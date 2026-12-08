from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .data import ViCocktailCollator, load_train_validation
from .evaluate import evaluate_split
from .model import Recognizer


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scheduler(optimizer, warmup: int, total: int):
    def scale(step: int) -> float:
        if step < warmup:
            return max(1, step) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def _checkpoint(model, optimizer, scheduler, step, best_wer, config):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "best_wer": best_wer,
        "config": config,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def _restore(path: Path, model, optimizer, scheduler):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if torch.cuda.is_available() and state["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return int(state["step"]), float(state["best_wer"])


def train(
    experiment: str,
    config_path: Path,
    run_dir: Path,
    resume: bool = False,
    max_steps: int | None = None,
    validation_eval_samples: int | None = None,
) -> Path:
    if experiment not in {"E1", "E2", "E3"}:
        raise ValueError("experiment must be E1, E2, or E3")
    config = yaml.safe_load(config_path.read_text())
    source, training = config["source"], config["training"]
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        training["max_steps"] = max_steps
    if validation_eval_samples is not None:
        if validation_eval_samples < 1:
            raise ValueError("validation_eval_samples must be positive")
        training["validation_eval_samples"] = validation_eval_samples
    run_config = {**config, "experiment": experiment}
    _seed(training["seed"])
    root = Path(__file__).resolve().parents[2]
    source_root = root / "references/AVSRCocktail"
    tokenizer_root = root / "references/viCocktail"
    from src.tokenizer.spm_tokenizer import TextTransform

    tokenizer = TextTransform(
        str(tokenizer_root / Path(source["tokenizer_model"]).name),
        str(tokenizer_root / Path(source["tokenizer_units"]).name),
    )
    model = Recognizer(
        experiment,
        config["experiments"][experiment],
        len(tokenizer.token_list),
        source["checkpoint"],
        source["checkpoint_revision"],
        os.environ.get("HF_HOME", str(root / "artifacts/cache")),
        training["loss_weights"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    encoder_ids = {id(parameter) for parameter in model.avsr.encoder.parameters()}
    encoder_params, decoder_params = [], []
    for parameter in model.parameters():
        (encoder_params if id(parameter) in encoder_ids else decoder_params).append(parameter)
    for parameter in encoder_params:
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [
            {"params": decoder_params, "lr": training["learning_rate"]},
            {"params": encoder_params, "lr": training["encoder_learning_rate"]},
        ]
    )
    scheduler = _scheduler(optimizer, training["warmup_steps"], training["max_steps"])

    train_rows, validation_rows = load_train_validation(
        source["dataset"], source["dataset_revision"],
        training["validation_samples"], training["seed"], training["shuffle_buffer"],
    )
    train_collator = ViCocktailCollator(source_root, tokenizer_root, subset="train")
    validation_collator = ViCocktailCollator(source_root, tokenizer_root, subset="val")
    train_loader = DataLoader(
        train_rows,
        batch_size=training["batch_size"],
        collate_fn=train_collator,
        num_workers=0,
    )
    batches = iter(train_loader)

    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "latest.pt"
    step, best_wer = 0, float("inf")
    if resume:
        if not latest.is_file():
            raise FileNotFoundError(f"cannot resume; checkpoint missing: {latest}")
        step, best_wer = _restore(latest, model, optimizer, scheduler)
        if step >= training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
    log_path = run_dir / "metrics.jsonl"
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    accumulation = training["gradient_accumulation_steps"]
    optimizer.zero_grad(set_to_none=True)
    model.train()

    while step < training["max_steps"]:
        if step == training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
        losses = []
        for _ in range(accumulation):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(train_loader)
                try:
                    batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("ViCocktail train split yielded no batches") from exc
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch)
                if not torch.isfinite(output.loss):
                    raise FloatingPointError(f"non-finite training loss at step {step}")
                loss = output.loss / accumulation
            scaler.scale(loss).backward()
            losses.append(float(output.loss.detach()))

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1

        if step % 25 == 0:
            row = {"step": step, "train_loss": float(np.mean(losses)), "lr": scheduler.get_last_lr()}
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

        if step % training["save_steps"] == 0 or step == training["max_steps"]:
            _save(latest, _checkpoint(model, optimizer, scheduler, step, best_wer, run_config))

        if step % training["eval_steps"] == 0 or step == training["max_steps"]:
            wer = evaluate_split(
                model,
                validation_rows,
                validation_collator,
                tokenizer,
                device,
                training["beam_size"],
                training.get("validation_eval_samples"),
            )
            row = {"step": step, "validation_wer": wer}
            print(json.dumps(row), flush=True)
            if wer < best_wer:
                best_wer = wer
                _save(run_dir / "best.pt", _checkpoint(model, optimizer, scheduler, step, best_wer, run_config))
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
            _save(latest, _checkpoint(model, optimizer, scheduler, step, best_wer, run_config))

    return run_dir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("E1", "E2", "E3"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--validation-eval-samples", type=int)
    args = parser.parse_args()
    result = train(
        args.experiment,
        args.config,
        args.run_dir / args.experiment,
        args.resume,
        args.max_steps,
        args.validation_eval_samples,
    )
    print(f"best_checkpoint={result}", flush=True)


if __name__ == "__main__":
    main()
