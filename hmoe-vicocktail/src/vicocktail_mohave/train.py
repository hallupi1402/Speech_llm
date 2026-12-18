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

from .data import ViCocktailCollator, build_interference_audio_pool, load_train_validation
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


def _truncate_metrics(path: Path, checkpoint_step: int) -> None:
    if not path.is_file():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    keep = [row for row in rows if int(row.get("step", -1)) <= checkpoint_step]
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(row) + "\n" for row in keep), encoding="utf-8")
    temp.replace(path)


def _checkpoint(
    model, optimizer, scheduler, step, best_wer, config,
    av_frames_seen: int = 0, av_frames_counted_from_step: int = 0,
):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "best_wer": best_wer,
        "av_frames_seen": av_frames_seen,
        "av_frames_counted_from_step": av_frames_counted_from_step,
        "config": config,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def _restore(path: Path, model, optimizer, scheduler, restore_optimizer: bool = True):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    if restore_optimizer:
        optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if not restore_optimizer:
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
            group["lr"] = lr
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if torch.cuda.is_available() and state["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    step = int(state["step"])
    return (
        step,
        float(state["best_wer"]),
        int(state.get("av_frames_seen", 0)),
        int(state.get("av_frames_counted_from_step", step)),
    )


def train(
    experiment: str,
    config_path: Path,
    run_dir: Path,
    resume: bool = False,
    max_steps: int | None = None,
    validation_eval_samples: int | None = None,
    stop_at_step: int | None = None,
    reset_optimizer_on_resume: bool = False,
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
    if stop_at_step is not None and stop_at_step < 1:
        raise ValueError("stop_at_step must be positive")
    stop_at_step = min(stop_at_step or training["max_steps"], training["max_steps"])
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
    interference_audio = build_interference_audio_pool(
        train_rows,
        source["dataset"],
        source["dataset_revision"],
        training["interference_pool_size"],
        training["seed"],
        os.environ.get("HF_HOME", str(root / "artifacts/cache")),
        source_root,
    )
    train_collator = ViCocktailCollator(
        source_root,
        tokenizer_root,
        subset="train",
        speech_dataset=interference_audio,
    )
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
    step, best_wer, av_frames_seen, av_frames_counted_from_step = 0, float("inf"), 0, 0
    if resume:
        if not latest.is_file():
            raise FileNotFoundError(f"cannot resume; checkpoint missing: {latest}")
        step, best_wer, av_frames_seen, av_frames_counted_from_step = _restore(
            latest, model, optimizer, scheduler,
            restore_optimizer=not reset_optimizer_on_resume,
        )
        if step >= training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
    log_path = run_dir / "metrics.jsonl"
    if resume:
        _truncate_metrics(log_path, step)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    accumulation = training["gradient_accumulation_steps"]
    optimizer.zero_grad(set_to_none=True)
    model.train()

    while step < stop_at_step:
        if step == training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
        losses = []
        component_values: dict[str, list[float]] = {}
        router_stat_values: dict[str, list[list[float] | float]] = {}
        token_nll_sums, token_counts = [], []
        microbatches = []
        for _ in range(accumulation):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(train_loader)
                try:
                    batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("ViCocktail train split yielded no batches") from exc
            microbatches.append({
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            })
        microbatch_token_counts = [
            int(batch["labels"].ne(model.ignore_id).sum()) + batch["labels"].shape[0]
            for batch in microbatches
        ]
        accumulated_tokens = sum(microbatch_token_counts)
        if accumulated_tokens == 0:
            raise ValueError("accumulation group has no valid target tokens")
        av_frames_step = (
            sum(int(batch["video_lengths"].sum()) for batch in microbatches)
            if model.use_video else 0
        )
        av_frames_seen += av_frames_step
        for batch, valid_tokens in zip(microbatches, microbatch_token_counts):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch)
                if not torch.isfinite(output.loss):
                    raise FloatingPointError(f"non-finite training loss at step {step}")
                weighted_ce = output.loss_components["weighted_loss_ce"]
                auxiliary_loss = output.loss - weighted_ce
                loss = weighted_ce * (valid_tokens / accumulated_tokens) + auxiliary_loss / accumulation
            scaler.scale(loss).backward()
            losses.append(float(loss.detach()))
            token_nll_sums.append(float(output.token_loss.detach()) * valid_tokens)
            token_counts.append(valid_tokens)
            for name, value in output.loss_components.items():
                component_values.setdefault(name, []).append(float(value.detach()))
            for layer_index, layer_stats in enumerate(output.router_stats):
                for name, value in layer_stats.items():
                    scalar = value.detach().float().cpu()
                    router_stat_values.setdefault(
                        f"train/router/layer_{layer_index}/{name}", []
                    ).append(scalar.item() if scalar.ndim == 0 else scalar.tolist())

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1

        if step % 25 == 0:
            row = {
                "step": step,
                "train_loss": float(sum(losses)),
                "token_nll_per_token": sum(token_nll_sums) / max(1, sum(token_counts)),
                **{f"train/{name}": float(np.mean(values)) for name, values in component_values.items()},
                **{
                    name: np.asarray(values, dtype=np.float64).mean(axis=0).tolist()
                    if isinstance(values[0], list)
                    else float(np.mean(values))
                    for name, values in router_stat_values.items()
                },
                "train/gradient_norm": float(grad_norm),
                "train/av_frames_per_update": av_frames_step,
                "train/av_frames_seen": av_frames_seen,
                "train/av_frames_counted_from_step": av_frames_counted_from_step,
                "lr": scheduler.get_last_lr(),
            }
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

        if step % training["save_steps"] == 0 or step == stop_at_step:
            _save(latest, _checkpoint(
                model, optimizer, scheduler, step, best_wer, run_config,
                av_frames_seen, av_frames_counted_from_step,
            ))

        if step % training["eval_steps"] == 0 or step == stop_at_step:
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
                _save(run_dir / "best.pt", _checkpoint(
                    model, optimizer, scheduler, step, best_wer, run_config,
                    av_frames_seen, av_frames_counted_from_step,
                ))
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
            _save(latest, _checkpoint(
                model, optimizer, scheduler, step, best_wer, run_config,
                av_frames_seen, av_frames_counted_from_step,
            ))

    return run_dir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("E1", "E2", "E3"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--validation-eval-samples", type=int)
    parser.add_argument("--stop-at-step", type=int)
    parser.add_argument("--reset-optimizer-on-resume", action="store_true")
    args = parser.parse_args()
    result = train(
        args.experiment,
        args.config,
        args.run_dir / args.experiment,
        args.resume,
        args.max_steps,
        args.validation_eval_samples,
        args.stop_at_step,
        args.reset_optimizer_on_resume,
    )
    print(f"best_checkpoint={result}", flush=True)


if __name__ == "__main__":
    main()
