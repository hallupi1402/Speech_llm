from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
from itertools import islice
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset
import yaml

from .data import (
    ViCocktailCollator,
    build_interference_audio_pool,
    load_fixed_validation_samples,
    load_train_validation,
)
from .evaluate import evaluate_split, save_fixed_validation_samples
from .model import Recognizer


class RankRows(IterableDataset):
    def __init__(self, rows, rank, world_size):
        self.rows, self.rank, self.world_size = rows, rank, world_size

    def __iter__(self):
        rows = iter(self.rows)
        while len(group := list(islice(rows, self.world_size))) == self.world_size:
            yield group[self.rank]


class DistributedLoss(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, ce_scale, auxiliary_scale):
        self.output = self.model(batch)
        ce = self.output.loss_components["weighted_loss_ce"]
        return ce * ce_scale + (self.output.loss - ce) * auxiliary_scale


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
    scaler=None, train_data_state: dict | None = None,
):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "train_data_state": train_data_state,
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


def _restore_rng(rng: dict) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng["cuda"] is not None:
        if "cuda_device" in rng:
            torch.cuda.set_rng_state(rng["cuda"][0])
        else:
            torch.cuda.set_rng_state_all(rng["cuda"])


def _restore(
    path: Path, model, optimizer, scheduler, scaler, train_rows,
    restore_optimizer: bool = True,
    restore_data_state: bool = True,
    rank: int = 0,
    world_size: int = 1,
):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(state["model"], strict=True)
    if restore_optimizer:
        optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if not restore_optimizer:
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
            group["lr"] = lr
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    else:
        print("resume_warning=checkpoint_has_no_amp_scaler_state", flush=True)
    rank_states = state.get("rank_states")
    same_layout = rank_states is not None and len(rank_states) == world_size
    local_state = rank_states[rank] if same_layout else state
    data_state = local_state.get("train_data_state")
    if world_size > 1 and not same_layout:
        restore_data_state = False
    if data_state is not None and restore_data_state:
        # shortcut: shuffle-buffer order changes on resume, serialize the buffer if exact sample replay is required.
        train_rows.load_state_dict(data_state)
        print("resume_data=stream_cursor_restored_shuffle_buffer_refilled", flush=True)
    elif data_state is not None:
        print("resume_data=stream_restarted", flush=True)
    else:
        print("resume_warning=checkpoint_has_no_train_data_state_stream_restarts", flush=True)
    rng = local_state["rng"] if same_layout or rank == 0 else None
    step = int(state["step"])
    return (
        step,
        float(state["best_wer"]),
        int(state.get("av_frames_seen", 0)),
        int(state.get("av_frames_counted_from_step", step)),
        rng,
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
    profile_only: bool = False,
    profile_unfreeze_encoder: bool = False,
    batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    reset_data_on_resume: bool = False,
    latest_only: bool = False,
    skip_final_validation: bool = False,
) -> Path:
    if experiment not in {"E1", "E2", "E3"}:
        raise ValueError("experiment must be E1, E2, or E3")
    config = yaml.safe_load(config_path.read_text())
    source, training = config["source"], config["training"]
    if profile_unfreeze_encoder and not profile_only:
        raise ValueError("--profile-unfreeze-encoder requires --profile-only")
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        training["batch_size"] = batch_size
    if gradient_accumulation_steps is not None:
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        training["gradient_accumulation_steps"] = gradient_accumulation_steps
    if profile_only:
        training["max_steps"] = 2
        training["encoder_frozen_steps"] = 0 if profile_unfreeze_encoder else 1
        training["interference_pool_size"] = 1
        training["validation_samples"] = 1
        training["shuffle_buffer"] = min(training["shuffle_buffer"], 100)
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
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0")) if distributed else 0
    primary = rank == 0
    if distributed:
        if stop_at_step > training["encoder_frozen_steps"]:
            raise ValueError("Distributed mode currently supports the frozen encoder stage only")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=timedelta(hours=1))
        print(f"rank={rank} device=cuda:{local_rank} gpu={torch.cuda.get_device_name()}", flush=True)
        run_config["world_size"] = world_size
    _seed(training["seed"] + rank)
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
    if profile_only and profile_unfreeze_encoder:
        for parameter in encoder_params:
            parameter.requires_grad_(True)
    if profile_only:
        print(json.dumps({
            "profile": "model",
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "encoder_parameters": sum(parameter.numel() for parameter in encoder_params),
            "decoder_and_other_parameters": sum(parameter.numel() for parameter in model.parameters())
            - sum(parameter.numel() for parameter in encoder_params),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "batch_size": training["batch_size"],
            "gradient_accumulation_steps": training["gradient_accumulation_steps"],
        }), flush=True)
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
    run_dir.mkdir(parents=True, exist_ok=True)
    fixed_validation_samples = None
    if primary and experiment == "E3" and not profile_only:
        fixed_validation_samples = load_fixed_validation_samples(
            validation_rows,
            training.get("validation_sample_log_count", 20),
            run_dir / "validation_samples" / "manifest.json",
        )
    if distributed and not primary:
        dist.barrier()
    interference_audio = None if profile_only else build_interference_audio_pool(
        train_rows,
        source["dataset"],
        source["dataset_revision"],
        training["interference_pool_size"],
        training["seed"],
        os.environ.get("HF_HOME", str(root / "artifacts/cache")),
        source_root,
    )
    if distributed and primary:
        dist.barrier()
    train_collator = ViCocktailCollator(
        source_root,
        tokenizer_root,
        subset="train",
        speech_dataset=interference_audio,
    )
    validation_collator = ViCocktailCollator(source_root, tokenizer_root, subset="val")
    train_loader = DataLoader(
        RankRows(train_rows, rank, world_size) if distributed else train_rows,
        batch_size=training["batch_size"],
        collate_fn=train_collator,
        num_workers=0,
    )
    latest = run_dir / "latest.pt"
    step, best_wer, av_frames_seen, av_frames_counted_from_step = 0, float("inf"), 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    resume_rng = None
    if resume:
        if not latest.is_file():
            raise FileNotFoundError(f"cannot resume; checkpoint missing: {latest}")
        (step, best_wer, av_frames_seen, av_frames_counted_from_step, resume_rng) = _restore(
            latest, model, optimizer, scheduler, scaler, train_rows,
            restore_optimizer=not reset_optimizer_on_resume,
            restore_data_state=not reset_data_on_resume,
            rank=rank, world_size=world_size,
        )
        if step >= training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
    log_path = run_dir / "metrics.jsonl"
    if primary and resume:
        _truncate_metrics(log_path, step)
    elif primary:
        log_path.unlink(missing_ok=True)
    batches = iter(train_loader)
    if resume_rng is not None:
        # Creating a DataLoader iterator consumes the global torch RNG.
        _restore_rng(resume_rng)
    accumulation = training["gradient_accumulation_steps"]
    optimizer.zero_grad(set_to_none=True)
    model.train()

    loss_model = DistributedLoss(model)
    forward_model = DistributedDataParallel(
        loss_model, device_ids=[torch.cuda.current_device()], find_unused_parameters=True,
        broadcast_buffers=False, gradient_as_bucket_view=True,
    ) if distributed else loss_model

    def save_latest():
        rank_states = None
        if distributed:
            local_state = {
                "train_data_state": train_rows.state_dict(),
                "rng": {
                    "python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(), "cuda": [torch.cuda.get_rng_state()],
                    "cuda_device": True,
                },
            }
            rank_states = [None] * world_size
            dist.all_gather_object(rank_states, local_state)
        if primary:
            state = _checkpoint(
                model, optimizer, scheduler, step, best_wer, run_config,
                av_frames_seen, av_frames_counted_from_step, scaler, train_rows.state_dict(),
            )
            if rank_states is not None:
                state["rank_states"] = rank_states
            _save(latest, state)
        if distributed:
            dist.barrier()

    while step < stop_at_step:
        if step == training["encoder_frozen_steps"]:
            for parameter in encoder_params:
                parameter.requires_grad_(True)
        losses = []
        component_values: dict[str, list[float]] = {}
        router_stat_values: dict[str, list[list[float] | float]] = {}
        token_nll_sums, token_counts = [], []
        microbatches = []
        profile_started = time.perf_counter() if profile_only else 0.0
        if profile_only and device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(accumulation):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(train_loader)
                try:
                    batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("ViCocktail train split yielded no batches") from exc
            microbatches.append(batch)
        profile_data_seconds = time.perf_counter() - profile_started if profile_only else 0.0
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
        if distributed:
            counts = torch.tensor([accumulated_tokens, av_frames_step], device=device)
            dist.all_reduce(counts)
            accumulated_tokens, av_frames_step = counts.tolist()
        av_frames_seen += av_frames_step
        for index, (batch, valid_tokens) in enumerate(zip(microbatches, microbatch_token_counts)):
            batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            sync = forward_model.no_sync() if distributed and index + 1 < accumulation else nullcontext()
            with sync:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = forward_model(
                        batch, world_size * valid_tokens / accumulated_tokens, 1 / accumulation
                    )
                    output = loss_model.output
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite training loss at step {step}")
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
        profile_update_seconds = 0.0
        if profile_only:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            profile_update_seconds = time.perf_counter() - profile_started

        if step % 25 == 0 or step == stop_at_step or profile_only:
            totals = torch.tensor([sum(losses), sum(token_nll_sums), sum(token_counts)],
                                  dtype=torch.float64, device=device) if distributed else None
            if totals is not None:
                dist.all_reduce(totals)
                loss_sum, nll_sum, token_count = totals.tolist()
            else:
                loss_sum, nll_sum, token_count = sum(losses), sum(token_nll_sums), sum(token_counts)

            row = {
                "step": step,
                "train_loss": loss_sum / world_size,
                "token_nll_per_token": nll_sum / max(1, token_count),
                **{f"train/{name}": float(np.mean(values)) for name, values in component_values.items()},
                **({} if profile_only else {
                    name: np.asarray(values, dtype=np.float64).mean(axis=0).tolist()
                    if isinstance(values[0], list)
                    else float(np.mean(values))
                    for name, values in router_stat_values.items()
                }),
                "train/gradient_norm": float(grad_norm),
                "train/av_frames_per_update": av_frames_step,
                "train/av_frames_seen": av_frames_seen,
                "train/av_frames_counted_from_step": av_frames_counted_from_step,
                "lr": scheduler.get_last_lr(),
            }
            if profile_only:
                row.update({
                    "profile/data_seconds": profile_data_seconds,
                    "profile/update_seconds": profile_update_seconds,
                    "profile/av_frames_per_update": av_frames_step,
                    "profile/max_memory_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == "cuda" else 0.0,
                    "profile/max_memory_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                    if device.type == "cuda" else 0.0,
                })
            if distributed:
                peak = torch.tensor([torch.cuda.max_memory_reserved(device)], device=device)
                peaks = [torch.empty_like(peak) for _ in range(world_size)]
                dist.all_gather(peaks, peak)
                row["peak_reserved_mib_by_rank"] = [int(value.item()) / 2**20 for value in peaks]
                row["rank_local_metrics"] = rank
            if primary:
                with log_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(row) + "\n")
            if primary or profile_only:
                print(json.dumps(row), flush=True)

        should_save = not profile_only and (step % training["save_steps"] == 0 or step == stop_at_step)
        if should_save:
            save_latest()

        should_evaluate = not profile_only and (
            step % training["eval_steps"] == 0 or (step == stop_at_step and not skip_final_validation)
        )
        if should_evaluate and primary:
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
            if fixed_validation_samples is not None:
                sample_path = (
                    run_dir / "validation_samples" / f"step_{step:06d}.jsonl"
                )
                save_fixed_validation_samples(
                    model,
                    fixed_validation_samples,
                    validation_collator,
                    tokenizer,
                    device,
                    training["beam_size"],
                    step,
                    sample_path,
                )
                row["validation_sample_predictions"] = str(sample_path)
            print(json.dumps(row), flush=True)
            if wer < best_wer:
                best_wer = wer
                if not latest_only:
                    _save(run_dir / "best.pt", _checkpoint(
                        model, optimizer, scheduler, step, best_wer, run_config,
                        av_frames_seen, av_frames_counted_from_step, scaler,
                        train_rows.state_dict(),
                    ))
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
        if should_evaluate:
            save_latest()

    if distributed:
        dist.destroy_process_group()
    return run_dir / ("metrics.jsonl" if profile_only else "latest.pt" if latest_only else "best.pt")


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
    parser.add_argument("--reset-data-on-resume", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-unfreeze-encoder", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--latest-only", action="store_true")
    parser.add_argument("--skip-final-validation", action="store_true")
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
        args.profile_only,
        args.profile_unfreeze_encoder,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.reset_data_on_resume,
        args.latest_only,
        args.skip_final_validation,
    )
    if os.environ.get("RANK", "0") == "0":
        print(f"best_checkpoint={result}" if not args.latest_only else f"latest_checkpoint={result}", flush=True)


if __name__ == "__main__":
    main()
