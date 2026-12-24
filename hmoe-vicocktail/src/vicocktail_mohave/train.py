from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
from datetime import timedelta
from itertools import islice
import json
import os
import queue
import random
import shutil
import threading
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
    _text,
    build_interference_audio_pool,
    load_fixed_validation_samples,
    load_train_validation,
    validation_sample_ids,
)
from .evaluate import evaluate_split, save_fixed_validation_samples
from .model import Recognizer


class RankRows(IterableDataset):
    """Give each rank its own row of every ``world_size`` group, minus ``exclude_ids``.

    Every rank reads the same stream and drops the same rows, so the groups stay aligned. Train is
    ``rows.skip(validation)`` of one shuffle order; from the second epoch on that order changes, so
    validation rows would land in train unless they are dropped by ``sample_id``.
    """

    def __init__(self, rows, rank, world_size, exclude_ids=frozenset()):
        self.rows, self.rank, self.world_size = rows, rank, world_size
        self.exclude_ids = frozenset(exclude_ids)

    def __iter__(self):
        rows = iter(self.rows)
        if self.exclude_ids:
            rows = (row for row in rows if _text(row["sample_id"]).strip() not in self.exclude_ids)
        while len(group := list(islice(rows, self.world_size))) == self.world_size:
            yield group[self.rank]


def _start_next_epoch(rows) -> None:
    """Move an exhausted HF stream to its next epoch: a new shuffle order, read from the start.

    Without this a stream resumed at its end stays empty: HF reapplies the saved (exhausted) state
    on every new iterator while the epoch still matches the checkpoint's.
    """
    if hasattr(rows, "set_epoch"):
        rows.set_epoch(rows.epoch + 1)
        print(f"train_stream_epoch={rows.epoch}", flush=True)


class PrefetchBatches:
    """Read and collate upcoming train batches on a background thread while the GPU computes.

    The stream cursor stays exact: ``cursor`` is the dataset state right after the rows of the last
    batch handed to the trainer, so batches still waiting in the queue are read again after a
    resume instead of being skipped. Collation draws from the process-global RNGs on this thread,
    so augmentation order is not bit-reproducible across runs (the shuffle-buffer refill on resume
    already breaks exact replay).
    """

    def __init__(self, loader: DataLoader, rows, depth: int):
        self.loader, self.rows = loader, rows
        self.iterator = iter(loader)  # created here: it consumes the global torch RNG
        self.cursor = rows.state_dict()
        self.ready: queue.Queue = queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._produce, name="prefetch-batches", daemon=True)

    def start(self) -> "PrefetchBatches":
        self.thread.start()
        return self

    def _produce(self) -> None:
        try:
            while True:
                try:
                    batch = next(self.iterator)
                except StopIteration:
                    _start_next_epoch(self.rows)
                    self.iterator = iter(self.loader)
                    try:
                        batch = next(self.iterator)
                    except StopIteration as exc:
                        raise RuntimeError("ViCocktail train split yielded no batches") from exc
                self.ready.put((self.rows.state_dict(), batch))
        except BaseException as exc:  # surface loader errors in the training thread
            self.ready.put((None, exc))

    def __iter__(self):
        return self

    def __next__(self):
        state, batch = self.ready.get()
        if state is None:
            raise batch
        self.cursor = state
        return batch

    def state_dict(self) -> dict:
        return copy.deepcopy(self.cursor)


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
    # Fail with a clear message instead of a half-written zip when the disk cannot hold the
    # new file next to the old one (Kaggle's /kaggle/working is a hard 20 GB volume).
    needed = path.stat().st_size if path.is_file() else 0
    free = shutil.disk_usage(path.parent).free
    if needed and free < needed * 1.02:
        raise OSError(
            f"not enough space to write {temp}: {free / 2**30:.1f} GiB free, "
            f"~{needed / 2**30:.1f} GiB needed"
        )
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


def _clone_cpu_tensors(value):
    """Copy CPU tensors so nothing keeps the mmapped checkpoint file alive after restore."""
    if isinstance(value, torch.Tensor):
        return value.clone() if value.device.type == "cpu" else value
    if isinstance(value, dict):
        return {key: _clone_cpu_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_cpu_tensors(item) for item in value)
    return value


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
        if hasattr(train_rows, "set_epoch"):
            # HF applies a saved state only while the dataset's epoch equals the state's epoch.
            train_rows.set_epoch(int(data_state.get("epoch", 0)))
        print("resume_data=stream_cursor_restored_shuffle_buffer_refilled", flush=True)
    elif data_state is not None:
        print("resume_data=stream_restarted", flush=True)
    else:
        print("resume_warning=checkpoint_has_no_train_data_state_stream_restarts", flush=True)
    rng = _clone_cpu_tensors(local_state["rng"]) if same_layout or rank == 0 else None
    # Adam keeps its CPU "step" tensors as views of the loaded state. With mmap=True they would pin
    # the whole checkpoint file on disk even after latest.pt is replaced (Kaggle session B ran out
    # of its 20 GB at the second save), so copy them out and drop every reference to the file.
    for parameter_state in optimizer.state.values():
        for key, item in list(parameter_state.items()):
            parameter_state[key] = _clone_cpu_tensors(item)
    result = (
        int(state["step"]),
        float(state["best_wer"]),
        int(state.get("av_frames_seen", 0)),
        int(state.get("av_frames_counted_from_step", int(state["step"]))),
        rng,
    )
    del state, rank_states, local_state, data_state
    return result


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
    time_budget_seconds: float | None = None,
    best_dir: Path | None = None,
    save_steps: int | None = None,
    prefetch_batches: int = 0,
    resume_from: Path | None = None,
) -> Path:
    started_at = time.monotonic()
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
    if save_steps is not None:
        if save_steps < 1:
            raise ValueError("save_steps must be positive")
        training["save_steps"] = save_steps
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
        # Rank 1 waits in a collective while rank 0 runs validation; 1h was too tight on T4.
        dist.init_process_group(
            "nccl", timeout=timedelta(hours=3), device_id=torch.device("cuda", local_rank),
        )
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
    excluded_ids = set() if profile_only else validation_sample_ids(validation_rows)
    train_loader = DataLoader(
        RankRows(train_rows, rank, world_size, excluded_ids) if distributed or excluded_ids else train_rows,
        batch_size=training["batch_size"],
        collate_fn=train_collator,
        num_workers=0,
    )
    latest = run_dir / "latest.pt"
    best_path = (best_dir or run_dir) / "best.pt"
    step, best_wer, av_frames_seen, av_frames_counted_from_step = 0, float("inf"), 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    resume_rng = None
    if resume:
        source_checkpoint = resume_from or latest
        if not source_checkpoint.is_file():
            raise FileNotFoundError(f"cannot resume; checkpoint missing: {source_checkpoint}")
        (step, best_wer, av_frames_seen, av_frames_counted_from_step, resume_rng) = _restore(
            source_checkpoint, model, optimizer, scheduler, scaler, train_rows,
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
    prefetcher = PrefetchBatches(train_loader, train_rows, prefetch_batches) if prefetch_batches > 0 else None
    batches = prefetcher if prefetcher is not None else iter(train_loader)
    if resume_rng is not None:
        # Creating a DataLoader iterator consumes the global torch RNG.
        _restore_rng(resume_rng)
    if prefetcher is not None:
        prefetcher.start()

    def data_state() -> dict:
        # Position after the last batch the trainer consumed, not after what is prefetched.
        return prefetcher.state_dict() if prefetcher is not None else train_rows.state_dict()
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
                "train_data_state": data_state(),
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
                av_frames_seen, av_frames_counted_from_step, scaler, data_state(),
            )
            if rank_states is not None:
                state["rank_states"] = rank_states
            _save(latest, state)
        if distributed:
            dist.barrier()

    loop_started = time.monotonic()
    loop_start_step = step
    data_seconds_total = 0.0
    longest_video_seen = 0
    save_seconds_last = 0.0
    eval_seconds_last = 3600.0  # pessimistic until the first validation in this session is timed

    while step < stop_at_step:
        update_started = time.monotonic()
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
                _start_next_epoch(train_rows)
                batches = iter(train_loader)
                try:
                    batch = next(batches)
                except StopIteration as exc:
                    raise RuntimeError("ViCocktail train split yielded no batches") from exc
            microbatches.append(batch)
        data_seconds = time.monotonic() - update_started
        data_seconds_total += data_seconds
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
        # Longest clip in this update (batch size 1 on Kaggle): it sets the activation peak.
        longest_video = max(int(batch["video_lengths"].max()) for batch in microbatches) if model.use_video else 0
        longest_audio = max(int(batch["audio_lengths"].max()) for batch in microbatches)
        if distributed:
            counts = torch.tensor([accumulated_tokens, av_frames_step], device=device)
            dist.all_reduce(counts)
            accumulated_tokens, av_frames_step = counts.tolist()
            longest = torch.tensor([longest_video, longest_audio], device=device)
            dist.all_reduce(longest, op=dist.ReduceOp.MAX)
            longest_video, longest_audio = longest.tolist()
        longest_video_seen = max(longest_video_seen, int(longest_video))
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
                "train/longest_video_frames": longest_video,
                "train/longest_audio_samples": longest_audio,
                "train/longest_video_frames_session": longest_video_seen,
                "train/av_frames_seen": av_frames_seen,
                "train/av_frames_counted_from_step": av_frames_counted_from_step,
                "lr": scheduler.get_last_lr(),
                "time/update_seconds": time.monotonic() - update_started,
                "time/data_seconds": data_seconds,
                "time/avg_update_seconds": (time.monotonic() - loop_started) / (step - loop_start_step),
                "time/avg_data_seconds": data_seconds_total / (step - loop_start_step),
                "time/last_save_seconds": save_seconds_last,
                "time/elapsed_seconds": time.monotonic() - started_at,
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

        out_of_time = False
        if time_budget_seconds is not None and not profile_only:
            # Leave room for one more update, a save and a slow update before the hard session limit.
            average = (time.monotonic() - loop_started) / (step - loop_start_step)
            reserve = 2 * average + max(save_seconds_last, 120.0)
            if (step + 1) % training["eval_steps"] == 0:
                reserve += eval_seconds_last + max(save_seconds_last, 120.0)
            flag = torch.tensor(
                [float(time.monotonic() - started_at + reserve > time_budget_seconds)], device=device,
            )
            if distributed:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            out_of_time = bool(flag.item())

        should_save = not profile_only and (
            step % training["save_steps"] == 0 or step == stop_at_step or out_of_time
        )
        if should_save:
            save_started = time.monotonic()
            save_latest()
            save_seconds_last = time.monotonic() - save_started
            if primary:
                print(json.dumps({"step": step, "save_seconds": save_seconds_last}), flush=True)
        if out_of_time:
            if primary:
                print(json.dumps({"step": step, "stopped_by_time_budget": True,
                                  "elapsed_seconds": time.monotonic() - started_at}), flush=True)
            break

        should_evaluate = not profile_only and (
            step % training["eval_steps"] == 0 or (step == stop_at_step and not skip_final_validation)
        )
        eval_started = time.monotonic()
        if should_evaluate and primary:
            # Hand cached training blocks back before beam search allocates on the same GPU.
            torch.cuda.empty_cache()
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
                    _save(best_path, _checkpoint(
                        model, optimizer, scheduler, step, best_wer, run_config,
                        av_frames_seen, av_frames_counted_from_step, scaler,
                        data_state(),
                    ))
            with log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(row) + "\n")
        if should_evaluate:
            save_latest()
            eval_seconds_last = time.monotonic() - eval_started

    if distributed:
        dist.destroy_process_group()
    return run_dir / "metrics.jsonl" if profile_only else latest if latest_only else best_path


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
    parser.add_argument(
        "--time-budget-seconds", type=float,
        help="save latest.pt and stop before this many seconds since start (e.g. Kaggle's 12h limit)",
    )
    parser.add_argument("--best-dir", type=Path, help="where best.pt is written (default: run dir)")
    parser.add_argument(
        "--resume-from", type=Path,
        help="checkpoint to resume from instead of RUN_DIR/latest.pt (e.g. a read-only Kaggle input)",
    )
    parser.add_argument("--save-steps", type=int, help="override training.save_steps (latest.pt cadence)")
    parser.add_argument(
        "--prefetch-batches", type=int, default=0,
        help="collate this many train batches ahead on a background thread (0 = inline, as before)",
    )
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
        args.time_budget_seconds,
        args.best_dir,
        args.save_steps,
        args.prefetch_batches,
        args.resume_from,
    )
    if os.environ.get("RANK", "0") == "0":
        print(f"best_checkpoint={result}" if not args.latest_only else f"latest_checkpoint={result}", flush=True)


if __name__ == "__main__":
    main()
