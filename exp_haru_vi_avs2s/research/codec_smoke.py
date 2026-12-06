"""Inspect a local Haru VibeVoice checkpoint without loading the language model."""

import argparse
import json
import math
import time
from pathlib import Path


def load_manifest(path, max_samples):
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    rows, ids, splits = [], set(), {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = (
            "sample_id", "source", "revision", "split", "speaker_id", "audio_path",
            "transcript", "license", "alignment_provenance",
        )
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip() for key in required
        ):
            raise ValueError(f"Invalid manifest fields at line {line_number}")
        sample_id = row["sample_id"]
        rate, duration = row.get("sample_rate"), row.get("duration_s")
        if (
            not sample_id.isascii() or not sample_id.replace("_", "").replace("-", "").isalnum()
            or sample_id in ids or type(rate) is not int or rate <= 0
            or type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0
            or row["split"] not in ("train", "validation", "test")
        ):
            raise ValueError(f"Invalid sample ID, audio metadata or split at line {line_number}")
        group = row["source"], row["speaker_id"]
        if splits.setdefault(group, row["split"]) != row["split"]:
            raise ValueError(f"Speaker crosses splits at line {line_number}: {group}")
        ids.add(sample_id)
        rows.append(row)
    if not rows:
        raise ValueError("Manifest is empty")
    return rows[:max_samples]


def read_samples(manifest, max_samples):
    rows = load_manifest(manifest, max_samples)
    return [(row, (manifest.parent / row["audio_path"]).read_bytes()) for row in rows]


def load_codec(checkpoint, device):
    import torch
    from haru.config import HaruConfig
    from haru.models.loaders import weight_files
    from haru.models.vibevoice_codec import VibeVoiceCodec
    from safetensors import safe_open

    config = HaruConfig.from_file(checkpoint / "config.json")
    weights, normalization = {}, {}
    for shard in weight_files(checkpoint):
        with safe_open(str(shard), framework="pt") as weight:
            for name in weight.keys():
                if name.startswith("codec."):
                    weights[name.removeprefix("codec.")] = weight.get_tensor(name)
                elif name in ("latent_bias", "latent_scale"):
                    normalization[name] = weight.get_tensor(name).float().to(device)
    with torch.device("meta"):
        codec = VibeVoiceCodec(config.codec)
    codec.load_state_dict(weights, strict=True, assign=True)
    codec.eval().requires_grad_(False).to(device)
    return config, codec, normalization["latent_bias"], normalization["latent_scale"]


def reconstruct(codec, stream, audio, frame_samples, latent_dim, bias, scale):
    import torch

    if audio.ndim != 1 or not audio.numel() or not torch.isfinite(audio).all():
        raise ValueError("Expected nonempty, finite mono audio")
    original_samples = audio.numel()
    padded = torch.nn.functional.pad(audio, (0, -original_samples % frame_samples))
    raw = codec.encode(padded)
    offline = codec.decode(raw)
    stream.reset()
    stream_latents, stream_audio = [], []
    for frame in padded.split(frame_samples):
        latent = stream.encode(frame[None])
        stream_latents.append(latent)
        stream_audio.append(stream.decode(latent))
    raw_stream = torch.cat(stream_latents, dim=1)
    streamed = torch.cat(stream_audio, dim=1)
    expected_latents = (1, padded.numel() // frame_samples, latent_dim)
    if raw.shape != expected_latents or raw_stream.shape != expected_latents:
        raise ValueError(f"Unexpected latent shapes: {raw.shape}, {raw_stream.shape}")
    if offline.shape != (1, padded.numel()) or streamed.shape != offline.shape:
        raise ValueError(f"Unexpected reconstructed audio shapes: {offline.shape}, {streamed.shape}")
    raw = raw.float()
    normalized = (raw + bias) * scale
    if not all(torch.isfinite(x).all() for x in (raw, normalized, raw_stream, offline, streamed)):
        raise ValueError("Non-finite codec output or normalization")
    torch.testing.assert_close(normalized / scale - bias, raw, rtol=1e-5, atol=1e-6)
    silence = codec.encode(torch.zeros_like(padded[:frame_samples])).float()
    offline = offline[0, :original_samples].float()
    streamed = streamed[0, :original_samples].float()
    return offline, streamed, {
        "input_samples": original_samples,
        "padding_samples": padded.numel() - original_samples,
        "latent_frames": raw.shape[1],
        "raw_mean": raw.mean().item(),
        "raw_std": raw.std(unbiased=False).item(),
        "normalized_mean": normalized.mean().item(),
        "normalized_std": normalized.std(unbiased=False).item(),
        "silence_raw_rms": silence.square().mean().sqrt().item(),
        "silence_normalized_rms": ((silence + bias) * scale).square().mean().sqrt().item(),
        "stream_latent_max_abs_error": (raw - raw_stream.float()).abs().max().item(),
        "stream_audio_max_abs_error": (offline - streamed).abs().max().item(),
        "stream_audio_rmse": (offline - streamed).square().mean().sqrt().item(),
        "stream_clipped_samples": (streamed.abs() > 1).sum().item(),
    }


def run_codec_smoke(checkpoint, revision, samples, output_dir, *, seed=1234, device="cpu"):
    """Reconstruct validated manifest samples and write the same artifacts on local and Modal runs."""
    import torch
    from haru.audio import decode_audio, save_audio
    from haru.models.vibevoice_codec import open_stream

    torch.manual_seed(seed)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Use a CUDA device with BF16 support for the original checkpoint")
    config, codec, bias, scale = load_codec(checkpoint, device)
    stream = open_stream(codec, backend="torch")
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "checkpoint_revision": revision, "device": str(device),
        "dtype": str(codec.dtype), "torch": torch.__version__, "seed": seed,
        "sample_rate": config.sample_rate, "frame_samples": config.frame_samples,
        "latent_domain": "raw encoder mean; normalization used for diagnostics only", "samples": [],
    }
    for row, audio_bytes in samples:
        audio = decode_audio(audio_bytes, sample_rate=config.sample_rate)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            offline, streamed, metrics = reconstruct(
                codec, stream, torch.from_numpy(audio).to(device), config.frame_samples,
                config.latent_dim, bias, scale,
            )
        metrics["seconds"] = time.perf_counter() - start
        metrics["rtf_offline_plus_streaming"] = metrics["seconds"] / (len(audio) / config.sample_rate)
        if device.type == "cuda":
            metrics["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        output = output_dir / row["sample_id"]
        output.mkdir()
        save_audio(output / "input.wav", audio, config.sample_rate)
        save_audio(output / "offline.wav", offline.cpu().numpy(), config.sample_rate)
        save_audio(output / "stream.wav", streamed.cpu().numpy(), config.sample_rate)
        result = {**row, **metrics}
        summary["samples"].append(result)
        (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"sample_id": row["sample_id"], **metrics}), flush=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-revision", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    samples = read_samples(args.manifest, args.max_samples)
    if args.dry_run:
        print(json.dumps({
            "samples": [row["sample_id"] for row, _ in samples],
            "checkpoint": str(args.checkpoint),
        }))
        return
    run_codec_smoke(
        args.checkpoint, args.checkpoint_revision, samples, args.output_dir,
        seed=args.seed, device=args.device,
    )


if __name__ == "__main__":
    main()
