"""Inspect the official AV1 safetensors header or run inference on one mouth-crop MP4."""

import argparse
import json
from pathlib import Path
import sys
import time


def inspect_checkpoint(path):
    config = json.loads((path / "config.json").read_text())
    with (path / "model.safetensors").open("rb") as weights:
        size = int.from_bytes(weights.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(weights.read(size))
    layers = sorted({
        int(key.split(".")[4]) for key in header
        if key.startswith("avsr.encoder.encoder.layers.")
    })
    expected = config["num_hidden_layers"]
    if layers != list(range(expected)):
        raise ValueError(f"Expected {expected} encoder layers, found indices {layers}")
    return {
        "checkpoint_bytes": (path / "model.safetensors").stat().st_size,
        "encoder_layers": len(layers),
        "configured_feature_width": config["hidden_size"],
        "vocab_size": config["odim"],
    }


def run_clip(args, metadata):
    import torch

    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    from src.avhubert_avsr.avhubert_avsr_model import AVHubertAVSR, get_beam_search_decoder
    from src.dataset.avhubert_dataset import AudioTransform, DataCollator, VideoTransform
    from src.tokenizer.spm_tokenizer import TextTransform
    from torchcodec.decoders import VideoDecoder

    device = torch.device(args.device)
    model, loading = AVHubertAVSR.from_pretrained(
        args.checkpoint, local_files_only=True, output_loading_info=True,
    )
    problems = {key: value for key, value in loading.items() if value}
    if problems:
        raise ValueError(f"AV1 checkpoint did not load strictly: {problems}")
    model.eval().requires_grad_(False).to(device)
    tokenizer = TextTransform(
        sp_model_path=str(args.tokenizer_dir / "unigram2048.model"),
        dict_path=str(args.tokenizer_dir / "unigram2048_units.txt"),
    )
    if len(tokenizer.token_list) != metadata["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size does not match AV1")
    collate = DataCollator(
        text_transform=tokenizer,
        audio_transform=AudioTransform(subset="test"),
        video_transform=VideoTransform(subset="test"),
    )
    clip = str(args.clip.resolve(strict=True))
    video_metadata = VideoDecoder(clip).metadata
    batch = collate([{"video": clip}])
    model = model.avsr
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        features = model.encoder(
            input_features=batch["audios"].to(device), video=batch["videos"].to(device),
        ).last_hidden_state
        count = int(batch["video_lengths"][0])
        if features.shape != (1, count, metadata["configured_feature_width"]):
            raise ValueError(f"Unexpected AV1 feature shape: {features.shape}")
        if not torch.isfinite(features).all():
            raise ValueError("Non-finite AV1 features")
        seconds = time.perf_counter() - started
        decode = get_beam_search_decoder(model, tokenizer.token_list).eval().to(device)
        hypotheses = decode(features[0])
        prediction = ""
        if hypotheses:
            prediction = tokenizer.post_process(hypotheses[0].yseq[1:].cpu()).replace("<eos>", "").strip()
    metrics = {
        "feature_shape": list(features.shape), "dtype": str(features.dtype),
        "audio_input_shape": list(batch["audios"].shape), "video_input_shape": list(batch["videos"].shape),
        "video_average_fps": video_metadata.average_fps, "encoder_seconds": seconds,
        "loading": loading, "prediction": prediction,
    }
    if device.type == "cuda":
        metrics["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    metadata = inspect_checkpoint(args.checkpoint)
    if args.clip:
        if not args.upstream or not args.tokenizer_dir:
            parser.error("--clip requires --upstream and --tokenizer-dir")
        metadata.update(run_clip(args, metadata))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
