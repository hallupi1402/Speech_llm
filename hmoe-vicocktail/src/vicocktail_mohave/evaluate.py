from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from .data import TEST_SPLITS, ViCocktailCollator, load_test_split, load_train_validation
from .model import Recognizer
from .text import normalize_text


def evaluate_split(
    model, rows, collator, tokenizer, device, beam_size: int,
    limit: int | None = None, show_examples: int = 0,
):
    from jiwer import wer

    loader = DataLoader(rows, batch_size=1, collate_fn=collator)
    references, hypotheses = [], []
    for index, row_batch in enumerate(loader):
        if limit is not None and index >= limit:
            break
        refs = row_batch.pop("transcripts")
        sample_ids = row_batch.pop("sample_ids")
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in row_batch.items()
        }
        predictions = model.transcribe(batch, tokenizer, beam_size)
        for reference, prediction in zip(refs, predictions):
            if index < show_examples:
                print(
                    f"[DEBUG-pair-12k] index={index} sample_id={sample_ids[0]!r} "
                    f"ref_words={len(reference.split())} "
                    f"hyp_words={len(prediction.split())} ref={reference!r}",
                    flush=True,
                )
                label_ids = [int(token) for token in row_batch["labels"][0].tolist() if token >= 0]
                print(f"[DEBUG-tokenizer-12k] round_trip={tokenizer.post_process(label_ids)!r}", flush=True)
                for start in range(0, len(prediction), 300):
                    print(f"example[{index}] hyp_part={prediction[start:start + 300]!r}", flush=True)
        hypotheses.extend(predictions)
        references.extend(refs)
    if not references:
        raise ValueError("evaluation split produced no samples")
    return wer(
        [normalize_text(text) for text in references],
        [normalize_text(text) for text in hypotheses],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("E1", "E2", "E3"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--split", choices=(*TEST_SPLITS, "all", "validation"), default="all")
    parser.add_argument("--video-off", action="store_true", help="E4: evaluate an E3 checkpoint without video")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--show-examples", type=int, default=0)
    args = parser.parse_args()
    if args.video_off and args.experiment != "E3":
        parser.error("--video-off is only valid for E3 checkpoints")

    config = yaml.safe_load(args.config.read_text())
    source = config["source"]
    from src.tokenizer.spm_tokenizer import TextTransform

    root = Path(__file__).resolve().parents[2]
    source_root = root / "references/AVSRCocktail"
    tokenizer_root = root / "references/viCocktail"
    tokenizer = TextTransform(
        str(tokenizer_root / Path(source["tokenizer_model"]).name),
        str(tokenizer_root / Path(source["tokenizer_units"]).name),
    )
    subset = "val" if args.split == "validation" else "test"
    collator = ViCocktailCollator(source_root, tokenizer_root, subset=subset)
    model = Recognizer(
        args.experiment,
        config["experiments"][args.experiment],
        len(tokenizer.token_list),
        source["checkpoint"],
        source["checkpoint_revision"],
        os.environ.get("HF_HOME", str(root / "artifacts/cache")),
        config["training"]["loss_weights"],
    )
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    splits = TEST_SPLITS if args.split == "all" else (args.split,)
    results = {}
    for split in splits:
        if split == "validation":
            _, rows = load_train_validation(
                source["dataset"], source["dataset_revision"],
                config["training"]["validation_samples"],
                config["training"]["seed"],
                config["training"]["shuffle_buffer"],
            )
        else:
            rows = load_test_split(source["dataset"], source["dataset_revision"], split)
        if args.video_off:
            model.use_video = False
        results[split] = evaluate_split(
            model,
            rows,
            collator,
            tokenizer,
            device,
            config["training"]["beam_size"],
            args.limit,
            args.show_examples,
        )
        print(f"{split}\tWER={results[split]:.4f}", flush=True)
    print(f"macro_average\tWER={sum(results.values()) / len(results):.4f}", flush=True)


if __name__ == "__main__":
    main()
