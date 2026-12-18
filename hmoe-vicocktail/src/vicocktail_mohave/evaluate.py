from __future__ import annotations

import argparse
import json
import math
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
    limit: int | None = None, show_examples: int = 0, diagnose_eos: bool = False,
):
    from jiwer import wer

    loader = DataLoader(rows, batch_size=1, collate_fn=collator)
    references, hypotheses = [], []
    eos_probabilities, eos_correct, eos_losses = [], [], []
    non_eos_loss_sum, non_eos_count = 0.0, 0
    forced_count, natural_count, decoded_count = 0, 0, 0
    length_ratios = []
    for index, row_batch in enumerate(loader):
        if limit is not None and index >= limit:
            break
        refs = row_batch.pop("transcripts")
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in row_batch.items()
        }
        if diagnose_eos:
            logits, targets = model.teacher_forced_logits(batch)
            log_probs = logits.log_softmax(-1)
            for row in range(targets.shape[0]):
                valid = targets[row] != model.ignore_id
                eos_mask = targets[row] == model.eos
                text_mask = valid & ~eos_mask
                eos_positions = eos_mask.nonzero(as_tuple=True)[0]
                if eos_positions.numel() != 1:
                    raise ValueError(f"expected one EOS target per row, got {eos_positions.numel()}")
                eos_position = eos_positions[0]
                eos_probabilities.append(float(log_probs[row, eos_position].exp()[model.eos]))
                eos_correct.append(float(logits[row, eos_position].argmax() == model.eos))
                eos_losses.append(float(-log_probs[row, eos_position, model.eos]))
                if text_mask.any():
                    non_eos_loss_sum += float(-log_probs[row, text_mask].gather(
                        1, targets[row, text_mask, None]
                    ).sum())
                    non_eos_count += int(text_mask.sum())
        predictions = model.transcribe(batch, tokenizer, beam_size)
        if diagnose_eos:
            for row, stats in enumerate(model.last_decode_stats):
                forced_count += int(stats["forced_eos"])
                natural_count += int(stats["natural_eos"])
                decoded_count += 1
                ref_tokens = int((batch["labels"][row] != model.ignore_id).sum())
                if ref_tokens:
                    length_ratios.append(stats["hyp_token_length"] / ref_tokens)
        for reference, prediction in zip(refs, predictions):
            if index < show_examples:
                print(
                    f"example[{index}] ref_words={len(reference.split())} "
                    f"hyp_words={len(prediction.split())} ref={reference!r}",
                    flush=True,
                )
                for start in range(0, len(prediction), 300):
                    print(f"example[{index}] hyp_part={prediction[start:start + 300]!r}", flush=True)
        hypotheses.extend(predictions)
        references.extend(refs)
    if not references:
        raise ValueError("evaluation split produced no samples")
    if diagnose_eos:
        ratios = sorted(length_ratios)
        percentile_90 = ratios[max(0, math.ceil(0.9 * len(ratios)) - 1)] if ratios else None
        report = {
            "samples": len(eos_probabilities),
            "teacher_forced_eos_probability": sum(eos_probabilities) / len(eos_probabilities),
            "eos_accuracy": sum(eos_correct) / len(eos_correct),
            "natural_eos_rate": natural_count / decoded_count,
            "forced_eos_rate": forced_count / decoded_count,
            "hyp_ref_token_length_ratio_median": ratios[len(ratios) // 2] if ratios else None,
            "hyp_ref_token_length_ratio_p90": percentile_90,
            "eos_ce_loss": sum(eos_losses) / len(eos_losses),
            "non_eos_ce_loss": non_eos_loss_sum / non_eos_count if non_eos_count else None,
            "decode_counts": {"natural_eos": natural_count, "forced_eos": forced_count},
        }
        print(f"eos_diagnostics\t{json.dumps(report, ensure_ascii=False)}", flush=True)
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
    parser.add_argument("--diagnose-eos", action="store_true")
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
            args.diagnose_eos,
        )
        print(f"{split}\tWER={results[split]:.4f}", flush=True)
    print(f"macro_average\tWER={sum(results.values()) / len(results):.4f}", flush=True)


if __name__ == "__main__":
    main()
