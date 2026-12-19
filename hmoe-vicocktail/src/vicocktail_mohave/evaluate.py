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
    output_path: Path | None = None,
):
    from jiwer import wer

    loader = DataLoader(rows, batch_size=1, collate_fn=collator)
    references, hypotheses = [], []
    eos_probabilities, eos_correct, eos_losses = [], [], []
    non_eos_loss_sum, non_eos_count = 0.0, 0
    forced_count, natural_count, decoded_count = 0, 0, 0
    length_ratios = []
    records = []
    for index, row_batch in enumerate(loader):
        if limit is not None and index >= limit:
            break
        refs = row_batch.pop("transcripts")
        sample_ids = row_batch.pop("sample_ids")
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
        for sample_id, reference, prediction in zip(sample_ids, refs, predictions):
            normalized_reference = normalize_text(reference)
            normalized_prediction = normalize_text(prediction)
            if output_path is not None:
                records.append({
                    "sample_id": sample_id,
                    "ref": normalized_reference,
                    "hyp": normalized_prediction,
                    "ref_words": len(normalized_reference.split()),
                    "hyp_words": len(normalized_prediction.split()),
                })
            if index < show_examples:
                print(
                    f"example[{index}] sample_id={sample_id} "
                    f"ref={normalized_reference!r} hyp={normalized_prediction!r}",
                    flush=True,
                )
                if len(normalized_prediction) > 1000:
                    print(f"example[{index}] hyp_truncated=true", flush=True)
        hypotheses.extend(predictions)
        references.extend(refs)
    if not references:
        raise ValueError("evaluation split produced no samples")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        temporary.replace(output_path)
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


def save_fixed_validation_samples(
    model, rows, collator, tokenizer, device, beam_size: int, step: int, output_path: Path,
) -> None:
    loader = DataLoader(rows, batch_size=1, collate_fn=collator)
    records = []
    for row_batch in loader:
        references = row_batch.pop("transcripts")
        sample_ids = row_batch.pop("sample_ids")
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in row_batch.items()
        }
        hypotheses = model.transcribe(batch, tokenizer, beam_size)
        for sample_id, reference, hypothesis in zip(sample_ids, references, hypotheses):
            if not sample_id:
                raise ValueError("fixed validation sample is missing sample_id")
            reference = normalize_text(reference)
            hypothesis = normalize_text(hypothesis)
            records.append({
                "step": step,
                "sample_id": sample_id,
                "ref": reference,
                "hyp": hypothesis,
                "ref_words": len(reference.split()),
                "hyp_words": len(hypothesis.split()),
            })
    if len(records) != len(rows):
        raise RuntimeError(f"saved {len(records)} of {len(rows)} fixed validation predictions")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    temporary.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("E1", "E2", "E3"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--encoder-init-only", action="store_true",
        help="evaluate with the configured pretrained encoder and a randomly initialized decoder",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--split", choices=(*TEST_SPLITS, "all", "validation"), default="all")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--video-off", action="store_true", help="E4: evaluate an E3 checkpoint without video")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--show-examples", type=int, default=0)
    parser.add_argument("--diagnose-eos", action="store_true")
    args = parser.parse_args()
    if args.encoder_init_only and args.checkpoint is not None:
        parser.error("--encoder-init-only cannot be combined with --checkpoint")
    if not args.encoder_init_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --encoder-init-only is set")
    if args.video_off and args.experiment != "E3":
        parser.error("--video-off is only valid for E3 checkpoints")

    config = yaml.safe_load(args.config.read_text())
    source = config["source"]
    if args.encoder_init_only:
        torch.manual_seed(config["training"]["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config["training"]["seed"])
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
    if args.encoder_init_only:
        print(
            "initialization=pretrained_encoder_only "
            "decoder=random "
            f"encoder_checkpoint={source['checkpoint']}@{source['checkpoint_revision']}",
            flush=True,
        )
    else:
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
            args.show_examples if args.split != "all" or split == "test" else 0,
            args.diagnose_eos,
            args.output_dir / f"{split}.jsonl" if args.output_dir else None,
        )
        print(f"{split}\tWER={results[split]:.4f}", flush=True)
    macro_average = sum(results.values()) / len(results)
    print(f"macro_average\tWER={macro_average:.4f}", flush=True)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "initialization": "pretrained_encoder_only_random_decoder" if args.encoder_init_only else "checkpoint",
            "encoder_checkpoint": source["checkpoint"],
            "encoder_revision": source["checkpoint_revision"],
            "dataset": source["dataset"],
            "dataset_revision": source["dataset_revision"],
            "WER_by_split": results,
            "macro_average_WER": macro_average,
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
