from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch
from .text import normalize_text


TEST_SPLITS = (
    "test",
    "test_snr_n5_interferer_1",
    "test_snr_n5_interferer_2",
    "test_snr_0_interferer_1",
    "test_snr_0_interferer_2",
    "test_snr_5_interferer_1",
    "test_snr_5_interferer_2",
    "test_snr_10_interferer_1",
    "test_snr_10_interferer_2",
)


def _text(value) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8")
    return str(value)


def load_train_validation(dataset_id: str, revision: str, count: int, seed: int, buffer: int):
    from datasets import load_dataset

    rows = load_dataset(dataset_id, split="train", streaming=True, revision=revision)
    rows = rows.shuffle(seed=seed, buffer_size=buffer)
    validation = rows.take(count).map(lambda row: {**row, "label": _text(row["label"])})
    train = rows.skip(count).map(lambda row: {**row, "label": _text(row["label"])})
    return train, validation


def load_test_split(dataset_id: str, revision: str, split: str):
    from datasets import load_dataset

    if split not in TEST_SPLITS:
        raise ValueError(f"unknown ViCocktail test split: {split}")
    return load_dataset(dataset_id, split=split, streaming=True, revision=revision)


class ViCocktailCollator:
    """Adapt ViCocktail MP4 shards to the pinned AV-HuBERT collator."""

    def __init__(self, source_root: str | Path, tokenizer_root: str | Path, subset: str):
        self.source_root = Path(source_root)
        self.tokenizer_root = Path(tokenizer_root)
        if not (self.source_root / "src/dataset/avhubert_dataset.py").is_file():
            raise FileNotFoundError(f"AVSR source checkout missing: {self.source_root}")
        sys.path.insert(0, str(self.source_root))
        from src.dataset.avhubert_dataset import AudioTransform, DataCollator, VideoTransform
        from src.tokenizer.spm_tokenizer import TextTransform

        self.text = TextTransform(
            str(self.tokenizer_root / "unigram2048.model"),
            str(self.tokenizer_root / "unigram2048_units.txt"),
        )
        self.collate = DataCollator(
            text_transform=self.text,
            # shortcut: training uses the dataset's provided audio as-is; add a
            # train-only interference pool when ViCocktail train is confirmed clean.
            audio_transform=AudioTransform(subset=subset),
            video_transform=VideoTransform(subset=subset),
        )

    def __call__(self, rows):
        with tempfile.TemporaryDirectory(prefix="vicocktail-batch-") as temp:
            prepared = []
            for index, row in enumerate(rows):
                item = dict(row)
                video = item["video"]
                if isinstance(video, Mapping):
                    if video.get("bytes") is not None:
                        video = video["bytes"]
                    elif video.get("path") and os.path.isfile(video["path"]):
                        video = video["path"]
                    else:
                        raise ValueError("ViCocktail row has no video bytes or readable path")
                if isinstance(video, (bytes, bytearray, memoryview)):
                    path = Path(temp) / f"{index}.mp4"
                    path.write_bytes(bytes(video))
                    video = path
                if not isinstance(video, (str, os.PathLike)):
                    raise TypeError(f"unsupported video value: {type(video).__name__}")
                item["video"] = os.fspath(video)
                item["label"] = normalize_text(_text(item["label"]))
                prepared.append(item)
            batch = self.collate(prepared)
        batch["labels"] = batch["labels"].squeeze(1).long()
        batch["video_lengths"] = batch["video_lengths"].long()
        batch["audio_lengths"] = batch["audio_lengths"].long()
        batch["transcripts"] = [normalize_text(_text(row["label"])) for row in rows]
        batch["sample_ids"] = [row.get("sample_id", "<missing>") for row in rows]
        return batch
