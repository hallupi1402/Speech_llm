from __future__ import annotations

import json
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


def validation_sample_ids(rows) -> set[str]:
    """IDs of every validation row, to keep them out of train once the shuffle order changes."""
    ids = {_text(row["sample_id"]).strip() for row in rows}
    if not ids:
        raise RuntimeError("validation split yielded no sample IDs")
    return ids


def load_fixed_validation_samples(rows, count: int, manifest_path: str | Path):
    if count < 1:
        raise ValueError("fixed validation sample count must be positive")
    samples = list(rows.take(count))
    if len(samples) != count:
        raise RuntimeError(f"validation split yielded only {len(samples)} of {count} fixed samples")
    sample_ids = [_text(row["sample_id"]).strip() for row in samples]
    if any(not sample_id for sample_id in sample_ids) or len(set(sample_ids)) != count:
        raise RuntimeError("fixed validation samples require unique, non-empty sample_id values")

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        saved_ids = json.loads(manifest_path.read_text(encoding="utf-8"))
        if set(sample_ids) != set(saved_ids):
            raise RuntimeError(
                "fixed validation sample IDs changed; refusing to compare different examples"
            )
        samples_by_id = dict(zip(sample_ids, samples))
        samples = [samples_by_id[sample_id] for sample_id in saved_ids]
    else:
        temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        temporary.write_text(json.dumps(sample_ids, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    return samples


def load_test_split(dataset_id: str, revision: str, split: str):
    from datasets import load_dataset

    if split not in TEST_SPLITS:
        raise ValueError(f"unknown ViCocktail test split: {split}")
    return load_dataset(dataset_id, split=split, streaming=True, revision=revision)


def build_interference_audio_pool(
    train_rows,
    dataset_id: str,
    revision: str,
    size: int,
    seed: int,
    cache_root: str | Path,
    source_root: str | Path,
) -> list[dict[str, str]]:
    """Cache a small, repeatable pool of clean train audio for speech mixing."""
    if size < 1:
        raise ValueError("interference pool size must be positive")
    dataset_key = dataset_id.replace("/", "--")
    cache_dir = Path(cache_root) / "vicocktail-interference" / dataset_key / f"{revision}-{size}-{seed}"
    manifest = cache_dir / "manifest.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        if len(entries) == size and all((cache_dir / name).is_file() for name in entries):
            return [{"video": str(cache_dir / name)} for name in entries]
        raise RuntimeError(f"incomplete ViCocktail interference cache: {cache_dir}")

    from scipy.io import wavfile

    source_root = Path(source_root)
    sys.path.insert(0, str(source_root))
    from src.dataset.avhubert_dataset import load_audio

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    rows = train_rows.take(size * 4)
    names = []
    with tempfile.TemporaryDirectory(prefix="pool-", dir=cache_dir.parent) as temporary:
        pool_dir = Path(temporary)
        for row in rows:
            video = row["video"]
            if isinstance(video, Mapping):
                video = video.get("bytes") or video.get("path")
            if isinstance(video, (bytes, bytearray, memoryview)):
                video_path = pool_dir / f"source-{len(names)}.mp4"
                video_path.write_bytes(bytes(video))
                remove_video = True
            elif isinstance(video, (str, os.PathLike)) and os.path.isfile(video):
                video_path = Path(video)
                remove_video = False
            else:
                continue

            audio = load_audio(os.fspath(video_path))
            if remove_video:
                video_path.unlink(missing_ok=True)
            duration = audio.shape[0] / 16000
            if not 2 <= duration <= 10:
                continue
            name = f"audio-{len(names):05d}.wav"
            waveform = audio.squeeze(-1).clamp(-1, 1)
            wavfile.write(
                str(pool_dir / name),
                16000,
                (waveform * 32767).to(torch.int16).numpy(),
            )
            names.append(name)
            if len(names) == size:
                break

        if len(names) != size:
            raise RuntimeError(
                f"could build only {len(names)} of {size} ViCocktail interference clips"
            )
        (pool_dir / "manifest.json").write_text(json.dumps(names), encoding="utf-8")
        try:
            os.rename(pool_dir, cache_dir)
        except FileExistsError:
            if not (cache_dir / "manifest.json").is_file():
                raise

    return [{"video": str(cache_dir / name)} for name in names]


class _TrainingVideoTransform:
    def __init__(self, transform, horizontal_flip: bool):
        self.transform = transform
        self.horizontal_flip = horizontal_flip

    def __call__(self, video):
        if self.horizontal_flip and torch.rand(()) < 0.5:
            video = torch.flip(video, dims=(-1,))
        return self.transform(video)


class ViCocktailCollator:
    """Adapt ViCocktail MP4 shards to the pinned AV-HuBERT collator."""

    def __init__(
        self,
        source_root: str | Path,
        tokenizer_root: str | Path,
        subset: str,
        speech_dataset: list[dict[str, str]] | None = None,
    ):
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
        audio_transform = AudioTransform(subset=subset, speech_dataset=speech_dataset)
        if subset == "train" and speech_dataset:
            # ViCocktail uses these target-to-interferer SNRs; AVSRCocktail's
            # generic transform otherwise also samples 15 and 20 dB.
            audio_transform.audio_pipeline[1].snr_levels = [-5, 0, 5, 10]
        self.collate = DataCollator(
            text_transform=self.text,
            audio_transform=audio_transform,
            video_transform=_TrainingVideoTransform(
                VideoTransform(subset=subset), horizontal_flip=subset == "train"
            ),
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
        batch["sample_ids"] = [_text(row["sample_id"]).strip() for row in rows]
        return batch
