import os
import tempfile
from collections.abc import Mapping

def _label_text(label):
    if isinstance(label, bytes):
        return label.decode("utf-8")
    return label


def load_vicocktail_datasets(revision, validation_samples=1024, shuffle_buffer=10000):
    if validation_samples < 1 or shuffle_buffer < 1:
        raise ValueError("validation_samples and shuffle_buffer must be positive")
    from datasets import load_dataset

    rows = load_dataset(
        "nguyenvulebinh/ViCocktail",
        split="train",
        streaming=True,
        revision=revision,
    ).shuffle(seed=11, buffer_size=shuffle_buffer)
    valid_dataset = rows.take(validation_samples).map(
        lambda row: {**row, "label": _label_text(row["label"])}
    )
    train_dataset = rows.skip(validation_samples).map(
        lambda row: {**row, "label": _label_text(row["label"])}
    )
    return train_dataset, valid_dataset


class ViCocktailDataCollator:
    def __init__(self, **collator_kwargs):
        self.collator_kwargs = collator_kwargs

    def __call__(self, features):
        from src.dataset.avhubert_dataset import DataCollator

        with tempfile.TemporaryDirectory(prefix="vicocktail-batch-") as temp_dir:
            prepared = []
            for index, feature in enumerate(features):
                item = dict(feature)
                video = item["video"]
                if isinstance(video, Mapping):
                    video_bytes = video.get("bytes")
                    video_path = video.get("path")
                    if video_bytes is not None:
                        video = video_bytes
                    elif video_path and os.path.isfile(video_path):
                        video = video_path
                    else:
                        raise ValueError("ViCocktail row has no video bytes or local video path")
                if isinstance(video, (bytes, bytearray, memoryview)):
                    video_path = os.path.join(temp_dir, f"{index}.mp4")
                    with open(video_path, "wb") as output:
                        output.write(bytes(video))
                    video = video_path
                if not isinstance(video, (str, os.PathLike)):
                    raise TypeError(f"Unsupported ViCocktail video value: {type(video).__name__}")
                item["video"] = os.fspath(video)
                item["label"] = _label_text(item["label"])
                prepared.append(item)
            return DataCollator(**self.collator_kwargs)(prepared)
