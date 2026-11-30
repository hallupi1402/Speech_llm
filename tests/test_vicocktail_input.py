import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.dataset import vicocktail_dataset


class FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, seed, buffer_size):
        return self

    def take(self, count):
        return FakeStream(self.rows[:count])

    def skip(self, count):
        return FakeStream(self.rows[count:])

    def map(self, function):
        return FakeStream([function(row) for row in self.rows])

    def __iter__(self):
        return iter(self.rows)


class ViCocktailInputTest(unittest.TestCase):
    def test_stream_train_validation_split_and_label_decode(self):
        rows = [{"label": b"c\xc3\xa2u", "video": b"mp4"} for _ in range(5)]
        loader = Mock(return_value=FakeStream(rows))
        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=loader)}):
            train, valid = vicocktail_dataset.load_vicocktail_datasets(
                revision="pinned", validation_samples=2, shuffle_buffer=16
            )
        loader.assert_called_once_with(
            "nguyenvulebinh/ViCocktail", split="train", streaming=True, revision="pinned"
        )
        self.assertEqual([row["label"] for row in valid], ["câu"] * 2)
        self.assertEqual([row["label"] for row in train], ["câu"] * 3)

    def test_batch_collator_materializes_bytes_only_during_call(self):
        observed = []
        temp_paths = []

        class FakeDataCollator:
            def __init__(self, **kwargs):
                pass

            def __call__(collator, features):
                path = features[0]["video"]
                self.assertTrue(os.path.isfile(path))
                temp_paths.append(path)
                with open(path, "rb") as video_file:
                    observed.append(video_file.read())
                self.assertEqual(features[0]["label"], "xin chào")
                return "batch"

        collator = vicocktail_dataset.ViCocktailDataCollator()
        with patch.dict(sys.modules, {"src.dataset.avhubert_dataset": SimpleNamespace(DataCollator=FakeDataCollator)}):
            result = collator([{"video": {"bytes": b"mp4", "path": None}, "label": b"xin ch\xc3\xa0o"}])
        self.assertEqual(result, "batch")
        self.assertEqual(observed, [b"mp4"])
        self.assertFalse(os.path.exists(temp_paths[0]))


if __name__ == "__main__":
    unittest.main()
