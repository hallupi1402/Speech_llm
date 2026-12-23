"""PrefetchBatches must checkpoint the position of consumed batches, not of prefetched ones."""

import time

import pytest
from torch.utils.data import DataLoader, IterableDataset

from vicocktail_mohave.train import PrefetchBatches


class CountingRows(IterableDataset):
    """Stand-in for a streaming HF dataset: state is the index after the last yielded row."""

    def __init__(self, total: int, start: int = 0):
        self.total, self.position = total, start

    def __iter__(self):
        while self.position < self.total:
            value = self.position
            self.position += 1
            yield value

    def state_dict(self) -> dict:
        return {"position": self.position}


def _loader(rows):
    return DataLoader(rows, batch_size=1, collate_fn=lambda items: items[0], num_workers=0)


def test_cursor_tracks_consumed_batches_while_thread_reads_ahead():
    rows = CountingRows(100)
    batches = PrefetchBatches(_loader(rows), rows, depth=3).start()
    consumed = [next(batches) for _ in range(5)]
    time.sleep(0.2)  # let the producer fill its queue past the consumed batches

    assert consumed == [0, 1, 2, 3, 4]
    assert rows.position > 5  # the thread really did read ahead
    assert batches.state_dict() == {"position": 5}


def test_resume_from_cursor_replays_prefetched_batches():
    rows = CountingRows(100)
    batches = PrefetchBatches(_loader(rows), rows, depth=3).start()
    for _ in range(7):
        next(batches)
    saved = batches.state_dict()

    resumed_rows = CountingRows(100, start=saved["position"])
    resumed = PrefetchBatches(_loader(resumed_rows), resumed_rows, depth=3).start()
    assert [next(resumed) for _ in range(3)] == [7, 8, 9]


def test_cursor_before_first_batch_is_initial_state():
    rows = CountingRows(10, start=4)
    batches = PrefetchBatches(_loader(rows), rows, depth=2)
    assert batches.state_dict() == {"position": 4}


def test_restarts_exhausted_stream_like_the_inline_loop():
    rows = CountingRows(2)
    batches = PrefetchBatches(_loader(rows), rows, depth=1).start()
    assert [next(batches) for _ in range(2)] == [0, 1]
    # CountingRows does not rewind, so the restarted iterator is empty -> error surfaces here.
    with pytest.raises(RuntimeError, match="yielded no batches"):
        next(batches)


def test_loader_errors_surface_in_training_thread():
    class Broken(CountingRows):
        def __iter__(self):
            yield 0
            raise ValueError("bad clip")

    rows = Broken(10)
    batches = PrefetchBatches(_loader(rows), rows, depth=2).start()
    assert next(batches) == 0
    with pytest.raises(ValueError, match="bad clip"):
        next(batches)
