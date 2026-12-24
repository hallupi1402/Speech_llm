"""A train stream resumed at its end must start a new epoch, and keep validation rows out of it.

Reproduces Kaggle e3-t4x2-a (hyennguyen123) v1: the step-11295 checkpoint saved the stream right
after its last shard, and the resumed run died with "ViCocktail train split yielded no batches".
"""

from datasets import IterableDataset as HFIterableDataset
from torch.utils.data import DataLoader

from vicocktail_mohave.train import PrefetchBatches, RankRows, _start_next_epoch

ROWS, SHARDS, VALIDATION = 40, 4, 6


def _generate(shards):
    for shard in shards:
        for index in range(ROWS // SHARDS):
            yield {"sample_id": f"s{shard}-{index}", "label": "x"}


def _split():
    """The same shape as data.load_train_validation: one shuffle, take(validation)/skip(validation)."""
    rows = HFIterableDataset.from_generator(_generate, gen_kwargs={"shards": list(range(SHARDS))})
    rows = rows.shuffle(seed=11, buffer_size=8)
    return rows.skip(VALIDATION).map(lambda row: row), rows.take(VALIDATION)


def _loader(rows, exclude=frozenset()):
    return DataLoader(RankRows(rows, 0, 1, exclude), batch_size=1, collate_fn=lambda items: items[0])


def _restore(state):
    """What train._restore does with a saved stream state."""
    train, validation = _split()
    train.load_state_dict(state)
    train.set_epoch(int(state.get("epoch", 0)))
    return train, validation


def _exhausted_state():
    train, _ = _split()
    for _ in train:
        pass
    return train.state_dict()


def test_resumed_exhausted_stream_without_epoch_bump_is_empty():
    train, _ = _restore(_exhausted_state())
    assert list(train) == []  # the failure mode: every new iterator re-applies the exhausted state


def test_prefetcher_starts_next_epoch_when_resumed_at_the_end():
    train, validation = _restore(_exhausted_state())
    ids = {row["sample_id"] for row in validation}
    batches = PrefetchBatches(_loader(train, ids), train, depth=2).start()

    epoch_rows = [next(batches)["sample_id"] for _ in range(15)]  # fewer than one epoch holds
    assert batches.state_dict()["epoch"] == 1
    assert not ids & set(epoch_rows)  # validation rows never reach train in the new order
    assert len(set(epoch_rows)) == len(epoch_rows)


def test_resume_inside_second_epoch_continues_it_instead_of_restarting_epoch_zero():
    train, _ = _restore(_exhausted_state())
    _start_next_epoch(train)
    seen = []
    for row in train:
        seen.append(row["sample_id"])
        if len(seen) == 10:
            break
    state = train.state_dict()

    resumed, _ = _restore(state)
    assert resumed.epoch == 1
    resumed_rest = [row["sample_id"] for row in resumed]
    # Epoch 0 restarted would replay all 34 rows; continuing epoch 1 gives the unseen rest, minus
    # what sat in the 8-row shuffle buffer (HF refills the buffer on resume).
    assert not set(seen) & set(resumed_rest)
    assert ROWS - VALIDATION - len(seen) - 8 <= len(resumed_rest) <= ROWS - VALIDATION - len(seen)


def test_rank_rows_drops_excluded_ids_identically_on_every_rank():
    rows = [{"sample_id": f"r{index}"} for index in range(10)]
    excluded = {"r1", "r4"}
    left = list(RankRows(rows, 0, 2, excluded))
    right = list(RankRows(rows, 1, 2, excluded))
    kept = [row["sample_id"] for row in rows if row["sample_id"] not in excluded]
    assert [row["sample_id"] for row in left] == kept[0::2]
    assert [row["sample_id"] for row in right] == kept[1::2]


def test_stream_without_epochs_is_left_alone():
    _start_next_epoch(object())  # no set_epoch: a no-op, the caller then reports the empty split
