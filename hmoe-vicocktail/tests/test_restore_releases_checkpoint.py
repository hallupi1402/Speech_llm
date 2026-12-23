import os

import torch

from vicocktail_mohave import train


class _Rows:
    def load_state_dict(self, state):
        self.state = state


def _maps_mention(path):
    with open(f"/proc/{os.getpid()}/maps") as maps:
        return any(str(path) in line for line in maps)


def test_restore_does_not_pin_mmapped_checkpoint(tmp_path):
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    rng = {"python": __import__("random").getstate(), "numpy": __import__("numpy").random.get_state(),
           "torch": torch.get_rng_state(), "cuda": None}
    path = tmp_path / "latest.pt"
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": None, "step": 7, "best_wer": 1.5,
        "rank_states": [{"rng": rng, "train_data_state": {"cursor": 1}}],
    }, path)

    new_model = torch.nn.Linear(4, 4)
    new_optimizer = torch.optim.Adam(new_model.parameters())
    new_scheduler = torch.optim.lr_scheduler.LambdaLR(new_optimizer, lambda _: 1.0)
    step, best_wer, *_ , restored_rng = train._restore(
        path, new_model, new_optimizer, new_scheduler, scaler, _Rows(), rank=0, world_size=1,
    )

    assert (step, best_wer) == (7, 1.5)
    assert restored_rng["torch"].equal(rng["torch"])
    assert not _maps_mention(path)
