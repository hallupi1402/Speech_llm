import math
import json
import tempfile
from pathlib import Path

import torch

from src.vicocktail_mohave.hmoe import HierarchicalMoE
from src.vicocktail_mohave.model import aggregate_router_losses, compose_training_loss
from src.vicocktail_mohave.train import _truncate_metrics


def _losses(group, audio, visual, audio_choices, visual_choices, modes, valid=None):
    n = len(group)
    valid = torch.ones(n, dtype=torch.bool) if valid is None else valid
    return HierarchicalMoE._losses(
        None,
        torch.tensor(audio, dtype=torch.float32),
        torch.tensor(visual, dtype=torch.float32),
        torch.tensor(group, dtype=torch.float32),
        torch.tensor(audio_choices),
        torch.tensor(visual_choices),
        valid,
        torch.tensor(modes, dtype=torch.bool),
        n,
        1,
    )


def test_balance_is_one_per_uniform_group_and_ignores_padding():
    logits = [[0.0, 0.0]] * 3
    losses = _losses(logits, logits, logits, [0, 1, 1], [0, 1, 1], [[1, 1]] * 3,
                     valid=torch.tensor([True, True, False]))
    assert torch.allclose(losses["balance_audio"], torch.tensor(1.0))
    assert torch.allclose(losses["balance_visual"], torch.tensor(1.0))


def test_bias_formula_and_av_exclusion():
    group_logits = [[math.log(4), 0], [0, math.log(3)], [12, -12]]
    zeros = [[0.0, 0.0]] * 3
    losses = _losses(group_logits, zeros, zeros, [0] * 3, [0] * 3,
                     [[1, 0], [0, 1], [1, 1]])
    expected_audio = 1 - 1.0 * 0.8
    expected_visual = 1 - 1.0 * 0.75
    assert torch.allclose(losses["bias_audio"], torch.tensor(expected_audio))
    assert torch.allclose(losses["bias_visual"], torch.tensor(expected_visual))
    only_av = _losses(group_logits[2:], zeros[2:], zeros[2:], [0], [0], [[1, 1]])
    assert only_av["bias_audio"].item() == 0
    assert only_av["bias_visual"].item() == 0


def test_z_loss_uses_raw_logits_and_is_finite_for_extreme_values():
    group = [[1000.0, 999.0], [-1000.0, -1001.0]]
    experts = [[0.0, 0.0], [0.0, 0.0]]
    losses = _losses(group, experts, experts, [0, 0], [0, 0], [[1, 1], [1, 1]])
    expected = torch.logsumexp(torch.tensor(group), dim=-1).square().mean()
    assert torch.allclose(losses["z_inter"], expected)
    assert all(torch.isfinite(value) for value in losses.values())


def test_auxiliary_gradients_reach_routers_but_argmax_is_not_differentiable():
    torch.manual_seed(4)
    layer = HierarchicalMoE(4, 8, 0.0)
    layer.train()
    x = torch.randn(3, 2, 4, requires_grad=True)
    valid = torch.tensor([[True, True], [True, False], [True, True]])
    modes = torch.tensor([[True, False], [False, True], [True, True]])
    layer.set_loss_context(valid, modes)
    output = layer(x)
    output.square().sum().backward(retain_graph=True)
    assert layer.group_router.weight.grad is not None
    assert layer.audio_router.weight.grad is None
    assert layer.visual_router.weight.grad is None
    assert any(expert.input.weight.grad is not None for expert in layer.audio_experts)
    assert any(expert.input.weight.grad is not None for expert in layer.visual_experts)

    layer.zero_grad(set_to_none=True)
    sum(layer.last_losses.values()).backward()
    assert layer.audio_router.weight.grad is not None
    assert layer.visual_router.weight.grad is not None
    assert layer.group_router.weight.grad is not None


def test_empty_bias_subsets_and_all_invalid_tokens_are_safe():
    logits = [[0.0, 0.0]] * 2
    modes = _losses(logits, logits, logits, [0, 1], [0, 1], [[1, 1], [1, 1]])
    assert modes["bias_audio"].item() == 0
    assert modes["bias_visual"].item() == 0
    empty = _losses(logits, logits, logits, [0, 1], [0, 1], [[1, 1], [1, 1]],
                    valid=torch.tensor([False, False]))
    assert all(value.item() == 0 for value in empty.values())


def test_total_loss_coefficients_and_all_layer_reductions():
    layers = [
        {"balance_audio": torch.tensor(1.0), "balance_visual": torch.tensor(2.0),
         "bias_audio": torch.tensor(3.0), "bias_visual": torch.tensor(4.0),
         "z_inter": torch.tensor(5.0), "z_audio": torch.tensor(6.0), "z_visual": torch.tensor(7.0)},
        {"balance_audio": torch.tensor(3.0), "balance_visual": torch.tensor(4.0),
         "bias_audio": torch.tensor(5.0), "bias_visual": torch.tensor(6.0),
         "z_inter": torch.tensor(7.0), "z_audio": torch.tensor(8.0), "z_visual": torch.tensor(9.0)},
    ]
    mean_losses = aggregate_router_losses(layers, "mean")
    sum_losses = aggregate_router_losses(layers, "sum")
    assert mean_losses["balance_audio"].item() == 2
    assert sum_losses["balance_audio"].item() == 4
    ce = torch.tensor(2.0)
    weights = {"cross_entropy": 1.0, "load_balance": 0.01, "load_biasing": 0.01, "router_z": 0.001}
    total, components = compose_training_loss(ce, mean_losses, weights)
    expected = 2.0 + 0.01 * (2 + 3) + 0.01 * (4 + 5) + 0.001 * 7
    assert torch.allclose(total, torch.tensor(expected))
    assert torch.allclose(components["weighted_loss_balance"], torch.tensor(0.05))
    ce_only, _ = compose_training_loss(ce, None, weights)
    assert ce_only.item() == 2.0


def test_resume_discards_metrics_after_checkpoint_step():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.jsonl"
        path.write_text(''.join(json.dumps({"step": step}) + "\n" for step in (8000, 8025, 9000)))
        _truncate_metrics(path, 8000)
        assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [8000]
