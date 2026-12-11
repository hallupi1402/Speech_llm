from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Expert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.input = nn.Linear(dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(F.relu(self.input(x))))


class HierarchicalMoE(nn.Module):
    """Drop-in decoder FFN with sparse top-1 audio and visual experts."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
        experts_per_group: int = 4,
    ):
        super().__init__()
        self.audio_experts = nn.ModuleList(
            Expert(dim, hidden_dim, dropout) for _ in range(experts_per_group)
        )
        self.visual_experts = nn.ModuleList(
            Expert(dim, hidden_dim, dropout) for _ in range(experts_per_group)
        )
        self.audio_router = nn.Linear(dim, experts_per_group, bias=False)
        self.visual_router = nn.Linear(dim, experts_per_group, bias=False)
        self.group_router = nn.Linear(dim, 2, bias=False)
        self._context: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_losses: dict[str, torch.Tensor] | None = None
        self.last_stats: dict[str, torch.Tensor] = {}

    def set_loss_context(
        self, valid_tokens: torch.Tensor, modalities: torch.Tensor
    ) -> None:
        self._context = (valid_tokens, modalities)

    def clear_loss_context(self) -> None:
        self._context = None

    @staticmethod
    def _dispatch(
        tokens: torch.Tensor, choices: torch.Tensor, experts: nn.ModuleList
    ) -> torch.Tensor:
        output = torch.zeros_like(tokens)
        for index, expert in enumerate(experts):
            rows = (choices == index).nonzero(as_tuple=True)[0]
            if rows.numel():
                values = expert(tokens.index_select(0, rows)).to(output.dtype)
                output.index_copy_(0, rows, values)
        return output

    def _losses(
        self,
        audio_logits: torch.Tensor,
        visual_logits: torch.Tensor,
        group_logits: torch.Tensor,
        audio_choices: torch.Tensor,
        visual_choices: torch.Tensor,
        valid_tokens: torch.Tensor,
        modalities: torch.Tensor,
        batch: int,
        steps: int,
    ) -> dict[str, torch.Tensor]:
        valid = valid_tokens.reshape(-1).bool()
        token_modes = modalities[:, None, :].expand(batch, steps, 2).reshape(-1, 2)
        if valid.numel() != audio_logits.shape[0] or modalities.shape != (batch, 2):
            raise ValueError("router masks do not match decoder tokens")
        z_losses = [raw[valid].float().logsumexp(-1).square().mean()
                    for raw in (group_logits, audio_logits, visual_logits)] if valid.any() else []
        zero = group_logits.new_zeros(())
        if not valid.any():
            return {name: zero for name in (
                "balance_audio", "balance_visual", "bias_audio", "bias_visual",
                "z_inter", "z_audio", "z_visual",
            )}

        balances = []
        for logits, choices in ((audio_logits, audio_choices), (visual_logits, visual_choices)):
            logits = logits[valid].float()
            probs = logits.softmax(-1)
            freq = F.one_hot(choices[valid], num_classes=logits.shape[-1]).float().mean(0)
            balances.append(logits.shape[-1] * (freq * probs.mean(0)).sum())

        group_logits = group_logits[valid].float()
        group_probs = group_logits.softmax(-1)
        token_modes = token_modes[valid]
        winners = group_probs.argmax(-1)
        biases = []
        for group in (0, 1):
            single_mode = token_modes[:, group] & ~token_modes[:, 1 - group]
            if single_mode.any():
                selected = group_probs[single_mode]
                chosen_share = (winners[single_mode] == group).float().mean()
                group_probability = selected[:, group].mean()
                biases.append(1 - chosen_share * group_probability)
            else:
                biases.append(zero)

        return {
            "balance_audio": balances[0], "balance_visual": balances[1],
            "bias_audio": biases[0], "bias_visual": biases[1],
            "z_inter": z_losses[0], "z_audio": z_losses[1], "z_visual": z_losses[2],
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected [batch, steps, dim], got {tuple(x.shape)}")
        batch, steps, dim = x.shape
        tokens = x.reshape(-1, dim)
        audio_logits = self.audio_router(tokens).float()
        visual_logits = self.visual_router(tokens).float()
        group_logits = self.group_router(tokens).float()
        audio_choices = audio_logits.argmax(-1)
        visual_choices = visual_logits.argmax(-1)

        audio = self._dispatch(tokens, audio_choices, self.audio_experts)
        visual = self._dispatch(tokens, visual_choices, self.visual_experts)
        group_probs = group_logits.softmax(-1).to(tokens.dtype)
        output = (
            group_probs[:, :1] * audio + group_probs[:, 1:] * visual
        ).reshape_as(x)

        if self._context is None:
            if self.training:
                raise RuntimeError("set_loss_context() is required while training H-MoE")
            self.last_losses = None
            return output

        valid_tokens, modalities = self._context
        token_modes = modalities[:, None, :].expand(batch, steps, 2).reshape(-1, 2)
        self.last_losses = self._losses(
            audio_logits,
            visual_logits,
            group_logits,
            audio_choices,
            visual_choices,
            valid_tokens,
            modalities,
            batch,
            steps,
        )
        valid = valid_tokens.reshape(-1).bool()
        self.last_stats = {
            "audio_counts": torch.bincount(audio_choices[valid], minlength=len(self.audio_experts)),
            "visual_counts": torch.bincount(visual_choices[valid], minlength=len(self.visual_experts)),
            "group_mean": group_probs[valid].mean(0).detach()
            if valid.any()
            else group_probs.new_zeros(2),
            **{f"loss_{name}": value.detach() for name, value in self.last_losses.items()},
        }
        for name, selector in (
            ("audio_only", token_modes[:, 0] & ~token_modes[:, 1]),
            ("visual_only", token_modes[:, 1] & ~token_modes[:, 0]),
            ("audio_visual", token_modes.all(-1)),
        ):
            selected = valid & selector
            self.last_stats[f"group_mean_{name}"] = (
                group_probs[selected].mean(0).detach()
                if selected.any() else group_probs.new_zeros(2)
            )
            self.last_stats[f"audio_counts_{name}"] = torch.bincount(
                audio_choices[selected], minlength=len(self.audio_experts)
            )
            self.last_stats[f"visual_counts_{name}"] = torch.bincount(
                visual_choices[selected], minlength=len(self.visual_experts)
            )
        return output
