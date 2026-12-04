import torch
from torch import nn

from src.nets.backend.transformer.positionwise_feed_forward import PositionwiseFeedForward


class HierarchicalMoE(nn.Module):
    """Two groups of four FFNs with one active expert per group and token."""

    def __init__(self, idim, hidden_units, dropout_rate):
        super().__init__()
        self.audio_experts = nn.ModuleList(
            PositionwiseFeedForward(idim, hidden_units, dropout_rate) for _ in range(4)
        )
        self.visual_experts = nn.ModuleList(
            PositionwiseFeedForward(idim, hidden_units, dropout_rate) for _ in range(4)
        )
        self.audio_router = nn.Linear(idim, 4, bias=False)
        self.visual_router = nn.Linear(idim, 4, bias=False)
        self.group_router = nn.Linear(idim, 2, bias=False)
        self.smoke_tracking = False
        self.last_smoke_routing = None

    @staticmethod
    def _dispatch(tokens, choices, experts):
        output = torch.zeros_like(tokens)
        for index, expert in enumerate(experts):
            rows = (choices == index).nonzero(as_tuple=True)[0]
            if rows.numel():
                values = expert(tokens.index_select(0, rows))
                output.index_copy_(0, rows, values.to(output.dtype))
        return output

    def forward(self, x, router_inputs=None):
        tokens = x.flatten(0, 1)
        audio_logits = self.audio_router(tokens).float()
        visual_logits = self.visual_router(tokens).float()
        group_logits = self.group_router(tokens).float()
        audio_choices = audio_logits.argmax(dim=-1)
        visual_choices = visual_logits.argmax(dim=-1)
        group_probs = group_logits.softmax(dim=-1)

        audio = self._dispatch(tokens, audio_choices, self.audio_experts)
        visual = self._dispatch(tokens, visual_choices, self.visual_experts)
        audio_weight, visual_weight = group_probs.to(tokens.dtype).split(1, dim=-1)
        output = (audio_weight * audio + visual_weight * visual).reshape_as(x)
        if router_inputs is None:
            return output

        valid_tokens, modalities = router_inputs
        valid = valid_tokens.flatten()
        if self.smoke_tracking:
            audio_counts = torch.bincount(audio_choices[valid], minlength=4)
            visual_counts = torch.bincount(visual_choices[valid], minlength=4)
            valid_count = int(valid.sum().item())
            if int(audio_counts.sum().item()) != valid_count or int(visual_counts.sum().item()) != valid_count:
                raise AssertionError("Each valid token must be routed to one expert per group")
            self.last_smoke_routing = {
                "valid_tokens": valid_count,
                "audio_counts": audio_counts.detach().cpu().tolist(),
                "visual_counts": visual_counts.detach().cpu().tolist(),
                "modalities": modalities.detach().cpu().tolist(),
            }
        group_probs = group_probs[valid]
        modalities = modalities[:, None, :].expand(-1, x.shape[1], -1)[valid_tokens]
        count = valid.sum().clamp_min(1)
        balancing = group_logits.new_zeros(())
        for logits, choices in ((audio_logits, audio_choices), (visual_logits, visual_choices)):
            frequencies = torch.nn.functional.one_hot(choices[valid], num_classes=4).sum(0) / count
            probabilities = logits[valid].softmax(-1).sum(0) / count
            balancing = balancing + 4 * (frequencies * probabilities).sum()

        biasing = group_logits.new_zeros(())
        winners = group_probs.argmax(dim=-1)
        for group in (0, 1):
            subset = modalities[:, group] & ~modalities[:, 1 - group]
            size = subset.sum()
            frequency = (winners[subset] == group).sum() / size.clamp_min(1)
            probability = group_probs[subset, group].sum() / size.clamp_min(1)
            has_samples = (size > 0).to(group_probs.dtype)
            biasing = biasing + has_samples - frequency * probability

        z_loss = sum(
            logits[valid].logsumexp(dim=-1).square().sum() / count
            for logits in (audio_logits, visual_logits, group_logits)
        )
        losses = torch.stack((balancing, biasing, z_loss))
        if self.smoke_tracking:
            self.last_smoke_routing["router_losses"] = losses.detach().float().cpu().tolist()
        return output, losses

    def enable_smoke_tracking(self):
        self.smoke_tracking = True
