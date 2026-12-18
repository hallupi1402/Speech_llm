from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
from torch import nn

from .hmoe import HierarchicalMoE


@dataclass
class ModelOutput:
    loss: torch.Tensor
    token_loss: torch.Tensor
    router_losses: dict[str, torch.Tensor] | None
    loss_components: dict[str, torch.Tensor]
    router_stats: list[dict[str, torch.Tensor]]


def aggregate_router_losses(
    layer_losses: list[dict[str, torch.Tensor]], reduction: str = "mean"
) -> dict[str, torch.Tensor]:
    if not layer_losses or reduction not in {"mean", "sum"}:
        raise ValueError("layer losses must be non-empty and reduction must be mean or sum")
    return {
        key: getattr(torch.stack([loss[key] for loss in layer_losses]), reduction)(0)
        for key in layer_losses[0]
    }


def compose_training_loss(
    token_loss: torch.Tensor,
    router_losses: dict[str, torch.Tensor] | None,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    components = {"loss_ce": token_loss}
    weighted_ce = weights["cross_entropy"] * token_loss
    loss = weighted_ce
    components["weighted_loss_ce"] = weighted_ce
    if router_losses is not None:
        components.update({f"loss_{key}": value for key, value in router_losses.items()})
        components["loss_balance"] = router_losses["balance_audio"] + router_losses["balance_visual"]
        components["loss_bias"] = router_losses["bias_audio"] + router_losses["bias_visual"]
        components["loss_z"] = torch.stack(
            [router_losses[f"z_{name}"] for name in ("inter", "audio", "visual")]
        ).mean()
        components["weighted_loss_balance"] = weights["load_balance"] * components["loss_balance"]
        components["weighted_loss_bias"] = weights["load_biasing"] * components["loss_bias"]
        components["weighted_loss_z"] = weights["router_z"] * components["loss_z"]
        loss = loss + components["weighted_loss_balance"] + components["weighted_loss_bias"] + components["weighted_loss_z"]
    components["loss_total"] = loss
    return loss, components


class Recognizer(nn.Module):
    """ViCocktail recognizer backed by the pinned AV-HuBERT Transformers port."""

    def __init__(
        self,
        experiment: str,
        experiment_config: dict[str, Any],
        vocab_size: int,
        encoder_checkpoint: str,
        encoder_revision: str,
        cache_dir: str,
        loss_weights: dict[str, float] | None = None,
        decoder_layers: int = 9,
        decoder_heads: int = 16,
        decoder_hidden: int = 3072,
    ):
        super().__init__()
        if experiment not in {"E1", "E2", "E3"}:
            raise ValueError("experiment must be E1, E2, or E3")

        from src.nets.backend.e2e_asr_avhubert import E2E
        from src.avhubert_avsr.configuration_avhubert_avsr import AVHubertAVSRConfig

        self.experiment = experiment
        if experiment_config["decoder_type"] not in {"ffn", "hmoe"}:
            raise ValueError("decoder_type must be ffn or hmoe")
        if experiment_config["decoder_type"] == "hmoe" and not experiment_config["use_video"]:
            raise ValueError("H-MoE requires audio-visual input")
        if not experiment_config["use_audio"]:
            raise ValueError("these experiments require audio input")
        self.use_hmoe = experiment_config["decoder_type"] == "hmoe"
        self.use_video = bool(experiment_config["use_video"])
        loss_weights = loss_weights or {}
        self.loss_weights = {
            "cross_entropy": float(loss_weights.get("cross_entropy", 1.0)),
            "load_balance": float(loss_weights.get("load_balance", 0.01)),
            "load_biasing": float(loss_weights.get("load_biasing", 0.01)),
            "router_z": float(loss_weights.get("router_z", 0.001)),
        }
        self.aux_loss_layer_reduction = experiment_config.get("aux_loss_layer_reduction", "mean")
        if self.aux_loss_layer_reduction not in {"mean", "sum"}:
            raise ValueError("aux_loss_layer_reduction must be mean or sum")
        self.modality_dropout_probs = experiment_config.get(
            "modality_dropout_probs", {"audio_only": 0.25, "visual_only": 0.25, "audio_visual": 0.5}
        )
        if set(self.modality_dropout_probs) != {"audio_only", "visual_only", "audio_visual"}:
            raise ValueError("modality_dropout_probs must define audio_only, visual_only, and audio_visual")
        if any(value < 0 for value in self.modality_dropout_probs.values()) or abs(
            sum(self.modality_dropout_probs.values()) - 1.0
        ) > 1e-6:
            raise ValueError("modality_dropout_probs must sum to 1")
        config = AVHubertAVSRConfig(
            odim=vocab_size,
            modality="av" if self.use_video else "audio",
            mtlalpha=0.0,
            lsm_weight=0.0,
            transformer_length_normalized_loss=True,
            dlayers=decoder_layers,
            dheads=decoder_heads,
            dunits=decoder_hidden,
            use_hmoe=False,
        )
        self.backbone = E2E(config)

        encoder_type = type(self.avsr.encoder)
        encoder, load_info = encoder_type.from_pretrained(
            encoder_checkpoint,
            revision=encoder_revision,
            cache_dir=cache_dir,
            output_loading_info=True,
        )
        if any(load_info.get(key) for key in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
        )):
            raise RuntimeError(f"MuAViC encoder checkpoint mismatch: {load_info}")
        self.avsr.encoder.load_state_dict(encoder.state_dict(), strict=True)

        self.modality_dropout = experiment in {"E2", "E3"}
        self._install_modality_mask()
        self.hmoe_layers: list[HierarchicalMoE] = []
        if self.use_hmoe:
            for layer in self.avsr.decoder.decoders:
                layer.feed_forward = HierarchicalMoE(
                    config.ddim,
                    config.dunits,
                    config.dropout_rate,
                )
                self.hmoe_layers.append(layer.feed_forward)

        if self.avsr.ctc is not None:
            raise RuntimeError("sequence-to-sequence setup unexpectedly created a CTC head")
        self.sos = self.avsr.sos
        self.eos = self.avsr.eos
        self.ignore_id = self.avsr.ignore_id

    @property
    def avsr(self):
        return self.backbone

    def _install_modality_mask(self) -> None:
        encoder = self.avsr.encoder
        encoder._active_modality_mask = None
        encoder.modality_dropout = 0.0
        original = encoder.forward_features

        def forward_features(this, source, modality):
            features = original(source, modality)
            mask = this._active_modality_mask
            if mask is not None:
                index = 0 if modality == "audio" else 1
                features = features.masked_fill(~mask[:, index, None, None], 0)
            return features

        encoder.forward_features = MethodType(forward_features, encoder)

    def _sample_modalities(self, batch: int, device: torch.device) -> torch.Tensor:
        if not self.use_video:
            return torch.tensor([True, False], dtype=torch.bool, device=device).expand(batch, -1)
        if not self.training or not self.modality_dropout:
            return torch.ones((batch, 2), dtype=torch.bool, device=device)
        probs = self.modality_dropout_probs
        draw = torch.rand(batch, device=device)
        audio_only = draw < probs["audio_only"]
        visual_only = (draw >= probs["audio_only"]) & (
            draw < probs["audio_only"] + probs["visual_only"]
        )
        return torch.stack((~visual_only, ~audio_only), dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> ModelOutput:
        videos, audio, labels = batch["videos"], batch["audios"], batch["labels"]
        video_lengths = batch["video_lengths"]
        valid_source = torch.arange(videos.shape[2], device=videos.device)[None, :] < video_lengths[:, None]
        modalities = self._sample_modalities(videos.shape[0], videos.device)
        encoder = self.avsr.encoder
        encoder._active_modality_mask = modalities
        try:
            memory = encoder(
                input_features=audio,
                video=videos,
                attention_mask=valid_source,
            ).last_hidden_state
            if self.avsr.proj_decoder is not None:
                memory = self.avsr.proj_decoder(memory)

            from src.nets.backend.transformer.add_sos_eos import add_sos_eos
            from src.nets.backend.transformer.mask import target_mask

            ys_in, ys_out = add_sos_eos(labels, self.sos, self.eos, self.ignore_id)
            valid_tokens = ys_out != self.ignore_id
            if not valid_tokens.any():
                raise ValueError("batch has no valid target tokens")
            decoder_mask = target_mask(ys_in, self.ignore_id)
            memory_mask = valid_source.unsqueeze(-2)
            if self.use_hmoe:
                for layer in self.hmoe_layers:
                    layer.set_loss_context(valid_tokens, modalities)
            logits, _ = self.avsr.decoder(
                ys_in,
                decoder_mask,
                memory,
                memory_mask,
            )
            token_loss = self.avsr.criterion(logits, ys_out)
            router_losses = None
            stats: list[dict[str, torch.Tensor]] = []
            router_losses = None
            if self.use_hmoe:
                layer_losses = [layer.last_losses for layer in self.hmoe_layers]
                if any(value is None for value in layer_losses):
                    raise RuntimeError("H-MoE decoder did not produce router losses")
                router_losses = aggregate_router_losses(layer_losses, self.aux_loss_layer_reduction)
                stats = [layer.last_stats for layer in self.hmoe_layers]
            loss, components = compose_training_loss(token_loss, router_losses, self.loss_weights)
            components["modality_audio_only_ratio"] = ((~modalities[:, 1]) & modalities[:, 0]).float().mean()
            components["modality_visual_only_ratio"] = ((~modalities[:, 0]) & modalities[:, 1]).float().mean()
            components["modality_av_ratio"] = modalities.all(dim=1).float().mean()
            if stats:
                components["router_audio_group_weight"] = torch.stack([s["group_mean"][0] for s in stats]).mean()
                components["router_visual_group_weight"] = torch.stack([s["group_mean"][1] for s in stats]).mean()
            return ModelOutput(loss, token_loss, router_losses, components, stats)
        finally:
            encoder._active_modality_mask = None
            for layer in self.hmoe_layers:
                layer.clear_loss_context()
                layer.last_losses = None

    @torch.inference_mode()
    def teacher_forced_logits(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return decoder logits and EOS-appended targets for EOS diagnostics."""
        from src.nets.backend.transformer.add_sos_eos import add_sos_eos
        from src.nets.backend.transformer.mask import target_mask

        was_training = self.training
        self.eval()
        encoder = self.avsr.encoder
        modalities = torch.tensor(
            [True, self.use_video], dtype=torch.bool, device=batch["videos"].device
        ).expand(batch["videos"].shape[0], -1)
        encoder._active_modality_mask = modalities
        try:
            valid_source = (
                torch.arange(batch["videos"].shape[2], device=batch["videos"].device)[None, :]
                < batch["video_lengths"][:, None]
            )
            memory = encoder(
                input_features=batch["audios"],
                video=batch["videos"],
                attention_mask=valid_source,
            ).last_hidden_state
            if self.avsr.proj_decoder is not None:
                memory = self.avsr.proj_decoder(memory)
            ys_in, ys_out = add_sos_eos(batch["labels"], self.sos, self.eos, self.ignore_id)
            logits, _ = self.avsr.decoder(
                ys_in,
                target_mask(ys_in, self.ignore_id),
                memory,
                valid_source.unsqueeze(-2),
            )
            return logits.float(), ys_out
        finally:
            encoder._active_modality_mask = None
            if was_training:
                self.train()

    @torch.inference_mode()
    def transcribe(self, batch: dict[str, torch.Tensor], tokenizer: Any, beam_size: int = 3) -> list[str]:
        from src.nets.batch_beam_search import BatchBeamSearch

        was_training = self.training
        self.eval()
        encoder = self.avsr.encoder
        encoder._active_modality_mask = torch.tensor(
            [True, self.use_video], dtype=torch.bool, device=batch["videos"].device
        ).expand(batch["videos"].shape[0], -1)
        try:
            valid_source = (
                torch.arange(batch["videos"].shape[2], device=batch["videos"].device)[None, :]
                < batch["video_lengths"][:, None]
            )
            memory = encoder(
                input_features=batch["audios"],
                video=batch["videos"],
                attention_mask=valid_source,
            ).last_hidden_state
            if self.avsr.proj_decoder is not None:
                memory = self.avsr.proj_decoder(memory)
            beam = BatchBeamSearch(
                beam_size=beam_size,
                vocab_size=len(tokenizer.token_list),
                scorers={"decoder": self.avsr.decoder},
                weights={"decoder": 1.0},
                sos=self.sos,
                eos=self.eos,
                token_list=tokenizer.token_list,
                pre_beam_score_key=None,
            )
            predictions = []
            decode_stats = []
            for index in range(memory.shape[0]):
                hypotheses = beam(memory[index])
                if hypotheses:
                    best = hypotheses[0]
                    tokens = best.yseq[1:].cpu()
                    ended_with_eos = int(best.yseq[-1]) == self.eos
                    at_limit = best.yseq.numel() == memory.shape[1] + 2
                    emitted_eos_at_limit = at_limit and int(best.yseq[-2]) == self.eos
                    forced = ended_with_eos and at_limit and not emitted_eos_at_limit
                    lexical_tokens = int(tokens.ne(self.eos).sum())
                else:
                    tokens = torch.empty(0, dtype=torch.long)
                    ended_with_eos = forced = False
                    lexical_tokens = 0
                decode_stats.append({
                    "natural_eos": ended_with_eos and not forced,
                    "forced_eos": forced,
                    "hyp_token_length": lexical_tokens,
                    "source_length": int(memory.shape[1]),
                })
                predictions.append(tokenizer.post_process(tokens).replace("<eos>", "").strip())
            self.last_decode_stats = decode_stats
            return predictions
        finally:
            encoder._active_modality_mask = None
            if was_training:
                self.train()
