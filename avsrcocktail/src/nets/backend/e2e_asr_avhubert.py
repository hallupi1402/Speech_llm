# Copyright 2019 Shigeki Karita
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Transformer speech recognition model (pytorch)."""

import logging
import numpy
import torch

from src.nets.backend.ctc import CTC
from src.nets.backend.nets_utils import (
    make_non_pad_mask,
    th_accuracy,
)
from src.nets.backend.transformer.add_sos_eos import add_sos_eos
from src.nets.backend.transformer.decoder import Decoder
# from src.nets.backend.transformer.encoder import Encoder
from src.nets.backend.backbones.avhubert import AVHubertModel
from src.nets.backend.transformer.label_smoothing_loss import LabelSmoothingLoss
from src.nets.backend.transformer.mask import target_mask
from src.nets.backend.nets_utils import MLPHead


class E2E(torch.nn.Module):
    def __init__(self, args, ignore_id=-1):
        torch.nn.Module.__init__(self)

        # self.encoder = Encoder(
        #     attention_dim=args.adim,
        #     attention_heads=args.aheads,
        #     linear_units=args.eunits,
        #     num_blocks=args.elayers,
        #     input_layer=args.transformer_input_layer,
        #     dropout_rate=args.dropout_rate,
        #     positional_dropout_rate=args.dropout_rate,
        #     attention_dropout_rate=args.transformer_attn_dropout_rate,
        #     encoder_attn_layer_type=args.transformer_encoder_attn_layer_type,
        #     macaron_style=args.macaron_style,
        #     use_cnn_module=args.use_cnn_module,
        #     cnn_module_kernel=args.cnn_module_kernel,
        #     zero_triu=getattr(args, "zero_triu", False),
        #     a_upsample_ratio=args.a_upsample_ratio,
        #     relu_type=getattr(args, "relu_type", "swish"),
        # )

        # self.aux_encoder = Encoder(
        #     attention_dim=args.aux_adim,
        #     attention_heads=args.aux_aheads,
        #     linear_units=args.aux_eunits,
        #     num_blocks=args.aux_elayers,
        #     input_layer=args.aux_transformer_input_layer,
        #     dropout_rate=args.aux_dropout_rate,
        #     positional_dropout_rate=args.aux_dropout_rate,
        #     attention_dropout_rate=args.aux_transformer_attn_dropout_rate,
        #     encoder_attn_layer_type=args.aux_transformer_encoder_attn_layer_type,
        #     macaron_style=args.aux_macaron_style,
        #     use_cnn_module=args.aux_use_cnn_module,
        #     cnn_module_kernel=args.aux_cnn_module_kernel,
        #     zero_triu=getattr(args, "aux_zero_triu", False),
        #     a_upsample_ratio=args.aux_a_upsample_ratio,
        #     relu_type=getattr(args, "aux_relu_type", "swish"),
        # )
        
        self.use_hmoe = getattr(args, "use_hmoe", False)
        self.hmoe_smoke_check = False
        self.benchmark_av = False
        self._smoke_mode_step = 0
        self.smoke_modes_seen = set()
        self.smoke_metrics = None
        if self.use_hmoe and (args.dlayers < 1 or not 0 < args.mtlalpha < 1):
            raise ValueError("H-MoE requires at least one decoder layer and joint CTC/attention loss")
        self.encoder = AVHubertModel(args)
        # print(self.encoder)
        # exit()

        # self.transformer_input_layer = args.transformer_input_layer
        # self.a_upsample_ratio = args.a_upsample_ratio

        # self.fusion = MLPHead(
        #     idim=args.adim + args.aux_adim,
        #     hdim=args.fusion_hdim,
        #     odim=args.adim,
        #     norm=args.fusion_norm,
        # )

        self.proj_decoder = None
        if args.adim != args.ddim:
            self.proj_decoder = torch.nn.Linear(args.adim, args.ddim)

        if args.mtlalpha < 1:
            self.decoder = Decoder(
                odim=args.odim,
                attention_dim=args.ddim,
                attention_heads=args.dheads,
                linear_units=args.dunits,
                num_blocks=args.dlayers,
                dropout_rate=args.dropout_rate,
                positional_dropout_rate=args.dropout_rate,
                self_attention_dropout_rate=args.transformer_attn_dropout_rate,
                src_attention_dropout_rate=args.transformer_attn_dropout_rate,
                use_hmoe=self.use_hmoe,
            )
        else:
            self.decoder = None
        self.blank = 0
        self.sos = args.odim - 1
        self.eos = args.odim - 1
        self.odim = args.odim
        self.ignore_id = ignore_id

        # self.lsm_weight = a
        self.criterion = LabelSmoothingLoss(
            self.odim,
            self.ignore_id,
            args.lsm_weight,
            args.transformer_length_normalized_loss,
        )

        self.adim = args.adim
        self.mtlalpha = args.mtlalpha
        if args.mtlalpha > 0.0:
            self.ctc = CTC(
                args.odim, args.adim, args.dropout_rate, ctc_type=args.ctc_type, reduce=True
            )
        else:
            self.ctc = None

    def _sample_modalities(self, batch_size, device):
        if self.benchmark_av:
            return torch.ones((batch_size, 2), dtype=torch.bool, device=device)
        if self.encoder.modality == "audio":
            return torch.tensor([True, False], device=device).expand(batch_size, -1)
        if self.encoder.modality == "video":
            return torch.tensor([False, True], device=device).expand(batch_size, -1)
        if self.hmoe_smoke_check:
            schedule = ((True, True), (True, False), (False, True))
            mode = schedule[self._smoke_mode_step % len(schedule)]
            self._smoke_mode_step += 1
            selected = torch.tensor(mode, dtype=torch.bool, device=device)
            return selected.unsqueeze(0).expand(batch_size, -1)
        draw = torch.rand(batch_size, device=device)
        return torch.stack((draw >= 0.125, (draw < 0.125) | (draw >= 0.25)), dim=-1)

    def forward(self, video, audio, video_lengths, audio_lengths, label):
        video_padding_mask = make_non_pad_mask(video_lengths).to(video.device)
        modality_mask = None
        if self.use_hmoe and self.training:
            modality_mask = self._sample_modalities(len(video), video.device)
        avhubert_features = self.encoder(
            input_features=audio,
            video=video,
            attention_mask=video_padding_mask,
            modality_mask=modality_mask,
        )
        
        # avhubert_features = self.encoder(
        #     input_features = audio, 
        #     video = video,
        #     attention_mask = None
        # )
            # attention_mask: Optional[torch.Tensor] = None,

        # audio_lengths = torch.div(audio_lengths, 640, rounding_mode="trunc")
        # audio_padding_mask = make_non_pad_mask(audio_lengths).to(video.device).unsqueeze(-2)

        # audio_feat, _ = self.aux_encoder(audio, audio_padding_mask)

        # x = self.fusion(torch.cat((video_feat, audio_feat), dim=-1))
        x = avhubert_features.last_hidden_state
        # ctc loss
        loss_ctc, ys_hat = self.ctc(x, video_lengths, label)

        if self.proj_decoder:
            x = self.proj_decoder(x)

        # decoder loss
        ys_in_pad, ys_out_pad = add_sos_eos(label, self.sos, self.eos, self.ignore_id)
        ys_mask = target_mask(ys_in_pad, self.ignore_id)
        decoder_args = (ys_in_pad, ys_mask, x, video_padding_mask.unsqueeze(-2))
        if modality_mask is None:
            pred_pad, _ = self.decoder(*decoder_args)
        else:
            # Decoder input padding uses EOS, while label padding uses ignore_id.
            router_inputs = (ys_out_pad != self.ignore_id, modality_mask)
            pred_pad, _, router_losses = self.decoder(*decoder_args, router_inputs=router_inputs)
        loss_att = self.criterion(pred_pad, ys_out_pad)
        loss = self.mtlalpha * loss_ctc + (1 - self.mtlalpha) * loss_att
        if modality_mask is not None:
            balancing, biasing, z_loss = router_losses
            loss = loss + 0.01 * balancing + 0.01 * biasing + 0.001 * z_loss
        if self.hmoe_smoke_check:
            if modality_mask is None or router_losses is None:
                raise AssertionError("H-MoE smoke check requires router inputs and losses")
            mode = tuple(bool(value) for value in modality_mask[0].tolist())
            self.smoke_modes_seen.add(mode)
            layer_routes = [
                layer.feed_forward.last_smoke_routing for layer in self.decoder.decoders
            ]
            if any(route is None for route in layer_routes):
                raise AssertionError("Missing H-MoE routing counts")
            self.smoke_metrics = {
                "mode": mode,
                "loss": loss.detach().float().item(),
                "loss_ctc": loss_ctc.detach().float().item(),
                "loss_att": loss_att.detach().float().item(),
                "router_losses": router_losses.detach().float().cpu().tolist(),
                "routes": layer_routes,
            }
            if not all(numpy.isfinite(value) for value in (
                self.smoke_metrics["loss"],
                self.smoke_metrics["loss_ctc"],
                self.smoke_metrics["loss_att"],
                *self.smoke_metrics["router_losses"],
            )):
                raise FloatingPointError("H-MoE smoke check produced a non-finite loss")

        acc = th_accuracy(
            pred_pad.view(-1, self.odim), ys_out_pad, ignore_label=self.ignore_id
        )

        return loss, loss_ctc, loss_att, acc
