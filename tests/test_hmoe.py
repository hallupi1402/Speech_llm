import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.avhubert_avsr.avhubert_avsr_model import AVHubertAVSR, get_beam_search_decoder
from src.avhubert_avsr.configuration_avhubert_avsr import AVHubertAVSRConfig
from src.nets.backend.transformer.decoder import Decoder
from src.nets.backend.transformer.hierarchical_moe import HierarchicalMoE
from src.nets.backend.transformer.mask import subsequent_mask
from src.tokenizer.spm_tokenizer import TextTransform


class HMoETest(unittest.TestCase):
    @staticmethod
    def config(**kwargs):
        return AVHubertAVSRConfig(
            odim=11, adim=8, ddim=8, dunits=12, dheads=2, dlayers=2,
            hidden_size=8, encoder_embed_dim=8, audio_feat_dim=4, num_attention_heads=2,
            num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=5,
            num_hidden_layers=1, intermediate_size=16, dropout_rate=0,
            transformer_attn_dropout_rate=0, **kwargs,
        )

    def test_one_decoder_layer_routes_and_mixes(self):
        torch.manual_seed(5)
        decoder = Decoder(11, 8, 2, 12, 1, dropout_rate=0, positional_dropout_rate=0)
        moe = HierarchicalMoE(8, 12, 0)
        decoder.decoders[0].feed_forward = moe
        with torch.no_grad():
            for router, expert in ((moe.audio_router, 1), (moe.visual_router, 3)):
                router.weight.zero_()
                router.weight[expert, 0] = 1

        calls = {}
        hooks = []
        for group, experts in enumerate((moe.audio_experts, moe.visual_experts)):
            for index, expert in enumerate(experts):
                def record(module, args, key=(group, index)):
                    calls.setdefault(key, []).append(args[0].detach())

                hooks.append(expert.register_forward_pre_hook(record))

        ffn_outputs = []
        hooks.append(moe.register_forward_hook(
            lambda module, args, output: ffn_outputs.append((args[0], output))
        ))
        tgt = torch.tensor([[10, 1, 2], [10, 3, 4]])
        logits, _ = decoder(tgt, subsequent_mask(3).unsqueeze(0), torch.randn(2, 5, 8), None)
        self.assertEqual(logits.shape, (2, 3, 11))
        for hook in hooks:
            hook.remove()
        x, actual = ffn_outputs[0]
        x = x.flatten(0, 1)
        self.assertEqual(actual.shape, (2, 3, 8))
        weights = moe.group_router(x).softmax(-1)
        expected = torch.zeros_like(x)
        for group, (router, experts) in enumerate((
            (moe.audio_router, moe.audio_experts),
            (moe.visual_router, moe.visual_experts),
        )):
            choice = router(x).argmax(-1)
            for index, expert in enumerate(experts):
                selected = choice == index
                if selected.any():
                    self.assertEqual(len(calls[group, index]), 1)
                    torch.testing.assert_close(calls[group, index][0], x[selected])
                    expected[selected] += weights[selected, group, None] * expert(x[selected])
                else:
                    self.assertNotIn((group, index), calls)
        self.assertEqual(sum(len(batch) for batches in calls.values() for batch in batches), 12)
        torch.testing.assert_close(actual.flatten(0, 1), expected)

    def test_router_losses_mask_padding_and_train_each_router(self):
        torch.manual_seed(91)
        moe = HierarchicalMoE(8, 12, 0)
        x = torch.randn(3, 4, 8)
        valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        modalities = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool)
        _, losses = moe(x, (valid, modalities))
        valid_x = x[valid]
        expected_balance = 0
        for router in (moe.audio_router, moe.visual_router):
            probs = router(valid_x).softmax(-1)
            for expert in range(4):
                share = (probs.argmax(-1) == expert).float().mean()
                expected_balance += 4 * share * probs[:, expert].mean()
        group_probs = moe.group_router(valid_x).softmax(-1)
        expected_bias = 0
        for group, subset in ((0, group_probs[:2]), (1, group_probs[2:5])):
            share = (subset.argmax(-1) == group).float().mean()
            expected_bias += 1 - share * subset[:, group].mean()
        expected_z = sum(
            router(valid_x).logsumexp(-1).square().mean()
            for router in (moe.audio_router, moe.visual_router, moe.group_router)
        )
        torch.testing.assert_close(losses, torch.stack((expected_balance, expected_bias, expected_z)))
        changed = x.clone()
        changed[~valid] = 1000
        _, changed_losses = moe(changed, (valid, modalities))
        torch.testing.assert_close(losses, changed_losses)
        _, av_losses = moe(x, (valid, torch.ones_like(modalities)))
        self.assertEqual(av_losses[1].item(), 0)
        _, one_unimodal = moe(x, (valid[:1].expand_as(valid), modalities[:1].expand_as(modalities)))
        self.assertTrue(torch.isfinite(one_unimodal).all())
        _, empty_losses = moe(x, (torch.zeros_like(valid), modalities))
        torch.testing.assert_close(empty_losses, torch.zeros_like(empty_losses))

        for router in (moe.audio_router, moe.visual_router):
            gradient, = torch.autograd.grad(losses[0], router.weight, retain_graph=True)
            self.assertGreater(gradient.abs().sum().item(), 0)
        losses.dot(torch.tensor([0.01, 0.01, 0.001])).backward()
        for router in (moe.audio_router, moe.visual_router, moe.group_router):
            self.assertTrue(torch.isfinite(router.weight.grad).all())
            self.assertGreater(router.weight.grad.abs().sum().item(), 0)

    def test_e2e_loss_modality_and_decode_in_both_modes(self):
        for enabled in (False, True):
            with self.subTest(use_hmoe=enabled):
                torch.manual_seed(40)
                model = AVHubertAVSR(self.config(use_hmoe=enabled))
                avsr = model.avsr
                b, t = 3, 6
                videos = torch.randn(b, 1, t, 32, 32)
                audios = torch.randn(b, 4, t)
                labels = torch.tensor([[1, 2], [3, -1], [4, 5]])
                lengths = torch.tensor([6, 5, 6])
                features = []
                losses = []
                feature_hook = avsr.encoder.layer_norm.register_forward_pre_hook(
                    lambda module, args: features.append(args[0].detach())
                )
                decoder_hook = avsr.decoder.register_forward_hook(
                    lambda module, args, result: losses.append(result[2]) if enabled else None
                )
                with patch("torch.rand", return_value=torch.tensor([0.15, 0.05, 0.9])):
                    selected = avsr._sample_modalities(b, videos.device)
                torch.testing.assert_close(
                    selected, torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool)
                )
                with patch.object(avsr, "_sample_modalities", return_value=selected):
                    output = model(videos, audios, labels, lengths, lengths, torch.tensor([2, 1, 2]))
                feature_hook.remove()
                decoder_hook.remove()
                expect = 0.1 * output.loss_ctc + 0.9 * output.loss_att

                if enabled:
                    self.assertTrue(all(isinstance(layer.feed_forward, HierarchicalMoE)
                                        for layer in avsr.decoder.decoders))
                    audio, video = features[0].chunk(2, dim=-1)
                    self.assertEqual(video[0].count_nonzero().item(), 0)
                    self.assertEqual(audio[1].count_nonzero().item(), 0)
                    for kept in (audio[0], video[1], audio[2], video[2]):
                        self.assertGreater(kept.count_nonzero().item(), 0)
                    expect = expect + losses[0].dot(torch.tensor([0.01, 0.01, 0.001]))
                torch.testing.assert_close(output.loss, expect)
                self.assertTrue(torch.isfinite(output.loss))
                output.loss.backward()
                self.assertGreater(avsr.ctc.ctc_lo.weight.grad.norm().item(), 0)
                if enabled:
                    for layer in avsr.decoder.decoders:
                        moe = layer.feed_forward
                        for router in (moe.audio_router, moe.visual_router, moe.group_router):
                            self.assertTrue(torch.isfinite(router.weight.grad).all())
                            self.assertGreater(router.weight.grad.norm().item(), 0)

                model.eval()
                with torch.no_grad():
                    memory = avsr.encoder(input_features=audios[:1], video=videos[:1]).last_hidden_state
                    beam = get_beam_search_decoder(avsr, [str(i) for i in range(11)])
                    hyps = beam(memory[0], maxlenratio=-3)
                    self.assertTrue(hyps)
                    self.assertTrue(torch.isfinite(hyps[0].score))
                    tgt = torch.tensor([[10, 1, 2]])
                    cache = None
                    for size in (1, 2, 3):
                        mask = subsequent_mask(size).unsqueeze(0)
                        step, cache = avsr.decoder.forward_one_step(tgt[:, :size], mask, memory, cache=cache)
                        full, _ = avsr.decoder(tgt[:, :size], mask, memory, None)
                        torch.testing.assert_close(step, full[:, -1].log_softmax(-1))
                        self.assertEqual([layer.shape for layer in cache], [(1, size, 8)] * 2)

    def test_dense_checkpoint_conversion_and_hmoe_round_trip(self):
        torch.manual_seed(8)
        dense = AVHubertAVSR(self.config())
        tgt = torch.tensor([[10, 1, 2]])
        inputs = (tgt, subsequent_mask(3).unsqueeze(0), torch.randn(1, 5, 8), None)
        with tempfile.TemporaryDirectory() as directory:
            dense.save_pretrained(directory + "/dense")
            baseline = AVHubertAVSR.from_training_checkpoint(directory + "/dense")
            self.assertFalse(baseline.config.use_hmoe)
            self.assertEqual(baseline.state_dict().keys(), dense.state_dict().keys())
            moe = AVHubertAVSR.from_training_checkpoint(directory + "/dense", use_hmoe=True)
            self.assertTrue(moe.config.use_hmoe)
            for key, value in dense.state_dict().items():
                if ".feed_forward." not in key:
                    torch.testing.assert_close(moe.state_dict()[key], value)
            for layer in moe.avsr.decoder.decoders:
                expert_0 = layer.feed_forward.audio_experts[0].w_1.weight
                expert_1 = layer.feed_forward.audio_experts[1].w_1.weight
                self.assertTrue(torch.isfinite(expert_0).all())
                self.assertFalse(torch.equal(expert_0, expert_1))
            moe.save_pretrained(directory + "/moe")
            restored = AVHubertAVSR.from_training_checkpoint(directory + "/moe")
            self.assertTrue(restored.config.use_hmoe)
            with torch.no_grad():
                torch.testing.assert_close(moe.avsr.decoder(*inputs)[0], restored.avsr.decoder(*inputs)[0])

    @unittest.skipUnless(os.environ.get("VICOCKTAIL_AV1_CHECKPOINT"), "set VICOCKTAIL_AV1_CHECKPOINT")
    def test_official_av1_checkpoint(self):
        from transformers.utils import logging

        previous_verbosity = logging.get_verbosity()
        logging.set_verbosity_error()
        self.addCleanup(logging.set_verbosity, previous_verbosity)
        tokenizer_path = Path(__file__).resolve().parents[1] / "references" / "viCocktail"
        tokenizer = TextTransform(
            str(tokenizer_path / "unigram2048.model"),
            str(tokenizer_path / "unigram2048_units.txt"),
        )
        torch.manual_seed(26)
        video = torch.randn(1, 1, 8, 88, 88)
        audio = torch.randn(1, 104, 8)
        for enabled in (False, True):
            with self.subTest(use_hmoe=enabled):
                model = AVHubertAVSR.from_training_checkpoint(
                    os.environ["VICOCKTAIL_AV1_CHECKPOINT"], use_hmoe=enabled, local_files_only=True
                ).eval()
                self.assertIs(model.config.use_hmoe, enabled)
                self.assertEqual(model.config.odim, len(tokenizer.token_list))
                with torch.inference_mode():
                    memory = model.avsr.encoder(input_features=audio, video=video).last_hidden_state
                    self.assertEqual(memory.shape, (1, 8, model.config.ddim))
                    beam = get_beam_search_decoder(model.avsr, tokenizer.token_list)
                    hyps = beam(memory[0], maxlenratio=-3)
                    self.assertTrue(hyps)
                    self.assertTrue(torch.isfinite(hyps[0].score))
                del beam, model
