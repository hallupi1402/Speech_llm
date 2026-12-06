import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import wave

import torch

from research.codec_smoke import load_manifest, reconstruct
from research.haru_training import teacher_forced_hidden, teacher_forcing_parity
from research.vivos_manifest import iter_records


class HaruSmokeTests(unittest.TestCase):
    def test_vivos_manifest_balances_speakers_and_keeps_tones(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            test = root / "test"
            for sample in ("A_02", "A_01", "B_01"):
                folder = test / "waves" / sample.partition("_")[0]
                folder.mkdir(parents=True, exist_ok=True)
                with wave.open(str(folder / f"{sample}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(bytes(320))
            (test / "prompts.txt").write_text(
                "A_02 hai\nA_01 ba\u0301\nB_01 bốn\n", encoding="utf-8",
            )
            rows = list(iter_records(test, root))
            self.assertEqual([row["sample_id"] for row in rows], ["A_01", "B_01", "A_02"])
            self.assertEqual(rows[0]["transcript"], "bá")
            self.assertEqual(rows[0]["duration_s"], 0.01)
            path = root / "manifest.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(load_manifest(path, 1), rows[:1])
            rows[-1]["split"] = "train"
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "Speaker crosses splits"):
                load_manifest(path, 1)

    def test_codec_padding_state_reset_and_trim(self):
        class Codec:
            def encode(self, audio):
                return audio.reshape(1, -1, 2) + 0.5

            def decode(self, raw):
                return (raw - 0.5).reshape(1, -1)

        class Stream(Codec):
            resets = 0

            def reset(self):
                self.resets += 1

        stream = Stream()
        audio = torch.tensor([0.2, 0.4, -0.6])
        offline, streamed, metrics = reconstruct(
            Codec(), stream, audio, 2, 2, torch.tensor(0.25), torch.tensor(2.0),
        )
        torch.testing.assert_close(offline, audio)
        torch.testing.assert_close(streamed, audio)
        self.assertEqual(metrics["padding_samples"], 1)
        self.assertEqual(metrics["latent_frames"], 2)
        self.assertEqual(metrics["silence_raw_rms"], 0.5)
        self.assertEqual(metrics["stream_latent_max_abs_error"], 0)
        self.assertEqual(stream.resets, 1)

    def test_teacher_forcing_masks_gradient_and_frame_shift(self):
        class Model:
            config = SimpleNamespace(latent_dim=1)
            dtype = torch.float32

            def embed(self, text, model, user, model_mask, user_mask):
                return text[..., None] + model * model_mask[..., None] + user * user_mask[..., None]

            def lm(self, *, inputs_embeds, use_cache):
                assert use_cache is False
                return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

            def new_cache(self):
                return {"sum": 0.0}

            def __call__(self, embeddings, cache):
                hidden = embeddings.cumsum(dim=1) + cache["sum"]
                cache["sum"] = hidden[:, -1:]
                return hidden

            def logits(self, hidden):
                return torch.cat((hidden, -hidden), dim=-1)

        model = Model()
        prompt = torch.tensor([[[2.0], [3.0]]])
        text = torch.tensor([[7, 11, 13]])
        reply = torch.tensor([[[17.0], [19.0], [23.0]]], requires_grad=True)
        user = torch.tensor([[[29.0], [31.0], [37.0]]])
        reply_mask = torch.tensor([[False, True, True]])
        user_mask = torch.ones_like(reply_mask)
        hidden = teacher_forced_hidden(model, prompt, text, reply, user, reply_mask, user_mask)
        torch.testing.assert_close(hidden, torch.tensor([[[5.0], [41.0], [102.0]]]))
        changed = reply.detach().clone()
        changed[:, 1:] += 100
        changed_hidden = teacher_forced_hidden(
            model, prompt, text, changed, user, reply_mask, user_mask,
        )
        torch.testing.assert_close(hidden[:, :2], changed_hidden[:, :2])
        hidden.sum().backward()
        torch.testing.assert_close(reply.grad, torch.tensor([[[0.0], [1.0], [0.0]]]))
        single = teacher_forced_hidden(
            model, prompt, text[:, :1], reply[:, :1], user[:, :1],
            reply_mask[:, :1], user_mask[:, :1],
        )
        torch.testing.assert_close(single, hidden[:, :1])
        parity = teacher_forcing_parity(
            model, prompt, text, reply, user, reply_mask, user_mask, slice(1, 3),
        )
        self.assertTrue(parity["passed"])
        self.assertEqual(parity["hidden_relative_rms"], 0)
        model.new_cache = lambda: {"sum": 20.0}
        mismatch = teacher_forcing_parity(
            model, prompt, text, reply, user, reply_mask, user_mask, slice(1, 3),
        )
        self.assertFalse(mismatch["passed"])
