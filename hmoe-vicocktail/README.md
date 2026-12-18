# Vietnamese MoHAVE

Train E1–E3 from one AV-HuBERT-based codebase on ViCocktail. E1/E2 use the upstream FFN decoder; E3 replaces each decoder FFN with H-MoE. Training and evaluation run on Modal.

## Prepare sources

```bash
bash scripts/prepare_upstream.sh
```

This checks out the Transformers AV-HuBERT port used by the supplied Hugging Face encoder checkpoint and the published ViCocktail tokenizer. The official MuAViC training repository uses a Fairseq branch; its weights are not assumed to load directly into the Transformers port. The model loader checks the checkpoint state dict strictly.

## Train

```bash
modal run scripts/modal_train.py::train --experiment E1 --gpu T4
modal run scripts/modal_train.py::train --experiment E2 --gpu T4
modal run scripts/modal_train.py::train --experiment E3 --gpu T4
```

Set `--gpu A100-80GB` or another Modal GPU for the full run if the T4 pilot exceeds available memory. Checkpoints, logs, and the Hugging Face cache are stored in the `vicocktail-mohave` Volume.

## Evaluate

```bash
modal run scripts/modal_train.py::evaluate \
  --experiment E3 \
  --checkpoint /persistent/runs/E3/best.pt \
  --split all \
  --gpu T4

# E4: same E3 checkpoint, with video disabled
modal run scripts/modal_train.py::evaluate \
  --experiment E3 \
  --checkpoint /persistent/runs/E3/best.pt \
  --split all \
  --video-off \
  --gpu T4
```

The evaluator reports WER for each of the nine official test splits and their macro average. It normalizes Unicode to NFC, lowercases text, and removes punctuation before scoring.

## Local entrypoints

With the pinned dependencies installed and the references prepared:

```bash
uv sync
PYTHONPATH="src:references/AVSRCocktail" python -m vicocktail_mohave.train --experiment E3
```

The initial config is [configs/experiments.yaml](configs/experiments.yaml). It uses the MuAViC English encoder, a fresh Vietnamese decoder, sequence-to-sequence loss, and the proposal's router-loss weights.

Training now applies ViCocktail-style speech interference from a cached pool sampled from the train split, with target-to-interferer SNRs of -5, 0, 5, and 10 dB. It also applies the paper's visual horizontal flip alongside the upstream random crop and adaptive time masking. Validation and test do not synthesize additional interference; the nine published test splits are evaluated as provided.
