# Codebase design

## Goal

Train three matched Vietnamese AVSR runs on ViCocktail using one AV-HuBERT-based codebase:

- E1: audio only with the standard decoder FFN.
- E2: audio and target-speaker video with the standard FFN.
- E3: audio and video with H-MoE replacing each decoder FFN.

E1 vs E2 measures the effect of vision; E2 vs E3 measures the effect of H-MoE. E4 is optional evaluation of E3 with video zeroed at inference. This project reuses the pinned AVSRCocktail Transformers port and ViCocktail tokenizer/data pipeline. The Vietnamese decoder is initialized from scratch; the encoder loads the selected MuAViC English checkpoint.

## Layout

```text
configs/experiments.yaml       # shared recipe and E1/E2/E3 switches
src/vicocktail_mohave/
  data.py                       # ViCocktail streaming rows and collator adapter
  model.py                      # AV-HuBERT wrapper, FFN/H-MoE selection, inference
  hmoe.py                       # experts, sparse top-1 dispatch and router losses
  train.py                      # one training loop, save/resume, validation
  evaluate.py                   # fixed nine-split WER evaluation
scripts/prepare_upstream.sh     # pinned source/tokenizer checkouts
scripts/modal_train.py          # Modal GPU jobs and persistent volume
```

## Module contracts

| Module | Contract |
|---|---|
| `data.py` | Converts ViCocktail rows with an MP4 `video` and Vietnamese `label` into padded audio/video/token batches using AVSRCocktail preprocessing; builds a cached train-only speech interference pool. |
| `model.py` | Loads the pinned encoder checkpoint strictly, creates a fresh Vietnamese decoder, and runs matched audio-only, AV-FFN, or AV-H-MoE conditions. |
| `hmoe.py` | Replaces a decoder FFN without changing its tensor shape. Selects one audio expert and one visual expert per token and weights their outputs with the group router. Padding is excluded from auxiliary losses. |
| `train.py` | Shares optimizer, freezing schedule, checkpointing, resume, and validation across E1–E3. |
| `evaluate.py` | Reports WER for each published test split and their macro average; optionally evaluates E3 with video disabled. |

The decoder FFN slot is the main seam. E1/E2 keep the upstream FFN implementation; E3 swaps only that module for H-MoE. The same data normalization, tokenizer, training recipe, and evaluation code are used across runs.

## Source and checkpoint boundary

The official MuAViC training code is a Fairseq branch, while the selected encoder checkpoint is Transformers/Safetensors. This project therefore pins the AVSRCocktail Transformers port and loads the checkpoint through its `AVHubertModel` class. Loading is fail-closed: any reported missing, unexpected, mismatched, or errored key aborts model construction. Compatibility still needs to be confirmed by the first actual load on Modal; the checkpoint is not vendored in this repository.

The source repositories are fetched at fixed commits by `scripts/prepare_upstream.sh`. Their licensing terms apply to use and redistribution; AVSRCocktail is CC BY-NC 4.0. Dataset and model terms must also be checked before redistribution.

## Run flow

1. Fetch pinned references with `bash scripts/prepare_upstream.sh`.
2. Run an E1 pilot on Modal to confirm dependency, data decoding, and strict checkpoint loading.
3. Train E1, E2, and E3 with the same seed and recipe; select checkpoints by validation WER.
4. Evaluate all nine test splits once the runs are complete. E4 is optional and uses the E3 checkpoint.

Modal stores the Hugging Face cache, logs, and checkpoints in the `vicocktail-mohave` Volume. The initial GPU choice is T4; use a larger GPU if the pilot does not fit. Full training has not been run as part of this implementation.

Training uses a cached 512-clip audio pool sampled from ViCocktail train to add up to two interfering speakers at the paper's SNR levels. Visual augmentation includes horizontal flip, random crop, and adaptive time masking. Validation uses 1,024 randomly held-out utterances from train; the paper does not describe a validation split. Source-video-grouped validation should replace the utterance-level split if metadata-backed manifests are added, to prevent same-video leakage.

At each E3 validation interval, the trainer also saves ref/hyp JSONL records for the same 20 validation `sample_id`s. The manifest is checked on resume to prevent silently changing the diagnostic examples.

## Out of scope

No extra model families, CTC objective, PhoWhisper baseline, tone-aware loss, router variants, or broad experiment framework. The core comparison stays focused on vision and H-MoE.
