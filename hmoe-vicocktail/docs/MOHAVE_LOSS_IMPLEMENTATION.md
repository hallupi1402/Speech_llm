# MoHAVE loss implementation

This document records the loss currently implemented in `src/vicocktail_mohave/` and separates paper specifications from choices needed to run it on ViCocktail.

## Paper-confirmed behavior

The primary source is [Kim et al., MoHAVE, ICML 2025](https://arxiv.org/html/2502.10447v2).

| Paper equation | Implementation | Behavior |
| --- | --- | --- |
| (3)–(5), (11) | `HierarchicalMoE._losses` in `src/vicocktail_mohave/hmoe.py` | Per intra-modal group: `N * sum(f * mean(probabilities))`; top-1 assignments and probabilities use every valid target token; audio and visual terms are added. |
| (6) | `HierarchicalMoE._losses` | `mean(logsumexp(raw_logits)^2)` over valid target tokens. |
| (9)–(10) | `HierarchicalMoE.forward` | One top-1 expert is dispatched in each group; its output is mixed with the two-way inter-modal softmax. The selected expert probability is not multiplied into its output. |
| (12)–(14) | `HierarchicalMoE._losses` | Audio-only tokens contribute `1 - g_A * Q_A`; visual-only tokens contribute `1 - g_V * Q_V`; AV tokens do not contribute. Empty subsets contribute zero. |
| (15) | `Recognizer.forward` in `src/vicocktail_mohave/model.py` | `CE + .01 * balance + .01 * bias + .001 * z`, with independently configurable coefficients. |

The paper does not specify a public reference implementation in its proceedings or author page; a search did not locate one. This project is therefore a reimplementation from the paper, not a source port. The linked paper is the authority for equations and stated coefficients.

## Engineering conventions

- Cross-entropy is token-mean negative log likelihood. The upstream AVSRCocktail criterion is reused with `lsm_weight=0` and `transformer_length_normalized_loss=True`; it previously defaulted to sum-of-token NLL divided by batch size. Padding is ignored, teacher-forced `ys_in` is shifted against `ys_out`, and `add_sos_eos` includes EOS in valid targets.
- Z-loss is computed for all three raw-logit routers (inter-modal, audio intra-modal, visual intra-modal), averaged across those routers, then averaged across decoder layers. The paper defines Eq. (6), but does not explicitly say how its hierarchical router terms or decoder layers are aggregated.
- Each auxiliary component is averaged across the nine H-MoE layers by default (`aux_loss_layer_reduction: mean`). `sum` is available as a controlled config choice. The paper gives no layer aggregation rule.
- Router logits, softmax statistics, z-loss, and reductions use FP32. Expert computations retain the input activation dtype.
- Intra-modal top-1 choices are discrete. Task CE reaches selected experts and the inter-modal router, but has no differentiable path through the intra-modal `argmax`. The auxiliary probability terms train intra-modal routers. The z-loss also differentiates raw logits. No straight-through estimator is used.
- If a modality subset is empty, its Eq. (14) term is zero. A batch with no valid target tokens is rejected before CE.
- Modality dropout probabilities for E2/E3 are explicit: 25% audio-only, 25% visual-only, 50% AV. This interprets “audio or video randomly dropped with a probability of 25%” as independently selecting either single-modality condition with 25% each. Both modalities are never dropped. Evaluation/inference disables random dropout. E1 remains audio-only.

## ViCocktail adaptation

- The encoder is initialized from the configured MuAViC English AV-HuBERT checkpoint; the Vietnamese SentencePiece tokenizer and ViCocktail labels remain unchanged.
- E1/E2 use the same token-mean CE and E2 uses the same modality-dropout schedule as E3. E3 alone adds the H-MoE router losses. CTC remains disabled (`mtlalpha=0`). Label smoothing remains disabled (`lsm_weight=0`).
- Loss values and weighted components are returned in `ModelOutput.loss_components` and written to `metrics.jsonl` on logging steps. Router statistics are collected per decoder layer in `router_stats`; training uses one process and computes them per microbatch, not globally across workers.

## Logging keys

The trainer logs `train/loss_total`, `train/loss_ce`, raw audio/visual balance and bias terms, raw inter/audio/visual z terms, aggregate auxiliary losses, weighted auxiliary losses, modality ratios, mean group weights, gradient norm, learning rates, and per-layer expert counts/group means separated by audio-only, visual-only, and AV input. `token_nll_per_token` is the token-normalized CE metric. Training uses one process and computes routing statistics per microbatch, not globally across workers.

For an accumulation update, `token_nll_per_token` is the CE weighted by valid target-token count across microbatches; valid targets include EOS and exclude padding. `train/loss_ce`, `train/loss_balance`, `train/loss_bias`, `train/loss_z`, and `train/loss_total` are simple means of the corresponding per-microbatch values. `train_loss` is the sum of the microbatch losses after applying token-count weighting to CE and dividing auxiliary loss by the accumulation count, so it is the logged value closest to the objective used for that optimizer update. These fields can differ slightly because they use different averaging.

Example from one pilot update: CE `7.8221` + balance `2.0343 × 0.01` + bias `0.6324 × 0.01` + z `1.8107 × 0.001` = total `7.8506`. The raw balance is the audio-group term plus the visual-group term; raw bias is the audio-only term plus the visual-only term; raw z is the mean of the inter-modal, audio-router, and visual-router z terms. The CE scale near 7.8 is plausible for a newly initialized decoder predicting among roughly 2,048 tokens; it is not itself a WER or a measure of whether decoding has learned to stop.

## Paper-fidelity limits

The implementation matches the published objective terms and coefficients in Eq. (3)–(6), (11)–(15): CE plus `0.01 * L_B + 0.01 * L_S + 0.001 * L_Z`. It uses no CTC term. The paper does not specify CE reduction, so token-mean CE is an explicit choice. It also does not specify how hierarchical router z-losses or auxiliary losses are aggregated across routers/layers; this implementation averages the three router z-losses and averages each auxiliary component over the nine decoder layers.

One relevant difference for the current `batch_size: 4`, `gradient_accumulation_steps: 16` setup: each router auxiliary loss is computed inside each microbatch and those scalar losses are then averaged across the 16 microbatches. The paper defines its routing statistics over a batch. Because `f * P` is nonlinear and an individual microbatch may contain no audio-only or visual-only examples, averaging per-microbatch losses is not mathematically identical to computing `L_B` and `L_S` once over all 64 examples/tokens in the effective batch. The paper does not describe gradient accumulation, so this is a documented implementation choice, not a confirmed paper-equivalent reduction. A strictly effective-batch calculation would require aggregating router assignment/probability statistics across all microbatches before forming the auxiliary losses.

## Checkpoint compatibility

The latest E3 checkpoint was trained before this loss correction, using CE sum divided by batch size and a single aggregate router-loss log. Its model weights remain loadable. Its optimizer moments were formed under a much larger CE gradient scale, so continuing with the new token-mean objective while restoring those moments is not an equivalent uninterrupted run. To continue its weights at the saved global step while starting fresh optimizer moments and preserving the LR schedule, use `modal run scripts/modal_train.py::train --experiment E3 --resume --reset-optimizer-on-resume`. Ordinary `--resume` still restores optimizer state for an unchanged objective. This change does not rewrite existing checkpoints.

New checkpoints also include AMP scaler and Hugging Face streaming-dataset cursor states. Older checkpoints lack these fields; resume remains possible but logs a warning, starts a fresh scaler, and restarts the training stream. Hugging Face refills the shuffle buffer after restoring the stream cursor, so exact sample order is not guaranteed. The latest run directory and cross-workspace handoff commands are documented in the README.

## Observed corrected-objective run

E3 resumed from step 8000 with fresh optimizer moments and completed decoder-only training through step 10000; the encoder remained frozen through this stage. A representative step-8025 batch logged CE `3.1925`, balance `2.0358` (weighted `0.02036`), bias `0.6470` (weighted `0.00647`), z `0.5335` (weighted `0.000534`), and total `3.2199`. The standalone validation job evaluated the step-10000 `latest.pt` on the same 1024-sample validation split and returned WER `2.1611`.

The prior step-8000 WER was `1.8248` under the old batch-normalized CE objective. Since the loss normalization and optimizer state changed for the resumed segment, the two WER values are reported as separate run checkpoints rather than evidence that one objective improved over the other.

## Tests and remaining limits

`tests/test_hmoe_loss.py` checks numeric balance/bias/z formulas, padding and empty subsets, extreme-logit finiteness, and gradient paths through experts and routers. These unit tests do not substitute for a Modal end-to-end smoke run against the encoder and real ViCocktail data. Routing statistics are local to each microbatch and are not synchronized across distributed workers. No official MoHAVE code was available to compare line-by-line.
