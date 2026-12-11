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

## Checkpoint compatibility

The latest E3 checkpoint was trained before this loss correction, using CE sum divided by batch size and a single aggregate router-loss log. Its model weights remain loadable. Its optimizer moments were formed under a much larger CE gradient scale, so continuing with the new token-mean objective while restoring those moments is not an equivalent uninterrupted run. To continue its weights at the saved global step while starting fresh optimizer moments and preserving the LR schedule, use `modal run scripts/modal_train.py::train --experiment E3 --resume --reset-optimizer-on-resume`. Ordinary `--resume` still restores optimizer state for an unchanged objective. This change does not rewrite existing checkpoints.

## Observed corrected-objective run

E3 resumed from step 8000 with fresh optimizer moments and completed decoder-only training through step 10000; the encoder remained frozen through this stage. A representative step-8025 batch logged CE `3.1925`, balance `2.0358` (weighted `0.02036`), bias `0.6470` (weighted `0.00647`), z `0.5335` (weighted `0.000534`), and total `3.2199`. The standalone validation job evaluated the step-10000 `latest.pt` on the same 1024-sample validation split and returned WER `2.1611`.

The prior step-8000 WER was `1.8248` under the old batch-normalized CE objective. Since the loss normalization and optimizer state changed for the resumed segment, the two WER values are reported as separate run checkpoints rather than evidence that one objective improved over the other.

## Tests and remaining limits

`tests/test_hmoe_loss.py` checks numeric balance/bias/z formulas, padding and empty subsets, extreme-logit finiteness, and gradient paths through experts and routers. These unit tests do not substitute for a Modal end-to-end smoke run against the encoder and real ViCocktail data. Routing statistics are local to each microbatch and are not synchronized across distributed workers. No official MoHAVE code was available to compare line-by-line.
