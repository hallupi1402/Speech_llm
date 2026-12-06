# Haru-VI-AV — Research & Implementation Proposal

**Technical handoff for coding agent | 2026-12-06**  
**Target:** Vietnamese native full-duplex audio-visual speech-to-speech based on Haru-4B.  
**Suggested experiment branch:** `exp/haru-vi-avs2s`.

## 0. Instructions to the coding agent

Act as an ML research engineer. Implement this project incrementally in the existing repository, not as a new independent application. Read repository instructions (`AGENTS.md`, README, configs) and inspect `git status` first. Locate existing Haru inference and ViCocktail code/checkpoints; reuse working code. Do not overwrite unrelated changes, remove existing functionality, change dependencies globally, expose secrets, or commit model weights/datasets. Use separate environments for incompatible dependencies if needed. Pin repository commits, model/dataset revisions, dependencies, seed and config for every experiment.

Do the smallest test that can falsify an assumption before spending GPU time. The user has chosen Modal for prior experiments; reuse existing Modal infrastructure where appropriate, but GPU provisioning, paid jobs, large downloads and long runs require an explicit user-approved budget. Do not start an unbounded run. Start by inspecting source and implementing local/CPU unit tests; show commands and estimated resources before a paid pilot. Never represent an unrun test as passing. If a dependency is gated, document the access requirement; do not bypass it. Respect licenses and consent for audio/video and speaker data. Store only necessary test artifacts, do not publish personal recordings or credentials. Use environment variables/secret management.

Maintain `docs/haru_vi_av/PROGRESS.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `DATA.md` and an experiment ledger. After each milestone report: goal, files changed, exact command, observed outputs, numerical metrics, peak memory/time, blockers, next task and a short Vietnamese explanation for the researcher. Separate facts observed in code from assumptions and proposals. Keep the existing realtime baseline runnable. Do not silently replace the architecture with ASR→LLM→TTS.

## 1. Problem and scope

User has already run original Haru-4B realtime: speech-to-speech interaction works reasonably well, but in their Vietnamese pilot it neither understood Vietnamese speech nor generated intelligible Vietnamese. This is a user-observed qualitative result, not a comprehensive benchmark. Vietnamese is not one of the nine primary languages in the official Haru description; do not infer it was absent from all pretraining.

Main research question: does lip video improve Vietnamese speech understanding and spoken responses under noise/interfering speakers while preserving native full-duplex interaction? Vietnamese adaptation is a prerequisite, not itself evidence that vision helps.

Deliverables:
- Haru-VI: audio-only checkpoint/adapters capable of Vietnamese spoken dialogue.
- AVEnhancer: streaming-compatible audio-visual frontend trained independently using ViCocktail.
- Haru-VI-AV: same Haru-VI with AVEnhancer; optional joint adaptation only if needed.
- Reproducible training, data preparation, evaluation, realtime demo and report. Report unsuccessful results honestly if a gate fails.

Non-goals: training Haru from scratch, replacing Qwen with a different model, external TTS in final inference, claiming novelty or guaranteed performance before evidence, or using test data for training.

## 2. References and how to use them

| Reference | Use | Caution |
|---|---|---|
| [Haru-4B model](https://huggingface.co/higurashi-ai/Haru-4B), [GitHub](https://github.com/higurashi-ai/Haru), [official technical blog](https://blog.higurashi.ai/melte/haru4b/) | Ground truth for architecture, stream timing, codec and original training tasks | Public repo describes inference code; full training recipe not established |
| [AV-STE code](https://github.com/bellagodiva/av-ste), [paper](https://aclanthology.org/2026.emnlp-main.1486/) | Input token enhancement using lip video and noisy audio | Moshi discrete semantic tokens ≠ Haru continuous latent; adapt loss and timing, do not copy directly |
| [J-Moshi](https://github.com/nu-dialogue/j-moshi), [paper](https://arxiv.org/abs/2506.02979), [fine-tuning code](https://github.com/nu-dialogue/moshi-finetune) | Language adaptation, stereo dialogue, stream alignment and masking | Not a Haru trainer; scale and codec differ |
| [MoshiVis](https://github.com/kyutai-labs/moshivis) | Alternative visual conditioning via adapter/cross-attention | Image conversation differs from lip-aware speech recognition |
| [ViCocktail](https://github.com/nguyenvulebinh/viCocktail), [AV-HuBERT](https://github.com/facebookresearch/av_hubert) | Vietnamese AV encoder, mouth crops, preprocessing, evaluation | Verify exact AV1 checkpoint and feature layer; bidirectional encoder may leak future |
| [Haru Japanese ASR](https://huggingface.co/Atotti/haru-4b-asr-streaming-ja), [Saturn German](https://huggingface.co/keyvan-ai/Saturn-Duplex-5B-DE) | Direct community Haru adaptation examples | Model cards/checkpoints are not verified complete training recipes; Japanese/German already primary languages |
| [MeanFlow paper](https://arxiv.org/abs/2505.13447), [reference implementation](https://github.com/Gsunshine/meanflow) | Study differentiable flow objective and one-step distillation | Match Haru time/interval/guidance parameterization; do not label ordinary MSE or FM as exact MeanFlow |
| [FastDialogueSidon](https://github.com/higurashi-ai/FastDialogueSidon) | Candidate dialogue separation/preprocessing | Verify output alignment and separation quality before using |

Agent must record exact commits, accessible files, licenses and what was actually reused. References are starting points, not proof of successful execution. The official Haru README, blog and the `embed` / `velocity` / `sample` methods were inspected for this handoff; no training run was performed here.

## 3. Original architecture and modification points

Expected from public code/docs (verify actual config and shapes at pinned revision): input waveform 24 kHz, 3200 samples/step, 7.5 Hz; continuous acoustic latent D=64; Qwen3.5-4B hidden H=2560. The model has three synchronized streams. At each step incoming user speech is combined with past/generated model speech and model text. Text and audio outputs are fed back at the next step according to the official session implementation.

```mermaid
flowchart TD
  U[User audio] --> C[VibeVoice encoder]
  C --> P[User audio projector]
  M[Previous model audio latent] --> MP[Model audio projector]
  T[Previous model text token] --> E[Text embedding]
  P --> S[Embedding addition]
  MP --> S
  E --> S
  S --> Q[Qwen3.5 backbone]
  Q --> F[MeanFlow audio head]
  Q --> L[Text head]
  F --> D[VibeVoice decoder]
  D --> O[Spoken response]
  F -. next timestep .-> M
  L -. next timestep .-> T
```

### 3.1 Primary proposal: front-end latent enhancement

```mermaid
flowchart TD
  A[Noisy user audio] --> V[VibeVoice encoder - frozen if viable]
  A --> AV[ViCocktail AV-HuBERT encoder]
  B[Lip video] --> AV
  AV --> R[Timestamp alignment / causal resampling]
  R --> P[Trainable AV adapter 1024 to 64]
  V --> F[Trainable residual fusion in normalized latent space]
  P --> F
  F --> U[Unscale to raw latent]
  U --> H[Original Haru user audio input]
  H --> Q[Haru-VI - all original feedback streams retained]
  Q --> S[Vietnamese speech]
```

Branch A is independent of Qwen and Vietnamese generation if codec is fixed. Branch B adapts Haru's existing audio/text streams with Vietnamese data. Both branches share the exact same codec revision, normalization and timestamp contract. If codec adaptation is required, stop and redesign both branches together; old cached latents may no longer be valid.

### 3.2 Module ownership

| Module | Branch | Initial action |
|---|---|---|
| VibeVoice encoder/decoder | Shared | Freeze after codec reconstruction gate |
| ViCocktail AV-HuBERT | A | Load AV1 encoder weights; freeze first; audit streaming feasibility |
| AV adapter + fusion | A | New trainable modules |
| User audio projector | B | Selective fine-tuning for Vietnamese input |
| Model audio projector | B | Optional fine-tuning for output feedback |
| Qwen backbone | B | LoRA, verify exact supported targets incl. hybrid architecture |
| MeanFlow audio head | B | Selective fine-tuning; training objective must be validated |
| Text embeddings / LM head | B | Freeze initially; confirm tying and tokenizer; revisit only if needed |
| Session/cache/feedback | Integration | Preserve semantics, add optional AV input and timing |

## 4. Milestone M0 — Code audit and reproducible baseline

Locate `haru/haru/models/haru.py`, `meanflow_head.py`, `vibevoice_codec.py`, `session.py`, loaders and model config in actual checkout. If paths changed, use actual paths. Read the baseline data flow all the way from input PCM to emitted output. Capture actual tensor shapes, dtype, device, timing, masking, special token IDs, text delay, system prompt, voice reference, silence latent, and feedback shifts. Inspect upstream updates/issues/forks for a genuine compatible training implementation. Document what exists vs what is missing.

Important confirmed interface details (public source as of date): `HaruModel.embed(tokens, model_latents, user_latents, model_mask, user_mask)` expects raw codec latents. It scales them internally with `scale_latents(raw) = (raw + bias) * scale`, then projects and applies masks. `unscale_latents` reverses this. Its public `forward` uses a `DynamicCache` for incremental inference. `MeanFlowHead.velocity(z, cond, t, h, guidance)` takes projected condition and interval/time/guidance, whereas `sample(hidden, noise, ...)` is decorated with `torch.no_grad()` and integrates velocity. Inspect exact implementation before training; never double-normalize or feed normalized latents to an API expecting raw ones.

Baseline experiment: rerun a fixed small English and Vietnamese audio set, both file replay and microphone demo where available. Save input audio, output text/audio, checkpoint revision and seeds. Record language, correctness, response time, realtime factor (RTF), memory and interruption behavior. Keep baseline config unchanged; separate user-observed and agent-measured outcomes. Tests must include original audio-only mode and reproducibility under fixed noise seed.

Acceptance: working official baseline or precise blocker; architecture docs with actual shapes and verified code locations; pinned artifact manifest. No training yet.

## 5. Milestone M1 — Codec reconstruction and data contracts (shared gate)

Implement a test using actual VibeVoice codec APIs only, no Qwen or MeanFlow. Convert consented/public evaluation speech to 24 kHz mono, preserve durations, handle final padding and trim. Encode, decode using the intended streaming state; compare offline vs streaming where supported. Check normalization round-trip and distinguish raw silence waveform latent from zeros in latent space. Use 10 utterances smoke test, then 50–100 held-out Vietnamese utterances with accents, tones and numbers, plus a small English control.

Save original/reconstructed WAV, duration, raw/normalized latent statistics, sample rate, frame count, optional Vietnamese ASR transcripts, WER/CER relative to ground truth and listening notes. Use fixed external ASR only as a proxy; human checks for tone errors/ intelligibility. Compare original ASR error to reconstructed error to isolate codec degradation. Proposed feasibility gate: no systematic tone/word loss; pre-register a tolerable delta (e.g. +5 absolute CER percentage points as exploratory screen, not a published benchmark). If gate fails, diagnose state/padding/scaling/resampling first, then evaluate codec adaptation; do not proceed blindly.

Data contracts: store `sample_id`, `source`, `revision`, `split`, `speaker_id` or session/source group, `duration_s`, `audio_path`, `transcript`, `license`, sample rate, alignment provenance and timestamps. AV records additionally contain `video_path`, `clean_audio_path`, `noisy_audio_path`, `video_fps`, `target_speaker`, `snr_db`, `noise_id`, `mix_seed`. Dialogue records contain `user_audio`, `model_audio`, timed transcripts for both, common time origin and optional user lip video. Cache latents with metadata for codec revision, preprocessing, normalization domain, dtype, sequence length and valid mask. Prevent train/test leakage by speaker and source/session; retain official ViCocktail evaluation split. No generated video or fake alignment used as ground truth.

## 6. Branch A — Audio-visual latent enhancement (can start alongside Branch B after codec interface fixed)

### A0. Dataset and encoder audit

Use [ViCocktail dataset](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail) / official repo and existing experiment artifacts. Resolve exact AV1 checkpoint and tokenizer/architecture config from previous workspace; do not assume filename or checkpoint ID. Load the encoder strictly and log missing/unexpected keys, allowing only explicitly discarded heads. First replicate AV1 on a small official subset before discarding ASR heads. Inspect encoder output dimension and rate (expected B,Tv,1024 at 25 Hz, verify actual). Reuse upstream audio features, mouth crop and normalization. No need for old attention decoder in final Haru runtime; optional frozen AVSR heads can serve separate evaluation/training auxiliaries if technically compatible.

Choose high-quality source utterances; create paired clean-ish and noisy versions using background noise and interfering speakers from disjoint train sources. Preserve time alignment, normalize levels without clipping, log target/mixture SNR and seeds. Evaluate clean audio as well. Avoid calling a source clean if it is already heavily mixed. Use 1–5 h train for pilot, smaller smoke subset; held-out speakers/sessions for validation. Cache frozen AV and VibeVoice features only after the streaming/windowing and time contract is fixed. Do not train on full-utterance lookahead features and later claim causal streaming.

### A1. Adapter design

Inputs: AV features `[B,Tv,1024]`, noisy raw codec latents `[B,Ta,64]`, timestamps, valid masks, and video availability. Use real timestamps, not a fixed integer stride (25/7.5 is noninteger). Output exactly `[B,Ta,64]`. Start with bounded-history pooling or a small temporal convolution/MLP, then projection `1024 -> 256 -> 64`. At each Haru timestamp only use past/current features or declared bounded lookahead; measure delay and ensure batch/stream equivalence. Audit AV-HuBERT bidirectional attention and frontend receptive fields. Start with trailing-window recomputation and no future video/audio; do not claim strict causality until tested. Consider distillation/causal masking if quality or latency is unacceptable.

Operate in normalized codec space: `n = scale_latents(z_noisy_raw)`, `target = scale_latents(z_clean_raw)`, `n_hat = n + gate * delta(AV_aligned, n)`. Gate may be a small sigmoid network conditioned on features, masks and noise cues; initialize correction near zero with non-dead gradient (zero final residual projection or small nonzero gate). Convert back using `unscale_latents(n_hat)` before passing to original `embed`. Keep original model and text feedback untouched. Video disabled/unavailable must have an explicit fallback; choose exact original audio bypass for disabled AV, and optionally a separately trained audio-only enhancer for missing frames. Avoid claiming improvement simply from an audio enhancement component.

Loss: masked MSE between normalized enhanced and clean codec latent, averaged over valid frames and D. Optional additional loss: feature/semantic consistency, cosine or Vietnamese ASR auxiliary only after basic pilot. Do not assume latent MSE equals recognition quality or reconstructs clean speech perfectly. Preserve silence and speaker identity. Use clean-identity examples, modality dropout and matched audio-only control. Train adapter/fusion only, AV-HuBERT and codec frozen/eval, no Qwen necessary. Proposed AdamW LR 1e-4, BF16 where supported, gradient clipping and fixed seed; tune after validation.

### A2. Acceptance and tests

- Shape/rate assertions for variable duration, padding, audio/video missing and chunk boundaries.
- No double scaling: identity bypass matches original user latent and embedding numerically within tolerance.
- Future perturbation test: changing unseen frames cannot affect earlier output beyond declared lookahead.
- Gradients reach trainable adapter/fusion; frozen params unchanged; loss finite; overfit 8–32 samples then held-out validation.
- Compare noisy baseline, enhanced audio-only, enhanced AV, and clean oracle on identical mixtures. Evaluate codec-decoded audio via Vietnamese ASR WER/CER and listening, not just MSE. Evaluate shuffled video and AV misalignment. Require evidence that true video helps over matched audio-only enhancer; if not, report and investigate before scaling.
- Log p50/p95 per-frame processing and added buffering. If 133 ms cadence cannot be sustained, optimize or report non-realtime limitation. Save adapter-only checkpoint plus dependency revisions and preprocessing metadata.

## 7. Branch B — Vietnamese Adaptation (hardest technical risk)

Goal is native Haru speech generation and listening in Vietnamese, not an ASR/TTS cascade. Begin from original checkpoint. Follow the task structure described by Haru (single-channel speech pretraining and duplex dialogue). J-Moshi is reference for data/task organization, not a compatible model implementation. No guarantee LoRA is sufficient to learn a new speech language.

### B0. Data inventory and stream alignment

Candidate corpora: [VIVOS](https://zenodo.org/records/7068130) for small pilot; [viVoice](https://huggingface.co/datasets/capleaf/viVoice) for audio/text (gated, CC BY-NC-SA 4.0; request access legitimately); [VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech) and [VietSuperSpeech paper](https://arxiv.org/abs/2603.01894) for expansion. Verify actual schema, sizes, licenses, availability, audio quality and split before using. Do not wait for viVoice access to build CPU tests using an authorized small dataset. For dialogue inspect licensed [CALLFRIEND Vietnamese](https://catalog.ldc.upenn.edu/LDC96S60), [SpeechDataAI Vietnamese](https://huggingface.co/datasets/SpeechDataAI/vietnamese-conversational-speech), or consented/synthetic dialogue with licensed Vietnamese TTS. 8 kHz telephone data cannot regain lost high frequency by upsampling; mixed speaker recordings require reliable separation, not merely stereo duplication.

Normalize Vietnamese transcript Unicode NFC, keep diacritics. Test tokenizer encode/decode and token density; retain existing tokenizer initially. Build timed token stream from forced alignment (verify Vietnamese aligner quality, word-to-subword mapping and ASR text delay; inspect official Haru conventions). At 7.5 Hz, some short syllables may share a frame; measure token collisions and implement a documented queue/delay strategy compatible with the original one-token-per-step and padding protocol. Never arbitrarily drop tokens, feed future transcript, or use invented timestamps as verified labels. For controlled generation, known response text can be provided only in the declared teacher-forced condition, not free-generation evaluation. Preserve silence and overlaps on two channels. Split by speaker/session and avoid leakage.

### B1. Implement training forward without breaking inference

Check whether upstream provides a genuine trainer at pinned revision. Otherwise build a separate differentiable full-sequence forward on the underlying LM: `embed` with masks, causal LM with cache disabled where supported, correct positions, logits from actual text head and hidden states for audio head. Verify Qwen hybrid attention/state layers, padding behavior, checkpointing and attention implementation. Do not just loop through inference `session.step()` or remove all `no_grad` blindly. Use teacher forcing for past model audio and past model text; no future/current targets at same prediction index unless original alignment explicitly specifies. User audio at current timestep is causal. Inspect exact session offset and compare teacher-forced forward versus stepwise inference on fixed prefixes before trusting shifts. Avoid cross-sample state leakage; maintain valid masks separately from real silence.

Expected batch fields (adapt actual naming): `user_raw_latents [B,T,64]`, `prev_model_raw_latents [B,T,64]`, `prev_text_ids [B,T]`, `target_model_raw_latents [B,T,64]`, `target_text_ids [B,T]`, `user_mask`, `model_mask`, `audio_loss_mask`, `text_loss_mask`, `valid_mask`, task IDs. System prompt/voice reference handling must follow real session conventions. For frozen codec use cached raw latents and normalize target once for head objective. Assert masks/shift with hand-crafted toy sequences and confirm no target leakage by perturbation. Text CE over valid target IDs; apply loss only for tasks/positions with meaningful labels. Report each task loss separately and do not accidentally train audio on absent/padded streams.

### B2. Implement and validate audio training objective

The public inference sampler is no-grad; `velocity` has scalar time/interval and projected condition, embeds fixed interval/config and guidance. Need differentiable training API that reproduces conditioning with tensor batch times or groups time samples, preserves checkpoint semantics and correct parameter dtypes. Read Haru technical blog, MeanFlow paper and any available upstream training recipe. Document time direction, latent scaling, noise distribution, interval convention, guidance and distillation scheme. Keep production sampler unchanged until verified.

For an exploratory Flow Matching (FM) sanity test only: in normalized space choose noise eps and target z, interpolate `z_t=(1-t)*eps+t*z`, predict velocity `z-eps` with masked MSE. This is not the original MeanFlow objective. Match the head's actual time/interval semantics before applying. Do not arbitrarily set h=0 or guidance values without testing their relationship to trained conditioning. A model trained only on instantaneous velocity may not preserve one-step inference; evaluate a compatible multi-step sampler as diagnostic, then implement compatible MeanFlow average-velocity/distillation using paper and known source. Check gradient/JVP/stop-gradient behavior, numerical precision and conditional guidance targets; record unsupported aspects. If unable to validate training semantics, stop before long training; a differentiable surrogate may be reported as exploratory but not as a faithful trainer. Compare one-step and multi-step generation on English and Vietnamese before/after adaptation. Do not substitute raw waveform MSE through no-grad sampler.

### B3. Single-channel Vietnamese pilot

Tasks:
1. ASR: user audio stream receives Vietnamese speech; model audio kept silent/disabled following verified task protocol; text output is timed Vietnamese transcript. Train user projector + LoRA, freeze audio head initially. Text CE. This tests recognition, not semantic dialogue understanding.
2. Speech continuation/generation: aligned Vietnamese text and previous model audio, predict target next acoustic latent and text according to actual Haru continuation protocol. Start with controlled teacher-forced test then free-running test; no future audio at inference. Train MeanFlow head and LoRA, consider model audio projector. Text CE + validated audio objective. Do not label this a TTS trainer without verified conditioning and free generation.
3. Rehearsal: text-only and/or licensed supported-language speech/dialogue examples to reduce forgetting; mask absent modalities. Interleave tasks with configurable sampling weights, report examples/hours per task. ASR-only checkpoints are experimental intermediates, not final dialogue checkpoints.

Proposed configs: LoRA rank 8–16, alpha configurable; inspect actual Qwen module names before selecting targets; verify adapters are applied and trainable parameter count. Freeze codec if gate passes. First compare head/projector-only vs adding LoRA; selective MeanFlow layers if full head too costly. Microbatch 1, grad accumulation 8, BF16, activation checkpointing, LR LoRA 1e-5 to 5e-5, head/projectors 1e-5 to 1e-4, clip 1.0, log gradients and loss components. These are starting hypotheses, not guaranteed fit/performance. Use per-module parameter groups, optimizer resume and validation. Save LoRA + changed modules and exact base revision; reload and compare outputs before calling checkpoint usable.

Pilot stages: CPU tiny-shape/unit tests; single forward/backward on real checkpoint; overfit 8–32 utterances; 100–200 steps throughput benchmark; 1–5 h authorized subset, speaker-disjoint validation. Expand to 10–100 h only after held-out Vietnamese ASR and intelligible free-running speech improve. Compare English control and text quality. Teacher-forced loss reduction alone is not success. Stop if divergence, no Vietnamese signal, one-step audio collapses, or duplex performance degrades severely. Increase trainable modules/data only on evidence; do not assume LoRA suffices. If pilot cannot generate intelligible speech within budget, record failure and reassess scope rather than hiding the blocker.

### B4. Vietnamese full-duplex dialogue fine-tune

Prepare samples with two separate synchronized audio streams and timed text, including real silence, overlapping speech, interruptions and backchannels. A normal QA transcript or concatenated single-channel audio does not constitute full-duplex training. Synthetic dialogue may bootstrap content; explicitly distinguish scripted overlap from genuine behavior. Prefer authorized real dialogue for validation. Keep original Haru three-stream feedback, no turn-boundary gating that disables listening while speaking. Start from B3, train text and validated audio objectives with masks. Include rehearsal of original supported-language dialogue when feasible. Save `Haru-VI` only after evaluation, with checkpoint state, config, revisions and inference loader. Evaluate free spoken Vietnamese questions, semantic correctness and whether a spoken correction during playback changes the answer; silence/stop alone does not count as understanding. Test spontaneous turn-taking and latency, not just reading predetermined text.

## 8. Milestone M2 — Integration

After Branch A and Branch B have independent results and identical fixed codec, connect AVEnhancer to user latent just before `HaruModel.embed` / user projector. Input enhanced raw latent; original normalization occurs exactly once. Do not enhance model audio feedback. Maintain independent streaming state for AV window, codec and LM; timestamps carry over chunk boundaries; reset on session close. Runtime should accept video optional; fallback when no video, delayed frames or missing face. Preserve original audio path for `--disable-av` and test numerical parity. Add webcam ingestion with consent, mouth crop and bounded queues; never use future frames; report capture, encode, buffering, model and playback latency separately.

First evaluate frozen Haru-VI + independently trained enhancer, no joint training. If mismatch remains despite correct shape/scaling and clean latent target, diagnose distribution and semantic mismatch. Optional joint FT on authorized paired AV dialogue: freeze backbone initially, tune adapter/fusion, then limited LoRA if necessary. Compare to matched audio-only controls trained on identical data. Do not merge separately trained LoRA weights blindly. Final artifact `Haru-VI-AV` is checkpoint manifest + modules + inference command and config.

## 9. Milestone M3 — Evaluation protocol

Baselines: B0 original Haru; B1 Haru-VI raw audio; B2 Haru-VI + matched audio-only enhancer; B3 same Haru-VI + AV enhancer; B4 optional jointly tuned model with matched audio-only joint control. Clean-audio oracle is a reference, not real deployment baseline. Compare B2 vs B3 to isolate lip information; B1 vs B3 for total effect. Same data/noise/seed/decoding and checkpoint for controlled comparisons. Use fixed speaker/session-disjoint splits and official ViCocktail test conditions for AVSR proxy; keep a separate Vietnamese dialogue test (e.g. 100–300 situations if feasible) with synchronized lip clips and known answer/intent, including clean, noise, other speakers, target interruption, wrong/shuffled lips, missing video, temporal offsets. [Vi-FDB](https://huggingface.co/datasets/tuanamz/vi-fdb-v1) is a candidate behavior benchmark; verify protocol and access, not training data.

Metrics: WER/CER on ASR tasks or decoded enhancement using same external ASR; report Vietnamese normalization/tokenization conventions (space-delimited units may be syllables). On controlled generation use transcript error vs expected text and human intelligibility/tone rating; on free responses use answer/intent correctness, language rate, relevance, human or documented evaluator rubric, not WER against a single arbitrary response. Report interruption understanding vs stop-only, turn-taking and backchannels, English regression, latency p50/p95 (including framing and AV lookahead), RTF, throughput, GPU memory, trainable params. Report per-noise/SNR results, failure examples and paired confidence intervals if sample size permits. Do not invent metric results, rank unsupported baselines, or equate low latent MSE with AVSR success.

## 10. Repository and interfaces (proposed, adapt existing tree)

```text
configs/haru_vi_av/{codec,baseline,av_pilot,vi_asr,vi_speech,vi_dialogue,eval}.yaml
src/haru_vi_av/
  codec.py              # audited wrapper and normalization contract
  av_encoder.py         # ViCocktail wrapper
  av_adapter.py         # temporal alignment, projection, fusion
  haru_training.py      # differentiable forward, task packing
  flow_losses.py        # validated FM/MeanFlow objectives
  data/{manifest,alignment,cache,dialogue}.py
  train/{av,vi,dialogue}.py
  runtime.py            # optional AV user-latent hook
  eval/{codec,av,vi,duplex,latency}.py
scripts/                # thin entry points, Modal launchers if approved
 tests/                 # shapes, causality, masks, shifts, grad, parity
 docs/haru_vi_av/       # evidence, decisions, progress
 artifacts/             # ignored: logs, metrics, WAV samples, checkpoint manifests
```

Names are design suggestions; do not pretend these files already exist. Provide CLI with `--config`, `--seed`, `--max-samples`, `--max-steps`, `--output-dir`, `--dry-run`, checkpoint/resume options where relevant. No implicit full data downloads. Config includes dataset revisions, base revision, codec metadata, adapter architecture, trainable modules, loss weights, frame rates, split, precision, budget and output path. Save machine-readable JSON/CSV metrics and stdout logs, not just screenshots. Tests should run on CPU with mock tiny tensors where possible and separately on real weights for parity.

## 11. Compute, order, and stop conditions

Suggested order: M0 source audit → M1 codec test → parallel A0/A1 and B0/B1/B2 → A2 and B3 pilot → B4 dialogue → M2 → M3. Source audit and data preparation can overlap codec test. Branch A actual latent training waits for fixed codec contract. Prefer cached features for A and cached latents for B. T4/L4 may suffice for cached adapter and inference; L40S 48 GB is a candidate for LoRA + head training, not verified. Use GPU-supported dtype (T4 does not have native BF16); do not assume 24 or 48 GB fits. Measure actual peak memory, seconds per optimizer step, examples/audio seconds per step on 100–200 steps if budget permits. Estimate GPU hours as steps × seconds/step / 3600, plus preprocessing/evaluation; compute price from current provider only after measurement. Avoid promising hours or cost now.

| Gate | Evidence required | If fails |
|---|---|---|
| M0 | Original inference and documented contracts | Fix baseline, no architecture edits blindly |
| M1 | Codec preserves Vietnamese content and tone | Diagnose codec; redesign shared latent contract if needed |
| A1 | Shapes, causal tests, gradient, identity bypass | Fix adapter/timestamps |
| A2 | Held-out AV improvement vs matched audio enhancer | Diagnose feature and supervision, do not scale |
| B1/B2 | Teacher-forcing parity, valid losses, gradients, alignment | Fix trainer; no long run |
| B3 | Held-out listening and free speech improvement, acceptable regression | Change recipe only with evidence or stop |
| B4 | Real Vietnamese dialogue and interruption understanding | Improve data and behavior training |
| M2/M3 | Controlled AV gain and measured realtime behavior | Report tradeoffs/negative findings |

## 12. First assignment (do this first, not whole proposal at once)

1. Inspect current git branch, existing Haru inference code, ViCocktail checkpoint locations/configs and Modal scripts. Do not modify unrelated files. Record exact revisions and missing assets.
2. Write architecture/data-flow audit with actual function signatures, shapes, raw vs normalized latent domains, stream shift/masks, codec state and MeanFlow constraints. Verify whether public trainer exists and document findings.
3. Implement codec reconstruction smoke-test script and small dataset manifest schema plus CPU unit tests. If existing script works, reuse and add missing checks.
4. Implement AV encoder loading/feature inspection smoke test (no training yet), locate authoritative AV1 checkpoint. Report actual shape and causal limitations. In parallel, draft differentiable Haru trainer interfaces and alignment tests; no fabricated MeanFlow recipe.
5. Provide commands for smallest real GPU checks, resource estimate and any permissions/data blockers. If GPU run is not approved or accessible, explicitly mark not run. Ask for approval before paid jobs/large downloads. Do not skip these gates by starting full fine-tune.

First deliverable is a small reviewable code change plus `PROGRESS.md` and `ARCHITECTURE.md`, not a claimed Vietnamese checkpoint. The user is studying alongside development: explain each module change, input/output and objective in Vietnamese after each milestone, and maintain a reproducible sequence of commands they can inspect.

## 13. Limitations of this proposal

This is an engineering/research design, not a verified training recipe. The official code audit above was limited to public source/documents; actual repo contents, checkpoint access, full training implementation, exact text/audio alignment, one-step MeanFlow objective, corpus licensing/quality and compute have not been tested locally. The AV residual enhancement in normalized latent space is a deliberate starting choice inspired by AV-STE, not a published Haru solution. Candidate datasets, hyperparameters and thresholds need validation. No promise that small-data PEFT will learn Vietnamese, that codec reconstructs Vietnamese adequately, or that AV-HuBERT will run realtime. If Branch B is not feasible within budget, document the negative result and optionally evaluate AV enhancement on an already supported language and independent Vietnamese AVSR as a reduced scope; do not label it Vietnamese full-duplex S2S.
