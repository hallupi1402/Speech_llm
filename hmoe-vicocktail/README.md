# Vietnamese MoHAVE

Train E1–E3 from one AV-HuBERT-based codebase on ViCocktail. E1/E2 use the upstream FFN decoder; E3 replaces each decoder FFN with H-MoE. Training and evaluation run on Modal.

## Prepare sources

```bash
bash scripts/prepare_upstream.sh
```

This checks out the Transformers AV-HuBERT port used by the supplied Hugging Face encoder checkpoint and the published ViCocktail tokenizer. The official MuAViC training repository uses a Fairseq branch; its weights are not assumed to load directly into the Transformers port. The model loader checks the checkpoint state dict strictly.

## Train

```bash
modal run scripts/modal_train.py::train --experiment E1 --gpu A100-80GB
modal run scripts/modal_train.py::train --experiment E2 --gpu A100-80GB
modal run scripts/modal_train.py::train --experiment E3 --gpu A100-80GB
```

Checkpoints, logs, and the Hugging Face cache are stored in the `vicocktail-mohave` Volume.

## Check the untrained initialization

Before training E3, run the configured MuAViC English encoder with a freshly initialized H-MoE decoder on the ViCocktail test splits:

```bash
modal run scripts/modal_train.py::baseline --split all --gpu A100-80GB --show-examples 10
```

This is an initialization/data-pipeline diagnostic, not a meaningful ASR baseline: the supplied checkpoint contains the pretrained encoder, while the Vietnamese H-MoE decoder has random weights. WER and `sample_id/ref/hyp` JSONL files are printed/saved under `/persistent/baseline/e3_encoder_init/`.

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

During E3 training, each validation checkpoint also writes predictions for the same 20 validation utterances to `runs/E3/validation_samples/step_XXXXXX.jsonl`. The fixed `sample_id` manifest is stored beside them so references and hypotheses can be compared across checkpoints and resumes.

### Resume and move a run to another Modal workspace

Training saves `runs/E3/latest.pt` every 500 optimizer steps. It contains model, optimizer, scheduler, AMP scaler, step, random-number-generator, and Hugging Face streaming-dataset cursor states. Modal retries automatically resume from `latest.pt` when it exists; manual resume also uses `--resume`. Use `latest.pt`, not `best.pt`, because `best.pt` is only the lowest-validation-WER model. The streaming shuffle buffer is refilled after resume, so its exact sample order can change slightly. If a restored stream cursor yields no batches in a new workspace, pass `--reset-data-on-resume`; this keeps model and optimizer state but restarts the data iterator, so some training examples may repeat.

Modal Volumes belong to a workspace, so move the run through a local directory:

```bash
# In the source Modal workspace
modal volume get vicocktail-mohave runs/E3 ./handoff/E3

# Switch the Modal CLI to the destination workspace, then:
modal volume create vicocktail-mohave --version 2
modal volume put vicocktail-mohave ./handoff/E3 runs/E3/
modal volume ls vicocktail-mohave runs/E3

# Resume in the destination workspace
modal run scripts/modal_train.py::train --experiment E3 --gpu A100-40GB --resume
```

The run folder contains the required `latest.pt` and useful metrics/validation records. The encoder cache and speech-interference cache under `hf-cache/` can be copied too to avoid downloading/rebuilding them; otherwise the job recreates them from the pinned Hugging Face revisions.
