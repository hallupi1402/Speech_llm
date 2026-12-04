"""Run the ViCocktail H-MoE training stages on Modal.

Fresh stage 1 starts from the Vietnamese AV1 checkpoint and converts its dense
decoder FFNs to newly initialized H-MoE experts. It does not resume Kaggle state.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/opt/vicocktail")
PERSIST_ROOT = Path("/persistent")
CHECKPOINT_REVISION = "b8a1fa5d6079701b3f8f791bfd601057fbd23de3"
DATASET_REVISION = "cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7"
DECODER_STEPS = 19_305
FULL_STEPS = 173_744
DECODER_OFFSET = 0
FULL_OFFSET = DECODER_STEPS

app = modal.App("vicocktail-hmoe")
checkpoint_volume = modal.Volume.from_name(
    "vicocktail-hmoe-modal", create_if_missing=True, version=2
)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "libsndfile1", "libgl1")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "torchaudio==2.7.1",
        "torchcodec==0.5.0",
        "huggingface-hub",
        "transformers==4.52.4",
        "accelerate==1.7.0",
        "datasets==3.6.0",
        "sentencepiece==0.2.1",
        "safetensors",
        "python_speech_features==0.6",
        "numpy",
        "scipy",
        "av==12.0.0",
        "opencv-python-headless==4.10.0.84",
        "scikit-image==0.25.2",
        "ffmpeg-python==0.2.0",
        "wandb==0.22.3",
        "jiwer==4.0.0",
    )
    .add_local_dir(
        str(ROOT / "references/AVSRCocktail"),
        remote_path=str(REMOTE_ROOT / "upstream"),
        ignore=[".git"],
    )
    .add_local_dir(
        str(ROOT / "avsrcocktail"),
        remote_path=str(REMOTE_ROOT / "overrides"),
    )
    .add_local_dir(
        str(ROOT / "references/viCocktail"),
        remote_path=str(REMOTE_ROOT / "tokenizer"),
    )
)


def _prepare_run_dir():
    run_dir = Path(tempfile.mkdtemp(prefix="avsrcocktail-run-"))
    shutil.copytree(
        REMOTE_ROOT / "upstream",
        run_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    shutil.copytree(REMOTE_ROOT / "overrides", run_dir, dirs_exist_ok=True)
    return run_dir


def _get_av1_checkpoint():
    checkpoint_dir = PERSIST_ROOT / "av1-checkpoint"
    if not (checkpoint_dir / "config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(
            "nguyenvulebinh/AV-HuBERT-CTC-Attention-VI",
            revision=CHECKPOINT_REVISION,
            local_dir=str(checkpoint_dir),
        )
    return checkpoint_dir


@app.function(
    image=image,
    gpu="T4",
    volumes={str(PERSIST_ROOT): checkpoint_volume},
    timeout=60 * 60,
    env={
        "HF_HOME": str(PERSIST_ROOT / "hf-cache"),
        "HF_HUB_ETAG_TIMEOUT": "600",
        "HF_HUB_DOWNLOAD_TIMEOUT": "600",
    },
)
def baseline_decode(clips_per_split: int = 2, checkpoint: str = ""):
    if clips_per_split < 1:
        raise ValueError("clips_per_split must be positive")

    run_dir = _prepare_run_dir()
    sys.path.insert(0, str(run_dir))
    checkpoint_dir = Path(checkpoint) if checkpoint else _get_av1_checkpoint()
    if checkpoint and not (checkpoint_dir / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

    import torch
    from datasets import load_dataset
    from src.avhubert_avsr.avhubert_avsr_model import (
        AVHubertAVSR,
        get_beam_search_decoder,
    )
    from src.dataset.avhubert_dataset import AudioTransform, VideoTransform
    from src.dataset.vicocktail_dataset import ViCocktailDataCollator, _label_text
    from src.tokenizer.spm_tokenizer import TextTransform

    tokenizer_dir = REMOTE_ROOT / "tokenizer"
    text_transform = TextTransform(
        sp_model_path=str(tokenizer_dir / "unigram2048.model"),
        dict_path=str(tokenizer_dir / "unigram2048_units.txt"),
    )
    model, loading_info = AVHubertAVSR.from_training_checkpoint(
        str(checkpoint_dir), output_loading_info=True
    )
    if checkpoint:
        if not model.config.use_hmoe:
            raise ValueError(f"Expected an H-MoE checkpoint: {checkpoint_dir}")
        if any(loading_info.values()):
            raise ValueError(f"Incomplete H-MoE model load: {loading_info}")
    print(f"Loaded checkpoint: {checkpoint_dir}; use_hmoe={model.config.use_hmoe}", flush=True)
    model.eval().cuda()
    if model.config.odim != len(text_transform.token_list):
        raise ValueError("Checkpoint vocabulary does not match ViCocktail tokenizer")
    beam = get_beam_search_decoder(
        model.avsr, text_transform.token_list, beam_size=3, ctc_weight=0.1
    ).eval().cuda()
    collator = ViCocktailDataCollator(
        text_transform=text_transform,
        audio_transform=AudioTransform(subset="test"),
        video_transform=VideoTransform(subset="test"),
    )

    results = []
    splits = ("test",) if checkpoint else ("test", "test_snr_n5_interferer_1")
    for split in splits:
        rows = load_dataset(
            "nguyenvulebinh/ViCocktail",
            split=split,
            streaming=True,
            revision=DATASET_REVISION,
        ).take(clips_per_split)
        for row in rows:
            batch = collator([row])
            with torch.inference_mode():
                features = model.avsr.encoder(
                    input_features=batch["audios"].cuda(),
                    video=batch["videos"].cuda(),
                ).last_hidden_state.squeeze(0)
                hypotheses = beam(features)
            prediction = ""
            if hypotheses:
                prediction = text_transform.post_process(
                    hypotheses[0].yseq[1:].cpu()
                ).replace("<eos>", "").strip()
            results.append(
                {
                    "split": split,
                    "sample_id": _label_text(row.get("sample_id", "")),
                    "reference": _label_text(row["label"]),
                    "prediction": prediction,
                }
            )

    if checkpoint and not any(result["prediction"] for result in results):
        raise RuntimeError("H-MoE decode returned no transcript")
    if not checkpoint:
        checkpoint_volume.commit()
    return results


@app.function(
    image=image,
    gpu="T4",
    volumes={str(PERSIST_ROOT): checkpoint_volume},
    secrets=[modal.Secret.from_name("wandb")],
    timeout=24 * 60 * 60,
    env={
        "HF_HOME": str(PERSIST_ROOT / "hf-cache"),
        "HF_HUB_ETAG_TIMEOUT": "600",
        "HF_HUB_DOWNLOAD_TIMEOUT": "600",
        "WANDB_PROJECT": "vicocktail-av1-hmoe-modal",
    },
)
def train(
    stage: str,
    steps: int = 0,
    resume: bool = False,
    run_name: str = "fresh-av1-hmoe",
    smoke_check: bool = False,
    smoke_fp16: bool = False,
    benchmark_model: str = "",
    benchmark_batch: int = 1,
    pilot_model: str = "",
    decoder_model: str = "hmoe",
):
    if stage not in {"decoder", "full"}:
        raise ValueError("stage must be 'decoder' or 'full'")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if smoke_check and (stage != "decoder" or (steps and steps < 5)):
        raise ValueError("smoke check requires decoder stage and at least 5 steps")
    if not run_name or run_name in {".", ".."} or Path(run_name).name != run_name:
        raise ValueError("run_name must be a single directory name")
    stage1_long = stage == "decoder" and not (smoke_check or benchmark_model or pilot_model)
    if decoder_model not in {"ffn", "hmoe"} or (decoder_model == "ffn" and not stage1_long):
        raise ValueError("FFN training is available for stage 1")
    if benchmark_model and (
        benchmark_model not in {"ffn", "hmoe"} or benchmark_batch not in {1, 2}
        or stage != "decoder" or resume or smoke_check or not 110 <= steps <= 300
    ):
        raise ValueError("Benchmark requires ffn or hmoe, batch 1 or 2, and 110–300 fresh decoder steps")
    if pilot_model and (
        pilot_model not in {"ffn", "hmoe"} or stage != "decoder"
        or benchmark_model or smoke_check or resume or not 4000 < steps < DECODER_STEPS
    ):
        raise ValueError("Pilot requires ffn or hmoe and must stop after decoder warmup")

    run_dir = _prepare_run_dir()

    tokenizer_model = REMOTE_ROOT / "tokenizer/unigram2048.model"
    tokenizer_units = REMOTE_ROOT / "tokenizer/unigram2048_units.txt"
    if not (tokenizer_model.is_file() and tokenizer_units.is_file()):
        raise FileNotFoundError("ViCocktail tokenizer files are missing")

    run_root = PERSIST_ROOT / "runs" / run_name
    output_root = run_dir / "checks" if benchmark_model or pilot_model else run_root / "checkpoints"
    if stage == "decoder":
        checkpoint_dir = PERSIST_ROOT / "av1-checkpoint"
        output_name = "hmoe-smoke" if smoke_check else f"{decoder_model}-decoder"
        target_steps = DECODER_STEPS if pilot_model else steps or (5 if smoke_check else DECODER_STEPS)
        offset = DECODER_OFFSET
        learning_rate = "1e-4"
        warmup = 0 if smoke_check else 4000
        decoder_only = True
        _get_av1_checkpoint()
    else:
        checkpoint_dir = output_root / "hmoe-decoder" / "final"
        if not (checkpoint_dir / "config.json").is_file():
            raise FileNotFoundError("Run decoder stage to completion before full stage")
        output_name = "hmoe-full"
        target_steps = steps or FULL_STEPS
        offset = FULL_OFFSET
        learning_rate = "1e-5"
        warmup = 4000
        decoder_only = False

    stage_dir = output_root / output_name
    if resume:
        if not any(stage_dir.glob("checkpoint-*/trainer_state.json")):
            raise FileNotFoundError(f"No Modal Trainer checkpoint found in {stage_dir}")
    elif stage_dir.exists() and any(stage_dir.iterdir()):
        raise FileExistsError(
            f"{stage_dir} already contains a run; use --resume to continue it"
        )

    command = [
        sys.executable,
        str(run_dir / "script/train.py"),
        "--dataset", "vicocktail",
        "--streaming_dataset",
        "--dataset_revision", DATASET_REVISION,
        "--model_name_or_path", str(checkpoint_dir),
        "--tokenizer_model", str(tokenizer_model),
        "--tokenizer_units", str(tokenizer_units),
        "--batch_size", "2" if pilot_model or stage1_long else str(benchmark_batch) if benchmark_model else "1",
        "--gradient_accumulation_steps", str(2 // benchmark_batch) if benchmark_model else "1",
        "--validation_samples", "1" if smoke_check or benchmark_model else "1024",
        "--shuffle_buffer", "32" if smoke_check or benchmark_model else "10000",
        "--train_row_offset", str(offset),
        "--max_steps", str(target_steps),
        "--eval_steps", "2000",
        "--save_steps", "5" if smoke_check else "2000",
        "--save_total_limit", "3",
        "--dataloader_num_workers", "0",
        "--learning_rate", learning_rate,
        "--warmup_steps", str(warmup),
        "--report_to", "none" if smoke_check or benchmark_model or pilot_model else "wandb",
        "--output_dir", str(output_root),
        "--checkpoint_name", output_name,
    ]
    if "ffn" not in (benchmark_model, pilot_model, decoder_model):
        command.append("--use_hmoe")
    if stage1_long:
        command.extend(("--stage1_long", "--log_interval", "100"))
    if pilot_model:
        command.extend(("--pilot_stop_step", str(steps), "--log_interval", "100"))
    if benchmark_model:
        command.append("--benchmark")
    if decoder_only:
        command.append("--train_decoder_only")
    if smoke_check:
        command.append("--hmoe_smoke_check")
    if smoke_fp16:
        command.append("--smoke_fp16")
    if resume:
        command.append("--resume_from_checkpoint")

    os.environ["PYTHONPATH"] = str(run_dir)
    print(f"Stage={stage}; steps={target_steps}; pilot={pilot_model or '-'}; stop={steps if pilot_model else target_steps}; output={stage_dir}", flush=True)
    try:
        if stage1_long:
            with subprocess.Popen(
                command, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        if line.startswith("[STAGE1_CHECKPOINT_SAVED] "):
                            checkpoint_volume.commit()
                            print(f"[STAGE1_VOLUME_COMMITTED] step={line.split()[-1]}", flush=True)
                except BaseException:
                    process.terminate()
                    raise
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
        else:
            subprocess.run(command, cwd=run_dir, check=True)
    finally:
        if not (benchmark_model or pilot_model):
            checkpoint_volume.commit()


@app.local_entrypoint()
def main(
    action: str = "baseline",
    stage: str = "decoder",
    steps: int = 0,
    resume: bool = False,
    run_name: str = "",
    clips_per_split: int = 2,
    checkpoint: str = "",
    smoke_fp16: bool = False,
    benchmark_model: str = "hmoe",
    benchmark_batch: int = 1,
    decoder_model: str = "hmoe",
):
    if smoke_fp16 and action != "smoke":
        raise ValueError("--smoke-fp16 requires --action smoke")
    if action in ("baseline", "decode"):
        if action == "decode" and not checkpoint:
            raise ValueError("--action decode requires --checkpoint")
        results = (
            baseline_decode.remote(1, checkpoint)
            if action == "decode" else baseline_decode.remote(clips_per_split)
        )
        for result in results:
            print(f"[{result['split']}] {result['sample_id']}")
            print("  Chuẩn:    ", result["reference"])
            print("  Dự đoán:  ", result["prediction"])
    elif action == "smoke":
        default_run = "hmoe-smoke-fp16" if smoke_fp16 else "hmoe-smoke"
        train.remote("decoder", steps or 5, resume, run_name or default_run, True, smoke_fp16)
    elif action == "train":
        target_run = run_name or f"fresh-av1-{decoder_model}"
        deployed_train = modal.Function.from_name(
            "vicocktail-hmoe", "train", environment_name="main"
        )
        call = deployed_train.spawn(
            stage, steps, resume, target_run, decoder_model=decoder_model,
        )
        print(f"[MODAL_TRAIN_SUBMITTED] call_id={call.object_id} run={target_run}", flush=True)
    elif action == "benchmark":
        train.remote(
            "decoder", steps or 110, False, "benchmark",
            benchmark_model=benchmark_model, benchmark_batch=benchmark_batch,
        )
    elif action == "pilot":
        train.remote("decoder", steps or 4400, pilot_model=benchmark_model)
    else:
        raise ValueError("action must be 'baseline', 'decode', 'smoke', 'train', 'benchmark', or 'pilot'")
