from pathlib import Path
import subprocess
import sys

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/vicocktail")
PERSIST = Path("/persistent")
APP = modal.App("vicocktail-mohave")
VOLUME = modal.Volume.from_name("vicocktail-mohave", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "libgl1")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "torchaudio==2.7.1",
        "torchcodec==0.5.0",
        "transformers==4.52.4",
        "accelerate==1.7.0",
        "datasets==3.6.0",
        "sentencepiece==0.2.1",
        "six",
        "safetensors",
        "python_speech_features==0.6",
        "numpy",
        "scipy",
        "av==12.0.0",
        "opencv-python-headless==4.10.0.84",
        "scikit-image==0.25.2",
        "jiwer==4.0.0",
        "PyYAML",
    )
    .env(
        {
            "PYTHONPATH": ":".join(
                (
                    str(REMOTE / "references/AVSRCocktail"),
                    str(REMOTE / "src"),
                )
            ),
            "HF_HOME": str(PERSIST / "hf-cache"),
            "HF_HUB_ETAG_TIMEOUT": "600",
            "HF_HUB_DOWNLOAD_TIMEOUT": "600",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(ROOT / "src"), remote_path=str(REMOTE / "src"))
    .add_local_dir(str(ROOT / "configs"), remote_path=str(REMOTE / "configs"))
    .add_local_dir(
        str(ROOT / "references/AVSRCocktail"),
        remote_path=str(REMOTE / "references/AVSRCocktail"),
        ignore=[".git"],
    )
    .add_local_dir(
        str(ROOT / "references/viCocktail"),
        remote_path=str(REMOTE / "references/viCocktail"),
        ignore=[".git"],
    )
)


@APP.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    timeout=24 * 60 * 60,
    volumes={str(PERSIST): VOLUME},
)
def train_job(
    experiment: str,
    resume: bool = False,
    max_steps: int | None = None,
    validation_eval_samples: int | None = None,
    run_group: str = "runs",
    stop_at_step: int | None = None,
    reset_optimizer_on_resume: bool = False,
    reset_data_on_resume: bool = False,
):
    if experiment not in {"E1", "E2", "E3"}:
        raise ValueError("experiment must be E1, E2, or E3")
    if run_group not in {"runs", "smoke", "resume-smoke"}:
        raise ValueError("run_group must be runs or smoke")
    command = [
        sys.executable,
        "-m",
        "vicocktail_mohave.train",
        "--experiment",
        experiment,
        "--run-dir",
        str(PERSIST / run_group),
    ]
    latest = PERSIST / run_group / experiment / "latest.pt"
    resume = resume or (run_group == "runs" and latest.is_file())
    print(f"train_resume={resume} checkpoint={latest if resume else 'none'}", flush=True)
    if resume:
        command.append("--resume")
    if max_steps is not None:
        command.extend(("--max-steps", str(max_steps)))
    if validation_eval_samples is not None:
        command.extend(("--validation-eval-samples", str(validation_eval_samples)))
    if stop_at_step is not None:
        command.extend(("--stop-at-step", str(stop_at_step)))
    if reset_optimizer_on_resume:
        command.append("--reset-optimizer-on-resume")
    if reset_data_on_resume:
        command.append("--reset-data-on-resume")
    try:
        subprocess.run(command, cwd=REMOTE, check=True)
    finally:
        VOLUME.commit()


@APP.function(
    image=image,
    gpu="T4",
    cpu=8,
    timeout=6 * 60 * 60,
    volumes={str(PERSIST): VOLUME},
)
def evaluate_job(
    experiment: str,
    checkpoint: str,
    split: str = "all",
    video_off: bool = False,
    limit: int | None = None,
    show_examples: int = 0,
    diagnose_eos: bool = False,
):
    command = [
        sys.executable,
        "-m",
        "vicocktail_mohave.evaluate",
        "--experiment",
        experiment,
        "--checkpoint",
        checkpoint,
        "--split",
        split,
    ]
    if video_off:
        command.append("--video-off")
    if limit is not None:
        command.extend(("--limit", str(limit)))
    if show_examples:
        command.extend(("--show-examples", str(show_examples)))
    if diagnose_eos:
        command.append("--diagnose-eos")
    subprocess.run(command, cwd=REMOTE, check=True)


@APP.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    timeout=12 * 60 * 60,
    volumes={str(PERSIST): VOLUME},
)
def baseline_job(
    split: str = "all",
    limit: int | None = None,
    show_examples: int = 10,
):
    command = [
        sys.executable,
        "-m",
        "vicocktail_mohave.evaluate",
        "--experiment",
        "E3",
        "--encoder-init-only",
        "--split",
        split,
        "--show-examples",
        str(show_examples),
        "--output-dir",
        str(PERSIST / "baseline/e3_encoder_init"),
    ]
    if limit is not None:
        command.extend(("--limit", str(limit)))
    try:
        subprocess.run(command, cwd=REMOTE, check=True)
    finally:
        VOLUME.commit()


@APP.function(
    image=image,
    gpu="T4",
    cpu=8,
    timeout=3 * 60 * 60,
    volumes={str(PERSIST): VOLUME},
)
def profile_job(
    experiment: str,
    batch_size: int,
    accumulation: int,
    unfreeze_encoder: bool,
    steps: int,
):
    command = [
        sys.executable,
        "-m",
        "vicocktail_mohave.train",
        "--experiment",
        experiment,
        "--run-dir",
        "/tmp/profile",
        "--profile-only",
        "--max-steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--gradient-accumulation-steps",
        str(accumulation),
    ]
    if unfreeze_encoder:
        command.append("--profile-unfreeze-encoder")
    try:
        subprocess.run(command, cwd=REMOTE, check=True)
    finally:
        VOLUME.commit()


@APP.local_entrypoint(name="train")
def train(
    experiment: str,
    gpu: str = "A100-80GB",
    resume: bool = False,
    max_steps: int | None = None,
    stop_at_step: int | None = None,
    reset_optimizer_on_resume: bool = False,
    reset_data_on_resume: bool = False,
):
    train_job.with_options(gpu=gpu).remote(
        experiment, resume, max_steps, None, "runs", stop_at_step,
        reset_optimizer_on_resume, reset_data_on_resume,
    )


@APP.local_entrypoint(name="smoke")
def smoke(experiment: str, gpu: str = "A100-80GB"):
    train_job.with_options(gpu=gpu).remote(experiment, False, 1, 1, "smoke")


@APP.local_entrypoint(name="resume-smoke")
def resume_smoke(experiment: str = "E3", gpu: str = "A100-40GB"):
    if experiment != "E3":
        raise ValueError("resume-smoke is reserved for E3")
    job = train_job.with_options(gpu=gpu)
    job.remote(experiment, False, None, 1, "resume-smoke", 25)
    job.remote(experiment, True, None, 1, "resume-smoke", 50)


@APP.local_entrypoint(name="evaluate")
def evaluate(
    experiment: str,
    checkpoint: str,
    split: str = "all",
    video_off: bool = False,
    gpu: str = "T4",
    limit: int | None = None,
    show_examples: int = 0,
    diagnose_eos: bool = False,
):
    evaluate_job.with_options(gpu=gpu).remote(
        experiment, checkpoint, split, video_off, limit, show_examples, diagnose_eos
    )


@APP.local_entrypoint(name="baseline")
def baseline(
    split: str = "all",
    gpu: str = "A100-80GB",
    limit: int | None = None,
    show_examples: int = 10,
):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if show_examples < 0:
        raise ValueError("show_examples must not be negative")
    baseline_job.with_options(gpu=gpu).remote(split, limit, show_examples)


@APP.local_entrypoint(name="profile")
def profile(
    gpu: str = "T4",
    batch_size: int = 2,
    accumulation: int = 32,
    unfreeze_encoder: bool = False,
    steps: int = 4,
):
    if batch_size < 1 or accumulation < 1 or steps < 1:
        raise ValueError("batch_size, accumulation, and steps must be positive")
    profile_job.with_options(gpu=gpu).remote(
        "E3", batch_size, accumulation, unfreeze_encoder, steps
    )
