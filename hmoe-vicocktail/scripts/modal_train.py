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
    modal.Image.debian_slim(python_version="3.10")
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
    gpu="T4",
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
):
    if experiment not in {"E1", "E2", "E3"}:
        raise ValueError("experiment must be E1, E2, or E3")
    if run_group not in {"runs", "smoke"}:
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


@APP.local_entrypoint(name="train")
def train(
    experiment: str,
    gpu: str = "T4",
    resume: bool = False,
    max_steps: int | None = None,
    stop_at_step: int | None = None,
    reset_optimizer_on_resume: bool = False,
):
    train_job.with_options(gpu=gpu).remote(
        experiment, resume, max_steps, None, "runs", stop_at_step, reset_optimizer_on_resume
    )


@APP.local_entrypoint(name="smoke")
def smoke(experiment: str, gpu: str = "A100-80GB"):
    train_job.with_options(gpu=gpu).remote(experiment, False, 1, 1, "smoke")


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
