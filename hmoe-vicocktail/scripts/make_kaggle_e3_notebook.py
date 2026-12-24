"""Build the Kaggle notebook that resumes E3 on T4 x2 from a previous session's output.

The private code dataset holds the source tree as of the 5.000-step handoff. Files changed since
then are embedded here (base64 + SHA-256) and written over that tree, so a run never needs a new
code upload for small trainer/launcher changes.

    python scripts/make_kaggle_e3_notebook.py --stop-step 5052 --mode pilot --profile-eval \
        > /tmp/e3.ipynb
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHED = ("src/vicocktail_mohave/train.py", "src/vicocktail_mohave/data.py", "scripts/kaggle_e3.sh")
CODE_DATASET = "kaggle-e3-step5000-pilot-inputs"
# Kaggle stores symlinks inside the uploaded HF cache as empty files; restore them.
CACHE_LINKS = {
    "hf-cache/models--nguyenvulebinh--avhubert_encoder_large_muavic_en/snapshots/"
    "dca9017359b17f630ff5d339acb12f15c8d1918c/config.json":
        "../../blobs/d4c72fd461a9568e87f4208a646fee3197f344a7",
    "hf-cache/models--nguyenvulebinh--avhubert_encoder_large_muavic_en/snapshots/"
    "dca9017359b17f630ff5d339acb12f15c8d1918c/model.safetensors":
        "../../blobs/7b5ece9ffe39298db170edb09731c86541d7ff78517a343b152b06add69a49dc",
    "hf-cache/hub/datasets--nguyenvulebinh--ViCocktail/snapshots/"
    "cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7/README.md":
        "../../blobs/83995bd150d15421e38eb7e0a233cc78a715dcb3",
}

SETUP = '''import base64, hashlib, json, os, subprocess, sys, time, zlib
from pathlib import Path
from shutil import copyfile, copytree

NOTEBOOK_STARTED = time.time()
SESSION_LIMIT_SECONDS = 12 * 3600
STOP_STEP = {stop_step}
MODE = {mode!r}
PROFILE_EVAL = {profile_eval}

# Checkpoint input: E3/latest.pt from the previous session's output (runs/E3/latest.pt) or from a
# private checkpoint dataset (E3/latest.pt at its root). The code dataset keeps the original
# step-5000 latest.pt at its root, outside any E3/ folder, so it never matches.
candidates = sorted(
    path.parents[1] for path in Path("/kaggle/input").glob("**/E3/latest.pt")
)
print("checkpoint candidates:", candidates)
(CHECKPOINT_INPUT,) = candidates
(dataset_input,) = (
    path.parent for path in Path("/kaggle/input").glob("**/kaggle-e3-code")
    if path.parent.name == {code_dataset!r}
)
gpu_lines = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
print("\\n".join(gpu_lines))
assert len(gpu_lines) == 2 and all("T4" in line for line in gpu_lines), gpu_lines
sums = CHECKPOINT_INPUT / "SHA256SUMS"
if sums.is_file():
    subprocess.run(["sha256sum", "-c", "--ignore-missing", str(sums)], cwd=CHECKPOINT_INPUT, check=True)

scratch = Path("/tmp/vicocktail-kaggle")
scratch.mkdir(exist_ok=True)
project = scratch / "hmoe-vicocktail"
copytree(dataset_input / "kaggle-e3-code" / project.name, project)
PATCHES = {patches}
for relative_path, (encoded, digest) in PATCHES.items():
    data = zlib.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(data).hexdigest() == digest, relative_path
    (project / relative_path).write_bytes(data)
    print("patched", relative_path, digest[:12])

copytree(dataset_input / "runpod-E3-step5000-hf-cache" / "hf-cache", scratch / "hf-cache")
for relative_path, link_target in {cache_links}.items():
    path = scratch / relative_path
    assert not path.exists() or path.stat().st_size == 0, path
    path.unlink(missing_ok=True)
    path.symlink_to(link_target)
    assert path.is_file() and path.stat().st_size > 0, path

subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
uv = [sys.executable, "-m", "uv"]
subprocess.run(uv + ["sync", "--frozen", "--python", "3.12"], cwd=project, check=True)
subprocess.run(uv + ["pip", "install", "--python", ".venv/bin/python", "six"], cwd=project, check=True)
print(f"setup_seconds={{time.time() - NOTEBOOK_STARTED:.0f}}")
'''

TRAIN = '''env = {**os.environ, "HF_HOME": str(scratch / "hf-cache")}
# Leave 45 min of the 12 h session for best.pt copy, checksums, profiling eval and Kaggle's
# output upload (~15 GB).
budget = SESSION_LIMIT_SECONDS - (time.time() - NOTEBOOK_STARTED) - 45 * 60
print(f"trainer_time_budget_seconds={budget:.0f}")

gpu_samples = Path("/tmp/e3-gpu-samples.csv")
train_started = time.time()
with gpu_samples.open("w") as sample_output:
    monitor = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-lms", "1000"],
        stdout=sample_output,
    )
    try:
        subprocess.run(
            ["bash", "scripts/kaggle_e3.sh", str(CHECKPOINT_INPUT), str(STOP_STEP), MODE, f"{budget:.0f}"],
            cwd=project, env=env, check=True,
        )
    finally:
        monitor.terminate()
        monitor.wait()
train_seconds = time.time() - train_started
'''

SUMMARY = '''metrics = Path("/kaggle/working/runs/E3/metrics.jsonl")
rows = [json.loads(line) for line in metrics.read_text().splitlines()]
train_rows = [row for row in rows if "train_loss" in row]
last = train_rows[-1]
# metrics.jsonl of a crashed session runs past its last saved checkpoint: read the step from it.
resume_step = int(subprocess.check_output(
    [str(project / ".venv/bin/python"), "-c",
     "import sys, torch; print(int(torch.load(sys.argv[1], map_location='cpu', mmap=True, "
     "weights_only=False)['step']))", f"{CHECKPOINT_INPUT}/E3/latest.pt"], text=True))
timed = [row for row in train_rows if "time/avg_update_seconds" in row and row["step"] > resume_step]

samples_by_gpu = {0: [], 1: []}
for line in gpu_samples.read_text().splitlines():
    fields = [field.strip() for field in line.split(",")]
    if len(fields) == 3 and all(field.isdigit() for field in fields):
        gpu, memory, utilization = map(int, fields)
        samples_by_gpu[gpu].append((memory, utilization))

eval_profile = {}
if PROFILE_EVAL:
    # Two sizes separate model/checkpoint loading from per-utterance decoding cost.
    eval_env = {**env, "CUDA_VISIBLE_DEVICES": "0",
                "PYTHONPATH": f"{project}/references/AVSRCocktail:{project}/src"}
    for limit in (32, 128):
        started = time.time()
        subprocess.run(
            [str(project / ".venv/bin/python"), "-m", "vicocktail_mohave.evaluate", "--experiment", "E3",
             "--checkpoint", "/kaggle/working/runs/E3/latest.pt", "--split", "validation",
             "--limit", str(limit)],
            cwd=project, env=eval_env, check=True,
        )
        eval_profile[f"wall_seconds_limit_{limit}"] = time.time() - started
    per_sample = (eval_profile["wall_seconds_limit_128"] - eval_profile["wall_seconds_limit_32"]) / 96
    eval_profile["seconds_per_utterance"] = per_sample
    eval_profile["estimated_full_validation_seconds_1024"] = per_sample * 1024

log_rows = [json.loads(line) for line in
            Path("/kaggle/working/runs/E3/train.log").read_text().splitlines() if line.startswith('{"step"')]
usage = subprocess.check_output(["du", "-sb", "/kaggle/working"], text=True).split()[0]
summary = {
    "resume_step": resume_step,
    "final_step": last["step"],
    "updates": last["step"] - resume_step,
    "train_wall_seconds": train_seconds,
    "avg_update_seconds": timed[-1]["time/avg_update_seconds"] if timed else None,
    "avg_data_seconds": timed[-1]["time/avg_data_seconds"] if timed else None,
    "save_seconds": [row["save_seconds"] for row in log_rows if "save_seconds" in row],
    "peak_reserved_mib_by_rank": last.get("peak_reserved_mib_by_rank"),
    "nvidia_smi": [
        {"gpu": gpu,
         "peak_used_mib": max(m for m, _ in s),
         "mean_utilization_pct": sum(u for _, u in s) / len(s),
         "samples": len(s)}
        for gpu, s in samples_by_gpu.items()
    ],
    "eval": eval_profile,
    "working_bytes": int(usage),
    "notebook_seconds": time.time() - NOTEBOOK_STARTED,
}
print(json.dumps(summary, indent=2))
Path("/kaggle/working/e3-session-summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
'''


def build(stop_step: int, mode: str, profile_eval: bool) -> dict:
    patches = {}
    for relative_path in PATCHED:
        data = (ROOT / relative_path).read_bytes()
        patches[relative_path] = (base64.b64encode(zlib.compress(data, 9)).decode(), hashlib.sha256(data).hexdigest())
    setup = SETUP.format(
        stop_step=stop_step, mode=mode, profile_eval=profile_eval, code_dataset=CODE_DATASET,
        patches=json.dumps(patches), cache_links=json.dumps(CACHE_LINKS),
    )

    def cell(kind: str, source: str) -> dict:
        body = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            body.update(execution_count=None, outputs=[])
        return body

    return {
        "cells": [
            cell("markdown", f"# E3 · T4 ×2 → step {stop_step} ({mode})\n\n"
                 "Resume từ output phiên trước (runs/E3/latest.pt). Output phiên này là input cho phiên sau."),
            cell("code", setup),
            cell("code", TRAIN),
            cell("code", SUMMARY),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument("--mode", choices=("pilot", "train"), default="train")
    parser.add_argument("--profile-eval", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.stop_step, args.mode, args.profile_eval)))


if __name__ == "__main__":
    main()
