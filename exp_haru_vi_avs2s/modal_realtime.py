"""Expose Haru's official browser demo on a selected Modal GPU."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import modal

GPU = os.environ.get("HARU_GPU", "")
HARU_GIT_REF = os.environ.get("HARU_GIT_REF", "main")
HARU_MODEL_REVISION = os.environ.get("HARU_MODEL_REVISION", "")
if not GPU:
    raise ValueError("Set HARU_GPU explicitly, for example HARU_GPU=L4")
if not re.fullmatch(r"[A-Za-z0-9._:-]+", GPU):
    raise ValueError("HARU_GPU must be a Modal GPU type, for example L4, A10, or A100")
if not re.fullmatch(r"[A-Za-z0-9._/-]+", HARU_GIT_REF):
    raise ValueError("HARU_GIT_REF must be a branch, tag, or commit identifier")

app = modal.App("haru-4b-vietnamese-realtime")
cache = modal.Volume.from_name("haru-4b-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch>=2.6")
    .run_commands(
        "git clone https://github.com/higurashi-ai/Haru.git /opt/Haru",
        f"git -C /opt/Haru checkout {HARU_GIT_REF}",
        # Modal's WebSocket proxy does not support permessage-deflate.
        "sed -i 's/WebSocketResponse(receive_timeout=CLIENT_SILENCE_SECONDS)/WebSocketResponse(receive_timeout=CLIENT_SILENCE_SECONDS, compress=False)/' /opt/Haru/haru/haru/server.py",
    )
    .pip_install("/opt/Haru/haru")
    .env({
        "HARU_GPU": GPU,
        "HARU_GIT_REF": HARU_GIT_REF,
        "HARU_MODEL_REVISION": HARU_MODEL_REVISION,
        "HF_HOME": "/cache/huggingface",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60,
    volumes={"/cache": cache},
    memory=32_768,
)
@modal.concurrent(max_inputs=20)
@modal.web_server(8998, startup_timeout=60 * 20)
def haru_demo():
    import json
    import torch
    from huggingface_hub import snapshot_download

    props = torch.cuda.get_device_properties(0)
    bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
    print(json.dumps({
        "event": "realtime_server_start",
        "gpu": props.name,
        "gpu_memory_gib": round(props.total_memory / 2**30, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "bf16_supported": bf16,
        "torch": torch.__version__,
        "haru_git_ref": HARU_GIT_REF,
        "model_revision": HARU_MODEL_REVISION or "default",
    }), flush=True)
    if not bf16:
        raise RuntimeError(
            f"{props.name} cannot run the original BF16 checkpoint without casting weights. "
            "Select a BF16-capable GPU such as L4 or A10."
        )

    checkpoint = snapshot_download(
        "higurashi-ai/Haru-4B",
        revision=HARU_MODEL_REVISION or None,
        allow_patterns=["config.json", "model.safetensors", "model.safetensors.index.json", "model-*.safetensors", "tokenizer.json"],
    )
    cache.commit()

    env = os.environ.copy()
    env["HF_HOME"] = "/cache/huggingface"
    subprocess.Popen(
        [
            sys.executable, "-m", "haru.server",
            "--model", checkpoint,
            "--host", "0.0.0.0",
            "--port", "8998",
            "--network-profile", "internet",
            "--webrtc", "off",
            "--warmup-frames", "16",
        ],
        cwd="/opt/Haru/haru",
        env=env,
    )
