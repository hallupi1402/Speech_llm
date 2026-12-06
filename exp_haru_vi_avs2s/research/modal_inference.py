"""Run the official Haru-4B inference code on Modal for five audio probes.

Inputs in INPUTS are short, user-provided WAV files. The official Haru package
is installed from its repository; this script only orchestrates its public API.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "haru-4b-vietnamese-baseline"
MODEL_ID = "higurashi-ai/Haru-4B"
HARU_4B_REVISION = "8d6e83bcd3701a76fc27a764965665da1df7da78"
INPUTS = {
    "english_pipeline": "en.wav",
    "vietnamese_codec_reconstruction": "vi_reconstruct.wav",
    "vietnamese_understanding": "vi_understanding.wav",
    "vietnamese_generation": "vi_generation.wav",
    "vietnamese_full_duplex": "vi_full_duplex.wav",
}
SAMPLE_RATE = 24_000
FRAME_SAMPLES = 3_200
REFERENCE_FILE = "voice_reference.wav"
HARU_GIT_REF = os.environ.get("HARU_GIT_REF", "main")
if not re.fullmatch(r"[A-Za-z0-9._/-]+", HARU_GIT_REF):
    raise ValueError("HARU_GIT_REF must be a branch, tag, or commit identifier")

app = modal.App(APP_NAME)
cache = modal.Volume.from_name("haru-4b-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch>=2.6", "numpy>=1.26")
    .run_commands(
        "git clone https://github.com/higurashi-ai/Haru.git /opt/Haru",
        f"git -C /opt/Haru checkout {HARU_GIT_REF}",
    )
    .pip_install("/opt/Haru/haru")
    .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(
    image=image,
    timeout=60 * 60,
    volumes={"/cache": cache},
    memory=32_768,
)
def evaluate(
    audio_files: dict[str, bytes], hf_revision: str | None = None, codec_only: bool = False,
) -> dict[str, bytes]:
    import numpy as np
    import torch
    import transformers
    import huggingface_hub
    from haru.audio import load_audio, save_audio
    from haru.audio import prepare_reference
    from haru.models import load_model
    from haru.prompt import card_templates, render_card
    from haru.session import DuplexConfig, DuplexSession

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on the selected Modal GPU")
    props = torch.cuda.get_device_properties(0)
    bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
    if not bf16:
        raise RuntimeError(
            f"{props.name} does not support the checkpoint's BF16 weights. "
            "Choose a Modal GPU with BF16 support (for example L4 or A10); "
            "the baseline run does not cast or alter checkpoint weights."
        )
    dtype = torch.bfloat16
    print(json.dumps({
        "event": "environment",
        "gpu": props.name,
        "gpu_memory_gib": round(props.total_memory / 2**30, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "bf16_supported": bf16,
        "runtime_dtype": str(dtype),
        "haru_git_commit": subprocess.run(["git", "-C", "/opt/Haru", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "model": MODEL_ID,
        "hf_revision": hf_revision or "default",
    }, ensure_ascii=False), flush=True)
    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout, flush=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("nvidia-smi unavailable", flush=True)

    model = load_model(MODEL_ID, device="cuda", revision=hf_revision)
    templates = card_templates()["templates"]
    card = render_card({
        "persona": "You are a friendly conversational partner. Reply naturally and briefly in Vietnamese when the other person speaks Vietnamese.",
        "name": "Haru", "gender": "female", "other_name": "Bạn",
        "relationship": "A friendly acquaintance.",
        "situation": "A casual spoken conversation. Respond to what you hear.",
    }, templates["en"])
    results: dict[str, bytes] = {}
    manifest: dict[str, object] = {"model": MODEL_ID, "hf_revision": hf_revision or "default", "gpu": props.name, "runtime_dtype": str(dtype), "cases": {}}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if not codec_only:
            reference_path = root / REFERENCE_FILE
            reference_path.write_bytes(audio_files[REFERENCE_FILE])
            reference = prepare_reference(load_audio(reference_path))
            if not len(reference):
                raise ValueError(f"Voice reference is empty: {REFERENCE_FILE}")
            results[REFERENCE_FILE] = reference_path.read_bytes()
        cases = {Path(name).stem: name for name in audio_files} if codec_only else INPUTS
        for case, filename in cases.items():
            if filename not in audio_files:
                raise ValueError(f"Missing input {filename} for {case}")
            case_dir = root / case
            case_dir.mkdir()
            input_path = case_dir / "input.wav"
            input_path.write_bytes(audio_files[filename])
            audio = load_audio(input_path)
            if not len(audio):
                raise ValueError(f"Audio is empty: {filename}")
            count = max(1, (len(audio) + FRAME_SAMPLES - 1) // FRAME_SAMPLES)
            padded = np.pad(audio, (0, count * FRAME_SAMPLES - len(audio))).astype(np.float32)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()

            if codec_only or case == "vietnamese_codec_reconstruction":
                tensor = torch.from_numpy(padded).to("cuda")
                means = model.codec.encode(tensor)
                reconstructed = model.codec.decode(means)[0].float().cpu().numpy()
                out = reconstructed[:len(audio)]
                elapsed = time.perf_counter() - started
                if out.shape != audio.shape or not np.isfinite(out).all() or not np.any(out):
                    raise RuntimeError(f"Invalid codec output for {filename}")
                x = audio.astype(np.float64)
                y = out.astype(np.float64)
                denom = float(np.dot(x, x))
                noise = float(np.dot(x - y, x - y))
                metrics = {
                    "duration_seconds": round(len(audio) / SAMPLE_RATE, 3),
                    "latency_seconds": round(elapsed, 4),
                    "rtf": round(elapsed / (len(audio) / SAMPLE_RATE), 4),
                    "snr_db": round(10 * np.log10(max(denom, 1e-12) / max(noise, 1e-12)), 3),
                    "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "note": "VibeVoice codec encode/decode using latent means; no Haru language-model inference.",
                }
                save_audio(case_dir / "input_24k.wav", audio)
                save_audio(case_dir / "output.wav", out)
                if codec_only:
                    latent = means[0].float().cpu().numpy()
                    if latent.shape != (count, model.config.latent_dim) or not np.isfinite(latent).all():
                        raise RuntimeError(f"Invalid codec latent for {filename}: {latent.shape}")
                    np.save(case_dir / "latent_mean.npy", latent)
                (case_dir / "transcript.txt").write_text("", encoding="utf-8")
            else:
                config = DuplexConfig(
                    max_frames=count + 1,
                    seed=1234,
                    codec_backend="torch",
                    speak_first=(case == "vietnamese_full_duplex"),
                )
                session = DuplexSession(model, system_prompt=card, reference=reference, config=config)
                frames = [session.start()]
                frames.extend(session.step(chunk) for chunk in padded.reshape(-1, FRAME_SAMPLES))
                out = np.concatenate([frame.audio for frame in frames])
                elapsed = time.perf_counter() - started
                text = "".join(frame.text for frame in frames).strip()
                frame_times = [round(frame.seconds, 6) for frame in frames]
                metrics = {
                    "duration_seconds": round(len(audio) / SAMPLE_RATE, 3),
                    "latency_seconds": round(elapsed, 4),
                    "rtf": round(elapsed / (len(audio) / SAMPLE_RATE), 4),
                    "median_step_ms": round(float(np.median(frame_times[1:])) * 1000, 2) if len(frame_times) > 1 else 0,
                    "p95_step_ms": round(float(np.percentile(frame_times[1:], 95)) * 1000, 2),
                    "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "text": text,
                    "frames": len(frames),
                    "user_frames": count,
                    "seed": config.seed,
                    "output_duration_seconds": round(len(out) / SAMPLE_RATE, 3),
                }
                save_audio(case_dir / "output.wav", out)
                (case_dir / "transcript.txt").write_text(text + "\n", encoding="utf-8")
                (case_dir / "frames.jsonl").write_text("".join(json.dumps({"frame": f.index, "token": f.token, "text": f.text}, ensure_ascii=False) + "\n" for f in frames), encoding="utf-8")

            (case_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest["cases"][case] = metrics
            for path in case_dir.iterdir():
                results[f"{case}/{path.name}"] = path.read_bytes()
            print(json.dumps({"event": "case_complete", "case": case, **metrics}, ensure_ascii=False), flush=True)

        results["summary.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    cache.commit()
    return results


QA_SYSTEM_PROMPT = "Haru trò chuyện bằng tiếng Việt."


def qa_text_labels(model, sample):
    import torch

    cfg, device = model.config, model.device
    count = sample["num_frames"]
    start_sample = sample["reply"]["start_sample"]
    start, remainder = divmod(start_sample, cfg.frame_samples)
    reply_ids = model.tokenizer.encode(sample["reply"]["text"], add_special_tokens=False).ids
    # shortcut: place one token per frame from reply onset for this smoke test,
    # use chunk-aligned labels before training on a corpus.
    if remainder or start < 2 or not reply_ids or start + len(reply_ids) > count:
        raise ValueError("Reply text does not fit the pilot frame grid")

    tokens = torch.full((1, count), cfg.pad_token_id, device=device)
    tokens[0, start - 1] = cfg.eop_token_id
    tokens[0, start : start + len(reply_ids)] = torch.tensor(reply_ids, device=device)
    return tokens, slice(start - 1, start + len(reply_ids))


def qa_text_loss(model, sample, latents):
    import torch
    from haru.prompt import system_prompt_ids

    tokens, supervised = qa_text_labels(model, sample)
    prompt = torch.tensor(
        [system_prompt_ids(model.tokenizer, QA_SYSTEM_PROMPT)], device=model.device
    )

    dialogue = model.embed(tokens[:, :-1], latents["reply"][:, :-1], latents["user"][:, :-1])
    inputs = torch.cat((model.embed(prompt), dialogue), dim=1)
    hidden = model.lm(inputs_embeds=inputs, use_cache=False).last_hidden_state
    # A position predicts the following frame, starting with EOP.
    first = prompt.shape[1] + supervised.start - 1
    targets = tokens[:, supervised]
    logits = model.logits(hidden[:, first : first + targets.shape[1]])
    return torch.nn.functional.cross_entropy(logits[0], targets[0])


@app.function(image=image, timeout=600, volumes={"/cache": cache}, memory=32_768)
def text_train_step(sample: dict, tracks: dict[str, bytes]) -> tuple[dict, bytes]:
    import io

    import numpy as np
    import torch
    from haru.models import load_model

    model = load_model(MODEL_ID, device="cuda")
    model.requires_grad_(False)
    bias = model.user_audio_proj.fc2.bias
    bias.requires_grad_(True)
    optimizer = torch.optim.SGD([bias], lr=0.02)
    device = model.device

    cfg = model.config
    count = sample["num_frames"]
    if (sample["sample_rate_hz"], sample["frame_samples"]) != (cfg.sample_rate, cfg.frame_samples):
        raise ValueError("Sample grid does not match Haru checkpoint")
    latents = {}
    for role in ("user", "reply"):
        array = np.load(io.BytesIO(tracks[role]), allow_pickle=False)
        if array.shape != (count, cfg.latent_dim) or not np.isfinite(array).all():
            raise ValueError(f"Invalid {role} latents: {array.shape}")
        latents[role] = torch.from_numpy(array).unsqueeze(0).to(device)

    original = bias.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    before = qa_text_loss(model, sample, latents)
    before.backward()
    grad_norm = float(bias.grad.float().norm())
    if not torch.isfinite(before).item() or not np.isfinite(grad_norm) or grad_norm == 0:
        raise RuntimeError("Expected finite loss and nonzero gradient on the user audio projector")
    optimizer.step()
    with torch.no_grad():
        after = float(qa_text_loss(model, sample, latents))
        changed = int((bias != original).sum())
        if not np.isfinite(after) or not changed:
            raise RuntimeError("The update must change the bias and keep loss finite")
        buffer = io.BytesIO()
        np.save(buffer, bias.float().cpu().numpy())
    metrics = {
        "loss_before": float(before.detach()),
        "loss_after": after,
        "gradient_norm": grad_norm,
        "changed_values": changed,
        "trainable_values": bias.numel(),
        "labels": len(model.tokenizer.encode(sample["reply"]["text"], add_special_tokens=False).ids) + 1,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "gpu": torch.cuda.get_device_name(),
        "parameter": "user_audio_proj.fc2.bias",
    }
    return metrics, buffer.getvalue()


@app.local_entrypoint()
def train_step(sample_dir: str, gpu: str):
    root = Path(sample_dir)
    sample = json.loads((root / "sample.json").read_text(encoding="utf-8"))
    tracks = {role: (root / "encoded" / role / "latent_mean.npy").read_bytes() for role in ("user", "reply")}
    metrics, bias = text_train_step.with_options(gpu=gpu).remote(sample, tracks)
    output = root / "train-step"
    output.mkdir(exist_ok=True)
    (output / "user_audio_proj_fc2_bias.npy").write_bytes(bias)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


@app.function(image=image, timeout=900, volumes={"/cache": cache}, memory=32_768)
def qa_pilot(train: list, heldout: list) -> tuple[dict, dict]:
    import io

    import numpy as np
    import soundfile as sf
    import torch
    from haru.audio import decode_audio
    from haru.models import load_model
    from haru.session import DuplexConfig, DuplexSession

    model = load_model(MODEL_ID, device="cuda")
    model.requires_grad_(False)
    cfg = model.config
    examples = []
    with torch.no_grad():
        for sample, tracks in train:
            audio = np.stack([decode_audio(tracks[role]) for role in ("user", "reply")])
            if audio.shape[1] != sample["num_frames"] * cfg.frame_samples:
                raise ValueError("Training audio does not match its frame grid")
            frames = model.codec.encode(torch.from_numpy(audio).to(model.device))
            examples.append((sample, {"user": frames[:1], "reply": frames[1:]}))

    bias = model.user_audio_proj.fc2.bias
    original = bias.detach().clone()
    metrics = {"gpu": torch.cuda.get_device_name(), "epochs": 4, "heldout": {}}
    artifacts = {}

    @torch.no_grad()
    def replay(label):
        for name, sample, user_wav in heldout:
            audio = decode_audio(user_wav)[:sample["user"]["end_sample"]]
            # Keep stepping with silence while the model has time to answer.
            tail = 5 * cfg.sample_rate
            audio = np.pad(audio, (0, tail + (-(len(audio) + tail) % cfg.frame_samples)))
            session = DuplexSession(model, system_prompt=QA_SYSTEM_PROMPT, config=DuplexConfig(seed=1234))
            frame = session.start()
            output, text = [frame.audio], [frame.text]
            for chunk in audio.reshape(-1, cfg.frame_samples):
                frame = session.step(chunk)
                output.append(frame.audio)
                text.append(frame.text)
            result = "".join(text).strip()
            case = metrics["heldout"].setdefault(name, {
                "question": sample["user"]["text"], "expected_reply": sample["reply"]["text"],
            })
            case[label] = result
            wav = io.BytesIO()
            sf.write(wav, np.concatenate(output), cfg.sample_rate, format="WAV")
            artifacts[f"{name}/{label}.wav"] = wav.getvalue()
            artifacts[f"{name}/{label}.txt"] = (result + "\n").encode("utf-8")

    replay("base")
    bias.requires_grad_(True)
    optimizer = torch.optim.SGD([bias], lr=0.02)

    @torch.no_grad()
    def mean_loss():
        return sum(float(qa_text_loss(model, sample, latents)) for sample, latents in examples) / len(examples)

    torch.cuda.reset_peak_memory_stats()
    metrics["train_loss_before"] = mean_loss()
    metrics["train_loss_by_epoch"] = []
    for _ in range(metrics["epochs"]):
        for sample, latents in examples:
            optimizer.zero_grad(set_to_none=True)
            loss = qa_text_loss(model, sample, latents)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        epoch_loss = mean_loss()
        if not np.isfinite(epoch_loss):
            raise RuntimeError("Non-finite loss after update")
        metrics["train_loss_by_epoch"].append(epoch_loss)
    metrics["changed_values"] = int((bias != original).sum())
    if not metrics["changed_values"]:
        raise RuntimeError("Training did not change the audio projector bias")
    metrics["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    buffer = io.BytesIO()
    np.save(buffer, bias.detach().float().cpu().numpy())
    artifacts["user_audio_proj_fc2_bias.npy"] = buffer.getvalue()
    bias.requires_grad_(False)
    replay("updated")
    return metrics, artifacts


@app.local_entrypoint()
def run_qa_pilot(dataset: str, gpu: str):
    root = Path(dataset)
    train, heldout = [], []
    for directory in sorted((root / "train").iterdir()):
        sample = json.loads((directory / "sample.json").read_text(encoding="utf-8"))
        train.append((sample, {role: (directory / f"{role}.wav").read_bytes() for role in ("user", "reply")}))
    for directory in sorted((root / "heldout").iterdir()):
        sample = json.loads((directory / "sample.json").read_text(encoding="utf-8"))
        heldout.append((directory.name, sample, (directory / "user.wav").read_bytes()))
    if not train or not heldout:
        raise SystemExit("Both train/ and heldout/ need QA samples")
    metrics, artifacts = qa_pilot.with_options(gpu=gpu).remote(train, heldout)
    output = root / "evaluation"
    output.mkdir(exist_ok=True)
    for name, data in artifacts.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


@app.local_entrypoint()
def main(
    input_dir: str = "inputs",
    output_dir: str = "results",
    gpu: str = "",
    hf_revision: str = "",
    codec_wavs: str = "",
):
    source = Path(input_dir)
    if not gpu:
        raise SystemExit("Pass --gpu explicitly (for example T4, L4, or A10)")
    names = codec_wavs.split(",") if codec_wavs else [*INPUTS.values(), REFERENCE_FILE]
    if codec_wavs and (
        any(Path(name).name != name or Path(name).suffix.lower() != ".wav" for name in names)
        or len({Path(name).stem for name in names}) != len(names)
    ):
        raise SystemExit("--codec-wavs expects comma-separated WAV filenames with distinct stems")
    missing = [filename for filename in names if not (source / filename).is_file()]
    if missing:
        raise SystemExit(f"Missing input WAV files in {source}: {', '.join(missing)}")
    files = {name: (source / name).read_bytes() for name in names}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = evaluate.with_options(gpu=gpu).remote(files, hf_revision or None, bool(codec_wavs))
    for name, data in artifacts.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"Saved {len(artifacts)} artifacts to {output.resolve()}")


def cached_haru_checkpoint(*, tokenizer=False):
    from huggingface_hub.constants import HF_HUB_CACHE

    checkpoint = Path(HF_HUB_CACHE) / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / HARU_4B_REVISION
    required = ["config.json", "model.safetensors"]
    if tokenizer:
        required.append("tokenizer.json")
    for name in required:
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(f"Cached Haru checkpoint is missing {checkpoint / name}")
    return checkpoint


def haru_runtime():
    from importlib.metadata import version

    return {
        "haru_commit": subprocess.check_output(
            ["git", "-C", "/opt/Haru", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "packages": {name: version(name) for name in (
            "haru-speech", "huggingface-hub", "torch", "transformers", "numpy", "scipy",
            "soundfile", "safetensors",
        )},
    }


@app.function(
    image=image.add_local_file(Path(__file__).with_name("codec_smoke.py"), "/root/codec_smoke.py"),
    gpu="L4",
    timeout=600,
    cpu=2,
    memory=8192,
    max_containers=1,
    single_use_containers=True,
    volumes={"/cache": cache},
)
def codec_probe(samples):
    from codec_smoke import run_codec_smoke

    checkpoint = cached_haru_checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "codec"
        run_codec_smoke(checkpoint, HARU_4B_REVISION, samples, output, device="cuda")
        (output / "runtime.json").write_text(json.dumps(haru_runtime(), indent=2) + "\n")
        return {path.relative_to(output).as_posix(): path.read_bytes() for path in output.rglob("*") if path.is_file()}


@app.local_entrypoint()
def run_codec(manifest: str, output_dir: str, max_samples: int = 1):
    from research.codec_smoke import read_samples

    if not 1 <= max_samples <= 10:
        raise SystemExit("--max-samples must be between 1 and 10")
    if not re.fullmatch(r"[0-9a-f]{40}", HARU_GIT_REF):
        raise SystemExit("Set HARU_GIT_REF to the full audited Haru commit")
    output = Path(output_dir)
    if output.exists():
        raise SystemExit(f"Output directory already exists: {output}")
    samples = read_samples(Path(manifest), max_samples)
    print(json.dumps({
        "samples": [row["sample_id"] for row, _ in samples],
        "upload_bytes": sum(len(audio) for _, audio in samples),
        "haru_commit": HARU_GIT_REF,
        "checkpoint_revision": HARU_4B_REVISION,
        "gpu": "L4",
        "timeout_seconds": 600,
    }), flush=True)
    artifacts = codec_probe.remote(samples)
    output.mkdir(parents=True, exist_ok=False)
    for name, content in artifacts.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    print(f"Saved {len(artifacts)} artifacts to {output.resolve()}")


@app.function(
    image=image.add_local_file(Path(__file__).with_name("haru_training.py"), "/root/haru_training.py"),
    gpu="L4",
    timeout=600,
    cpu=2,
    memory=32_768,
    max_containers=1,
    single_use_containers=True,
    volumes={"/cache": cache},
)
def b1_text_probe(sample, tracks, fp32_lm=False):
    import hashlib

    import numpy as np
    import torch
    from haru.audio import decode_audio
    from haru.models import load_model
    from haru.prompt import build_prompt
    from haru_training import teacher_forced_hidden, teacher_forcing_parity
    from safetensors.torch import load, save

    seed = 1234
    torch.manual_seed(seed)
    started = time.perf_counter()
    model = load_model(cached_haru_checkpoint(tokenizer=True), device="cuda")
    model.eval().requires_grad_(False)
    cfg = model.config
    if (sample["sample_rate_hz"], sample["frame_samples"]) != (cfg.sample_rate, cfg.frame_samples):
        raise ValueError("Sample grid does not match Haru checkpoint")
    audio = np.stack([decode_audio(tracks[role], cfg.sample_rate) for role in ("user", "reply")])
    count = sample["num_frames"]
    if audio.shape != (2, count * cfg.frame_samples) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid training audio shape or values: {audio.shape}")
    with torch.no_grad():
        raw = model.codec.encode(torch.from_numpy(audio).to(model.device))
        if raw.shape != (2, count, cfg.latent_dim) or not torch.isfinite(raw).all():
            raise ValueError(f"Invalid training latents: {raw.shape}")
        prompt = build_prompt(cfg, model.codec, model.tokenizer, QA_SYSTEM_PROMPT)
        if fp32_lm:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            model.lm.float()
            model.model_audio_proj.float()
            model.user_audio_proj.float()
            if model.lm_head is not None:
                model.lm_head.float()
        prompt_embeddings = model.embed(
            prompt.tokens[None], prompt.model_latents[None], prompt.user_latents[None],
            prompt.model_mask[None], prompt.user_mask[None],
        )
        tokens, supervised = qa_text_labels(model, sample)
        present = torch.ones_like(tokens, dtype=torch.bool)
    inputs = (prompt_embeddings, tokens, raw[1:], raw[:1], present, present)
    metrics = {
        **haru_runtime(),
        "model": MODEL_ID,
        "hf_revision": HARU_4B_REVISION,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        "dtype": str(model.dtype),
        "codec_dtype": str(model.codec.dtype),
        "precision_control": "fp32_without_tf32" if fp32_lm else "checkpoint_dtype",
        "frames": count,
        "prompt_frames": prompt.length,
        "supervised_labels": supervised.stop - supervised.start,
        "sample_sha256": {
            "metadata": hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest(),
            **{role: hashlib.sha256(data).hexdigest() for role, data in tracks.items()},
        },
        "label_policy": "synthetic QA reply tokens from known onset, preceded by EOP",
        "optimizer_steps": 0,
    }
    torch.cuda.reset_peak_memory_stats()
    metrics["parity"] = teacher_forcing_parity(model, *inputs, supervised)
    print(json.dumps({"event": "b1_parity", **metrics["parity"]}), flush=True)
    if not metrics["parity"]["passed"]:
        metrics["elapsed_seconds"] = time.perf_counter() - started
        metrics["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        return metrics, None

    projector = model.user_audio_proj.requires_grad_(True)
    parameters = list(projector.parameters())
    lr = 0.005
    optimizer = torch.optim.SGD(parameters, lr=lr)
    original = {name: value.detach().clone() for name, value in projector.state_dict().items()}

    def loss():
        logits = model.logits(teacher_forced_hidden(model, *inputs)[:, supervised])
        return torch.nn.functional.cross_entropy(logits[0], tokens[0, supervised])

    before = loss()
    if not torch.isfinite(before):
        raise RuntimeError("Non-finite Text CE before optimizer step")
    before.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not float(grad_norm):
        raise RuntimeError("User audio projector received zero gradient")
    optimizer.step()
    with torch.no_grad():
        after = loss()
        state = projector.state_dict()
        changed = sum(int((value != original[name]).sum()) for name, value in state.items())
        if not torch.isfinite(after) or not changed:
            raise RuntimeError("Expected a finite loss and changed projection weights after SGD")
        weights = save({name: value.cpu().contiguous() for name, value in state.items()})
        projector.load_state_dict(original, strict=True)
        projector.load_state_dict(load(weights), strict=True)
        reloaded = loss()
        torch.testing.assert_close(reloaded, after)
    metrics.update(
        optimizer_steps=1, learning_rate=lr, grad_norm_before_clip=float(grad_norm),
        loss_before=float(before.detach()), loss_after=float(after),
        loss_after_reload=float(reloaded), changed_values=changed,
        trainable_values=sum(param.numel() for param in parameters),
        trainable_names=[f"user_audio_proj.{name}" for name, _ in projector.named_parameters()],
        elapsed_seconds=time.perf_counter() - started,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    return metrics, weights


@app.local_entrypoint()
def run_b1_text_step(sample_dir: str, output_dir: str, fp32_lm: bool = False):
    if not re.fullmatch(r"[0-9a-f]{40}", HARU_GIT_REF):
        raise SystemExit("Set HARU_GIT_REF to the full audited Haru commit")
    source, output = Path(sample_dir), Path(output_dir)
    if output.exists():
        raise SystemExit(f"Output directory already exists: {output}")
    sample = json.loads((source / "sample.json").read_text(encoding="utf-8"))
    tracks = {role: (source / f"{role}.wav").read_bytes() for role in ("user", "reply")}
    print(json.dumps({
        "sample": str(source), "upload_audio_bytes": sum(map(len, tracks.values())),
        "gpu": "L4", "timeout_seconds": 600, "max_optimizer_steps": 1,
        "fp32_lm": fp32_lm,
    }), flush=True)
    metrics, weights = b1_text_probe.remote(sample, tracks, fp32_lm)
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    if weights is not None:
        (output / "user_audio_proj.safetensors").write_bytes(weights)
    print(json.dumps(metrics, indent=2))
    if not metrics["parity"]["passed"]:
        raise SystemExit("B1 parity failed. Metrics saved. Optimizer was not run.")
