"""Put two mono PCM16 WAV clips on Haru's shared 24 kHz timeline."""

import argparse
import json
import wave
from pathlib import Path

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 3_200


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"{path} must be mono PCM16 WAV at 24 kHz")
        pcm = wav.readframes(wav.getnframes())
    if not any(pcm):
        raise ValueError(f"{path} has no audio signal")
    return pcm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", type=Path)
    parser.add_argument("answer", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--question-text", required=True)
    parser.add_argument("--answer-text", required=True)
    args = parser.parse_args()
    question, answer = read_pcm(args.question), read_pcm(args.answer)
    question_samples, answer_samples = len(question) // 2, len(answer) // 2
    # Place the reply on a frame boundary after about half a second of silence.
    reply_frame = (question_samples + SAMPLE_RATE // 2 + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    reply_start = reply_frame * FRAME_SAMPLES
    num_frames = (reply_start + answer_samples + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    track_bytes = num_frames * FRAME_SAMPLES * 2

    args.output_dir.mkdir(parents=True, exist_ok=False)
    tracks = {"user": question, "reply": bytes(reply_start * 2) + answer}
    for role, pcm in tracks.items():
        with wave.open(str(args.output_dir / f"{role}.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm.ljust(track_bytes, b"\0"))

    manifest = {
        "sample_rate_hz": SAMPLE_RATE,
        "frame_samples": FRAME_SAMPLES,
        "num_frames": num_frames,
        "user": {"wav": "user.wav", "text": args.question_text, "start_sample": 0, "end_sample": question_samples},
        "reply": {
            "wav": "reply.wav", "text": args.answer_text,
            "start_sample": reply_start, "end_sample": reply_start + answer_samples,
        },
    }
    (args.output_dir / "sample.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
