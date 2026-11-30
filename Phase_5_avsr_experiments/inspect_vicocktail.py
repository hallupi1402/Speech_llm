import argparse
import re
import shutil
import subprocess
from pathlib import Path

from datasets import load_dataset


def decode(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


def video_bytes(value):
    path = None
    if isinstance(value, dict):
        path = value.get("path")
        value = value.get("bytes")

    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value), Path(path).suffix if path else ".mp4"

    if path and Path(path).is_file():
        path = Path(path)
        return path.read_bytes(), path.suffix or ".mp4"

    if isinstance(value, str) and Path(value).is_file():
        path = Path(value)
        return path.read_bytes(), path.suffix or ".mp4"

    return None, ".mp4"


def print_media_info(path):
    if not shutil.which("ffprobe"):
        print("  ffprobe chưa có; bỏ qua metadata audio/video.")
        return

    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,"
            "r_frame_rate,avg_frame_rate,sample_rate,channels,channel_layout",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        print("  ffprobe không đọc được file:", result.stderr.strip())
    else:
        print("  media metadata:", result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(
        description="Stream a few Hugging Face AVSR samples for inspection."
    )
    parser.add_argument("--dataset", required=True, help="Hugging Face ID, e.g. org/name")
    parser.add_argument("--split", default="train")
    parser.add_argument("--config", help="Dataset config name, if required")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/vicocktail-samples"))
    args = parser.parse_args()

    if args.num_samples < 1:
        parser.error("--num-samples phải lớn hơn 0")

    dataset = load_dataset(
        args.dataset,
        args.config,
        split=args.split,
        streaming=True,
    )
    print("Features:", dataset.features)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(dataset.take(args.num_samples)):
        print(f"\n--- sample {index + 1} ---")
        print("Fields:", list(row))
        print("Types:", {key: type(value).__name__ for key, value in row.items()})
        print("sample_id:", decode(row.get("sample_id")))
        print("length:", row.get("length"))
        print("transcript:", decode(row.get("label")))

        content, suffix = video_bytes(row.get("video"))
        if content is None:
            print("Video chưa ở dạng bytes/path có thể lưu:", repr(row.get("video"))[:300])
            continue

        sample_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(decode(row.get("sample_id", index))))
        path = args.output_dir / f"{index + 1}_{sample_id}{suffix}"
        path.write_bytes(content)
        print("Video saved:", path)
        print_media_info(path)


if __name__ == "__main__":
    main()
