"""Create a bounded codec smoke manifest from the extracted VIVOS test split."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import unicodedata
import wave


def iter_records(test_dir, relative_to):
    speakers = defaultdict(list)
    for line in (test_dir / "prompts.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        sample_id, transcript = line.split(maxsplit=1)
        speaker_id, separator, utterance = sample_id.partition("_")
        if not separator or not speaker_id.isalnum() or not utterance.isalnum():
            raise ValueError(f"Unexpected VIVOS utterance ID: {sample_id}")
        speakers[speaker_id].append((sample_id, transcript))
    ordered = sorted(
        (index, speaker, sample, transcript)
        for speaker, samples in speakers.items()
        for index, (sample, transcript) in enumerate(sorted(samples))
    )
    for _, speaker, sample, transcript in ordered:
        audio = test_dir / "waves" / speaker / f"{sample}.wav"
        with wave.open(str(audio)) as wav:
            rate = wav.getframerate()
            duration = wav.getnframes() / rate
        yield {
            "sample_id": sample, "source": "VIVOS", "revision": "10.5281/zenodo.7068130",
            "split": "test", "speaker_id": speaker, "duration_s": duration,
            "audio_path": os.path.relpath(audio, relative_to), "sample_rate": rate,
            "transcript": unicodedata.normalize("NFC", transcript.strip()),
            "license": "CC-BY-NC-SA-4.0", "alignment_provenance": "VIVOS utterance transcript",
        }


def main():
    from itertools import islice

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vivos-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=10)
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples must be positive")
    rows = list(islice(iter_records(args.vivos_dir / "test", args.output.parent), args.max_samples))
    if not rows:
        parser.error("VIVOS test prompts are empty")
    with args.output.open("x", encoding="utf-8") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(rows)} samples written to {args.output}")


if __name__ == "__main__":
    main()
