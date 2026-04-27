#!/usr/bin/env python3
"""Convert browser-recorded webm/m4a files to 16k mono WAV + transcript pairs."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


SUPPORTED_AUDIO_EXT = {".webm", ".m4a", ".mp3", ".ogg", ".wav"}


def convert_with_ffmpeg(input_audio: Path, output_wav: Path, sample_rate: int = 16000) -> None:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_audio),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {input_audio.name}: {result.stderr.strip()}")


def normalize_stem(stem: str) -> str:
    # Input stems are typically sentence_001_20260420T...Z from web demo uploads.
    # We normalize to sentence_001 for training scripts.
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] == "sentence":
        sentence_id = parts[1]
        return f"sentence_{sentence_id}"
    return stem


def prepare(input_dir: Path, output_dir: Path, sample_rate: int) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = 0
    failures = 0

    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXT:
            continue

        normalized = normalize_stem(path.stem)
        output_wav = output_dir / f"{normalized}.wav"
        input_txt = path.with_suffix(".txt")
        output_txt = output_dir / f"{normalized}.txt"

        if not input_txt.exists():
            print(f"[skip] Missing transcript for {path.name}")
            skipped += 1
            continue

        try:
            convert_with_ffmpeg(path, output_wav, sample_rate=sample_rate)
            output_txt.write_text(input_txt.read_text(encoding="utf-8").strip(), encoding="utf-8")
            converted += 1
            print(f"[ok] {path.name} -> {output_wav.name}")
        except Exception as exc:
            failures += 1
            print(f"[fail] {path.name}: {exc}")

    return {"converted": converted, "skipped": skipped, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare browser recordings for training.")
    parser.add_argument(
        "--input-dir",
        default="web_demo/recordings/raw",
        help="Directory containing raw browser audio files and .txt transcripts.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/recordings_prepared",
        help="Directory to place sentence_XXX.wav and sentence_XXX.txt files.",
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    summary = prepare(Path(args.input_dir), Path(args.output_dir), sample_rate=args.sample_rate)
    print("\nSummary:")
    print(f"  converted: {summary['converted']}")
    print(f"  skipped:   {summary['skipped']}")
    print(f"  failures:  {summary['failures']}")
    if summary["failures"] > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
