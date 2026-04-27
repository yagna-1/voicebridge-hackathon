#!/usr/bin/env python3
"""Validate WAV/TXT recording pairs for fine-tuning readiness."""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf


def validate(dataset_dir: Path, expected_sr: int = 16000) -> int:
    wav_files = sorted(dataset_dir.glob("*.wav"))
    if not wav_files:
        print("No WAV files found.")
        return 1

    failures = 0
    for wav in wav_files:
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            print(f"[fail] Missing transcript: {txt.name}")
            failures += 1
            continue

        try:
            info = sf.info(str(wav))
        except Exception as exc:
            print(f"[fail] Could not read {wav.name}: {exc}")
            failures += 1
            continue

        if info.samplerate != expected_sr:
            print(f"[fail] {wav.name}: sample rate {info.samplerate} != {expected_sr}")
            failures += 1
        if info.channels != 1:
            print(f"[fail] {wav.name}: channels {info.channels} != 1")
            failures += 1
        if info.frames <= 0:
            print(f"[fail] {wav.name}: empty audio")
            failures += 1

        transcript = txt.read_text(encoding="utf-8").strip()
        if not transcript:
            print(f"[fail] {txt.name}: empty transcript")
            failures += 1

    passed = len(wav_files) - failures
    print(f"\nChecked {len(wav_files)} WAV files")
    print(f"Passed checks: {max(passed, 0)}")
    print(f"Failures: {failures}")
    return 0 if failures == 0 else 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate recording dataset.")
    parser.add_argument("--dataset-dir", required=True, help="Directory with WAV/TXT pairs")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    raise SystemExit(validate(Path(args.dataset_dir), args.sample_rate))


if __name__ == "__main__":
    main()
