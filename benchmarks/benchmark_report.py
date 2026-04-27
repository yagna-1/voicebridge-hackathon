#!/usr/bin/env python3
"""Generate benchmark JSON and human-readable summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_benchmark_report(
    baseline_wer: float,
    baseline_cer: float,
    finetuned_wer: float,
    finetuned_cer: float,
    model_name: str,
    user_description: str,
    num_train_samples: int,
    num_val_samples: int,
    inference_latency_ms: float,
    device_name: str,
) -> dict:
    wer_improvement = ((baseline_wer - finetuned_wer) / baseline_wer * 100) if baseline_wer else 0.0
    cer_improvement = ((baseline_cer - finetuned_cer) / baseline_cer * 100) if baseline_cer else 0.0

    report = {
        "model": model_name,
        "user_profile": user_description,
        "training_data": {
            "train_samples": num_train_samples,
            "val_samples": num_val_samples,
        },
        "metrics": {
            "WER_before": round(baseline_wer, 4),
            "WER_after": round(finetuned_wer, 4),
            "WER_relative_improvement": f"{wer_improvement:.1f}%",
            "CER_before": round(baseline_cer, 4),
            "CER_after": round(finetuned_cer, 4),
            "CER_relative_improvement": f"{cer_improvement:.1f}%",
        },
        "deployment": {
            "runtime": "LiteRT-LM",
            "quantization": "Q4_K_M",
            "device": device_name,
            "avg_latency_ms": inference_latency_ms,
            "offline": True,
        },
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark report JSON.")
    parser.add_argument("--baseline-wer", type=float, required=True)
    parser.add_argument("--baseline-cer", type=float, required=True)
    parser.add_argument("--finetuned-wer", type=float, required=True)
    parser.add_argument("--finetuned-cer", type=float, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--user-description", required=True)
    parser.add_argument("--num-train-samples", type=int, required=True)
    parser.add_argument("--num-val-samples", type=int, required=True)
    parser.add_argument("--inference-latency-ms", type=float, required=True)
    parser.add_argument("--device-name", required=True)
    parser.add_argument("--output", default="benchmarks/benchmark_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = generate_benchmark_report(
        baseline_wer=args.baseline_wer,
        baseline_cer=args.baseline_cer,
        finetuned_wer=args.finetuned_wer,
        finetuned_cer=args.finetuned_cer,
        model_name=args.model_name,
        user_description=args.user_description,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        inference_latency_ms=args.inference_latency_ms,
        device_name=args.device_name,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(
        f"WER: {args.baseline_wer * 100:.1f}% -> {args.finetuned_wer * 100:.1f}% "
        f"({report['metrics']['WER_relative_improvement']} relative improvement)"
    )
    print(
        f"CER: {args.baseline_cer * 100:.1f}% -> {args.finetuned_cer * 100:.1f}% "
        f"({report['metrics']['CER_relative_improvement']} relative improvement)"
    )
    print(f"Latency: ~{args.inference_latency_ms:.0f}ms on {args.device_name}")
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
