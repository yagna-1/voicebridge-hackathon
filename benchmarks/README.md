# Benchmarks

## Generate Final Report

```bash
python benchmarks/benchmark_report.py \
  --baseline-wer 0.72 \
  --baseline-cer 0.55 \
  --finetuned-wer 0.14 \
  --finetuned-cer 0.09 \
  --model-name "gemma-4-e4b personalized" \
  --user-description "Adult with moderate dysarthria" \
  --num-train-samples 720 \
  --num-val-samples 80 \
  --inference-latency-ms 820 \
  --device-name "OnePlus 12"
```

This writes `benchmarks/benchmark_report.json`.

## Android Latency Measurement

Use 10 repeated transcriptions over a fixed sample and log:

- average latency
- p95 latency
- device model

Store summarized values in the final JSON report.
