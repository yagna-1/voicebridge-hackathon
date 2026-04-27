# VoiceBridge: Personalized Speech Assistance for Dysarthric Users

## The Problem

1 in 100 people globally live with dysarthria, a motor speech disorder that causes mainstream voice assistants to fail.
For many users, essential phone actions like calling family or sending messages are inaccessible through speech.

## Our Solution

VoiceBridge is an offline Android assistant that:

1. Collects short guided recordings from the target user.
2. Fine-tunes Gemma 4 E4B with Unsloth LoRA.
3. Deploys the personalized model on-device.
4. Converts transcribed intent into phone actions.

## Technical Architecture

**Model stack**
- Base model: Gemma 4 E4B
- Training: Unsloth LoRA (QLoRA)
- Runtime: LiteRT-LM (Android)
- Quantization: GGUF `q4_k_m`

**Pipeline**
- Guided data collection (WAV + transcript)
- Train/val split + augmentation
- Baseline WER/CER evaluation
- Fine-tuning
- Post-training WER/CER and latency evaluation

## Results

| Metric | Base model | Fine-tuned model | Improvement |
|---|---:|---:|---:|
| WER | [XX.X]% | [X.X]% | [XX.X]% |
| CER | [XX.X]% | [X.X]% | [XX.X]% |
| Avg on-device latency | [X] ms | [X] ms | N/A |

## Impact

This approach gives users a practical voice interface tuned to their real speech patterns, enabling day-to-day communication and phone interaction without cloud dependence.

## Gemma 4 Capabilities Used

- Native multimodal capability for speech workflows
- On-device deployment support
- Instruction-following for structured intent extraction

## Reproducibility Links

- GitHub: [repository URL]
- Hugging Face Adapter: [adapter URL]
- Hugging Face Quantized Model: [gguf URL]
- Demo Video: [YouTube URL]
- APK: [release URL]
