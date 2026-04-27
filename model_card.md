---
license: apache-2.0
base_model: google/gemma-4-e4b-it
tags:
  - gemma4
  - unsloth
  - speech-recognition
  - dysarthria
  - accessibility
  - lora
  - on-device
language:
  - en
pipeline_tag: automatic-speech-recognition
---

# Gemma 4 E4B - Personalized Speech Assistant

Fine-tuned with Unsloth LoRA on a single-user dysarthric speech dataset for the Gemma 4 Good Hackathon.

## Model Summary

This model adapts Gemma 4 E4B to better transcribe one user's atypical speech patterns for high-utility phone commands.

## Performance

| Metric | Base (zero-shot) | Fine-tuned | Relative improvement |
|---|---:|---:|---:|
| WER | XX.X% | X.X% | XX.X% |
| CER | XX.X% | X.X% | XX.X% |

## Training Configuration

- Base model: `google/gemma-4-e4b-it`
- Method: Unsloth LoRA (`r=16`, `alpha=16`, dropout `0`)
- Quantization during training: 4-bit (QLoRA)
- Epochs: `3`
- Learning rate: `2e-4`
- Optimizer: `adamw_8bit`
- Hardware: Kaggle T4 GPU

## Data

- Domain: guided sentence reading + daily command utterances
- Audio format: 16kHz mono WAV
- Pair format: `{sentence_id}.wav` + `{sentence_id}.txt`
- Augmentation: speed perturbation, pitch shift, mild additive noise

## Deployment

- Runtime target: LiteRT-LM (Android)
- Export target: GGUF `q4_k_m`
- Inference mode: Fully offline

## Intended Use

Assistive mobile control for users with speech impairment where generic ASR underperforms.

## Limitations

- Personalized to a specific speaker; cross-speaker generalization is limited.
- Performance can degrade in high-noise environments.
- Not a medical diagnostic tool.

## Safety and Privacy

- Obtain explicit consent for all recordings.
- Minimize and protect sensitive speech data.
- Prefer on-device inference for privacy preservation.
