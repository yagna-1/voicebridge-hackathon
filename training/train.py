#!/usr/bin/env python3
"""
End-to-end fine-tuning pipeline for personalized speech assistant.

Expected dataset layout:
  dataset_dir/
    sentence_001.wav
    sentence_001.txt
    sentence_002.wav
    sentence_002.txt
    ...
"""

from __future__ import annotations

import argparse
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Dataset
from jiwer import cer, wer


@dataclass
class TrainConfig:
    data_dir: str
    output_dir: str
    model_name: str = "unsloth/gemma-4-e4b-it"
    sample_rate: int = 16000
    val_ratio: float = 0.1
    random_seed: int = 42
    augment: bool = True
    baseline_samples: int = 20
    max_seq_length: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 16
    epochs: int = 3
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_new_tokens_eval: int = 128
    export_gguf: bool = True
    gguf_quant: str = "q4_k_m"


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 for personalized speech.")
    parser.add_argument("--data-dir", required=True, help="Directory with WAV/TXT pairs.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for checkpoints and exports.")
    parser.add_argument("--model-name", default="unsloth/gemma-4-e4b-it")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true", help="Disable audio augmentation.")
    parser.add_argument("--baseline-samples", type=int, default=20)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens-eval", type=int, default=128)
    parser.add_argument("--no-gguf-export", action="store_true")
    parser.add_argument("--gguf-quant", default="q4_k_m")
    args = parser.parse_args()

    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        sample_rate=args.sample_rate,
        val_ratio=args.val_ratio,
        random_seed=args.random_seed,
        augment=not args.no_augment,
        baseline_samples=args.baseline_samples,
        max_seq_length=args.max_seq_length,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_new_tokens_eval=args.max_new_tokens_eval,
        export_gguf=not args.no_gguf_export,
        gguf_quant=args.gguf_quant,
    )


def load_audio_dataset(data_dir: Path, sample_rate: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    wav_files = sorted(data_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in {data_dir}")

    for wav_path in wav_files:
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            print(f"[warn] Missing transcript for {wav_path.name}; skipping")
            continue

        audio, _ = librosa.load(str(wav_path), sr=sample_rate, mono=True)
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = audio / peak

        transcript = txt_path.read_text(encoding="utf-8").strip()
        if not transcript:
            print(f"[warn] Empty transcript for {txt_path.name}; skipping")
            continue

        examples.append(
            {
                "audio": audio.astype(np.float32),
                "sample_rate": sample_rate,
                "transcript": transcript,
                "filename": wav_path.name,
            }
        )

    if not examples:
        raise RuntimeError("No valid audio/transcript pairs found.")

    return examples


def augment_audio(audio: np.ndarray, sr: int) -> list[np.ndarray]:
    augmented: list[np.ndarray] = []

    for speed in [0.9, 0.95, 1.0, 1.05, 1.1]:
        stretched = librosa.effects.time_stretch(audio, rate=speed)
        augmented.append(stretched.astype(np.float32))

    for steps in [-1, 1]:
        shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)
        augmented.append(shifted.astype(np.float32))

    noise = (audio + 0.004 * np.random.randn(len(audio))).astype(np.float32)
    augmented.append(noise)
    return augmented


def prepare_dataset(raw_examples: list[dict[str, Any]], augment: bool) -> list[tuple[np.ndarray, str]]:
    dataset: list[tuple[np.ndarray, str]] = []
    for item in raw_examples:
        audio = item["audio"]
        transcript = item["transcript"]
        dataset.append((audio, transcript))
        if augment:
            for aug in augment_audio(audio, item["sample_rate"]):
                dataset.append((aug, transcript))
    return dataset


def split_dataset(
    full_dataset: list[tuple[np.ndarray, str]], val_ratio: float, random_seed: int
) -> tuple[list[tuple[np.ndarray, str]], list[tuple[np.ndarray, str]]]:
    shuffled = full_dataset[:]
    random.Random(random_seed).shuffle(shuffled)
    split_idx = int(len(shuffled) * (1.0 - val_ratio))
    split_idx = max(1, min(split_idx, len(shuffled) - 1))
    return shuffled[:split_idx], shuffled[split_idx:]


def to_chat_messages(audio: np.ndarray, transcript: str, include_answer: bool) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio},
                {"type": "text", "text": "Transcribe this audio exactly as spoken."},
            ],
        }
    ]
    if include_answer:
        messages.append({"role": "assistant", "content": transcript})
    return messages


def build_hf_train_dataset(train_data: list[tuple[np.ndarray, str]]) -> Dataset:
    payload = [{"messages": to_chat_messages(a, t, include_answer=True)} for a, t in train_data]
    return Dataset.from_list(payload)


def compute_wer_baseline(
    model: Any,
    tokenizer: Any,
    val_data: list[tuple[np.ndarray, str]],
    max_samples: int,
    max_new_tokens: int,
) -> tuple[float, float, list[str], list[str]]:
    from unsloth import FastModel
    import torch

    FastModel.for_inference(model)
    hypotheses: list[str] = []
    references: list[str] = []

    capped = val_data[: min(max_samples, len(val_data))]
    for audio, transcript in capped:
        messages = to_chat_messages(audio, transcript, include_answer=False)
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=False,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        hypotheses.append(generated.lower())
        references.append(transcript.lower())

    return wer(references, hypotheses), cer(references, hypotheses), hypotheses, references


def run(config: TrainConfig) -> dict[str, Any]:
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    raw_data = load_audio_dataset(Path(config.data_dir), sample_rate=config.sample_rate)
    print(f"Loaded {len(raw_data)} base samples")

    full_dataset = prepare_dataset(raw_data, augment=config.augment)
    print(f"Prepared {len(full_dataset)} training examples (after augmentation)")
    train_data, val_data = split_dataset(full_dataset, config.val_ratio, config.random_seed)
    print(f"Train size: {len(train_data)} | Val size: {len(val_data)}")

    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel, is_bfloat16_supported

    print(f"Loading model: {config.model_name}")
    model, tokenizer = FastModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        load_in_4bit=True,
        load_in_16bit=False,
    )

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0,
        bias="none",
        random_state=config.random_seed,
        use_rslora=False,
        loftq_config=None,
    )

    print("Running baseline evaluation...")
    baseline_wer, baseline_cer, _, _ = compute_wer_baseline(
        model=model,
        tokenizer=tokenizer,
        val_data=val_data,
        max_samples=config.baseline_samples,
        max_new_tokens=config.max_new_tokens_eval,
    )
    print(f"Baseline WER: {baseline_wer:.4f} | CER: {baseline_cer:.4f}")

    hf_train_dataset = build_hf_train_dataset(train_data)
    print(f"HF train rows: {len(hf_train_dataset)}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=hf_train_dataset,
        args=SFTConfig(
            per_device_train_batch_size=config.per_device_train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=10,
            num_train_epochs=config.epochs,
            learning_rate=config.learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=config.random_seed,
            output_dir=str(out_dir / "checkpoints"),
            save_strategy="epoch",
            report_to="none",
            use_gradient_checkpointing="unsloth",
            dataloader_num_workers=0,
            max_seq_length=config.max_seq_length,
            packing=False,
        ),
    )

    print("Starting fine-tuning...")
    stats = trainer.train()
    print(f"Train runtime: {stats.metrics.get('train_runtime', 0):.2f}s")

    print("Evaluating fine-tuned model...")
    finetuned_wer, finetuned_cer, _, _ = compute_wer_baseline(
        model=model,
        tokenizer=tokenizer,
        val_data=val_data,
        max_samples=config.baseline_samples,
        max_new_tokens=config.max_new_tokens_eval,
    )
    print(f"Fine-tuned WER: {finetuned_wer:.4f} | CER: {finetuned_cer:.4f}")

    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved adapter to {adapter_dir}")

    gguf_dir: str | None = None
    if config.export_gguf:
        gguf_path = out_dir / "gguf"
        model.save_pretrained_gguf(
            str(gguf_path),
            tokenizer,
            quantization_method=config.gguf_quant,
        )
        gguf_dir = str(gguf_path)
        print(f"Saved GGUF to {gguf_path}")

    report = {
        "model_name": config.model_name,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "baseline_wer": baseline_wer,
        "baseline_cer": baseline_cer,
        "finetuned_wer": finetuned_wer,
        "finetuned_cer": finetuned_cer,
        "wer_relative_improvement_percent": (
            (baseline_wer - finetuned_wer) / baseline_wer * 100 if baseline_wer > 0 else 0.0
        ),
        "cer_relative_improvement_percent": (
            (baseline_cer - finetuned_cer) / baseline_cer * 100 if baseline_cer > 0 else 0.0
        ),
        "adapter_dir": str(adapter_dir),
        "gguf_dir": gguf_dir,
    }

    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved training report to {report_path}")
    return report


def main() -> None:
    config = parse_args()
    run(config)


if __name__ == "__main__":
    main()
