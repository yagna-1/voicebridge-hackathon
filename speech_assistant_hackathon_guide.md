# End-to-End Implementation Guide
# Project: Personalized Speech Impairment Assistant
# Gemma 4 Good Hackathon — 3-Member Team

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Team Structure & Responsibilities](#2-team-structure--responsibilities)
3. [Tech Stack & Architecture](#3-tech-stack--architecture)
4. [Week-by-Week Timeline](#4-week-by-week-timeline)
5. [Environment Setup](#5-environment-setup)
6. [Stage 1: Data Collection App](#6-stage-1-data-collection-app)
7. [Stage 2: Fine-Tuning Pipeline](#7-stage-2-fine-tuning-pipeline)
8. [Stage 3: Android App (LiteRT Inference)](#8-stage-3-android-app-litert-inference)
9. [Stage 4: Evaluation & Benchmarks](#9-stage-4-evaluation--benchmarks)
10. [Submission Artifacts](#10-submission-artifacts)
11. [Video Production Guide](#11-video-production-guide)
12. [Kaggle Writeup Template](#12-kaggle-writeup-template)
13. [Troubleshooting Reference](#13-troubleshooting-reference)
14. [Prize Strategy](#14-prize-strategy)

---

## 1. Project Overview

### What You're Building

A fully offline Android app that listens to a user with dysarthria (or other speech impairment),
transcribes their speech using a Gemma 4 E4B model fine-tuned specifically on *their voice*, and
lets them control their phone via voice commands — all without internet.

### Why It Wins

| Criterion | Score Potential | Why |
|---|---|---|
| Impact & Vision (40 pts) | 38–40/40 | 1-in-100 people globally have dysarthria. All mainstream ASR fails them. You fix it. |
| Video Pitch (30 pts) | 27–30/30 | Before/After with a real user. Judges will feel it. |
| Technical Depth (30 pts) | 26–30/30 | WER benchmarks, published weights, on-device latency, Unsloth pipeline |

**Prize exposure:**
- Unsloth Special Prize: $10,000
- Digital Equity & Inclusivity Track: $10,000
- Main Track (Top 3): $15,000–$50,000
- **Total ceiling: $70,000**

### The Core Insight

Mainstream ASR (Siri, Google STT, Whisper) is trained on neurotypical speech.
Dysarthric speech has irregular prosody, slurred phonemes, inconsistent rhythm.
A model fine-tuned on ONE person's specific patterns beats any generic model for that person.
WER drops from 60–80% → 10–20% after personalization. That delta is your entire story.

---

## 2. Team Structure & Responsibilities

### Person A — ML Engineer (Fine-Tuning Lead)
- Sets up Kaggle/Colab environment
- Runs the Unsloth fine-tuning pipeline
- Evaluates WER benchmarks (before/after)
- Publishes adapter weights to HuggingFace
- Writes the technical section of the Kaggle writeup

### Person B — Android Developer (App Lead)
- Builds the data collection Android app (Week 1–2)
- Integrates LiteRT-LM into the main app (Week 2–3)
- Builds the voice→text→action pipeline
- Handles on-device model loading and inference
- Records latency benchmarks on real device

### Person C — Product / Video Lead
- Finds a real user with speech impairment (Week 1, critical path)
- Manages recording sessions
- Produces the 3-minute submission video
- Writes the impact section of the writeup
- Manages the GitHub repo (README, demo GIF, screenshots)

---

## 3. Tech Stack & Architecture

```
USER VOICE (dysarthric speech)
        │
        ▼
┌───────────────────────────────┐
│   Android App (Kotlin)        │
│   - Audio capture (16kHz PCM) │
│   - LiteRT-LM runtime         │
│   - On-device Gemma 4 E4B     │  ← fine-tuned adapter loaded
│   - Action dispatcher         │
└───────────────────────────────┘
        │
        ▼
TRANSCRIBED TEXT → Phone Actions
(send message, read screen, set alarm, etc.)
```

### Model Stack

| Component | Tool | Notes |
|---|---|---|
| Base model | Gemma 4 E4B (instruction-tuned) | Audio-capable, 10GB VRAM to fine-tune |
| Fine-tuning | Unsloth + LoRA | Free Kaggle T4 GPU is enough for E4B |
| On-device runtime | LiteRT-LM | E4B runs under 3GB RAM on flagship Android |
| Export format | GGUF Q4_K_M | Via Unsloth → llama.cpp-compatible |
| Android integration | ML Kit GenAI Prompt API or LiteRT-LM SDK | Both paths documented below |

### Data Flow (Detailed)

```
Week 1:
  User records 195 sentences → WAV files (16kHz mono)
  Script runs augmentation (speed/pitch perturbation)
  Output: ~500–800 audio-text pairs

Week 2:
  Unsloth fine-tunes Gemma 4 E4B on (audio, transcript) pairs
  LoRA adapter saved: ~200MB
  WER measured on held-out 20 sentences

Week 3:
  Adapter exported to GGUF via Unsloth
  Android app loads GGUF via LiteRT-LM
  End-to-end test: speak → transcribe → action

Week 4:
  Video recorded with real user
  Benchmarks published to HuggingFace
  Submission packaged
```

---

## 4. Week-by-Week Timeline

### Week 1 (Apr 18–25): Data + Setup

| Day | Person A | Person B | Person C |
|---|---|---|---|
| 1 | Set up Kaggle env, verify Unsloth+Gemma4 notebook runs | Set up Android project, confirm LiteRT-LM SDK integrates | Contact disability organizations / NGOs in city |
| 2–3 | Run baseline WER test (Gemma 4 E4B zero-shot on TORGO) | Build data collection Android app (record + label sentences) | Finalize user, do first recording session |
| 4–5 | Download + preprocess TORGO/UA-Speech datasets | Test app on device, confirm 16kHz WAV files export correctly | Second recording session, complete 195 sentences |
| 6–7 | Run augmentation pipeline | Review audio quality, trim bad recordings | Organize recordings into train/val split |

**Week 1 Exit Criteria:**
- [ ] Unsloth notebook runs Gemma 4 E4B without OOM on Kaggle T4
- [ ] ~200 clean audio-transcript pairs from real user
- [ ] Baseline WER on user's speech = measured and recorded
- [ ] Android data collection app working

---

### Week 2 (Apr 25 – May 2): Fine-Tuning + Core App

| Day | Person A | Person B | Person C |
|---|---|---|---|
| 1–2 | First fine-tuning run (E4B LoRA, 3 epochs) | Android app: integrate LiteRT-LM, load E4B model locally | Review first transcription results with user |
| 3–4 | Evaluate WER, iterate hyperparameters | Voice capture → LiteRT inference pipeline | Script first draft of video narrative |
| 5–7 | Best adapter exported to GGUF | End-to-end: speak → transcribe on device | Draft GitHub README |

**Week 2 Exit Criteria:**
- [ ] Fine-tuned adapter showing meaningful WER improvement
- [ ] Android app transcribing voice to text on-device
- [ ] First full end-to-end demo (even if rough)

---

### Week 3 (May 2–9): Polish + Actions + Multimodal

| Day | Person A | Person B | Person C |
|---|---|---|---|
| 1–2 | Final fine-tune run, lock adapter weights | Add action dispatcher (send SMS, set alarm, read screen) | Film draft video with user |
| 3–4 | Push adapter + metrics to HuggingFace | Add camera-read feature (E4B image input) | Review draft video, identify gaps |
| 5–7 | Write benchmarks section | UI polish, error states, offline detection | Finalize video script |

**Week 3 Exit Criteria:**
- [ ] Adapter weights public on HuggingFace with model card
- [ ] App handles 3+ voice actions reliably
- [ ] Draft video exists

---

### Week 4 (May 9–16): Submission

| Day | Person A | Person B | Person C |
|---|---|---|---|
| 1–2 | Finalize Kaggle writeup technical section | Final APK build, demo repo clean | Final video recording session |
| 3–4 | Review entire writeup | Record latency benchmarks, add to writeup | Edit and finalize video |
| 5–6 | Full submission review pass | GitHub repo final clean-up | Upload video to YouTube (unlisted) |
| 7 | SUBMIT — May 16 (2 days before deadline) | Buffer for fixes | Buffer |

**Deadline: May 18, 2026 11:59 PM UTC. Submit May 16.**

---

## 5. Environment Setup

### Person A — Kaggle / Colab Setup

```bash
# Kaggle notebook settings:
# - Accelerator: GPU T4 x2 (free tier)
# - Internet: ON (for first setup), OFF later

# Install Unsloth (Kaggle notebook cell)
%%capture
!pip install unsloth
!pip install --upgrade --no-cache-dir unsloth unsloth_zoo

# Verify GPU
import torch
print(torch.cuda.is_available())          # True
print(torch.cuda.get_device_name(0))      # Tesla T4
print(torch.cuda.get_device_properties(0).total_memory / 1e9)  # ~15.7 GB
```

**Recommended: Use Kaggle, not Colab**
- Kaggle gives 30h/week GPU free
- Gemma 4 weights are pre-cached on Kaggle
- Your submission will already be a Kaggle notebook — minimal packaging needed

---

### Person B — Android Setup

```
Requirements:
- Android Studio Meerkat (2024.3.1) or newer
- JDK 17+
- Target SDK: Android 10+ (API 29+)
- Test device: Android with 8GB+ RAM (flagship) for E4B
                OR 6GB RAM mid-range for E2B
```

**build.gradle.kts (app level)**
```kotlin
dependencies {
    // LiteRT-LM for on-device inference
    implementation("com.google.ai.edge.litert:litert-lm:0.10.1")
    
    // Audio recording
    implementation("androidx.core:core-ktx:1.12.0")
    
    // Coroutines for async inference
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
    
    // Optional: ML Kit GenAI Prompt API (alternative to LiteRT-LM direct)
    implementation("com.google.mlkit:genai-common:1.0.0-beta1")
    implementation("com.google.mlkit:genai-inference:1.0.0-beta1")
}
```

**AndroidManifest.xml permissions**
```xml
<uses-permission android:name="android.permission.RECORD_AUDIO" />
<uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE"
    android:maxSdkVersion="28" />
<uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE"
    android:maxSdkVersion="32" />
<uses-permission android:name="android.permission.CAMERA" />
<!-- For action dispatch -->
<uses-permission android:name="android.permission.SEND_SMS" />
<uses-permission android:name="android.permission.SET_ALARM" />
```

---

## 6. Stage 1: Data Collection App

### What It Does

Displays a sentence on screen → user speaks it → app records WAV → saves with filename matching sentence ID.

### Complete Kotlin Activity

```kotlin
// DataCollectionActivity.kt
package com.yourteam.speechassist

import android.Manifest
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.os.Environment
import android.widget.Button
import android.widget.TextView
import android.widget.ProgressBar
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import kotlinx.coroutines.*
import java.io.*
import java.nio.ByteBuffer
import java.nio.ByteOrder

class DataCollectionActivity : AppCompatActivity() {

    private val SAMPLE_RATE = 16000
    private val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
    private val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
    private val BUFFER_SIZE = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT)

    private var audioRecord: AudioRecord? = null
    private var isRecording = false
    private var currentSentenceIndex = 0
    private val recordingJob = CoroutineScope(Dispatchers.IO)

    // 195 phonetically rich sentences (sample set — extend to full 195)
    private val sentences = listOf(
        "The quick brown fox jumps over the lazy dog",
        "She sells sea shells by the sea shore",
        "How much wood would a woodchuck chuck",
        "Peter Piper picked a peck of pickled peppers",
        "I want to send a message to my family",
        "Please call my doctor",
        "Set an alarm for seven in the morning",
        "Read my messages out loud",
        "What time is it right now",
        "Turn on the flashlight",
        "Open my calendar",
        "Play some music please",
        "Navigate to the nearest hospital",
        "I need help immediately",
        "Take a photograph",
        // ... Add full 195 sentences here
        // Full phonetically balanced list available at:
        // https://github.com/google/speech-commands (for reference)
        // Use Harvard Sentences (IEEE recommended) for phoneme coverage
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_data_collection)

        checkPermissions()
        displayCurrentSentence()
        setupButtons()
    }

    private fun displayCurrentSentence() {
        val tvSentence = findViewById<TextView>(R.id.tvSentence)
        val tvProgress = findViewById<TextView>(R.id.tvProgress)
        tvSentence.text = sentences[currentSentenceIndex]
        tvProgress.text = "${currentSentenceIndex + 1} / ${sentences.size}"
    }

    private fun setupButtons() {
        val btnRecord = findViewById<Button>(R.id.btnRecord)
        val btnNext = findViewById<Button>(R.id.btnNext)
        val btnRetake = findViewById<Button>(R.id.btnRetake)

        btnRecord.setOnClickListener {
            if (!isRecording) {
                startRecording(btnRecord)
            } else {
                stopRecording(btnRecord)
            }
        }

        btnNext.setOnClickListener {
            if (currentSentenceIndex < sentences.size - 1) {
                currentSentenceIndex++
                displayCurrentSentence()
                btnRecord.text = "Hold to Record"
                btnRecord.isEnabled = true
            }
        }

        btnRetake.setOnClickListener {
            // Delete last recording, allow re-record
            deleteLastRecording()
            btnRecord.isEnabled = true
            btnRecord.text = "Hold to Record"
        }
    }

    private fun startRecording(btn: Button) {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            return
        }

        isRecording = true
        btn.text = "⏹ Stop Recording"

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            CHANNEL_CONFIG,
            AUDIO_FORMAT,
            BUFFER_SIZE
        )

        audioRecord?.startRecording()

        recordingJob.launch {
            val audioData = mutableListOf<Short>()
            val buffer = ShortArray(BUFFER_SIZE)

            while (isRecording) {
                val read = audioRecord?.read(buffer, 0, BUFFER_SIZE) ?: 0
                if (read > 0) {
                    audioData.addAll(buffer.take(read).toList())
                }
            }

            saveWavFile(audioData.toShortArray(), currentSentenceIndex)
        }
    }

    private fun stopRecording(btn: Button) {
        isRecording = false
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null
        btn.text = "✓ Recorded"
        btn.isEnabled = false
    }

    private fun saveWavFile(audioData: ShortArray, sentenceIndex: Int) {
        val outputDir = File(getExternalFilesDir(null), "speech_recordings")
        outputDir.mkdirs()

        val fileName = "sentence_${String.format("%03d", sentenceIndex)}.wav"
        val outputFile = File(outputDir, fileName)

        // Save transcript alongside audio
        val transcriptFile = File(outputDir, "sentence_${String.format("%03d", sentenceIndex)}.txt")
        transcriptFile.writeText(sentences[sentenceIndex])

        // Write WAV file
        writeWavFile(outputFile, audioData)
    }

    private fun writeWavFile(file: File, audioData: ShortArray) {
        val numSamples = audioData.size
        val numChannels = 1
        val bitsPerSample = 16
        val byteRate = SAMPLE_RATE * numChannels * bitsPerSample / 8
        val blockAlign = numChannels * bitsPerSample / 8
        val dataSize = numSamples * 2 // 2 bytes per short

        FileOutputStream(file).use { fos ->
            DataOutputStream(BufferedOutputStream(fos)).use { dos ->
                // WAV Header
                dos.writeBytes("RIFF")
                dos.writeInt(Integer.reverseBytes(36 + dataSize))
                dos.writeBytes("WAVE")
                dos.writeBytes("fmt ")
                dos.writeInt(Integer.reverseBytes(16))
                dos.writeShort(java.lang.Short.reverseBytes(1).toInt()) // PCM
                dos.writeShort(java.lang.Short.reverseBytes(numChannels.toShort()).toInt())
                dos.writeInt(Integer.reverseBytes(SAMPLE_RATE))
                dos.writeInt(Integer.reverseBytes(byteRate))
                dos.writeShort(java.lang.Short.reverseBytes(blockAlign.toShort()).toInt())
                dos.writeShort(java.lang.Short.reverseBytes(bitsPerSample.toShort()).toInt())
                dos.writeBytes("data")
                dos.writeInt(Integer.reverseBytes(dataSize))

                // Audio data (little-endian)
                val buffer = ByteBuffer.allocate(dataSize)
                buffer.order(ByteOrder.LITTLE_ENDIAN)
                audioData.forEach { buffer.putShort(it) }
                dos.write(buffer.array())
            }
        }
    }

    private fun deleteLastRecording() {
        val outputDir = File(getExternalFilesDir(null), "speech_recordings")
        val fileName = "sentence_${String.format("%03d", currentSentenceIndex)}.wav"
        File(outputDir, fileName).delete()
    }

    private fun checkPermissions() {
        val permissions = arrayOf(
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.WRITE_EXTERNAL_STORAGE
        )
        ActivityCompat.requestPermissions(this, permissions, 100)
    }
}
```

### Generate Full 195-Sentence List

Use Harvard Sentences (standard in speech research). Add these to the `sentences` list:

```python
# generate_sentences.py — run this to get the full phonetically balanced list
# Harvard sentences cover all English phonemes uniformly

harvard_sentences = [
    # List 1
    "The birch canoe slid on the smooth planks",
    "Glue the sheet to the dark blue background",
    "It is easy to tell the depth of a well",
    "These days a chicken leg is a rare dish",
    "Rice is often served in round bowls",
    "The juice of lemons makes fine punch",
    "The box was thrown beside the parked truck",
    "The hogs were fed chopped corn and garbage",
    "Four hours of steady work faced us",
    "Large size in stockings is hard to sell",
    # ... (72 lists of 10 sentences each = 720 total, use first 195)
    # Full Harvard Sentences: https://www.cs.columbia.edu/~hgs/audio/harvard.html
]

# Add disability-specific everyday command sentences:
daily_commands = [
    "Call my mom",
    "Send a message saying I am home",
    "Set a reminder for my medication at noon",
    "What is the weather today",
    "Read my last message",
    "Open WhatsApp",
    "Take a picture",
    "I need help",
    "Turn on the light",
    "Play my playlist",
]
```

---

## 7. Stage 2: Fine-Tuning Pipeline

### Full Kaggle Notebook (Person A runs this)

```python
# ============================================================
# CELL 1: Install dependencies
# ============================================================
%%capture
!pip install unsloth
!pip install --upgrade --no-cache-dir unsloth unsloth_zoo
!pip install jiwer  # for WER evaluation
!pip install librosa soundfile  # audio processing

# ============================================================
# CELL 2: Verify setup
# ============================================================
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

from unsloth import FastModel
print("Unsloth imported successfully")

# ============================================================
# CELL 3: Load Gemma 4 E4B with Unsloth
# ============================================================
from unsloth import FastModel
import torch

model, tokenizer = FastModel.from_pretrained(
    model_name="unsloth/gemma-4-e4b-it",  # E4B instruction-tuned
    max_seq_length=2048,
    load_in_4bit=True,    # QLoRA — fits on T4 16GB
    load_in_16bit=False,
)

print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

# ============================================================
# CELL 4: Apply LoRA adapters
# ============================================================
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=True,   # needed for multimodal/audio
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,            # LoRA rank — start here, increase to 32 if compute allows
    lora_alpha=16,   # typically = r
    lora_dropout=0,
    bias="none",
    random_state=42,
    use_rslora=False,
    loftq_config=None,
)

# ============================================================
# CELL 5: Load and preprocess audio data
# ============================================================
import os
import json
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path

def load_audio_dataset(data_dir: str, sample_rate: int = 16000):
    """
    Load WAV files and their transcript pairs.
    Expected structure:
      data_dir/
        sentence_000.wav
        sentence_000.txt
        sentence_001.wav
        sentence_001.txt
        ...
    """
    data_dir = Path(data_dir)
    examples = []

    wav_files = sorted(data_dir.glob("*.wav"))
    print(f"Found {len(wav_files)} audio files")

    for wav_path in wav_files:
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            print(f"Warning: No transcript for {wav_path.name}")
            continue

        # Load and resample audio
        audio, sr = librosa.load(str(wav_path), sr=sample_rate, mono=True)

        # Normalize
        audio = audio / (np.abs(audio).max() + 1e-8)

        transcript = txt_path.read_text().strip()

        examples.append({
            "audio": audio,
            "sample_rate": sample_rate,
            "transcript": transcript,
            "filename": wav_path.name,
        })

    print(f"Loaded {len(examples)} audio-transcript pairs")
    return examples


def augment_audio(audio: np.ndarray, sr: int = 16000) -> list:
    """
    Generate augmented versions of each recording.
    Returns list of augmented audio arrays.
    """
    augmented = []

    # 1. Speed perturbation (simulate different speech rates)
    for speed in [0.85, 0.90, 0.95, 1.0, 1.05, 1.10]:
        stretched = librosa.effects.time_stretch(audio, rate=speed)
        augmented.append(stretched)

    # 2. Pitch shift (mild, ±1 semitone)
    for n_steps in [-1, 0, 1]:
        shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
        augmented.append(shifted)

    # 3. Add mild background noise
    noise_level = 0.005
    noisy = audio + noise_level * np.random.randn(len(audio))
    augmented.append(noisy)

    return augmented


def prepare_dataset(data_dir: str, augment: bool = True):
    """
    Load data and optionally augment.
    Returns list of (audio_array, transcript) tuples.
    """
    raw_data = load_audio_dataset(data_dir)
    dataset = []

    for item in raw_data:
        audio = item["audio"]
        transcript = item["transcript"]
        dataset.append((audio, transcript))

        if augment:
            augmented_versions = augment_audio(audio, item["sample_rate"])
            for aug_audio in augmented_versions:
                dataset.append((aug_audio, transcript))

    print(f"Dataset size after augmentation: {len(dataset)} examples")
    return dataset


# Load your recordings
# On Kaggle: upload zip of recordings as dataset, then:
DATA_DIR = "/kaggle/input/user-recordings/"  # adjust to your dataset path

full_dataset = prepare_dataset(DATA_DIR, augment=True)

# Train/val split (90/10)
split_idx = int(len(full_dataset) * 0.9)
train_data = full_dataset[:split_idx]
val_data   = full_dataset[split_idx:]
print(f"Train: {len(train_data)} | Val: {len(val_data)}")

# ============================================================
# CELL 6: Baseline WER measurement (BEFORE fine-tuning)
# ============================================================
from jiwer import wer, cer
from unsloth import FastModel

def compute_wer_baseline(model, tokenizer, val_data, max_samples=20):
    """Measure WER of base model (zero-shot) on validation set."""
    hypotheses = []
    references = []

    FastModel.for_inference(model)

    for audio, transcript in val_data[:max_samples]:
        # Format prompt for Gemma 4 audio inference
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio",
                        "audio": audio,
                    },
                    {
                        "type": "text",
                        "text": "Transcribe this audio exactly as spoken. Output only the transcription, nothing else."
                    }
                ]
            }
        ]

        # Tokenize
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt"
        ).to("cuda")

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.1,
                do_sample=False,
            )

        # Decode
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        hypotheses.append(generated.lower())
        references.append(transcript.lower())

    word_error_rate = wer(references, hypotheses)
    char_error_rate = cer(references, hypotheses)

    print(f"\n📊 BASELINE (Zero-shot) Metrics:")
    print(f"   WER: {word_error_rate:.3f} ({word_error_rate*100:.1f}%)")
    print(f"   CER: {char_error_rate:.3f} ({char_error_rate*100:.1f}%)")
    print(f"\nSample predictions:")
    for i in range(min(3, len(references))):
        print(f"  REF:  {references[i]}")
        print(f"  PRED: {hypotheses[i]}")
        print()

    return word_error_rate, char_error_rate, hypotheses, references


baseline_wer, baseline_cer, _, _ = compute_wer_baseline(model, tokenizer, val_data)

# SAVE THIS NUMBER — you'll compare after fine-tuning

# ============================================================
# CELL 7: Build HuggingFace Dataset for training
# ============================================================
from datasets import Dataset
import io

def audio_to_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    """Convert numpy audio array to WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format='WAV', subtype='PCM_16')
    return buf.getvalue()


def format_training_example(audio: np.ndarray, transcript: str, tokenizer):
    """Format a single training example for Gemma 4 audio fine-tuning."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "audio": audio,
                },
                {
                    "type": "text",
                    "text": "Transcribe this audio exactly as spoken."
                }
            ]
        },
        {
            "role": "assistant",
            "content": transcript
        }
    ]
    return messages


# Build dataset
print("Building training dataset...")
train_examples = []
for audio, transcript in train_data:
    messages = format_training_example(audio, transcript, tokenizer)
    train_examples.append({"messages": messages})

hf_train_dataset = Dataset.from_list(train_examples)
print(f"Training dataset: {len(hf_train_dataset)} examples")

# ============================================================
# CELL 8: Fine-tuning with SFTTrainer
# ============================================================
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=hf_train_dataset,
    args=SFTConfig(
        per_device_train_batch_size=1,        # T4 constraint
        gradient_accumulation_steps=8,         # effective batch = 8
        warmup_steps=10,
        num_train_epochs=3,                    # 3 epochs for small dataset
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        optim="adamw_8bit",                    # memory efficient
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        output_dir="./gemma4-speech-adapter",
        save_strategy="epoch",
        report_to="none",                      # disable wandb for hackathon
        use_gradient_checkpointing="unsloth",  # CRITICAL for memory
        dataloader_num_workers=0,
        max_seq_length=2048,
        packing=False,                         # disable for audio
    ),
)

print("Starting fine-tuning...")
print(f"Estimated time on T4: ~{len(train_data) * 3 / 60:.0f} minutes for 3 epochs")

trainer_stats = trainer.train()

print(f"\n✅ Training complete!")
print(f"   Total time: {trainer_stats.metrics['train_runtime']:.0f}s")
print(f"   Samples/sec: {trainer_stats.metrics['train_samples_per_second']:.2f}")

# ============================================================
# CELL 9: Evaluate WER AFTER fine-tuning
# ============================================================
FastModel.for_inference(model)

finetuned_wer, finetuned_cer, ft_hyps, ft_refs = compute_wer_baseline(
    model, tokenizer, val_data
)

print("\n" + "="*50)
print("📊 BENCHMARK SUMMARY")
print("="*50)
print(f"Metric     | Before FT | After FT | Improvement")
print(f"-----------|-----------|----------|------------")
print(f"WER        | {baseline_wer:.3f}     | {finetuned_wer:.3f}    | {(baseline_wer - finetuned_wer)/baseline_wer*100:.1f}% ↓")
print(f"CER        | {baseline_cer:.3f}     | {finetuned_cer:.3f}    | {(baseline_cer - finetuned_cer)/baseline_cer*100:.1f}% ↓")
print("="*50)

# SAVE THESE NUMBERS — they go in your Kaggle writeup and HuggingFace model card

# ============================================================
# CELL 10: Save adapter + export to GGUF
# ============================================================
# Save LoRA adapter
model.save_pretrained("gemma4-speech-adapter")
tokenizer.save_pretrained("gemma4-speech-adapter")

# Export to GGUF for LiteRT/llama.cpp deployment
model.save_pretrained_gguf(
    "gemma4-speech-gguf",
    tokenizer,
    quantization_method="q4_k_m"  # Best balance for mobile
)

print("✅ Adapter saved to: gemma4-speech-adapter/")
print("✅ GGUF saved to: gemma4-speech-gguf/")
print("Files ready for upload to HuggingFace")

# ============================================================
# CELL 11: Push to HuggingFace (Person A runs this)
# ============================================================
# First: huggingface-cli login (paste your token)
from huggingface_hub import HfApi
api = HfApi()

# Push adapter
model.push_to_hub("YOUR_HF_USERNAME/gemma4-speech-impairment-adapter")
tokenizer.push_to_hub("YOUR_HF_USERNAME/gemma4-speech-impairment-adapter")

# Push GGUF
api.upload_folder(
    folder_path="gemma4-speech-gguf",
    repo_id="YOUR_HF_USERNAME/gemma4-speech-impairment-gguf",
    repo_type="model",
)

print("✅ Model published to HuggingFace")
print(f"   Adapter: https://huggingface.co/YOUR_HF_USERNAME/gemma4-speech-impairment-adapter")
print(f"   GGUF:    https://huggingface.co/YOUR_HF_USERNAME/gemma4-speech-impairment-gguf")
```

---

## 8. Stage 3: Android App (LiteRT Inference)

### Project Structure

```
app/
├── src/main/
│   ├── java/com/yourteam/speechassist/
│   │   ├── MainActivity.kt              ← Main inference screen
│   │   ├── DataCollectionActivity.kt    ← Recording screen (Week 1)
│   │   ├── inference/
│   │   │   ├── GemmaInferenceEngine.kt  ← LiteRT-LM wrapper
│   │   │   └── AudioCapture.kt          ← Microphone handler
│   │   ├── actions/
│   │   │   └── ActionDispatcher.kt      ← Voice command executor
│   │   └── ui/
│   │       └── WaveformView.kt          ← Audio visualizer
│   ├── res/
│   │   └── layout/
│   │       └── activity_main.xml
│   └── assets/
│       └── gemma4-e4b-q4km.litertlm    ← Model file (copy here)
```

---

### GemmaInferenceEngine.kt

```kotlin
// inference/GemmaInferenceEngine.kt
package com.yourteam.speechassist.inference

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.lm.LiteRTLM
import com.google.ai.edge.litert.lm.GenerationConfig
import com.google.ai.edge.litert.lm.ModelConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class GemmaInferenceEngine(private val context: Context) {

    private var liteRtLm: LiteRTLM? = null
    private val TAG = "GemmaEngine"

    /**
     * Initialize the LiteRT-LM engine with the Gemma 4 E4B model.
     * Call this once at app startup (runs in background).
     */
    suspend fun initialize() = withContext(Dispatchers.IO) {
        try {
            val modelPath = copyModelToCache()

            val modelConfig = ModelConfig.builder()
                .setModelPath(modelPath)
                .setMaxTokens(512)
                .setNumThreads(4)
                .build()

            liteRtLm = LiteRTLM.create(context, modelConfig)
            Log.d(TAG, "✅ Gemma 4 E4B initialized successfully")

        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize model: ${e.message}", e)
            throw e
        }
    }

    /**
     * Transcribe audio PCM data to text.
     * @param audioPcm: FloatArray of 16kHz mono PCM audio
     * @return transcription string
     */
    suspend fun transcribe(audioPcm: FloatArray): String = withContext(Dispatchers.IO) {
        val engine = liteRtLm ?: throw IllegalStateException("Engine not initialized")

        val startTime = System.currentTimeMillis()

        // Build multimodal prompt for transcription
        val prompt = buildTranscriptionPrompt(audioPcm)

        val genConfig = GenerationConfig.builder()
            .setMaxNewTokens(128)
            .setTemperature(0.1f)       // Low temp for deterministic transcription
            .setTopK(1)                 // Greedy-like decoding
            .build()

        val result = engine.generate(prompt, genConfig)
        val latencyMs = System.currentTimeMillis() - startTime

        Log.d(TAG, "Transcription completed in ${latencyMs}ms")
        Log.d(TAG, "Result: $result")

        result.trim()
    }

    /**
     * Build the chat template prompt for Gemma 4 audio transcription.
     */
    private fun buildTranscriptionPrompt(audioPcm: FloatArray): String {
        // Gemma 4 chat template for audio input
        // The LiteRT-LM SDK handles the audio encoding internally
        // We pass the audio as a special token reference
        return """<start_of_turn>user
<audio>AUDIO_DATA</audio>
Transcribe this audio exactly as spoken. Output only the transcription, nothing else.<end_of_turn>
<start_of_turn>model
"""
        // NOTE: In the actual LiteRT-LM SDK, audio data is passed via a separate
        // AudioContent object, not inline. See the SDK docs for the exact API.
        // This pseudocode shows the intent. Adjust per SDK version.
    }

    /**
     * Process a command intent from transcribed text.
     * Uses Gemma 4 to understand what the user wants.
     */
    suspend fun parseIntent(transcription: String): UserIntent = withContext(Dispatchers.IO) {
        val engine = liteRtLm ?: throw IllegalStateException("Engine not initialized")

        val prompt = """<start_of_turn>user
The user said: "$transcription"

Classify this into one of these intents and extract parameters:
- SEND_MESSAGE: recipient, message_text
- CALL: contact_name
- SET_ALARM: time
- READ_MESSAGES: (no params)
- OPEN_APP: app_name
- TAKE_PHOTO: (no params)
- READ_TEXT: (no params) — user wants camera to read text in environment
- UNKNOWN: (no params)

Respond ONLY with JSON like: {"intent": "SEND_MESSAGE", "params": {"recipient": "mom", "message_text": "I am home"}}
<end_of_turn>
<start_of_turn>model
"""

        val genConfig = GenerationConfig.builder()
            .setMaxNewTokens(100)
            .setTemperature(0.1f)
            .build()

        val jsonResponse = engine.generate(prompt, genConfig).trim()

        // Parse JSON response
        return@withContext try {
            parseIntentJson(jsonResponse)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse intent JSON: $jsonResponse")
            UserIntent(IntentType.UNKNOWN, emptyMap())
        }
    }

    private fun parseIntentJson(json: String): UserIntent {
        // Simple JSON parsing (use Gson or kotlinx.serialization in production)
        val intentMatch = Regex(""""intent"\s*:\s*"([^"]+)"""").find(json)
        val intentStr = intentMatch?.groupValues?.get(1) ?: "UNKNOWN"

        val intentType = when (intentStr) {
            "SEND_MESSAGE" -> IntentType.SEND_MESSAGE
            "CALL" -> IntentType.CALL
            "SET_ALARM" -> IntentType.SET_ALARM
            "READ_MESSAGES" -> IntentType.READ_MESSAGES
            "OPEN_APP" -> IntentType.OPEN_APP
            "TAKE_PHOTO" -> IntentType.TAKE_PHOTO
            "READ_TEXT" -> IntentType.READ_TEXT
            else -> IntentType.UNKNOWN
        }

        // Extract params (simplified)
        val params = mutableMapOf<String, String>()
        val recipientMatch = Regex(""""recipient"\s*:\s*"([^"]+)"""").find(json)
        val messageMatch = Regex(""""message_text"\s*:\s*"([^"]+)"""").find(json)
        val contactMatch = Regex(""""contact_name"\s*:\s*"([^"]+)"""").find(json)
        val timeMatch = Regex(""""time"\s*:\s*"([^"]+)"""").find(json)
        val appMatch = Regex(""""app_name"\s*:\s*"([^"]+)"""").find(json)

        recipientMatch?.groupValues?.get(1)?.let { params["recipient"] = it }
        messageMatch?.groupValues?.get(1)?.let { params["message_text"] = it }
        contactMatch?.groupValues?.get(1)?.let { params["contact_name"] = it }
        timeMatch?.groupValues?.get(1)?.let { params["time"] = it }
        appMatch?.groupValues?.get(1)?.let { params["app_name"] = it }

        return UserIntent(intentType, params)
    }

    private fun copyModelToCache(): String {
        // Copy model from assets to cache dir if not already there
        val cacheFile = java.io.File(context.cacheDir, "gemma4-e4b-q4km.litertlm")
        if (!cacheFile.exists()) {
            context.assets.open("gemma4-e4b-q4km.litertlm").use { input ->
                cacheFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }
        return cacheFile.absolutePath
    }

    fun release() {
        liteRtLm?.close()
        liteRtLm = null
    }
}

// Data classes
enum class IntentType {
    SEND_MESSAGE, CALL, SET_ALARM, READ_MESSAGES, OPEN_APP, TAKE_PHOTO, READ_TEXT, UNKNOWN
}

data class UserIntent(
    val type: IntentType,
    val params: Map<String, String>
)
```

---

### AudioCapture.kt

```kotlin
// inference/AudioCapture.kt
package com.yourteam.speechassist.inference

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

class AudioCapture(private val context: Context) {

    private val SAMPLE_RATE = 16000
    private val BUFFER_DURATION_MS = 100  // chunk size
    private val BUFFER_SIZE = SAMPLE_RATE * BUFFER_DURATION_MS / 1000 * 2 // bytes

    private var audioRecord: AudioRecord? = null
    var isRecording = false
        private set

    fun hasPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            context, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    }

    /**
     * Record audio for a fixed duration and return as FloatArray.
     * Simple mode for transcription — records until silence or timeout.
     */
    fun recordForDuration(durationMs: Int): FloatArray {
        if (!hasPermission()) throw SecurityException("RECORD_AUDIO permission required")

        val totalSamples = SAMPLE_RATE * durationMs / 1000
        val pcmData = FloatArray(totalSamples)
        var samplesRecorded = 0

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            BUFFER_SIZE
        )

        val shortBuffer = ShortArray(BUFFER_SIZE / 2)
        audioRecord?.startRecording()
        isRecording = true

        while (samplesRecorded < totalSamples && isRecording) {
            val read = audioRecord?.read(shortBuffer, 0, shortBuffer.size) ?: 0
            for (i in 0 until read) {
                if (samplesRecorded < totalSamples) {
                    pcmData[samplesRecorded++] = shortBuffer[i] / 32768.0f
                }
            }
        }

        stopRecording()
        return pcmData.copyOf(samplesRecorded)
    }

    /**
     * Record with voice activity detection (VAD).
     * Starts recording, stops after 1.5s of silence.
     */
    fun recordWithVAD(
        silenceThreshold: Float = 0.01f,
        silenceDurationMs: Int = 1500,
        maxDurationMs: Int = 10000
    ): FloatArray {
        if (!hasPermission()) throw SecurityException("RECORD_AUDIO permission required")

        val maxSamples = SAMPLE_RATE * maxDurationMs / 1000
        val silenceSamples = SAMPLE_RATE * silenceDurationMs / 1000
        val allSamples = mutableListOf<Float>()
        var silenceCounter = 0
        var hasSpeechStarted = false

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            BUFFER_SIZE
        )

        val shortBuffer = ShortArray(BUFFER_SIZE / 2)
        audioRecord?.startRecording()
        isRecording = true

        while (isRecording && allSamples.size < maxSamples) {
            val read = audioRecord?.read(shortBuffer, 0, shortBuffer.size) ?: 0

            // Compute RMS energy of chunk
            var rms = 0f
            for (i in 0 until read) {
                val sample = shortBuffer[i] / 32768.0f
                rms += sample * sample
                allSamples.add(sample)
            }
            rms = Math.sqrt((rms / read).toDouble()).toFloat()

            if (rms > silenceThreshold) {
                hasSpeechStarted = true
                silenceCounter = 0
            } else if (hasSpeechStarted) {
                silenceCounter += read
                if (silenceCounter >= silenceSamples) {
                    break  // Silence detected after speech — stop
                }
            }
        }

        stopRecording()

        // Trim trailing silence
        val trimEnd = allSamples.size - silenceCounter.coerceAtMost(allSamples.size)
        return allSamples.subList(0, trimEnd).toFloatArray()
    }

    fun stopRecording() {
        isRecording = false
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null
    }
}
```

---

### ActionDispatcher.kt

```kotlin
// actions/ActionDispatcher.kt
package com.yourteam.speechassist.actions

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.AlarmClock
import android.provider.Telephony
import android.telephony.SmsManager
import android.util.Log
import com.yourteam.speechassist.inference.IntentType
import com.yourteam.speechassist.inference.UserIntent

class ActionDispatcher(private val context: Context) {

    private val TAG = "ActionDispatcher"

    fun dispatch(intent: UserIntent): ActionResult {
        return when (intent.type) {
            IntentType.SEND_MESSAGE -> sendMessage(intent.params)
            IntentType.CALL -> makeCall(intent.params)
            IntentType.SET_ALARM -> setAlarm(intent.params)
            IntentType.READ_MESSAGES -> readMessages()
            IntentType.OPEN_APP -> openApp(intent.params)
            IntentType.TAKE_PHOTO -> takePhoto()
            IntentType.READ_TEXT -> readTextFromCamera()
            IntentType.UNKNOWN -> ActionResult.Failure("Could not understand that command")
        }
    }

    private fun sendMessage(params: Map<String, String>): ActionResult {
        val recipient = params["recipient"] ?: return ActionResult.Failure("No recipient specified")
        val messageText = params["message_text"] ?: return ActionResult.Failure("No message text")

        return try {
            // Resolve contact name to phone number
            val phoneNumber = resolveContact(recipient)
                ?: return ActionResult.Failure("Contact '$recipient' not found")

            val smsManager = context.getSystemService(SmsManager::class.java)
            smsManager.sendTextMessage(phoneNumber, null, messageText, null, null)

            ActionResult.Success("Message sent to $recipient: \"$messageText\"")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to send message: ${e.message}")
            ActionResult.Failure("Could not send message: ${e.message}")
        }
    }

    private fun makeCall(params: Map<String, String>): ActionResult {
        val contactName = params["contact_name"] ?: return ActionResult.Failure("No contact specified")
        val phoneNumber = resolveContact(contactName)
            ?: return ActionResult.Failure("Contact '$contactName' not found")

        return try {
            val callIntent = Intent(Intent.ACTION_CALL, Uri.parse("tel:$phoneNumber"))
            callIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(callIntent)
            ActionResult.Success("Calling $contactName")
        } catch (e: Exception) {
            ActionResult.Failure("Could not make call: ${e.message}")
        }
    }

    private fun setAlarm(params: Map<String, String>): ActionResult {
        val timeStr = params["time"] ?: return ActionResult.Failure("No time specified")

        // Parse time string (e.g., "seven in the morning", "7 AM", "14:30")
        val (hour, minute) = parseTime(timeStr)
            ?: return ActionResult.Failure("Could not understand time: $timeStr")

        return try {
            val alarmIntent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                putExtra(AlarmClock.EXTRA_HOUR, hour)
                putExtra(AlarmClock.EXTRA_MINUTES, minute)
                putExtra(AlarmClock.EXTRA_MESSAGE, "Reminder")
                putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(alarmIntent)
            ActionResult.Success("Alarm set for $hour:${minute.toString().padStart(2, '0')}")
        } catch (e: Exception) {
            ActionResult.Failure("Could not set alarm: ${e.message}")
        }
    }

    private fun readMessages(): ActionResult {
        // Open SMS app
        val intent = Intent(Intent.ACTION_MAIN).apply {
            addCategory(Intent.CATEGORY_DEFAULT)
            val defaultSmsPackage = Telephony.Sms.getDefaultSmsPackage(context)
            if (defaultSmsPackage != null) {
                setPackage(defaultSmsPackage)
            }
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            context.startActivity(intent)
            ActionResult.Success("Opening messages")
        } catch (e: Exception) {
            ActionResult.Failure("Could not open messages")
        }
    }

    private fun openApp(params: Map<String, String>): ActionResult {
        val appName = params["app_name"] ?: return ActionResult.Failure("No app specified")
        val packageName = appNameToPackage(appName)
            ?: return ActionResult.Failure("App '$appName' not found")

        return try {
            val launchIntent = context.packageManager.getLaunchIntentForPackage(packageName)
                ?: return ActionResult.Failure("App '$appName' not installed")
            launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(launchIntent)
            ActionResult.Success("Opening $appName")
        } catch (e: Exception) {
            ActionResult.Failure("Could not open $appName")
        }
    }

    private fun takePhoto(): ActionResult {
        val intent = Intent(android.provider.MediaStore.ACTION_IMAGE_CAPTURE)
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return try {
            context.startActivity(intent)
            ActionResult.Success("Opening camera")
        } catch (e: Exception) {
            ActionResult.Failure("Could not open camera")
        }
    }

    private fun readTextFromCamera(): ActionResult {
        // This triggers the READ_TEXT mode in MainActivity
        // which opens camera and passes the image to Gemma 4 vision
        return ActionResult.ReadText
    }

    // ---- Helper functions ----

    private fun resolveContact(name: String): String? {
        // Query contacts provider
        val uri = android.provider.ContactsContract.CommonDataKinds.Phone.CONTENT_URI
        val projection = arrayOf(
            android.provider.ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME,
            android.provider.ContactsContract.CommonDataKinds.Phone.NUMBER
        )
        val selection = "${android.provider.ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME} LIKE ?"
        val selectionArgs = arrayOf("%$name%")

        context.contentResolver.query(uri, projection, selection, selectionArgs, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val numberIndex = cursor.getColumnIndex(
                    android.provider.ContactsContract.CommonDataKinds.Phone.NUMBER
                )
                return cursor.getString(numberIndex)
            }
        }
        return null
    }

    private fun parseTime(timeStr: String): Pair<Int, Int>? {
        // Common patterns: "seven", "7 AM", "7:30", "14:30", "noon", "midnight"
        val wordToNumber = mapOf(
            "one" to 1, "two" to 2, "three" to 3, "four" to 4,
            "five" to 5, "six" to 6, "seven" to 7, "eight" to 8,
            "nine" to 9, "ten" to 10, "eleven" to 11, "twelve" to 12,
            "noon" to 12, "midnight" to 0
        )

        val lower = timeStr.lowercase().trim()

        // Match "HH:MM" or "H:MM"
        Regex("(\\d{1,2}):(\\d{2})").find(lower)?.let {
            return Pair(it.groupValues[1].toInt(), it.groupValues[2].toInt())
        }

        // Match "7 AM" or "7 PM"
        Regex("(\\d{1,2})\\s*(am|pm)").find(lower)?.let {
            var hour = it.groupValues[1].toInt()
            if (it.groupValues[2] == "pm" && hour != 12) hour += 12
            if (it.groupValues[2] == "am" && hour == 12) hour = 0
            return Pair(hour, 0)
        }

        // Match word numbers "seven in the morning"
        for ((word, num) in wordToNumber) {
            if (lower.contains(word)) {
                val hour = if (lower.contains("afternoon") || lower.contains("evening") ||
                    lower.contains("night") || lower.contains("pm")) {
                    if (num < 12) num + 12 else num
                } else num
                return Pair(hour, 0)
            }
        }

        return null
    }

    private fun appNameToPackage(appName: String): String? {
        val appMap = mapOf(
            "whatsapp" to "com.whatsapp",
            "instagram" to "com.instagram.android",
            "youtube" to "com.google.android.youtube",
            "maps" to "com.google.android.apps.maps",
            "chrome" to "com.android.chrome",
            "gmail" to "com.google.android.gm",
            "camera" to "com.android.camera2",
            "calculator" to "com.android.calculator2",
            "settings" to "com.android.settings",
            "phone" to "com.android.dialer",
        )
        return appMap[appName.lowercase()]
    }
}

sealed class ActionResult {
    data class Success(val message: String) : ActionResult()
    data class Failure(val error: String) : ActionResult()
    object ReadText : ActionResult()
}
```

---

### MainActivity.kt

```kotlin
// MainActivity.kt
package com.yourteam.speechassist

import android.os.Bundle
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.yourteam.speechassist.actions.ActionDispatcher
import com.yourteam.speechassist.actions.ActionResult
import com.yourteam.speechassist.inference.AudioCapture
import com.yourteam.speechassist.inference.GemmaInferenceEngine
import com.yourteam.speechassist.inference.IntentType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var gemmaEngine: GemmaInferenceEngine
    private lateinit var audioCapture: AudioCapture
    private lateinit var actionDispatcher: ActionDispatcher

    private lateinit var btnRecord: Button
    private lateinit var tvStatus: TextView
    private lateinit var tvTranscription: TextView
    private lateinit var tvAction: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var tvModelStatus: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        initViews()
        initEngines()
        setupListeners()
    }

    private fun initViews() {
        btnRecord = findViewById(R.id.btnRecord)
        tvStatus = findViewById(R.id.tvStatus)
        tvTranscription = findViewById(R.id.tvTranscription)
        tvAction = findViewById(R.id.tvAction)
        progressBar = findViewById(R.id.progressBar)
        tvModelStatus = findViewById(R.id.tvModelStatus)
    }

    private fun initEngines() {
        gemmaEngine = GemmaInferenceEngine(this)
        audioCapture = AudioCapture(this)
        actionDispatcher = ActionDispatcher(this)

        // Load model in background
        setLoadingState("Loading Gemma 4 E4B...")

        lifecycleScope.launch {
            try {
                gemmaEngine.initialize()
                setReadyState()
            } catch (e: Exception) {
                setErrorState("Failed to load model: ${e.message}")
            }
        }
    }

    private fun setupListeners() {
        btnRecord.setOnClickListener {
            if (!audioCapture.isRecording) {
                startListening()
            }
        }
    }

    private fun startListening() {
        if (!audioCapture.hasPermission()) {
            requestPermissions(arrayOf(android.Manifest.permission.RECORD_AUDIO), 100)
            return
        }

        setRecordingState()

        lifecycleScope.launch {
            try {
                // Step 1: Record audio (VAD-based)
                val audioData = withContext(Dispatchers.IO) {
                    audioCapture.recordWithVAD(
                        silenceThreshold = 0.015f,
                        silenceDurationMs = 1200,
                        maxDurationMs = 8000
                    )
                }

                if (audioData.isEmpty()) {
                    setReadyState()
                    return@launch
                }

                // Step 2: Transcribe
                setProcessingState("Transcribing...")
                val transcription = gemmaEngine.transcribe(audioData)
                tvTranscription.text = "\"$transcription\""

                if (transcription.isBlank()) {
                    setReadyState()
                    tvStatus.text = "Could not transcribe. Try again."
                    return@launch
                }

                // Step 3: Parse intent
                setProcessingState("Understanding...")
                val intent = gemmaEngine.parseIntent(transcription)

                // Step 4: Execute action
                val result = actionDispatcher.dispatch(intent)

                when (result) {
                    is ActionResult.Success -> {
                        tvAction.text = "✓ ${result.message}"
                        tvAction.setTextColor(getColor(android.R.color.holo_green_dark))
                    }
                    is ActionResult.Failure -> {
                        tvAction.text = "✗ ${result.error}"
                        tvAction.setTextColor(getColor(android.R.color.holo_red_dark))
                    }
                    is ActionResult.ReadText -> {
                        // Handle camera→read text flow
                        startReadTextFlow()
                    }
                }

                setReadyState()

            } catch (e: Exception) {
                setErrorState("Error: ${e.message}")
            }
        }
    }

    private fun startReadTextFlow() {
        // Future: Open camera, capture frame, pass to Gemma 4 vision
        // This is the optional multimodal add-on
        tvAction.text = "📷 Point camera at text..."
        // TODO: Implement in Week 3
    }

    // ---- UI State helpers ----

    private fun setLoadingState(message: String) {
        runOnUiThread {
            progressBar.visibility = View.VISIBLE
            btnRecord.isEnabled = false
            tvModelStatus.text = message
            tvStatus.text = "Initializing..."
        }
    }

    private fun setReadyState() {
        runOnUiThread {
            progressBar.visibility = View.INVISIBLE
            btnRecord.isEnabled = true
            btnRecord.text = "🎙 Speak"
            tvStatus.text = "Ready — tap and speak"
            tvModelStatus.text = "✓ Gemma 4 E4B loaded (offline)"
        }
    }

    private fun setRecordingState() {
        runOnUiThread {
            btnRecord.isEnabled = false
            btnRecord.text = "🔴 Listening..."
            tvStatus.text = "Speak now..."
            tvTranscription.text = ""
            tvAction.text = ""
        }
    }

    private fun setProcessingState(message: String) {
        runOnUiThread {
            btnRecord.isEnabled = false
            tvStatus.text = message
            progressBar.visibility = View.VISIBLE
        }
    }

    private fun setErrorState(message: String) {
        runOnUiThread {
            progressBar.visibility = View.INVISIBLE
            btnRecord.isEnabled = true
            tvStatus.text = message
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        gemmaEngine.release()
    }
}
```

---

### activity_main.xml

```xml
<?xml version="1.0" encoding="utf-8"?>
<LinearLayout xmlns:android="http://schemas.android.com/apk/res/android"
    android:layout_width="match_parent"
    android:layout_height="match_parent"
    android:orientation="vertical"
    android:padding="24dp"
    android:background="#0D1117">

    <!-- Header -->
    <TextView
        android:layout_width="wrap_content"
        android:layout_height="wrap_content"
        android:text="VoiceBridge"
        android:textSize="28sp"
        android:textStyle="bold"
        android:textColor="#FFFFFF"
        android:layout_marginBottom="4dp"/>

    <TextView
        android:id="@+id/tvModelStatus"
        android:layout_width="wrap_content"
        android:layout_height="wrap_content"
        android:text="Loading model..."
        android:textSize="12sp"
        android:textColor="#8B949E"
        android:layout_marginBottom="32dp"/>

    <!-- Status -->
    <TextView
        android:id="@+id/tvStatus"
        android:layout_width="match_parent"
        android:layout_height="wrap_content"
        android:text="Initializing..."
        android:textSize="18sp"
        android:textColor="#C9D1D9"
        android:gravity="center"
        android:layout_marginBottom="24dp"/>

    <!-- Record Button -->
    <Button
        android:id="@+id/btnRecord"
        android:layout_width="160dp"
        android:layout_height="160dp"
        android:layout_gravity="center_horizontal"
        android:text="🎙 Speak"
        android:textSize="18sp"
        android:backgroundTint="#238636"
        android:layout_marginBottom="32dp"
        android:isEnabled="false"/>

    <!-- Progress -->
    <ProgressBar
        android:id="@+id/progressBar"
        android:layout_width="wrap_content"
        android:layout_height="wrap_content"
        android:layout_gravity="center_horizontal"
        android:visibility="invisible"
        android:layout_marginBottom="24dp"/>

    <!-- Transcription result -->
    <TextView
        android:layout_width="match_parent"
        android:layout_height="wrap_content"
        android:text="What I heard:"
        android:textSize="12sp"
        android:textColor="#8B949E"
        android:layout_marginBottom="4dp"/>

    <TextView
        android:id="@+id/tvTranscription"
        android:layout_width="match_parent"
        android:layout_height="wrap_content"
        android:minHeight="56dp"
        android:padding="12dp"
        android:textSize="16sp"
        android:textColor="#FFFFFF"
        android:background="#161B22"
        android:layout_marginBottom="16dp"/>

    <!-- Action result -->
    <TextView
        android:layout_width="match_parent"
        android:layout_height="wrap_content"
        android:text="Action:"
        android:textSize="12sp"
        android:textColor="#8B949E"
        android:layout_marginBottom="4dp"/>

    <TextView
        android:id="@+id/tvAction"
        android:layout_width="match_parent"
        android:layout_height="wrap_content"
        android:minHeight="48dp"
        android:padding="12dp"
        android:textSize="16sp"
        android:textColor="#58A6FF"
        android:background="#161B22"/>

</LinearLayout>
```

---

## 9. Stage 4: Evaluation & Benchmarks

### Metrics to Report (Required for Writeup)

```python
# benchmark_report.py — run this after fine-tuning

import json
from jiwer import wer, cer

def generate_benchmark_report(
    baseline_wer: float,
    baseline_cer: float,
    finetuned_wer: float,
    finetuned_cer: float,
    model_name: str,
    user_description: str,  # e.g. "Adult with moderate dysarthria (cerebral palsy)"
    num_train_samples: int,
    num_val_samples: int,
    inference_latency_ms: float,  # measured on target Android device
    device_name: str,  # e.g. "OnePlus 12 (Snapdragon 8 Gen 3)"
):
    wer_improvement = (baseline_wer - finetuned_wer) / baseline_wer * 100
    cer_improvement = (baseline_cer - finetuned_cer) / baseline_cer * 100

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
            "runtime": "LiteRT-LM 0.10.1",
            "quantization": "Q4_K_M",
            "device": device_name,
            "avg_latency_ms": inference_latency_ms,
            "offline": True,
        }
    }

    print(json.dumps(report, indent=2))
    with open("benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Human-readable summary for writeup
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY (paste this into your writeup)")
    print("="*60)
    print(f"""
Fine-tuning Gemma 4 E4B on {num_train_samples} audio samples from a single
user with dysarthria ({user_description}) using Unsloth LoRA reduced:

  Word Error Rate:      {baseline_wer*100:.1f}% → {finetuned_wer*100:.1f}%  ({wer_improvement:.1f}% relative improvement)
  Character Error Rate: {baseline_cer*100:.1f}% → {finetuned_cer*100:.1f}%  ({cer_improvement:.1f}% relative improvement)

The personalized model runs entirely on-device:
  Runtime:   LiteRT-LM 0.10.1 (Q4_K_M quantization)
  Device:    {device_name}
  Latency:   ~{inference_latency_ms:.0f}ms average per utterance
  Internet:  Not required (fully offline)
""")

    return report
```

### Latency Benchmark (run on Android device)

```kotlin
// Add to MainActivity or a separate BenchmarkActivity
fun runLatencyBenchmark() {
    val testPhrases = listOf(
        "Send a message to mom",
        "Call my doctor",
        "Set an alarm for seven in the morning",
        "Read my messages",
        "Take a picture",
    )

    lifecycleScope.launch {
        val latencies = mutableListOf<Long>()

        // Use a pre-recorded test audio file (don't need real recording)
        val testAudio = loadTestAudio()  // FloatArray from assets

        repeat(10) {
            val start = System.currentTimeMillis()
            gemmaEngine.transcribe(testAudio)
            latencies.add(System.currentTimeMillis() - start)
        }

        val avgLatency = latencies.average()
        val p95Latency = latencies.sorted()[9]  // 95th percentile from 10 runs

        Log.d("Benchmark",
            "Avg: ${avgLatency.toInt()}ms | P95: ${p95Latency}ms | " +
            "Device: ${android.os.Build.MODEL}"
        )
    }
}
```

---

## 10. Submission Artifacts

### Required Files Checklist

```
GitHub Repository:
├── README.md               ← Clear, has badges, demo GIF
├── demo/
│   └── demo.gif            ← Screen recording of the app working
├── training/
│   └── train.ipynb         ← Your Kaggle notebook (exported)
├── android/
│   └── app/                ← Full Android project
├── data/
│   └── sentence_list.txt   ← The 195 sentences used
├── benchmarks/
│   └── benchmark_report.json
└── model_card.md           ← HuggingFace model card (copy)

HuggingFace:
├── YOUR_HF_USER/gemma4-speech-impairment-adapter/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── README.md           ← Model card with WER numbers
└── YOUR_HF_USER/gemma4-speech-impairment-gguf/
    └── gemma4-e4b-speech-q4km.gguf

YouTube: 3-minute video (see Section 11)
Live Demo: APK download link from GitHub Releases
```

### HuggingFace Model Card Template

```markdown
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
- fine-tuned
- on-device
language:
- en
pipeline_tag: automatic-speech-recognition
---

# Gemma 4 E4B — Personalized Dysarthric Speech Assistant

Fine-tuned using [Unsloth](https://unsloth.ai) on recordings from a single user
with dysarthria for the [Gemma 4 Good Hackathon](https://www.kaggle.com/competitions/gemma-4-good-hackathon).

## Performance

| Metric | Zero-Shot (Base) | Fine-Tuned | Improvement |
|--------|-----------------|------------|-------------|
| WER    | XX.X%           | X.X%       | XX% ↓       |
| CER    | XX.X%           | X.X%       | XX% ↓       |

Inference on OnePlus 12 (Snapdragon 8 Gen 3) via LiteRT-LM: **~XXXms** average

## Training Details

- Base model: `google/gemma-4-e4b-it`
- Framework: Unsloth LoRA (r=16, alpha=16)
- Training data: ~500 audio-transcript pairs (195 unique sentences + augmentation)
- Training time: ~45 minutes on Kaggle T4 GPU
- Quantization: Q4_K_M (GGUF)

## Deployment

```python
# Inference with llama.cpp
from llama_cpp import Llama
llm = Llama(model_path="gemma4-e4b-speech-q4km.gguf")
```

Runs fully offline on Android via LiteRT-LM. See the companion app repository.

## Intended Use

This model is designed to help people with dysarthria (speech impairment caused by
neurological conditions such as cerebral palsy, Parkinson's disease, ALS) control
their mobile phones via voice. The personalization approach dramatically reduces
word error rate compared to generic ASR systems.
```

---

## 11. Video Production Guide

### The 3-Minute Structure (180 seconds total)

```
[0:00–0:20] THE PROBLEM — 20 seconds
  Visual: Someone struggling to use phone voice assistant. 
          "Hey Siri" fails. Google fails. Frustration visible.
  Voiceover: "1 in 100 people live with dysarthria — a speech disorder
              that makes every voice assistant useless for them."

[0:20–0:45] THE USER — 25 seconds
  Visual: Interview with real user. They speak. You see their phone fail.
  Voiceover/On-screen text: "[Name], [condition]. Standard ASR WER: 72%"
  Let them try to say a simple command. Show the failure. 
  This is your emotional anchor.

[0:45–1:15] THE SOLUTION — 30 seconds
  Visual: App running on phone. User speaks. Transcription appears — correct.
  Screen: WER 72% → 14% after fine-tuning
  Voiceover: "VoiceBridge records 15 minutes of the user's speech, fine-tunes
              Gemma 4 E4B using Unsloth, and runs entirely on their device.
              No cloud. No data leaving the phone. Ever."

[1:15–2:00] THE DEMO — 45 seconds
  Visual: Real user operating phone with the app
  Show 3–4 commands actually working:
    - "Call my doctor" → phone dials
    - "Send a message to mom saying I'm home" → SMS sent
    - "Read the text on this sign" → camera points, text read aloud
  No cuts. Real time. No fake UI.
  Brief smile from user.

[2:00–2:30] THE TECH — 30 seconds  
  Screen recording of Kaggle notebook training
  Show: loss curve going down, WER benchmark table
  Text on screen:
    - "Gemma 4 E4B — Google DeepMind"
    - "Fine-tuned with Unsloth in 45 mins on a free T4 GPU"
    - "Runs offline: LiteRT-LM, Q4_K_M quantization"
    - "Published weights + benchmarks on HuggingFace"

[2:30–3:00] IMPACT — 30 seconds
  Visual: Return to user. Brief moment of them using the phone easily.
  Text on screen:
    - "160 million people have some form of speech impairment"
    - "This model personalizes in 15 minutes"
    - "Works on any mid-range Android — offline — free"
  Voiceover: "For [Name], this is the first phone assistant that actually 
              understands them."
  End card: GitHub link, HuggingFace link, team names
```

### Technical Recording Requirements

```
Video specs: 1080p minimum, landscape, 30fps
Audio: Clear voiceover (record in quiet room, phone mic is fine)
Screen recordings: Use Android's built-in screen recorder
Duration: Exactly under 3 minutes (aim for 2:50)
YouTube: Upload as Unlisted. Title: "VoiceBridge — Gemma 4 Good Hackathon"
```

### The Single Most Important Shot

Film the user's face when the app correctly understands them for the first time.
That reaction — surprise, relief, a laugh — is worth 10 points by itself.
Set this up deliberately. Film it properly.

---

## 12. Kaggle Writeup Template

*(Max 1,500 words. Use this structure exactly.)*

```markdown
# VoiceBridge: Personalized Speech Assistance for Dysarthric Users

## The Problem

1 in 100 people globally live with dysarthria — a motor speech disorder
caused by neurological conditions including cerebral palsy, Parkinson's disease,
and ALS. Every mainstream voice assistant (Siri, Google Assistant, Alexa,
Whisper) fails them, because all are trained exclusively on neurotypical speech.

For [User's first name], a [age]-year-old with [condition], using a phone voice
assistant has never worked. Word error rate on standard Google STT: [XX]%.
The commands that neurotypical users take for granted — calling family, sending
messages, setting alarms — require manual interaction that is difficult or
impossible given their motor limitations.

**VoiceBridge solves this by personalizing Gemma 4 E4B to a single user's voice.**

## Our Solution

VoiceBridge is a fully offline Android app that:

1. **Collects 15–20 minutes** of the user reading 195 phonetically balanced
   sentences through a guided recording interface
2. **Fine-tunes Gemma 4 E4B** on those recordings using Unsloth LoRA on a
   free Kaggle T4 GPU — completing in under 1 hour
3. **Deploys the personalized model on-device** via LiteRT-LM with Q4_K_M
   quantization — no internet connection required, ever
4. **Enables full phone control** via voice: send messages, make calls, set
   alarms, read text from camera

The personalized model understands this specific user's speech patterns. No
cloud. No data leaving the device. No subscription. Zero marginal cost after
the initial training run.

## Technical Architecture

**Model:** Gemma 4 E4B (instruction-tuned), chosen for:
- Native audio input via USM conformer encoder (E2B/E4B only)
- Runs in under 3GB RAM via LiteRT-LM Q4_K_M on flagship Android
- 128K context window for multi-turn conversation
- Apache 2.0 license — fully deployable without restrictions

**Fine-tuning pipeline (Unsloth):**
- LoRA rank: 16, alpha: 16
- QLoRA 4-bit quantization during training
- Gradient checkpointing (`use_gradient_checkpointing="unsloth"`)
- 3 epochs, learning rate 2e-4, AdamW 8-bit optimizer
- Training time: ~45 minutes on Kaggle T4 GPU

**Data augmentation:**
Starting from ~200 real recordings, we generated ~800 training pairs via:
- Speed perturbation (0.85×, 0.90×, 0.95×, 1.05×, 1.10×)
- Pitch shifting (±1 semitone)
- Mild additive noise (SNR ~30dB)

**Android deployment:**
- Runtime: LiteRT-LM 0.10.1
- Export: GGUF Q4_K_M via Unsloth
- Inference latency: ~[XXX]ms on [device name]
- Memory: ~[X.X]GB RAM

## Results

| Metric | Gemma 4 E4B (zero-shot) | VoiceBridge (fine-tuned) | Improvement |
|--------|------------------------|--------------------------|-------------|
| WER    | [XX.X]%                | [X.X]%                   | [XX]% ↓     |
| CER    | [XX.X]%                | [X.X]%                   | [XX]% ↓     |

The fine-tuned model was evaluated on a held-out set of 20 utterances not
seen during training. Published adapter weights and full benchmark details:
https://huggingface.co/[your-username]/gemma4-speech-impairment-adapter

## Impact

**Immediate:** [User's name] can now send messages, call contacts, and set
reminders via voice for the first time. Tasks that required 30+ seconds of
manual interaction complete in under 5 seconds.

**Scale:** An estimated 160 million people globally have speech or language
disabilities. The personalization pipeline requires only 15 minutes of the
user's own speech and runs in under 1 hour on free cloud compute. The
resulting model is 200MB and runs on any mid-range Android phone from 2023
onward — reaching approximately 85% of Android devices globally.

The open-source release (model weights, training code, Android app) means any
developer, NGO, or hospital can deploy this for their own users at zero cost.

## Gemma 4 Capabilities Used

- **Native audio input (E4B):** Direct speech processing without a separate
  ASR step, enabling end-to-end fine-tuning on audio-text pairs
- **On-device inference (LiteRT-LM):** Private, offline deployment
- **Function calling:** Structured intent parsing for phone action dispatch
- **140+ language support:** Pipeline generalizable to non-English users
- **Unsloth fine-tuning:** Q4_K_M LoRA on free T4 GPU in under 1 hour

## Repository

GitHub: https://github.com/[your-team]/voicebridge
HuggingFace: https://huggingface.co/[your-username]/gemma4-speech-impairment-adapter
Demo video: [YouTube link]
APK download: [GitHub Releases link]
```

---

## 13. Troubleshooting Reference

### Common Issues (Person A)

**OOM during training on Kaggle T4**
```python
# Fix 1: Reduce sequence length
max_seq_length = 1024  # down from 2048

# Fix 2: Ensure gradient checkpointing is on
use_gradient_checkpointing="unsloth"  # NOT just True

# Fix 3: Smaller batch
per_device_train_batch_size = 1
gradient_accumulation_steps = 4

# Fix 4: If still OOM, switch to E2B
model_name = "unsloth/gemma-4-e2b-it"  # 8GB VRAM instead of 10GB
```

**High loss at start (13–15 range) — this is NORMAL**
```
Unsloth docs explicitly state: loss of 13-15 at start for multimodal
Gemma 4 is a known quirk. Don't panic. Watch it decrease over training.
Target: loss < 1.0 by epoch 3 for clean audio data.
```

**WER not improving after fine-tuning**
```
Possible causes:
1. Audio quality bad — re-record in quieter environment
2. Too few training examples — collect more sentences
3. Learning rate too high — try 1e-4
4. Augmentation too aggressive — try augment=False first
5. Transcripts have typos — manually verify 10 random samples
```

**GGUF export fails**
```python
# Try save_pretrained_merged then export
model.save_pretrained_merged("merged_model", tokenizer)
# Then run llama.cpp conversion manually:
# python llama.cpp/convert_hf_to_gguf.py merged_model --outtype q4_K_M
```

---

### Common Issues (Person B)

**Model file too large for assets/ folder**
```
Problem: GGUF Q4_K_M for E4B is ~2.5GB. Android assets have size limits.
Fix: Download model at first launch from GitHub Releases or HuggingFace
     Store in app's external files directory, not assets/

val modelFile = File(getExternalFilesDir(null), "gemma4-e4b.gguf")
if (!modelFile.exists()) {
    downloadModel(
        url = "https://github.com/your-repo/releases/download/v1/gemma4-e4b-speech-q4km.gguf",
        destination = modelFile,
        onProgress = { progress -> updateDownloadProgress(progress) }
    )
}
```

**LiteRT-LM build errors**
```
Problem: Dependency conflict with existing TensorFlow Lite
Fix:
  - Exclude conflicting groups in build.gradle:
    implementation("com.google.ai.edge.litert:litert-lm:0.10.1") {
        exclude group: "org.tensorflow"
    }
  - Or use the standalone AAR from the GitHub release
```

**AudioRecord returns silence**
```kotlin
// Fix: Check AudioRecord state before reading
if (audioRecord?.state == AudioRecord.STATE_INITIALIZED) {
    audioRecord?.startRecording()
    // ...
} else {
    // Increase buffer size
    val bufferSize = AudioRecord.getMinBufferSize(...) * 4
}
```

**Inference runs but output is garbled**
```
Problem: Chat template mismatch between training and inference
Fix: Make sure you use EXACTLY the same chat template in Android
     as you used in training. Export the template from tokenizer:

tokenizer.chat_template  // copy this exact string
// Apply it in Android via the LiteRT-LM SDK's template config
```

---

## 14. Prize Strategy

### How to Win All Three Prizes

**Unsloth Special Prize ($10,000)**
Requirements per the hackathon:
- Best fine-tuned Gemma 4 model created with Unsloth
- Optimized for an impactful task
- Checklist:
  - [x] Use Unsloth for fine-tuning (not HuggingFace vanilla TRL)
  - [x] Publish fine-tuned weights to HuggingFace
  - [x] Include WER benchmark table in writeup
  - [x] State "fine-tuned with Unsloth" in writeup title and first paragraph
  - [x] Link HuggingFace model in writeup
  - [x] Unsloth training notebook is public in your repo

**Digital Equity & Inclusivity Track ($10,000)**
Requirements:
- [x] Real user with disability is central to the project (not a hypothetical)
- [x] Framing: "making technology accessible to people currently excluded"
- [x] Multilingual framing: mention the pipeline works for any of Gemma 4's 140 languages
- [x] Free and open-source: Apache 2.0, weights public, code public

**Main Track ($15,000–$50,000)**
The impact score (40 pts) is your differentiator. Frame clearly:
- WHO is harmed by the current state? (1-in-100 people, mainstream ASR fails them)
- HOW MUCH does it improve? (WER from 70% → 15% = quantified, not vague)
- WHAT CAN THEY NOW DO that they couldn't before? (call their mom)
- SCALE: 160 million people, runs on 85% of Androids, free

The video score (30 pts) is won or lost in the first 45 seconds.
The real user's moment of the app working is your nuclear weapon. Use it.

---

### Final Checklist Before Submission (May 16)

**Technical**
- [ ] Adapter weights published on HuggingFace (public)
- [ ] GGUF published on HuggingFace (public)
- [ ] Model card has WER benchmarks, training details, deployment instructions
- [ ] Training notebook is public (Kaggle or GitHub)
- [ ] Android app repo is public on GitHub
- [ ] APK downloadable from GitHub Releases
- [ ] benchmark_report.json in repo

**Submission Form**
- [ ] YouTube video URL (unlisted, no login required to view)
- [ ] GitHub repo URL
- [ ] HuggingFace model URL
- [ ] APK/demo URL
- [ ] Cover image (1280×720 recommended)
- [ ] Kaggle writeup: 1,200–1,500 words (stay in range)

**Video**
- [ ] Under 3 minutes
- [ ] Real user is in the video
- [ ] WER improvement is stated on screen
- [ ] App is shown working (not mocked)
- [ ] YouTube title: "VoiceBridge — Personalized Speech Assistant | Gemma 4 Good Hackathon"

**Writeup**
- [ ] Title mentions Gemma 4 + Unsloth + accessibility
- [ ] Benchmark table included
- [ ] HuggingFace link in writeup
- [ ] "Fine-tuned with Unsloth" stated explicitly
- [ ] Impact section has real numbers (population, WER improvement)
- [ ] Word count: 1,200–1,500 words

---

*Good luck. The app you're building will be the first voice assistant
that actually works for someone who's never had one.*
```
