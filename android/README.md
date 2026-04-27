# Android App Setup

## Prerequisites

- Android Studio Meerkat or newer
- JDK 17
- Physical Android device (API 29+)

## Open Project

1. Open `android/` in Android Studio.
2. Let Gradle sync complete.
3. Run the `app` module on a connected device.

## Main Flows

- `MainActivity`: voice capture -> transcription -> intent -> phone action
- `DataCollectionActivity`: guided recording for personalized dataset creation
- `MainActivity` demo mode: typed command -> intent -> action (for reliable walkthrough/demo)

## Model Integration

Current scaffold expects:

- File: `gemma4-e4b-q4km.litertlm`
- Location: app external files directory

The app now includes a built-in downloader button.

Before using it, set your model URL in:

- `app/src/main/java/com/voicebridge/speechassist/model/ModelDownloadConfig.kt`

Set `MODEL_URL` to a public direct download URL (Hugging Face or GitHub Release asset).

You can still preload the model manually if preferred.

After placing the model file, wire your final LiteRT-LM inference API calls in:

- `app/src/main/java/com/voicebridge/speechassist/inference/GemmaInferenceEngine.kt`

## Current Inference Status

- Runtime first attempts the official `com.google.ai.edge.litertlm` engine/conversation API.
- Legacy reflection adapter remains as fallback for older LiteRT-LM package variants.
- Command parsing uses LiteRT generation when available, with deterministic fallback.
- Audio transcription now sends WAV bytes through the modern runtime when supported by model/runtime.

## Permissions

Requested at runtime:

- `RECORD_AUDIO`
- `READ_CONTACTS`
- `CAMERA`

Declared in manifest:

- `INTERNET` (for model download)
