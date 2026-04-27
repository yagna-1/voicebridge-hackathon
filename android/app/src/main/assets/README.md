# Android Assets

## Included

- `sentence_list.txt`: recording prompts used by `DataCollectionActivity`.

## Model File

Do not commit large model binaries to git by default.

Place your quantized model at runtime in app external files directory:

- Expected filename: `gemma4-e4b-q4km.litertlm` (or your chosen file)
- Suggested source: GitHub Release or Hugging Face download on first launch

Update `GemmaInferenceEngine` if you use a different filename or location.
