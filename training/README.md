# Training Pipeline

This folder contains the Unsloth fine-tuning pipeline for personalized speech adaptation.

## Files

- `requirements.txt`: local environment dependencies
- `train.py`: end-to-end CLI pipeline
- `train.ipynb`: Kaggle-friendly notebook scaffold that calls the same logic

## Dataset Format

Input directory must contain paired files:

```text
sentence_001.wav
sentence_001.txt
sentence_002.wav
sentence_002.txt
...
```

- Audio: 16kHz mono WAV
- Transcript: one sentence per TXT file

## Local Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt

python training/train.py \
  --data-dir /path/to/recordings \
  --output-dir training/outputs
```

## Kaggle Run (Recommended)

1. Upload this repository as a Kaggle notebook source.
2. Add your recordings dataset.
3. Open `train.ipynb`.
4. Set `DATA_DIR` in notebook cell.
5. Run all cells.

## Outputs

Generated in `--output-dir`:

- `adapter/` (LoRA adapter + tokenizer)
- `gguf/` (optional quantized export)
- `training_report.json` (metrics summary)
