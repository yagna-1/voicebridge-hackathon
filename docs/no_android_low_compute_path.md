# No Android Studio + Low Compute Path

If you cannot use Android Studio or local GPU, use this route to still prepare a strong hackathon submission.

## 1) Collect Voice Data in Browser

Run the browser demo app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r web_demo/requirements.txt
python3 web_demo/app.py
```

Open [http://localhost:7860](http://localhost:7860) and:

- record guided sentences,
- upload each clip,
- verify command parsing in typed demo mode.

Recordings are saved to `web_demo/recordings/raw`.

## 2) Convert Recordings for Training

Install `ffmpeg` (locally or in cloud notebook), then:

```bash
python3 scripts/prepare_web_recordings.py \
  --input-dir web_demo/recordings/raw \
  --output-dir data/recordings_prepared
```

Output will be normalized as:

- `sentence_001.wav`
- `sentence_001.txt`
- ...

## 3) Train in Cloud (Kaggle/Colab)

Use cloud GPUs instead of local compute:

- Open `training/train.ipynb` in Kaggle.
- Upload prepared recordings.
- Use a lighter config if needed:
  - model: `unsloth/gemma-4-e2b-it`
  - `--no-augment` for faster first iteration
  - fewer epochs for smoke run, then full run.

Recommended first smoke run:

```bash
python3 training/train.py \
  --data-dir /kaggle/input/your-recordings \
  --model-name unsloth/gemma-4-e2b-it \
  --epochs 1 \
  --no-augment \
  --output-dir outputs_smoke
```

Then run full training with augmentation and 3 epochs.

## 4) Submission Strategy Without Native Android Build

If Android app build is blocked, submit a transparent prototype package:

- Browser data collection + command demo (`web_demo`)
- Training + benchmark reports (`training`, `benchmarks`)
- Model artifacts (Hugging Face)
- Video showing:
  - real user recording flow,
  - personalized transcription quality gains,
  - command parsing + action previews.

Be explicit in your writeup that the team implemented the Android architecture plan and validated core behavior through the browser prototype due tooling constraints.
