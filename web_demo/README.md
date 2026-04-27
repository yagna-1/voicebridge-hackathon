# Browser Demo (No Android Required)

Use this when you cannot run Android Studio or local Android builds.

## What it provides

- Guided sentence recording in browser
- Upload and save recordings to `web_demo/recordings/raw`
- Typed command parser demo with intent/action preview

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r web_demo/requirements.txt
python3 web_demo/app.py
```

Open [http://localhost:7860](http://localhost:7860).

## Convert uploaded audio for training

```bash
python3 scripts/prepare_web_recordings.py \
  --input-dir web_demo/recordings/raw \
  --output-dir data/recordings_prepared
```

This requires `ffmpeg`.
