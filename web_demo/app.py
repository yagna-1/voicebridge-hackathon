#!/usr/bin/env python3
"""Browser-based fallback demo when Android Studio is unavailable."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

REPO_ROOT = Path(__file__).resolve().parent.parent
SENTENCE_FILE = REPO_ROOT / "data" / "sentence_list.txt"
RAW_RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings" / "raw"

app = Flask(__name__, template_folder="templates", static_folder="static")


def load_sentences() -> list[dict[str, str]]:
    sentences: list[dict[str, str]] = []
    for line in SENTENCE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", maxsplit=1)
        if len(parts) != 2:
            continue
        sentences.append({"id": parts[0], "text": parts[1]})
    return sentences


SENTENCES = load_sentences()


def parse_intent(text: str) -> dict[str, Any]:
    lowered = text.strip().lower()
    if not lowered:
        return {"intent": "UNKNOWN", "params": {}, "action_preview": "No command detected."}

    if "send" in lowered and "message" in lowered:
        recipient = extract_after_keyword(lowered, "to")
        message = extract_after_keyword(lowered, "saying")
        params = {}
        if recipient:
            params["recipient"] = recipient
        if message:
            params["message_text"] = message
        preview = f"Would open SMS compose for {recipient or 'target contact'}."
        return {"intent": "SEND_MESSAGE", "params": params, "action_preview": preview}

    if lowered.startswith("call ") or " call " in lowered:
        contact = extract_after_keyword(lowered, "call")
        return {
            "intent": "CALL",
            "params": {"contact_name": contact} if contact else {},
            "action_preview": f"Would open dialer for {contact or 'target contact'}.",
        }

    if "alarm" in lowered or "reminder" in lowered:
        time_value = extract_after_keyword(lowered, "for")
        return {
            "intent": "SET_ALARM",
            "params": {"time": time_value} if time_value else {},
            "action_preview": f"Would create alarm for {time_value or 'requested time'}.",
        }

    if "read" in lowered and "message" in lowered:
        return {
            "intent": "READ_MESSAGES",
            "params": {},
            "action_preview": "Would open messages and read latest content.",
        }

    if lowered.startswith("open ") or "open " in lowered:
        app_name = extract_after_keyword(lowered, "open")
        return {
            "intent": "OPEN_APP",
            "params": {"app_name": app_name} if app_name else {},
            "action_preview": f"Would open app: {app_name or 'requested app'}.",
        }

    if "take a photo" in lowered or "take a picture" in lowered or "camera" in lowered:
        return {"intent": "TAKE_PHOTO", "params": {}, "action_preview": "Would open camera capture flow."}

    if "read text" in lowered or "read this" in lowered or "sign" in lowered:
        return {"intent": "READ_TEXT", "params": {}, "action_preview": "Would start camera text-reading mode."}

    return {"intent": "UNKNOWN", "params": {}, "action_preview": "Command not recognized."}


def extract_after_keyword(text: str, keyword: str) -> str | None:
    idx = text.find(keyword)
    if idx < 0:
        return None
    raw = text[idx + len(keyword) :].strip()
    if not raw:
        return None
    for prefix in ("the ", "a ", "an "):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break
    return raw.strip() or None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/sentences")
def sentences():
    return jsonify({"count": len(SENTENCES), "items": SENTENCES})


@app.post("/api/upload_recording")
def upload_recording():
    sentence_id = (request.form.get("sentence_id") or "").strip()
    transcript = (request.form.get("transcript") or "").strip()
    audio_file = request.files.get("audio")

    if not sentence_id or not transcript or audio_file is None:
        return jsonify({"ok": False, "error": "Missing sentence_id, transcript, or audio file."}), 400

    RAW_RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".webm"
    if audio_file.filename and "." in audio_file.filename:
        ext = "." + audio_file.filename.rsplit(".", 1)[1].lower()

    timestamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    stem = f"sentence_{sentence_id}_{timestamp}"
    audio_path = RAW_RECORDINGS_DIR / f"{stem}{ext}"
    txt_path = RAW_RECORDINGS_DIR / f"{stem}.txt"

    audio_file.save(audio_path)
    txt_path.write_text(transcript, encoding="utf-8")

    return jsonify(
        {
            "ok": True,
            "audio_path": str(audio_path.relative_to(REPO_ROOT)),
            "transcript_path": str(txt_path.relative_to(REPO_ROOT)),
            "note": "Use scripts/prepare_web_recordings.py to convert to 16k mono WAV.",
        }
    )


@app.post("/api/parse_command")
def parse_command_endpoint():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    return jsonify(parse_intent(text))


@app.get("/api/health")
def health():
    return jsonify(
        {
            "ok": True,
            "sentences_loaded": len(SENTENCES),
            "recordings_dir": str(RAW_RECORDINGS_DIR.relative_to(REPO_ROOT)),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
