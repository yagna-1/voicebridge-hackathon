# Hackathon Execution Checklist

Use this as your daily working board. Keep one owner per checkbox.

## Week 1: Data + Setup

### ML Lead
- [ ] Validate Kaggle GPU environment and Unsloth installation
- [ ] Run baseline zero-shot WER/CER on validation samples
- [ ] Prepare audio-transcript dataset structure (`.wav` + `.txt`)
- [ ] Validate train/val split and dataset quality

### Android Lead
- [ ] Build and run `DataCollectionActivity`
- [ ] Request and validate microphone permissions
- [ ] Save correctly named WAV + transcript pairs
- [ ] Confirm recording quality on target device

### Fallback (No Android Studio)
- [ ] Run browser demo (`web_demo/app.py`) and collect recordings
- [ ] Convert browser audio with `scripts/prepare_web_recordings.py`
- [ ] Use typed command demo for repeatable feature walkthrough video

### Product/Video Lead
- [ ] Identify and onboard real user participant
- [ ] Complete consent flow and recording plan
- [ ] Capture first and second recording sessions
- [ ] Start collecting before/after qualitative notes

## Week 2: Fine-Tuning + Core App

### ML Lead
- [ ] Run first LoRA fine-tune
- [ ] Evaluate WER/CER delta vs baseline
- [ ] Iterate hyperparameters if WER gains are low
- [ ] Export best adapter and quantized model artifact

### Android Lead
- [ ] Integrate inference flow in `MainActivity`
- [ ] Implement capture -> transcribe -> intent -> action flow
- [ ] Add robust error states and status indicators
- [ ] Validate offline behavior with no internet

### Fallback (No Android Studio)
- [ ] Focus on cloud training metrics and browser-based prototype UX
- [ ] Validate command parsing/action preview scenarios in web demo

### Product/Video Lead
- [ ] Gather user feedback on first personalized model output
- [ ] Draft video narrative and storyboard
- [ ] Begin README impact section draft

## Week 3: Product Polish + Proof

### ML Lead
- [ ] Lock final model and metrics
- [ ] Publish adapter + quantized model to Hugging Face
- [ ] Draft benchmark and methods narrative for writeup

### Android Lead
- [ ] Stabilize 3+ key actions (call/message/alarm)
- [ ] Add guardrails for uncertain intent parsing
- [ ] Run latency benchmark script on real device
- [ ] Record clean screen captures for demo

### Product/Video Lead
- [ ] Film full before/after sequence with real user
- [ ] Add metrics overlays and key narrative claims
- [ ] Validate all public links and assets

## Week 4: Submission Hardening

### Team-wide
- [ ] Final pass on technical claims and evidence consistency
- [ ] Verify all links in writeup and README
- [ ] Ensure all deliverables are public and accessible
- [ ] Dry-run submission 48 hours before deadline

## Readiness Gates

- [ ] WER/CER improvement is measured and reproducible
- [ ] End-to-end on-device demo works without internet
- [ ] Video is under 3 minutes with real user proof
- [ ] Kaggle writeup stays within word count and includes links
