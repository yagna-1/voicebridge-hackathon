# Data Folder

## Files

- `sentence_list.txt`: 195 prompts for guided user recording.

Each line is:

```text
<3-digit-id>\t<sentence>
```

Example:

```text
001	The birch canoe slid on the smooth planks
```

## Recording Output Convention

For sentence ID `001`:

- Audio: `sentence_001.wav` (16kHz, mono, PCM16)
- Transcript: `sentence_001.txt` (plain text, exact sentence content)

## Notes

- Keep a consistent microphone distance across sessions.
- Re-record clips with clipping, low volume, or high background noise.
- Collect at least 2 passes when possible for robust adaptation.
