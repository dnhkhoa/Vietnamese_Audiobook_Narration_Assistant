# Audio stitching and pause prediction

This package implements the **pause and stitching** stage of the audiobook pipeline. It consumes per-sentence WAV files from the TTS layer and merges them into a single audiobook with natural-sounding pauses based on text metadata.

## Pipeline position

```
text frontend  ->  TTS synthesize  ->  per-sentence WAV  ->  [THIS PACKAGE]  ->  audiobook WAV
```

## Features

- **Rule-based pause prediction** from sentence metadata:
  - `ending_punctuation`: period, comma, semicolon, question, exclamation
  - `is_paragraph_end`: longer pause between paragraphs
  - `is_dialogue`: dialogue-specific pause
  - `is_title`: title/section header pause
- **Natural silence generation** with configurable durations
- **Fade-in/fade-out** to prevent audio clicks
- **Per-pause metrics** reporting total pause time and audio statistics

## Pause configuration

Default pause durations (seconds):

| Event | Duration |
|-------|----------|
| Comma | 0.12 |
| Period/Question/Exclamation | 0.22 |
| Semicolon/Colon | 0.18 |
| Paragraph end | 0.45 |
| Dialogue line | 0.25 |
| Title/Section | 0.40 |
| Default | 0.08 |

## Installation

Install with TTS extra (required):

```bash
python -m pip install -e ".[tts]"
```

If TTS is already installed, just use the existing environment.

## CLI usage

### Basic stitching

Merge per-sentence WAV files with default pause configuration:

```bash
python -m audio_stitcher stitch \
    --records data/processed/processed_records.jsonl \
    --audio-dir data/audio/normal \
    --output data/audiobook/audiobook_normal.wav
```

### Custom pause configuration

Override individual pause durations:

```bash
python -m audio_stitcher stitch \
    --records data/processed/processed_records.jsonl \
    --audio-dir data/audio/normal \
    --output data/audiobook/audiobook_normal.wav \
    --pause-period 0.30 \
    --pause-paragraph 0.50 \
    --pause-comma 0.15
```

### Disable fade effects (optional)

By default, 10ms fade-in/fade-out is applied to prevent clicks. To disable:

```bash
python -m audio_stitcher stitch \
    --records data/processed/processed_records.jsonl \
    --audio-dir data/audio/normal \
    --output data/audiobook/audiobook_no_fade.wav \
    --apply-fade=False
```

## Python API

### Basic usage

```python
from audio_stitcher import stitch_from_files

result = stitch_from_files(
    records_path="data/processed/processed_records.jsonl",
    audio_dir="data/audio/normal",
    output_path="data/audiobook/audiobook.wav",
)

print(f"Total duration: {result.total_duration_seconds}s")
print(f"Pause time: {result.total_pauses_seconds}s")
```

### Custom pause configuration

```python
from audio_stitcher import stitch_from_files, PauseConfig

config = PauseConfig(
    pause_period=0.30,
    pause_paragraph=0.50,
    pause_comma=0.15,
)

result = stitch_from_files(
    records_path="data/processed/processed_records.jsonl",
    audio_dir="data/audio/normal",
    output_path="data/audiobook/audiobook.wav",
    pause_config=config,
)
```

### Advanced usage

```python
from audio_stitcher import stitch_audiobook, PauseConfig
from vietnamese_tts.loader import load_sentence_records

# Load records
records = load_sentence_records("data/processed/processed_records.jsonl")

# Stitch with custom config
config = PauseConfig(
    pause_period=0.25,
    pause_paragraph=0.40,
)

result = stitch_audiobook(
    records=records,
    audio_dir="data/audio/normal",
    output_path="data/audiobook/final.wav",
    pause_config=config,
    apply_fade=True,
)

print(result.model_dump_json(indent=2))
```

## Output format

Stitching produces:
- `audiobook.wav` — final merged audiobook
- JSON output with metrics:
  - `total_duration_seconds` — full audiobook length
  - `total_sentences` — number of sentences included
  - `total_pauses_seconds` — sum of all pause durations
  - `paragraph_count` — number of unique paragraphs

## Known limitations

- Pause durations are rule-based and fixed; machine learning classifiers could improve naturalness.
- No support for speaker-specific pause strategies.
- Fade effects use fixed 10ms duration; could be made configurable.

## Future work

- Train a pause predictor classifier from real audiobook data.
- Support multiple reading styles with pause adjustments.
- Add prosody-aware pause scaling (e.g., slower reading = longer pauses).
- Implement silence normalization across different audio sources.

## Notes

- Input WAV files should have consistent sample rate (typically 16 kHz from TTS layer).
- Output will be normalized to prevent hard clipping.
- Fade-in/fade-out use 10ms duration by default to balance audio quality and click reduction.
