# Vietnamese Audiobook Narration Assistant

A Vietnamese text frontend for audiobook-oriented text-to-speech pipelines.

## Project overview

This repository provides the text-processing layer needed before Vietnamese text is sent to a speech system. It cleans raw text, applies Unicode normalization, expands common non-standard words, segments paragraphs and sentences, and exports structured sentence records for dataset preparation.

## Motivation

Vietnamese audiobook narration needs predictable text frontend behavior. Dates, numbers, abbreviations, percentages, currency values, dialogue lines, and chapter markers should be expanded consistently before any downstream model or annotation workflow consumes the text.

## Features

- Unicode NFC cleaning while preserving Vietnamese diacritics.
- Rule-based Vietnamese expansion for integers, decimal comma values, dates, times, percentages, currency values, audiobook labels, and supported section references.
- CSV-driven abbreviation expansion with longest match first.
- Paragraph and sentence segmentation that avoids common false splits such as `TP.HCM`, `95,5`, `1.1`, and `2.3.4`.
- Pydantic sentence records with deterministic IDs and provenance fields.
- TXT, CSV, and JSONL input support.
- CSV and JSONL processed dataset export.
- CLI commands for one-off text normalization and batch processing.

## Scope

The implementation covers only the Vietnamese text frontend:

```text
Raw Vietnamese text
-> text cleaning
-> Unicode normalization
-> non-standard word normalization
-> sentence and paragraph segmentation
-> structured output
-> CSV/JSONL dataset export
```

## Non-goals

This project does not implement TTS models, VITS, StyleTTS2, model fine-tuning, speech generation, audio processing, pause prediction, prosody control, audio stitching, a web application, a database, or authentication.

## Processing pipeline

Input files are loaded as source records, validated, deduplicated, cleaned, segmented into paragraphs and sentences, normalized, converted to structured records, and exported to:

- `processed_records.csv`
- `processed_records.jsonl`
- `processing_errors.csv`

Failed records are written to the error report with a concise reason.

## Project structure

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── raw/.gitkeep
│   ├── processed/.gitkeep
│   └── samples/
├── resources/abbreviations.csv
├── src/vietnamese_audiobook_text_frontend/
├── tests/
├── main.py
├── pyproject.toml
└── README.md
```

## Installation

Use Python 3.11 or newer.

```bash
python -m pip install -e ".[dev]"
```

## CLI usage

Normalize one text string:

```bash
python main.py normalize --text "Chương 2. Ngày 02/06/2026, SV đạt 95,5%."
```

Process a file:

```bash
python main.py process --input data/samples/sample_transcripts.csv --output data/processed
```

Supported input formats:

- `.txt`
- `.csv` with `source_id,text`
- `.jsonl` with `source_id` and `text` keys

## Examples

Input:

```text
Ngày 02/06/2026, SV ngành CNTT tại TP.HCM đạt 95,5% mục tiêu.
```

Normalized output:

```text
Ngày hai tháng sáu năm hai nghìn không trăm hai mươi sáu, sinh viên ngành Công nghệ thông tin tại Thành phố Hồ Chí Minh đạt chín mươi lăm phẩy năm phần trăm mục tiêu.
```

## Structured output format

Each sentence record includes:

```json
{
  "record_id": "stable-deterministic-id",
  "source_id": "sample-001",
  "paragraph_id": 1,
  "sentence_id": 1,
  "raw_text": "Ngày 02/06/2026, SV đạt 95,5%.",
  "cleaned_text": "Ngày 02/06/2026, SV đạt 95,5%.",
  "normalized_text": "Ngày hai tháng sáu năm hai nghìn không trăm hai mươi sáu, sinh viên đạt chín mươi lăm phẩy năm phần trăm.",
  "word_count": 18,
  "character_count": 128,
  "ending_punctuation": ".",
  "is_paragraph_end": true,
  "is_title": false,
  "is_dialogue": false,
  "normalization_actions": [
    "date_expansion",
    "abbreviation_expansion",
    "percentage_expansion"
  ],
  "warnings": []
}
```

The `record_id` is generated from a stable hash of `source_id`, `paragraph_id`, `sentence_id`, and sentence text.

## Adding abbreviations

Edit `resources/abbreviations.csv`:

```csv
abbreviation,expanded
TTS,chuyển văn bản thành giọng nói
NLP,xử lý ngôn ngữ tự nhiên
```

The normalizer loads this file at runtime. Longer abbreviations are matched first, and abbreviations are not expanded inside larger words.

## Running tests

```bash
pytest
```

## Ruff commands

```bash
ruff check .
ruff format --check .
ruff format .
```

## Optional external baseline

The internal deterministic normalizer works without external NLP packages. A real VietNormalizer package can be compared as an optional external baseline only after its installed package metadata and public API are verified in the local environment. It is not a required dependency.

## Known limitations

- Number expansion is deterministic and rule-based, not context-aware linguistic analysis.
- The abbreviation dictionary is intentionally small and should be extended for each corpus.
- Sentence segmentation handles common audiobook text cases but is not a full Vietnamese discourse parser.
- Invalid dates and times are preserved with warnings rather than corrected.

## Future work

- Add corpus-specific abbreviation packs.
- Add configurable normalization policies.
- Add richer validation reports for large dataset preparation jobs.
- Compare output against verified external Vietnamese normalization tools when available.
