"""Load the text-frontend output back into ``SentenceRecord`` objects.

The text frontend (owned by another member) exports ``processed_records.csv``
and ``processed_records.jsonl``. This loader reconstructs the records so the
TTS layer can synthesize them. JSONL is preferred because it round-trips list
fields cleanly; CSV is also supported for convenience.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord

_LIST_FIELDS = ("normalization_actions", "warnings")


def _coerce_list_field(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    return [str(item) for item in parsed] if isinstance(parsed, list) else [str(parsed)]


def load_sentence_records(input_path: str | Path) -> list[SentenceRecord]:
    """Load sentence records from a processed CSV or JSONL file."""

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed records file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[SentenceRecord] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    records.append(SentenceRecord.model_validate(json.loads(line)))
        return records

    if suffix == ".csv":
        dataframe = pd.read_csv(path, dtype=str, keep_default_na=False)
        records = []
        for _, row in dataframe.iterrows():
            payload = row.to_dict()
            for field in _LIST_FIELDS:
                if field in payload:
                    payload[field] = _coerce_list_field(payload[field])
            records.append(SentenceRecord.model_validate(payload))
        return records

    raise ValueError(f"Unsupported processed format: {suffix}. Expected .csv or .jsonl")
