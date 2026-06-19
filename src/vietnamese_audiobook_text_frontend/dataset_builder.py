"""Dataset loading and export utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records
from vietnamese_audiobook_text_frontend.schemas import (
    ProcessingError,
    ProcessingSummary,
    SourceRecord,
)


def _string_or_empty(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def load_source_records(input_path: str | Path) -> tuple[list[SourceRecord], list[ProcessingError]]:
    """Load source records from TXT, CSV, or JSONL input."""

    path = Path(input_path)
    errors: list[ProcessingError] = []
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [SourceRecord(source_id=path.stem, text=path.read_text(encoding="utf-8"))], errors

    if suffix == ".csv":
        dataframe = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"source_id", "text"}
        missing = required.difference(dataframe.columns)
        if missing:
            raise ValueError(f"CSV input is missing required columns: {sorted(missing)}")
        records = [
            SourceRecord(
                source_id=_string_or_empty(row["source_id"]).strip(),
                text=_string_or_empty(row["text"]),
            )
            for _, row in dataframe.iterrows()
        ]
        return records, errors

    if suffix == ".jsonl":
        records: list[SourceRecord] = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    records.append(
                        SourceRecord(
                            source_id=_string_or_empty(payload.get("source_id")).strip(),
                            text=_string_or_empty(payload.get("text")),
                        )
                    )
                except (json.JSONDecodeError, AttributeError) as exc:
                    errors.append(
                        ProcessingError(row_number=line_number, reason=f"Invalid JSONL row: {exc}")
                    )
        return records, errors

    raise ValueError(f"Unsupported input format: {suffix}. Expected .txt, .csv, or .jsonl")


def _filter_records(
    records: list[SourceRecord],
    errors: list[ProcessingError],
) -> tuple[list[SourceRecord], int, int]:
    filtered: list[SourceRecord] = []
    seen: set[tuple[str, str]] = set()
    empty_count = 0
    duplicate_count = 0

    for row_number, record in enumerate(records, start=1):
        source_id = record.source_id.strip()
        text = record.text.strip()
        if not source_id:
            errors.append(
                ProcessingError(row_number=row_number, reason="Missing source_id", text=record.text)
            )
            empty_count += 1
            continue
        if not text:
            errors.append(
                ProcessingError(source_id=source_id, row_number=row_number, reason="Empty text")
            )
            empty_count += 1
            continue
        key = (source_id, text)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        filtered.append(SourceRecord(source_id=source_id, text=text))
    return filtered, empty_count, duplicate_count


def _records_to_dataframe(records: list[Any]) -> pd.DataFrame:
    return pd.DataFrame([record.model_dump(mode="json") for record in records])


def build_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    abbreviations_path: str | Path | None = None,
) -> ProcessingSummary:
    """Load source text, build sentence records, and export CSV/JSONL outputs."""

    path = Path(input_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loaded_records, errors = load_source_records(path)
    filtered_records, empty_count, duplicate_count = _filter_records(loaded_records, errors)

    sentence_records = []
    for record in filtered_records:
        try:
            sentence_records.extend(
                build_sentence_records(
                    record.source_id,
                    record.text,
                    abbreviations_path=abbreviations_path,
                )
            )
        except (TypeError, ValueError) as exc:
            errors.append(
                ProcessingError(source_id=record.source_id, reason=str(exc), text=record.text)
            )

    csv_path = output / "processed_records.csv"
    jsonl_path = output / "processed_records.jsonl"
    errors_path = output / "processing_errors.csv"

    records_df = _records_to_dataframe(sentence_records)
    if not records_df.empty:
        records_df.to_csv(csv_path, index=False, encoding="utf-8")
        with jsonl_path.open("w", encoding="utf-8") as file:
            for sentence_record in sentence_records:
                file.write(sentence_record.model_dump_json() + "\n")
    else:
        pd.DataFrame().to_csv(csv_path, index=False, encoding="utf-8")
        jsonl_path.write_text("", encoding="utf-8")

    errors_df = _records_to_dataframe(errors)
    if errors_df.empty:
        errors_df = pd.DataFrame(columns=["source_id", "row_number", "reason", "text"])
    errors_df.to_csv(errors_path, index=False, encoding="utf-8")

    return ProcessingSummary(
        input_path=str(path),
        output_dir=str(output),
        input_records=len(loaded_records),
        skipped_empty_records=empty_count,
        skipped_duplicate_records=duplicate_count,
        sentence_records=len(sentence_records),
        errors=len(errors),
        csv_path=str(csv_path),
        jsonl_path=str(jsonl_path),
        errors_path=str(errors_path),
    )
