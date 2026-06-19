from __future__ import annotations

from pathlib import Path

import pandas as pd

from vietnamese_audiobook_text_frontend.dataset_builder import build_dataset, load_source_records


def test_txt_input(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("Chương 2.", encoding="utf-8")
    records, errors = load_source_records(path)
    assert records[0].source_id == "sample"
    assert errors == []


def test_csv_input(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text('source_id,text\ns1,"Ngày 02/06/2026."\n', encoding="utf-8")
    records, _ = load_source_records(path)
    assert records[0].source_id == "s1"


def test_jsonl_input(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    path.write_text('{"source_id":"s1","text":"SV đạt 15%."}\n', encoding="utf-8")
    records, _ = load_source_records(path)
    assert records[0].text == "SV đạt 15%."


def test_empty_duplicate_error_and_exports(tmp_path: Path) -> None:
    input_path = tmp_path / "sample.csv"
    output_dir = tmp_path / "processed"
    input_path.write_text(
        'source_id,text\ns1,"SV đạt 15%."\ns1,"SV đạt 15%."\ns2,""\n',
        encoding="utf-8",
    )

    summary = build_dataset(input_path, output_dir)

    assert summary.sentence_records == 1
    assert summary.skipped_duplicate_records == 1
    assert summary.skipped_empty_records == 1
    assert Path(summary.csv_path).exists()
    assert Path(summary.jsonl_path).exists()
    assert Path(summary.errors_path).exists()

    records_df = pd.read_csv(summary.csv_path)
    errors_df = pd.read_csv(summary.errors_path)
    assert records_df.loc[0, "source_id"] == "s1"
    assert "Empty text" in errors_df.loc[0, "reason"]
