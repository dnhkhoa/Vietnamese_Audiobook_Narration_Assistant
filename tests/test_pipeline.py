from __future__ import annotations

from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records
from vietnamese_audiobook_text_frontend.schemas import SentenceRecord


def test_deterministic_record_id() -> None:
    text = "Ngày 02/06/2026, SV đạt 95,5%."
    first = build_sentence_records("sample-001", text)[0]
    second = build_sentence_records("sample-001", text)[0]
    assert first.record_id == second.record_id


def test_structured_schema_validation() -> None:
    record = build_sentence_records("sample-001", "Chương 2.")[0]
    assert isinstance(record, SentenceRecord)
    assert record.normalized_text == "Chương hai."


def test_full_end_to_end_example() -> None:
    text = """Chương 2

Ngày 02/06/2026, SV ngành CNTT tại TP.HCM đạt 95,5% mục tiêu.
Giá tài liệu là 120.000đ.

— Bạn đã đọc Mục 1.1 chưa?
— Tôi sẽ đọc vào lúc 14:30."""
    records = build_sentence_records("sample-001", text)
    assert len(records) == 5
    assert records[0].is_title
    assert "date_expansion" in records[1].normalization_actions
    assert "abbreviation_expansion" in records[1].normalization_actions
    assert "percentage_expansion" in records[1].normalization_actions
    assert "currency_expansion" in records[2].normalization_actions
    assert records[3].is_dialogue
    assert "section_expression_expansion" in records[3].normalization_actions
    assert "time_expansion" in records[4].normalization_actions
