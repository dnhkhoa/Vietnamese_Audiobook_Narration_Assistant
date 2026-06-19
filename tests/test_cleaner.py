from __future__ import annotations

import unicodedata

import pytest

from vietnamese_audiobook_text_frontend.cleaner import clean_text


def test_unicode_nfc() -> None:
    decomposed = "a\u0300"
    assert clean_text(decomposed) == unicodedata.normalize("NFC", decomposed)


def test_duplicate_spaces_and_punctuation_spacing() -> None:
    text = "  Ngày   02/06/2026 , doanh thu tăng 15% . "
    assert clean_text(text) == "Ngày 02/06/2026, doanh thu tăng 15%."


def test_paragraph_preservation() -> None:
    text = "Đoạn một.\n\n\nĐoạn hai."
    assert clean_text(text) == "Đoạn một.\n\nĐoạn hai."


def test_invalid_input_type() -> None:
    with pytest.raises(TypeError, match="expects str"):
        clean_text(123)  # type: ignore[arg-type]
