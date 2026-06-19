from __future__ import annotations

from pathlib import Path

from vietnamese_audiobook_text_frontend.normalizer import normalize_text, number_to_words


def test_integer_number() -> None:
    assert number_to_words(15) == "mười lăm"
    assert number_to_words(2026) == "hai nghìn không trăm hai mươi sáu"


def test_decimal_comma() -> None:
    result = normalize_text("Tỷ lệ là 95,5.")
    assert "chín mươi lăm phẩy năm" in result.normalized_text
    assert "decimal_expansion" in result.actions


def test_thousands_separator() -> None:
    result = normalize_text("Có 120.000 lượt đọc.")
    assert "một trăm hai mươi nghìn" in result.normalized_text


def test_valid_date() -> None:
    result = normalize_text("Ngày 02/06/2026.")
    assert "Ngày hai tháng sáu năm hai nghìn không trăm hai mươi sáu" in result.normalized_text
    assert "Ngày ngày" not in result.normalized_text
    assert "date_expansion" in result.actions


def test_invalid_date_warning() -> None:
    result = normalize_text("Ngày 31/02/2026.")
    assert "31/02/2026" in result.normalized_text
    assert result.warnings


def test_time() -> None:
    result = normalize_text("Bắt đầu lúc 08:05.")
    assert "tám giờ năm phút" in result.normalized_text
    assert "time_expansion" in result.actions


def test_percentage() -> None:
    result = normalize_text("Đạt 95,5%.")
    assert "chín mươi lăm phẩy năm phần trăm" in result.normalized_text
    assert "percentage_expansion" in result.actions


def test_vietnamese_currency() -> None:
    result = normalize_text("Giá là 1.250.000 VNĐ.")
    assert "một triệu hai trăm năm mươi nghìn đồng" in result.normalized_text
    assert "currency_expansion" in result.actions


def test_abbreviation_expansion() -> None:
    result = normalize_text("SV học CNTT tại TP.HCM.")
    assert "sinh viên" in result.normalized_text
    assert "Công nghệ thông tin" in result.normalized_text
    assert "Thành phố Hồ Chí Minh" in result.normalized_text
    assert "abbreviation_expansion" in result.actions


def test_longest_abbreviation_match(tmp_path: Path) -> None:
    abbreviation_file = tmp_path / "abbreviations.csv"
    abbreviation_file.write_text(
        "abbreviation,expanded\nABC,ngắn\nABC.DEF,dài\n",
        encoding="utf-8",
    )
    result = normalize_text("ABC.DEF là ví dụ.", abbreviations_path=abbreviation_file)
    assert result.normalized_text.startswith("dài")


def test_chapter_expression() -> None:
    result = normalize_text("Chương 2")
    assert result.normalized_text == "Chương hai"
    assert "audiobook_expression_expansion" in result.actions


def test_section_expression() -> None:
    result = normalize_text("Mục 1.1")
    assert result.normalized_text == "Mục một chấm một"
    assert "section_expression_expansion" in result.actions


def test_warning_generation_for_invalid_time() -> None:
    result = normalize_text("Lúc 25:70.")
    assert "25:70" in result.normalized_text
    assert result.warnings
