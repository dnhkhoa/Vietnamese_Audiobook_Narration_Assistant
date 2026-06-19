from __future__ import annotations

from vietnamese_audiobook_text_frontend.segmenter import split_paragraphs, split_sentences


def test_normal_sentences() -> None:
    text = "Đây là câu một. Đây là câu hai."
    assert split_sentences(text) == ["Đây là câu một.", "Đây là câu hai."]


def test_question_and_exclamation() -> None:
    text = "Bạn đọc chưa? Tôi đọc rồi!"
    assert split_sentences(text) == ["Bạn đọc chưa?", "Tôi đọc rồi!"]


def test_paragraph_preservation() -> None:
    text = "Đoạn một.\n\nĐoạn hai."
    assert split_paragraphs(text) == ["Đoạn một.", "Đoạn hai."]


def test_dialogue_lines() -> None:
    text = "— Bạn đọc chưa?\n— Tôi đọc rồi."
    assert split_paragraphs(text) == ["— Bạn đọc chưa?", "— Tôi đọc rồi."]


def test_do_not_split_tp_hcm() -> None:
    text = "TP.HCM là thành phố lớn. Đây là trung tâm kinh tế."
    assert split_sentences(text) == [
        "TP.HCM là thành phố lớn.",
        "Đây là trung tâm kinh tế.",
    ]


def test_do_not_split_decimal_comma() -> None:
    text = "Tỷ lệ là 95,5%. Kết quả tốt."
    assert split_sentences(text) == ["Tỷ lệ là 95,5%.", "Kết quả tốt."]


def test_do_not_split_section_number() -> None:
    text = "Mục 1.1 còn hiệu lực. Đọc tiếp."
    assert split_sentences(text) == ["Mục 1.1 còn hiệu lực.", "Đọc tiếp."]


def test_do_not_split_version_like_number() -> None:
    text = "Phiên bản 2.3.4 ổn định. Không đổi."
    assert split_sentences(text) == ["Phiên bản 2.3.4 ổn định.", "Không đổi."]
