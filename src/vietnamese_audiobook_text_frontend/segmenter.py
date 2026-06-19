"""Paragraph and sentence segmentation for Vietnamese text."""

from __future__ import annotations

import re

from vietnamese_audiobook_text_frontend.cleaner import clean_text

_DIALOGUE_MARKERS = ("—", "–", "-")


def split_paragraphs(text: str) -> list[str]:
    """Split cleaned text into paragraphs while keeping dialogue lines separate."""

    cleaned = clean_text(text)
    if not cleaned:
        return []

    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", cleaned):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if any(line.startswith(_DIALOGUE_MARKERS) for line in lines):
            paragraphs.extend(lines)
        else:
            paragraphs.append(" ".join(lines))
    return paragraphs


def _is_decimal_or_section(text: str, index: int) -> bool:
    previous_char = text[index - 1] if index > 0 else ""
    next_char = text[index + 1] if index + 1 < len(text) else ""
    return previous_char.isdigit() and next_char.isdigit()


def _is_abbreviation_period(text: str, index: int) -> bool:
    previous = text[:index]
    following = text[index + 1 :]
    previous_token_match = re.search(r"([A-ZĐ]{1,5})$", previous)
    following_token_match = re.match(r"([A-ZĐ]{1,5})(?:\.|[^\wÀ-ỹĐđ]|$)", following)
    return bool(previous_token_match and following_token_match)


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences without breaking common numeric forms."""

    cleaned = clean_text(paragraph)
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    index = 0
    while index < len(cleaned):
        char = cleaned[index]
        boundary_end: int | None = None
        if cleaned.startswith("...", index):
            boundary_end = index + 3
            index += 2
        elif char == "…" or char in {"?", "!"}:
            boundary_end = index + 1
        elif char == "." and not _is_decimal_or_section(cleaned, index):
            if not _is_abbreviation_period(cleaned, index):
                boundary_end = index + 1

        if boundary_end is not None:
            next_char = cleaned[boundary_end] if boundary_end < len(cleaned) else ""
            if not next_char or next_char.isspace():
                sentence = cleaned[start:boundary_end].strip()
                if sentence:
                    sentences.append(sentence)
                start = boundary_end
        index += 1

    remainder = cleaned[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences
