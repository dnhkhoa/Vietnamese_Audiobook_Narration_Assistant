"""Text cleaning utilities."""

from __future__ import annotations

import re
import unicodedata

_SPACE_RE = re.compile(r"[ \t\f\v]+")
_BLANK_LINE_RE = re.compile(r"\n{3,}")
_VIETNAMESE_LETTER_OR_DIGIT = r"0-9A-Za-zÀ-ỹĐđ"


def _remove_control_characters(text: str) -> str:
    return "".join(
        char
        for char in text
        if char in {"\n", "\t"} or unicodedata.category(char) not in {"Cc", "Cf"}
    )


def _normalize_punctuation_spacing(line: str) -> str:
    line = re.sub(r"\s+([,.;:!?%])", r"\1", line)

    def comma_spacing(match: re.Match[str]) -> str:
        mark = match.group(1)
        next_char = match.group(2)
        prev_char = match.string[match.start(1) - 1] if match.start(1) > 0 else ""
        if mark == "," and prev_char.isdigit() and next_char.isdigit():
            return f"{mark}{next_char}"
        return f"{mark} {next_char}"

    line = re.sub(r"([,;!?])(\S)", comma_spacing, line)

    def colon_spacing(match: re.Match[str]) -> str:
        prev_char = match.string[match.start(1) - 1] if match.start(1) > 0 else ""
        next_char = match.group(2)
        if prev_char.isdigit() and next_char.isdigit():
            return f":{next_char}"
        return f": {next_char}"

    return re.sub(r"(:)(\S)", colon_spacing, line)


def clean_text(text: str) -> str:
    """Clean Vietnamese text while preserving diacritics and paragraph breaks."""

    if not isinstance(text, str):
        msg = f"clean_text expects str input, received {type(text).__name__}"
        raise TypeError(msg)
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _remove_control_characters(normalized)

    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        compact = _SPACE_RE.sub(" ", line).strip()
        compact = _normalize_punctuation_spacing(compact)
        cleaned_lines.append(compact)

    cleaned = "\n".join(cleaned_lines).strip()
    return _BLANK_LINE_RE.sub("\n\n", cleaned)
