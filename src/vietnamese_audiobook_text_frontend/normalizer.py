"""Deterministic Vietnamese text normalization."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from vietnamese_audiobook_text_frontend.cleaner import clean_text
from vietnamese_audiobook_text_frontend.schemas import NormalizationResult

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ABBREVIATIONS_PATH = PACKAGE_ROOT / "resources" / "abbreviations.csv"

_DIGIT_WORDS = {
    0: "không",
    1: "một",
    2: "hai",
    3: "ba",
    4: "bốn",
    5: "năm",
    6: "sáu",
    7: "bảy",
    8: "tám",
    9: "chín",
}
_SCALES = ["", "nghìn", "triệu", "tỷ"]
_WORD_BOUNDARY = r"(?<![0-9A-Za-zÀ-ỹĐđ]){abbr}(?![0-9A-Za-zÀ-ỹĐđ])"


@dataclass
class _NormalizationState:
    actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    protected: dict[str, str] = field(default_factory=dict)

    def add_action(self, action: str) -> None:
        if action not in self.actions:
            self.actions.append(action)

    def protect(self, value: str) -> str:
        token = f"__VNFRONTEND_PROTECTED_{len(self.protected)}__"
        self.protected[token] = value
        return token

    def restore(self, text: str) -> str:
        for token, value in self.protected.items():
            text = text.replace(token, value)
        return text


def _read_abbreviations(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        abbreviations = [
            (row["abbreviation"].strip(), row["expanded"].strip())
            for row in rows
            if row.get("abbreviation") and row.get("expanded")
        ]
    return sorted(abbreviations, key=lambda pair: len(pair[0]), reverse=True)


def _under_100(number: int) -> str:
    if number < 10:
        return _DIGIT_WORDS[number]
    if number < 20:
        if number == 10:
            return "mười"
        unit = number % 10
        return "mười lăm" if unit == 5 else f"mười {_DIGIT_WORDS[unit]}"

    ten = number // 10
    unit = number % 10
    words = f"{_DIGIT_WORDS[ten]} mươi"
    if unit == 0:
        return words
    if unit == 1:
        return f"{words} mốt"
    if unit == 5:
        return f"{words} lăm"
    return f"{words} {_DIGIT_WORDS[unit]}"


def _under_1000(number: int, *, force_zero_hundreds: bool = False) -> str:
    if number < 100:
        if force_zero_hundreds:
            if number < 10:
                return f"không trăm linh {_DIGIT_WORDS[number]}"
            return f"không trăm {_under_100(number)}"
        return _under_100(number)

    hundred = number // 100
    remainder = number % 100
    words = f"{_DIGIT_WORDS[hundred]} trăm"
    if remainder == 0:
        return words
    if remainder < 10:
        return f"{words} linh {_DIGIT_WORDS[remainder]}"
    return f"{words} {_under_100(remainder)}"


def number_to_words(number: int) -> str:
    """Convert a non-negative integer to Vietnamese words."""

    if number < 0:
        return f"âm {number_to_words(abs(number))}"
    if number == 0:
        return _DIGIT_WORDS[0]

    groups: list[int] = []
    remaining = number
    while remaining:
        groups.append(remaining % 1000)
        remaining //= 1000
    groups.reverse()

    parts: list[str] = []
    total_groups = len(groups)
    for index, group in enumerate(groups):
        if group == 0:
            continue
        scale_index = total_groups - index - 1
        force_zero = index > 0 and group < 100
        group_words = _under_1000(group, force_zero_hundreds=force_zero)
        scale = _SCALES[scale_index] if scale_index < len(_SCALES) else ""
        parts.append(f"{group_words} {scale}".strip())
    return " ".join(parts)


def _decimal_to_words(value: str) -> str:
    integer_part, decimal_part = value.split(",", 1)
    integer_words = number_to_words(int(integer_part.replace(".", "")))
    decimal_words = " ".join(_DIGIT_WORDS[int(digit)] for digit in decimal_part)
    return f"{integer_words} phẩy {decimal_words}"


def _numeric_expression_to_words(value: str) -> str:
    if "," in value:
        return _decimal_to_words(value)
    return number_to_words(int(value.replace(".", "")))


def _expand_abbreviations(text: str, abbreviations_path: Path, state: _NormalizationState) -> str:
    for abbreviation, expanded in _read_abbreviations(abbreviations_path):
        pattern = re.compile(_WORD_BOUNDARY.format(abbr=re.escape(abbreviation)))
        text, count = pattern.subn(expanded, text)
        if count:
            state.add_action("abbreviation_expansion")
    return text


def _protect_urls(text: str, state: _NormalizationState) -> str:
    return re.sub(r"https?://\S+|www\.\S+", lambda match: state.protect(match.group(0)), text)


def _expand_dates(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b([Nn]gày\s+)?(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")

    def replace(match: re.Match[str]) -> str:
        prefix = match.group(1) or "ngày "
        day = int(match.group(2))
        month = int(match.group(3))
        year = int(match.group(4))
        try:
            date(year, month, day)
        except ValueError:
            state.warnings.append(f"Invalid date preserved: {match.group(0)}")
            return state.protect(match.group(0))
        state.add_action("date_expansion")
        return (
            f"{prefix}{number_to_words(day)} tháng {number_to_words(month)} "
            f"năm {number_to_words(year)}"
        )

    return pattern.sub(replace, text)


def _expand_times(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b(\d{1,2}):(\d{2})\b")

    def replace(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if hour > 23 or minute > 59:
            state.warnings.append(f"Invalid time preserved: {match.group(0)}")
            return state.protect(match.group(0))
        state.add_action("time_expansion")
        return f"{number_to_words(hour)} giờ {number_to_words(minute)} phút"

    return pattern.sub(replace, text)


def _expand_currency(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?\s*(đồng|VNĐ|đ)\b", re.I)

    def replace(match: re.Match[str]) -> str:
        number = match.group(1)
        decimal_part = match.group(2)
        value = f"{number},{decimal_part}" if decimal_part else number
        state.add_action("currency_expansion")
        return f"{_numeric_expression_to_words(value)} đồng"

    return pattern.sub(replace, text)


def _expand_percentages(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b(\d+(?:,\d+)?)%")

    def replace(match: re.Match[str]) -> str:
        state.add_action("percentage_expansion")
        return f"{_numeric_expression_to_words(match.group(1))} phần trăm"

    return pattern.sub(replace, text)


def _expand_audiobook_expressions(text: str, state: _NormalizationState) -> str:
    text = re.sub(
        r"\b(Chương|Phần|Bài|Tập|Điều)\s+(\d+)\b",
        lambda match: _replace_labeled_integer(match, state),
        text,
    )
    return re.sub(
        r"\b(Mục)\s+(\d+(?:\.\d+)+)\b",
        lambda match: _replace_section(match, state),
        text,
    )


def _replace_labeled_integer(match: re.Match[str], state: _NormalizationState) -> str:
    state.add_action("audiobook_expression_expansion")
    return f"{match.group(1)} {number_to_words(int(match.group(2)))}"


def _replace_section(match: re.Match[str], state: _NormalizationState) -> str:
    state.add_action("section_expression_expansion")
    parts = match.group(2).split(".")
    spoken = " chấm ".join(number_to_words(int(part)) for part in parts)
    return f"{match.group(1)} {spoken}"


def _protect_dotted_identifiers(text: str, state: _NormalizationState) -> str:
    patterns = [
        r"\b\d+(?:\.\d+){1,}\b",
        r"\b[A-Za-z]+(?:\.\d+)+(?:\.[A-Za-z0-9]+)*\b",
    ]
    for pattern in patterns:
        text = re.sub(pattern, lambda match: state.protect(match.group(0)), text)
    return text


def _expand_decimals(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b\d+,\d+\b")

    def replace(match: re.Match[str]) -> str:
        state.add_action("decimal_expansion")
        return _decimal_to_words(match.group(0))

    return pattern.sub(replace, text)


def _expand_thousands(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")

    def replace(match: re.Match[str]) -> str:
        state.add_action("integer_expansion")
        return number_to_words(int(match.group(0).replace(".", "")))

    return pattern.sub(replace, text)


def _expand_integers(text: str, state: _NormalizationState) -> str:
    pattern = re.compile(r"(?<![\w/.-])\d+(?![\w/.-])")

    def replace(match: re.Match[str]) -> str:
        state.add_action("integer_expansion")
        return number_to_words(int(match.group(0)))

    return pattern.sub(replace, text)


def normalize_text(
    text: str,
    abbreviations_path: str | Path | None = None,
) -> NormalizationResult:
    """Normalize Vietnamese text with deterministic internal rules."""

    cleaned = clean_text(text)
    state = _NormalizationState()
    abbr_path = Path(abbreviations_path) if abbreviations_path else DEFAULT_ABBREVIATIONS_PATH

    normalized = _protect_urls(cleaned, state)
    normalized = _expand_abbreviations(normalized, abbr_path, state)
    normalized = _expand_dates(normalized, state)
    normalized = _expand_times(normalized, state)
    normalized = _expand_currency(normalized, state)
    normalized = _expand_percentages(normalized, state)
    normalized = _expand_audiobook_expressions(normalized, state)
    normalized = _expand_thousands(normalized, state)
    normalized = _protect_dotted_identifiers(normalized, state)
    normalized = _expand_decimals(normalized, state)
    normalized = _expand_integers(normalized, state)
    normalized = state.restore(normalized)
    normalized = clean_text(normalized)

    return NormalizationResult(
        normalized_text=normalized,
        actions=state.actions,
        warnings=state.warnings,
    )
