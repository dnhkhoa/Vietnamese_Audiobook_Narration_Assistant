"""Pydantic schemas for structured text frontend output."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class NormalizationResult(BaseModel):
    """Result returned by the rule-based normalizer."""

    model_config = ConfigDict(frozen=True)

    normalized_text: str
    actions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SourceRecord(BaseModel):
    """Input text record loaded from TXT, CSV, or JSONL."""

    source_id: str
    text: str


class SentenceRecord(BaseModel):
    """Structured sentence-level output for downstream dataset preparation."""

    record_id: str
    source_id: str
    paragraph_id: int
    sentence_id: int
    raw_text: str
    cleaned_text: str
    normalized_text: str
    word_count: int
    character_count: int
    ending_punctuation: str | None = None
    is_paragraph_end: bool
    is_title: bool
    is_dialogue: bool
    normalization_actions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ProcessingError(BaseModel):
    """Recoverable input processing error."""

    source_id: str | None = None
    row_number: int | None = None
    reason: str
    text: str | None = None


class ProcessingSummary(BaseModel):
    """Summary returned after building dataset files."""

    input_path: str
    output_dir: str
    input_records: int
    skipped_empty_records: int
    skipped_duplicate_records: int
    sentence_records: int
    errors: int
    csv_path: str
    jsonl_path: str
    errors_path: str
