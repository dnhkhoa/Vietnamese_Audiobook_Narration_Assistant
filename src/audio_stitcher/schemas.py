"""Schemas for audio stitching and pause prediction."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PauseConfig(BaseModel):
    """Configuration for pause durations between sentences."""

    model_config = ConfigDict(frozen=True)

    # Pause after comma or light punctuation (seconds)
    pause_comma: float = Field(default=0.12, description="Pause after comma.")

    # Pause after period, question mark, exclamation
    pause_period: float = Field(default=0.22, description="Pause after period/question/exclamation.")

    # Pause after semicolon or colon
    pause_semicolon: float = Field(default=0.18, description="Pause after semicolon/colon.")

    # Pause at paragraph boundary
    pause_paragraph: float = Field(default=0.45, description="Pause at paragraph boundary.")

    # Pause after dialogue line
    pause_dialogue: float = Field(default=0.25, description="Pause after dialogue.")

    # Pause after title or section header
    pause_title: float = Field(default=0.40, description="Pause after title/section.")

    # Default pause (between sentences in same paragraph with no specific marker)
    pause_default: float = Field(default=0.08, description="Default pause.")


class StitchingResult(BaseModel):
    """Result of audio stitching operation."""

    output_path: str
    sample_rate: int
    total_duration_seconds: float
    total_sentences: int
    total_pauses_seconds: float
    paragraph_count: int
