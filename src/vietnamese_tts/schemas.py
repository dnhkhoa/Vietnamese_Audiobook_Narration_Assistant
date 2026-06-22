"""Schemas for the Vietnamese TTS synthesis and prosody layer."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ProsodyConfig(BaseModel):
    """Prosody controls applied as post-processing to synthesized audio.

    The controls are engine-agnostic so the same prosody behavior works
    regardless of which pretrained TTS engine produced the raw waveform.
    """

    model_config = ConfigDict(frozen=True)

    speaking_rate: float = Field(
        default=1.0,
        gt=0.0,
        description="Tempo factor. 1.0 keeps the original speed; "
        ">1.0 is faster, <1.0 is slower. Pitch is preserved.",
    )
    pitch_steps: float = Field(
        default=0.0,
        description="Pitch shift in semitones. 0.0 leaves pitch unchanged.",
    )
    energy_gain: float = Field(
        default=1.0,
        gt=0.0,
        description="Linear amplitude gain. 1.0 leaves loudness unchanged.",
    )


class SynthesisResult(BaseModel):
    """Per-sentence synthesis output with stability and timing metrics."""

    record_id: str
    source_id: str
    paragraph_id: int
    sentence_id: int
    text: str
    output_path: str
    style: str

    sample_rate: int
    duration_seconds: float
    inference_seconds: float
    real_time_factor: float = Field(
        description="inference_seconds / duration_seconds. <1.0 is faster than real time."
    )
    peak_amplitude: float
    is_clipped: bool
    is_silent: bool

    speaking_rate: float
    pitch_steps: float
    energy_gain: float
