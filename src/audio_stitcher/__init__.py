"""Audio stitching and pause prediction for Vietnamese audiobook narration.

This package handles the **pause and stitching** stage of the audiobook pipeline.
It consumes per-sentence WAV files from the TTS layer and merges them into a
single audiobook with natural-sounding pauses based on text metadata
(punctuation, paragraph boundaries, dialogue markers).

Scope (owned by the pause/stitching member):
    - rule-based pause prediction from sentence metadata,
    - silence generation and audio concatenation,
    - fade-in/fade-out to reduce clicks,
    - output stability and metrics logging.

Out of scope (owned by other members): prosody control (TTS layer),
demo interface, and evaluation framework.

Pipeline position:
```
text frontend -> TTS synthesize -> per-sentence WAV -> [THIS PACKAGE] -> audiobook WAV
```
"""

from __future__ import annotations

from audio_stitcher.audio_merger import (
    create_silence,
    stitch_audiobook,
    stitch_from_files,
)
from audio_stitcher.pause_predictor import predict_pause
from audio_stitcher.schemas import PauseConfig, StitchingResult

__all__ = [
    "PauseConfig",
    "StitchingResult",
    "predict_pause",
    "create_silence",
    "stitch_audiobook",
    "stitch_from_files",
]
