"""Vietnamese TTS synthesis and prosody-control layer.

This package consumes the structured ``SentenceRecord`` output produced by the
text frontend (``vietnamese_audiobook_text_frontend``) and synthesizes
sentence-level Vietnamese speech with controllable prosody (speaking rate,
pitch, energy) and reading-style presets (normal / slow / fast).

Scope (owned by the TTS/prosody member):
    - pretrained Vietnamese TTS setup,
    - sentence-level audio generation,
    - speaking-rate / pitch / energy control,
    - inference-time and output-stability measurement.

Out of scope (owned by other members): pause modeling, audio stitching,
and the demo interface. This package only produces per-sentence WAV files
named ``<paragraph_id>_<sentence_id>.wav`` so the stitching step can consume
them directly.
"""

from __future__ import annotations

import contextlib

# Import order guard: on Windows with this pinned numpy/MKL build, PyTorch's
# native DLLs (c10.dll) must load before pandas's runtime DLLs, or torch fails
# with a "DLL initialization routine failed" error. The loader uses pandas and
# the engine uses torch, so we force torch to load first here, regardless of
# which submodule the consumer imports.
with contextlib.suppress(Exception):
    import torch as _torch  # noqa: F401

from vietnamese_tts.prosody import (
    READING_STYLES,
    apply_prosody,
    reading_style,
)
from vietnamese_tts.schemas import ProsodyConfig, SynthesisResult

__all__ = [
    "READING_STYLES",
    "ProsodyConfig",
    "SynthesisResult",
    "apply_prosody",
    "reading_style",
]
