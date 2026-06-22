"""Prosody control and reading-style presets.

Prosody is split across two stages:

- speaking rate -> applied natively by the VITS engine (pitch-preserving,
  higher quality than post-hoc stretching). See
  :meth:`vietnamese_tts.engine.VietnameseTTSEngine.synthesize`.
- pitch         -> semitone pitch shift via torchaudio (pure PyTorch),
- energy        -> linear gain with safe peak limiting (numpy).

Pitch and energy are post-processing in :func:`apply_prosody`; rate is read
from the same :class:`ProsodyConfig` but consumed by the engine.

Reading-style presets (``normal`` / ``slow`` / ``fast``) cover the
normal/slow/fast comparison required by the evaluation plan.
"""

from __future__ import annotations

import numpy as np

from vietnamese_tts.schemas import ProsodyConfig

# Reading-style presets. ``speaking_rate`` > 1.0 is faster, < 1.0 is slower.
READING_STYLES: dict[str, ProsodyConfig] = {
    "normal": ProsodyConfig(speaking_rate=1.0, pitch_steps=0.0, energy_gain=1.0),
    "slow": ProsodyConfig(speaking_rate=0.85, pitch_steps=0.0, energy_gain=1.0),
    "fast": ProsodyConfig(speaking_rate=1.18, pitch_steps=0.0, energy_gain=1.0),
}


def reading_style(name: str) -> ProsodyConfig:
    """Return the prosody preset for a reading style name."""

    key = name.strip().lower()
    if key not in READING_STYLES:
        valid = ", ".join(sorted(READING_STYLES))
        raise ValueError(f"Unknown reading style: {name!r}. Valid styles: {valid}.")
    return READING_STYLES[key]


def apply_prosody(audio: np.ndarray, sample_rate: int, config: ProsodyConfig) -> np.ndarray:
    """Apply pitch shift and energy gain to a synthesized waveform.

    Speaking rate is intentionally *not* applied here; it is handled natively
    by the engine during synthesis.
    """

    if audio.size == 0:
        return audio

    result = audio.astype(np.float32, copy=True)

    if not np.isclose(config.pitch_steps, 0.0):
        import torch
        import torchaudio

        tensor = torch.from_numpy(result)
        shifted = torchaudio.functional.pitch_shift(tensor, sample_rate, n_steps=config.pitch_steps)
        result = shifted.detach().cpu().numpy().astype(np.float32)

    if not np.isclose(config.energy_gain, 1.0):
        result = result * config.energy_gain

    # Prevent hard clipping introduced by gain or pitch-shift artifacts.
    peak = float(np.max(np.abs(result))) if result.size else 0.0
    if peak > 1.0:
        result = result / peak

    return result.astype(np.float32, copy=False)
