"""Pretrained Vietnamese TTS engine wrapper.

Uses Meta's MMS-TTS Vietnamese model (``facebook/mms-tts-vie``), a VITS
architecture served through Hugging Face ``transformers``. It is a pure
Vietnamese single-speaker model that runs on CPU, needs no reference voice,
and matches the VITS direction described in the proposal.

The engine only performs raw synthesis at a neutral speed. All prosody
control (rate, pitch, energy) lives in :mod:`vietnamese_tts.prosody` so it
stays engine-agnostic.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL_NAME = "facebook/mms-tts-vie"


class VietnameseTTSEngine:
    """Lazy-loading wrapper around the MMS-TTS Vietnamese VITS model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model = None
        self._tokenizer = None
        self._sample_rate: int | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        # Imported lazily so that importing this module (e.g. in tests that
        # mock the engine) does not pull in torch/transformers.
        import torch
        from transformers import AutoTokenizer, VitsModel

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._model = VitsModel.from_pretrained(self.model_name).to(self._device)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._sample_rate = int(self._model.config.sampling_rate)

    @property
    def sample_rate(self) -> int:
        self._ensure_loaded()
        assert self._sample_rate is not None
        return self._sample_rate

    def synthesize(self, text: str, speaking_rate: float = 1.0) -> tuple[np.ndarray, int]:
        """Synthesize one sentence into a mono float32 waveform.

        ``speaking_rate`` is applied natively by the VITS duration model:
        larger values produce faster, shorter speech while preserving pitch.

        Returns the waveform in ``[-1, 1]`` and its sample rate. Empty or
        whitespace-only text returns a short silent buffer so the caller can
        still produce a valid (silent) audio file.
        """

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None

        if not text or not text.strip():
            return np.zeros(int(0.1 * self.sample_rate), dtype=np.float32), self.sample_rate

        import torch

        self._model.speaking_rate = speaking_rate
        inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            waveform = self._model(**inputs).waveform

        audio = waveform.squeeze().detach().cpu().numpy().astype(np.float32)
        return audio, self.sample_rate
