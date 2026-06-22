"""Tests for the Vietnamese TTS synthesis and prosody layer.

The pretrained model is never loaded: a lightweight fake engine returns a
deterministic sine wave so the tests stay fast and offline.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

# The TTS layer needs the optional ``tts`` extra (torch, torchaudio, soundfile).
# Skip the whole module cleanly when those are not installed (e.g. text-only CI).
pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("soundfile")

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from vietnamese_tts.generator import AudiobookGenerator, summarize
from vietnamese_tts.loader import load_sentence_records
from vietnamese_tts.prosody import READING_STYLES, apply_prosody, reading_style
from vietnamese_tts.schemas import ProsodyConfig

SAMPLE_RATE = 16000


def _sine(seconds: float = 1.0, freq: float = 220.0) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class _FakeEngine:
    def __init__(self) -> None:
        self.sample_rate = SAMPLE_RATE
        self.calls: list[str] = []
        self.rates: list[float] = []

    def synthesize(self, text: str, speaking_rate: float = 1.0) -> tuple[np.ndarray, int]:
        self.calls.append(text)
        self.rates.append(speaking_rate)
        # Mimic native VITS behavior: a faster rate yields a shorter clip.
        return _sine(seconds=1.0 / speaking_rate), SAMPLE_RATE


def _record(paragraph_id: int, sentence_id: int, text: str = "Xin chào.") -> SentenceRecord:
    return SentenceRecord(
        record_id=f"r{paragraph_id}-{sentence_id}",
        source_id="sample-001",
        paragraph_id=paragraph_id,
        sentence_id=sentence_id,
        raw_text=text,
        cleaned_text=text,
        normalized_text=text,
        word_count=len(text.split()),
        character_count=len(text),
        ending_punctuation=".",
        is_paragraph_end=True,
        is_title=False,
        is_dialogue=False,
    )


def test_reading_style_presets_exist():
    assert set(READING_STYLES) == {"normal", "slow", "fast"}
    assert READING_STYLES["slow"].speaking_rate < 1.0 < READING_STYLES["fast"].speaking_rate


def test_reading_style_rejects_unknown():
    with pytest.raises(ValueError):
        reading_style("whisper")


def test_apply_prosody_ignores_speaking_rate():
    # Rate is handled by the engine, not by post-processing.
    audio = _sine()
    out = apply_prosody(audio, SAMPLE_RATE, ProsodyConfig(speaking_rate=0.5))
    assert out.size == audio.size


def test_pitch_shift_keeps_length_and_changes_signal():
    audio = _sine()
    shifted = apply_prosody(audio, SAMPLE_RATE, ProsodyConfig(pitch_steps=3.0))
    assert abs(shifted.size - audio.size) <= SAMPLE_RATE // 10
    assert not np.allclose(shifted[: audio.size], audio[: shifted.size])


def test_gain_is_peak_limited():
    audio = _sine()
    louder = apply_prosody(audio, SAMPLE_RATE, ProsodyConfig(energy_gain=10.0))
    assert float(np.max(np.abs(louder))) <= 1.0


def test_apply_prosody_handles_empty_audio():
    empty = np.zeros(0, dtype=np.float32)
    assert apply_prosody(empty, SAMPLE_RATE, ProsodyConfig(speaking_rate=0.5)).size == 0


def test_loader_round_trip_jsonl(tmp_path):
    records = [_record(1, 1), _record(1, 2)]
    path = tmp_path / "processed_records.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(record.model_dump_json() + "\n")

    loaded = load_sentence_records(path)
    assert [r.record_id for r in loaded] == ["r1-1", "r1-2"]
    assert loaded[0].normalization_actions == []


def test_loader_round_trip_csv(tmp_path):
    import pandas as pd

    records = [_record(2, 1)]
    path = tmp_path / "processed_records.csv"
    pd.DataFrame([r.model_dump(mode="json") for r in records]).to_csv(path, index=False)

    loaded = load_sentence_records(path)
    assert loaded[0].paragraph_id == 2
    assert loaded[0].normalized_text == "Xin chào."


def test_generator_writes_wav_and_metrics(tmp_path):
    engine = _FakeEngine()
    generator = AudiobookGenerator(engine=engine, style="slow")
    records = [_record(1, 1), _record(1, 2)]

    results = generator.generate_records(records, tmp_path)

    assert (tmp_path / "001_001.wav").exists()
    assert (tmp_path / "001_002.wav").exists()
    assert (tmp_path / "synthesis_metrics.jsonl").exists()
    assert (tmp_path / "synthesis_summary.json").exists()
    assert engine.calls == ["Xin chào.", "Xin chào."]
    assert engine.rates == [READING_STYLES["slow"].speaking_rate] * 2

    assert all(r.style == "slow" for r in results)
    assert all(r.sample_rate == SAMPLE_RATE for r in results)
    assert all(r.duration_seconds > 0 for r in results)

    summary = json.loads((tmp_path / "synthesis_summary.json").read_text(encoding="utf-8"))
    assert summary["sentences"] == 2
    assert summary["style"] == "slow"


def test_summarize_empty():
    assert summarize([]) == {"sentences": 0}
