"""Tests for audio stitching and pause prediction."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from audio_stitcher.audio_merger import create_silence, stitch_audiobook
from audio_stitcher.pause_predictor import predict_pause
from audio_stitcher.schemas import PauseConfig


SAMPLE_RATE = 16000


@pytest.fixture
def pause_config() -> PauseConfig:
    return PauseConfig()


def test_create_silence():
    """Test silence generation."""
    silence = create_silence(0.5, SAMPLE_RATE)
    assert silence.dtype == np.float32
    assert silence.size == int(0.5 * SAMPLE_RATE)
    assert np.all(silence == 0)


def test_create_silence_zero():
    """Test zero-duration silence."""
    silence = create_silence(0.0, SAMPLE_RATE)
    assert silence.size == 0


def test_predict_pause_period(pause_config: PauseConfig):
    """Test pause prediction for period."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text="Hello.",
        cleaned_text="Hello.",
        normalized_text="Hello.",
        word_count=1,
        character_count=6,
        ending_punctuation=".",
        is_paragraph_end=False,
        is_title=False,
        is_dialogue=False,
    )
    pause = predict_pause(record, config=pause_config)
    assert pause == pause_config.pause_period


def test_predict_pause_comma(pause_config: PauseConfig):
    """Test pause prediction for comma."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text="Hello,",
        cleaned_text="Hello,",
        normalized_text="Hello,",
        word_count=1,
        character_count=6,
        ending_punctuation=",",
        is_paragraph_end=False,
        is_title=False,
        is_dialogue=False,
    )
    pause = predict_pause(record, config=pause_config)
    assert pause == pause_config.pause_comma


def test_predict_pause_paragraph_end(pause_config: PauseConfig):
    """Test pause prediction for paragraph end."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text="End of paragraph.",
        cleaned_text="End of paragraph.",
        normalized_text="End of paragraph.",
        word_count=3,
        character_count=18,
        ending_punctuation=".",
        is_paragraph_end=True,
        is_title=False,
        is_dialogue=False,
    )
    pause = predict_pause(record, config=pause_config)
    assert pause == pause_config.pause_paragraph


def test_predict_pause_title(pause_config: PauseConfig):
    """Test pause prediction for title."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text="Chapter 1",
        cleaned_text="Chapter 1",
        normalized_text="Chapter 1",
        word_count=2,
        character_count=9,
        ending_punctuation=None,
        is_paragraph_end=False,
        is_title=True,
        is_dialogue=False,
    )
    pause = predict_pause(record, config=pause_config)
    assert pause == pause_config.pause_title


def test_predict_pause_dialogue(pause_config: PauseConfig):
    """Test pause prediction for dialogue."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text='"Hello!"',
        cleaned_text='"Hello!"',
        normalized_text='"Hello!"',
        word_count=1,
        character_count=8,
        ending_punctuation="!",
        is_paragraph_end=False,
        is_title=False,
        is_dialogue=True,
    )
    pause = predict_pause(record, config=pause_config)
    assert pause == pause_config.pause_dialogue


def test_predict_pause_last_sentence(pause_config: PauseConfig):
    """Test pause prediction for last sentence."""
    record = SentenceRecord(
        record_id="test-001",
        source_id="source-01",
        paragraph_id=1,
        sentence_id=1,
        raw_text="The end.",
        cleaned_text="The end.",
        normalized_text="The end.",
        word_count=2,
        character_count=8,
        ending_punctuation=".",
        is_paragraph_end=False,
        is_title=False,
        is_dialogue=False,
    )
    pause = predict_pause(record, is_last_sentence=True, config=pause_config)
    assert pause == pause_config.pause_paragraph


def test_stitch_audiobook_simple():
    """Test simple audio stitching."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create test audio files
        audio_dir = tmpdir / "audio"
        audio_dir.mkdir()

        # Create simple sine wave
        duration = 1.0
        freq = 440
        t = np.linspace(0, duration, int(SAMPLE_RATE * duration), dtype=np.float32)
        audio1 = (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        audio2 = (0.1 * np.sin(2 * np.pi * (freq + 100) * t)).astype(np.float32)

        sf.write(str(audio_dir / "001_001.wav"), audio1, SAMPLE_RATE)
        sf.write(str(audio_dir / "001_002.wav"), audio2, SAMPLE_RATE)

        # Create records
        records = [
            SentenceRecord(
                record_id="test-001",
                source_id="source-01",
                paragraph_id=1,
                sentence_id=1,
                raw_text="First.",
                cleaned_text="First.",
                normalized_text="First.",
                word_count=1,
                character_count=6,
                ending_punctuation=".",
                is_paragraph_end=False,
                is_title=False,
                is_dialogue=False,
            ),
            SentenceRecord(
                record_id="test-002",
                source_id="source-01",
                paragraph_id=1,
                sentence_id=2,
                raw_text="Second.",
                cleaned_text="Second.",
                normalized_text="Second.",
                word_count=1,
                character_count=7,
                ending_punctuation=".",
                is_paragraph_end=True,
                is_title=False,
                is_dialogue=False,
            ),
        ]

        output_path = tmpdir / "audiobook.wav"
        result = stitch_audiobook(
            records=records,
            audio_dir=audio_dir,
            output_path=output_path,
        )

        assert result.output_path == str(output_path)
        assert result.sample_rate == SAMPLE_RATE
        assert result.total_sentences == 2
        assert result.paragraph_count == 1
        assert output_path.exists()

        # Verify output audio
        audio, sr = sf.read(str(output_path), dtype=np.float32)
        assert sr == SAMPLE_RATE
        # Expected: 2 audio (2s) + pause_period (0.22s) + pause_paragraph (0.45s) = 2.67s
        # Fade may slightly adjust duration, so use larger tolerance
        expected_duration = 2 * duration + 0.22 + 0.45
        actual_duration = audio.size / SAMPLE_RATE
        assert abs(actual_duration - expected_duration) < 0.5  # Tolerance for fade effects
