"""Audio stitching and silence merging for audiobook narration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from vietnamese_tts.loader import load_sentence_records
from audio_stitcher.pause_predictor import predict_pause
from audio_stitcher.schemas import PauseConfig, StitchingResult

LOGGER = logging.getLogger(__name__)


def create_silence(duration_seconds: float, sample_rate: int) -> np.ndarray:
    """Create a silence buffer.

    Args:
        duration_seconds: Duration of silence in seconds.
        sample_rate: Sample rate in Hz.

    Returns:
        Silent numpy array of float32.
    """

    if duration_seconds <= 0:
        return np.array([], dtype=np.float32)
    sample_count = int(duration_seconds * sample_rate)
    return np.zeros(sample_count, dtype=np.float32)


def _apply_fade(audio: np.ndarray, sample_rate: int, fade_duration: float = 0.01) -> np.ndarray:
    """Apply short fade-in at start and fade-out at end to reduce clicks.

    Args:
        audio: Audio array.
        sample_rate: Sample rate in Hz.
        fade_duration: Fade duration in seconds (default 10ms).

    Returns:
        Audio with fade envelope applied.
    """

    if audio.size == 0:
        return audio

    fade_samples = max(1, int(fade_duration * sample_rate))
    fade_samples = min(fade_samples, audio.size // 2)

    result = audio.astype(np.float32, copy=True)

    # Fade in
    fade_in = np.linspace(0, 1, fade_samples)
    result[:fade_samples] *= fade_in

    # Fade out
    fade_out = np.linspace(1, 0, fade_samples)
    result[-fade_samples:] *= fade_out

    return result


def stitch_audiobook(
    records: list[SentenceRecord],
    audio_dir: str | Path,
    output_path: str | Path,
    pause_config: PauseConfig | None = None,
    apply_fade: bool = True,
) -> StitchingResult:
    """Merge sentence WAV files into a single audiobook with pauses.

    Args:
        records: List of sentence records in order.
        audio_dir: Directory containing per-sentence WAV files.
        output_path: Output path for final audiobook WAV.
        pause_config: Configuration for pause durations.
        apply_fade: Whether to apply fade-in/out to reduce clicks.

    Returns:
        StitchingResult with output metadata and metrics.
    """

    if pause_config is None:
        pause_config = PauseConfig()

    audio_dir = Path(audio_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("No records to stitch.")

    # Collect all audio
    audiobook_parts: list[np.ndarray] = []
    total_pause_seconds = 0.0
    sample_rate: int | None = None

    for idx, record in enumerate(records):
        # Construct WAV filename
        wav_file = audio_dir / f"{record.paragraph_id:03d}_{record.sentence_id:03d}.wav"

        if not wav_file.exists():
            LOGGER.warning(f"Audio file not found: {wav_file}, skipping record {record.record_id}")
            continue

        # Load audio
        audio, sr = sf.read(str(wav_file), dtype=np.float32)
        if sample_rate is None:
            sample_rate = sr
        elif sample_rate != sr:
            LOGGER.warning(f"Sample rate mismatch in {wav_file}: expected {sample_rate}, got {sr}")

        # Apply fade to reduce clicks
        if apply_fade:
            audio = _apply_fade(audio, sample_rate)

        audiobook_parts.append(audio)

        # Predict pause after this sentence
        is_last = idx == len(records) - 1
        pause_duration = predict_pause(record, is_last_sentence=is_last, config=pause_config)
        total_pause_seconds += pause_duration

        if not is_last:
            silence = create_silence(pause_duration, sample_rate)
            audiobook_parts.append(silence)

    if not audiobook_parts:
        raise ValueError("No audio parts were loaded.")

    if sample_rate is None:
        raise ValueError("Could not determine sample rate from audio files.")

    # Concatenate all parts
    full_audio = np.concatenate(audiobook_parts, dtype=np.float32)

    # Normalize to prevent clipping
    peak = float(np.max(np.abs(full_audio))) if full_audio.size else 0.0
    if peak > 1.0:
        full_audio = full_audio / peak

    # Write output
    sf.write(str(output_path), full_audio, sample_rate)

    total_duration = float(full_audio.size) / sample_rate
    audio_duration = total_duration - total_pause_seconds

    LOGGER.info(f"Stitched {len(records)} sentences into {output_path}")
    LOGGER.info(f"Total duration: {total_duration:.2f}s (audio: {audio_duration:.2f}s, pauses: {total_pause_seconds:.2f}s)")

    return StitchingResult(
        output_path=str(output_path),
        sample_rate=sample_rate,
        total_duration_seconds=round(total_duration, 3),
        total_sentences=len(records),
        total_pauses_seconds=round(total_pause_seconds, 3),
        paragraph_count=len(set(r.paragraph_id for r in records)),
    )


def stitch_from_files(
    records_path: str | Path,
    audio_dir: str | Path,
    output_path: str | Path,
    pause_config: PauseConfig | None = None,
    apply_fade: bool = True,
) -> StitchingResult:
    """Convenience function to load records and stitch in one call.

    Args:
        records_path: Path to processed_records.csv or processed_records.jsonl.
        audio_dir: Directory containing per-sentence WAV files.
        output_path: Output path for final audiobook WAV.
        pause_config: Configuration for pause durations.
        apply_fade: Whether to apply fade-in/out.

    Returns:
        StitchingResult with output metadata and metrics.
    """

    records = load_sentence_records(records_path)
    return stitch_audiobook(
        records=records,
        audio_dir=audio_dir,
        output_path=output_path,
        pause_config=pause_config,
        apply_fade=apply_fade,
    )
