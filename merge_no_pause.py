"""Merge sentence-level WAV files into one audiobook without inserting any pause."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Ensure `src` is importable when running from the repo root.
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vietnamese_tts.loader import load_sentence_records

LOGGER = logging.getLogger(__name__)


def _apply_fade(audio: np.ndarray, sample_rate: int, fade_duration: float = 0.01) -> np.ndarray:
    if audio.size == 0 or fade_duration <= 0:
        return audio

    fade_samples = max(1, int(fade_duration * sample_rate))
    fade_samples = min(fade_samples, audio.size // 2)
    result = audio.astype(np.float32, copy=True)

    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    result[:fade_samples] *= fade_in
    result[-fade_samples:] *= fade_out
    return result


def merge_wavs(
    records_path: str | Path,
    audio_dir: str | Path,
    output_path: str | Path,
    apply_fade: bool = True,
    fade_duration: float = 0.01,
) -> dict:
    records = load_sentence_records(records_path)
    audio_dir = Path(audio_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio_parts: list[np.ndarray] = []
    sample_rate: int | None = None
    loaded_count = 0
    skipped_count = 0

    for record in records:
        wav_file = audio_dir / f"{record.paragraph_id:03d}_{record.sentence_id:03d}.wav"
        if not wav_file.exists():
            LOGGER.warning("Missing audio file: %s", wav_file)
            skipped_count += 1
            continue

        audio, sr = sf.read(str(wav_file), dtype=np.float32)
        if sample_rate is None:
            sample_rate = sr
        elif sample_rate != sr:
            raise ValueError(
                f"Sample rate mismatch: expected {sample_rate}, got {sr} for {wav_file}"
            )

        if apply_fade:
            audio = _apply_fade(audio, sample_rate, fade_duration)

        audio_parts.append(audio)
        loaded_count += 1

    if not audio_parts:
        raise ValueError("No audio files were loaded for merging.")
    if sample_rate is None:
        raise ValueError("Unable to determine sample rate from audio files.")

    output_audio = np.concatenate(audio_parts, dtype=np.float32)
    peak = float(np.max(np.abs(output_audio))) if output_audio.size else 0.0
    if peak > 1.0:
        output_audio = output_audio / peak

    sf.write(str(output_path), output_audio, sample_rate)

    return {
        "output_path": str(output_path),
        "sample_rate": sample_rate,
        "total_duration_seconds": round(float(output_audio.size) / sample_rate, 3),
        "loaded_sentences": loaded_count,
        "skipped_sentences": skipped_count,
    }


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(
        description="Merge sentence WAV files into one audiobook without pause."
    )
    parser.add_argument("--records", required=True, help="Path to processed_records.csv or processed_records.jsonl.")
    parser.add_argument("--audio-dir", required=True, help="Directory containing per-sentence WAV files.")
    parser.add_argument("--output", required=True, help="Output path for merged audiobook WAV.")
    parser.add_argument("--no-fade", action="store_true", help="Do not apply fade-in/fade-out on sentence boundaries.")
    parser.add_argument("--fade-duration", type=float, default=0.01, help="Fade duration in seconds when fade is enabled.")
    args = parser.parse_args()

    try:
        result = merge_wavs(
            records_path=args.records,
            audio_dir=args.audio_dir,
            output_path=args.output,
            apply_fade=not args.no_fade,
            fade_duration=args.fade_duration,
        )
        print("Merge complete:")
        print(result)
        return 0
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
