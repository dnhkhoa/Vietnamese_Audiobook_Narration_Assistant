"""Sentence-level audiobook audio generation with prosody and metrics.

Iterates over ``SentenceRecord`` objects, synthesizes each one, applies the
selected prosody / reading style, writes a per-sentence WAV named
``<paragraph_id>_<sentence_id>.wav`` (ready for the downstream stitching step),
and records timing and output-stability metrics for evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from vietnamese_audiobook_text_frontend.schemas import SentenceRecord
from vietnamese_tts.engine import VietnameseTTSEngine
from vietnamese_tts.prosody import apply_prosody, reading_style
from vietnamese_tts.schemas import ProsodyConfig, SynthesisResult

_CLIPPING_THRESHOLD = 0.999
_SILENCE_THRESHOLD = 1e-4


class AudiobookGenerator:
    """Generate sentence-level Vietnamese audio with a fixed prosody config."""

    def __init__(
        self,
        engine: VietnameseTTSEngine | None = None,
        style: str = "normal",
        prosody: ProsodyConfig | None = None,
    ) -> None:
        self.engine = engine if engine is not None else VietnameseTTSEngine()
        self.style = style
        self.prosody = prosody if prosody is not None else reading_style(style)

    def generate_records(
        self,
        records: list[SentenceRecord],
        output_dir: str | Path,
    ) -> list[SynthesisResult]:
        """Synthesize every record into a WAV file and return per-sentence metrics."""

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        results: list[SynthesisResult] = []
        for record in records:
            start = perf_counter()
            audio, sample_rate = self.engine.synthesize(
                record.normalized_text, speaking_rate=self.prosody.speaking_rate
            )
            audio = apply_prosody(audio, sample_rate, self.prosody)
            inference_seconds = perf_counter() - start

            filename = output / f"{record.paragraph_id:03d}_{record.sentence_id:03d}.wav"
            sf.write(str(filename), audio, sample_rate)

            duration = float(audio.size) / sample_rate if sample_rate else 0.0
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            results.append(
                SynthesisResult(
                    record_id=record.record_id,
                    source_id=record.source_id,
                    paragraph_id=record.paragraph_id,
                    sentence_id=record.sentence_id,
                    text=record.normalized_text,
                    output_path=str(filename),
                    style=self.style,
                    sample_rate=sample_rate,
                    duration_seconds=round(duration, 4),
                    inference_seconds=round(inference_seconds, 4),
                    real_time_factor=round(inference_seconds / duration, 4)
                    if duration > 0
                    else 0.0,
                    peak_amplitude=round(peak, 4),
                    is_clipped=peak >= _CLIPPING_THRESHOLD,
                    is_silent=peak < _SILENCE_THRESHOLD,
                    speaking_rate=self.prosody.speaking_rate,
                    pitch_steps=self.prosody.pitch_steps,
                    energy_gain=self.prosody.energy_gain,
                )
            )

        _write_metrics(results, output)
        return results


def _write_metrics(results: list[SynthesisResult], output_dir: Path) -> None:
    """Write per-sentence metrics (JSONL) and an aggregate summary (JSON)."""

    metrics_path = output_dir / "synthesis_metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(result.model_dump_json() + "\n")

    summary_path = output_dir / "synthesis_summary.json"
    summary_path.write_text(
        json.dumps(summarize(results), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def summarize(results: list[SynthesisResult]) -> dict:
    """Aggregate metrics across all synthesized sentences."""

    if not results:
        return {"sentences": 0}

    total_audio = sum(r.duration_seconds for r in results)
    total_infer = sum(r.inference_seconds for r in results)
    return {
        "sentences": len(results),
        "style": results[0].style,
        "sample_rate": results[0].sample_rate,
        "total_audio_seconds": round(total_audio, 3),
        "total_inference_seconds": round(total_infer, 3),
        "avg_inference_seconds": round(total_infer / len(results), 4),
        "overall_real_time_factor": round(total_infer / total_audio, 4) if total_audio > 0 else 0.0,
        "clipped_sentences": sum(1 for r in results if r.is_clipped),
        "silent_sentences": sum(1 for r in results if r.is_silent),
    }
