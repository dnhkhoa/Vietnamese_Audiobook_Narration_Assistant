#!/usr/bin/env python
"""End-to-end demo: text -> TTS -> stitching -> audiobook.

This script demonstrates the complete Vietnamese audiobook narration pipeline.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from vietnamese_audiobook_text_frontend.dataset_builder import build_dataset
from vietnamese_tts.generator import AudiobookGenerator, summarize
from vietnamese_tts.loader import load_sentence_records
from vietnamese_tts.prosody import READING_STYLES
from vietnamese_tts.engine import VietnameseTTSEngine
from audio_stitcher import stitch_from_files, PauseConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def run_pipeline(
    input_file: str | Path,
    output_dir: str | Path,
    reading_style: str = "normal",
    only_first_n: int = 0,
) -> None:
    """Run the complete pipeline from raw text to audiobook.

    Args:
        input_file: Input text file (TXT, CSV, or JSONL).
        output_dir: Output directory for all outputs.
        reading_style: Reading style preset (normal, slow, fast).
        only_first_n: Limit to first N records (0 = all).
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = output_dir / "processed"
    audio_dir = output_dir / f"audio/{reading_style}"
    audiobook_dir = output_dir / "audiobook"

    # Step 1: Text processing
    LOGGER.info("=" * 60)
    LOGGER.info("Step 1: Text processing (frontend)")
    LOGGER.info("=" * 60)
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary = build_dataset(str(input_file), str(processed_dir))
    LOGGER.info(f"Processed {summary.sentence_records} sentences")
    print(f"Text processing summary:\n{summary.model_dump_json(indent=2)}")

    # Step 2: Load processed records
    records = load_sentence_records(processed_dir / "processed_records.jsonl")
    if only_first_n > 0:
        records = records[:only_first_n]
    LOGGER.info(f"Loaded {len(records)} sentence records")

    # Step 3: TTS synthesis
    LOGGER.info("=" * 60)
    LOGGER.info(f"Step 2: TTS synthesis ({reading_style} style)")
    LOGGER.info("=" * 60)
    audio_dir.mkdir(parents=True, exist_ok=True)
    engine = VietnameseTTSEngine()
    from vietnamese_tts.prosody import reading_style as get_reading_style
    generator = AudiobookGenerator(engine=engine, style=reading_style, prosody=get_reading_style(reading_style))
    results = generator.generate_records(records, audio_dir)
    tts_summary = summarize(results)
    LOGGER.info(f"Synthesized {len(results)} sentences")
    print(f"TTS synthesis summary:\n{json.dumps(tts_summary, indent=2, ensure_ascii=False)}")

    # Step 4: Audio stitching
    LOGGER.info("=" * 60)
    LOGGER.info("Step 3: Audio stitching with pause prediction")
    LOGGER.info("=" * 60)
    audiobook_dir.mkdir(parents=True, exist_ok=True)
    audiobook_path = audiobook_dir / f"audiobook_{reading_style}.wav"

    # Use default pause config
    result = stitch_from_files(
        records_path=processed_dir / "processed_records.jsonl",
        audio_dir=audio_dir,
        output_path=audiobook_path,
        pause_config=PauseConfig(),
    )
    LOGGER.info(f"Final audiobook written to: {audiobook_path}")
    print(f"Stitching summary:\n{result.model_dump_json(indent=2)}")

    # Step 5: Summary
    LOGGER.info("=" * 60)
    LOGGER.info("Pipeline complete!")
    LOGGER.info("=" * 60)
    print(f"\nOutputs:")
    print(f"  Processed text: {processed_dir}")
    print(f"  Per-sentence audio: {audio_dir}")
    print(f"  Final audiobook: {audiobook_path}")
    print(f"  Duration: {result.total_duration_seconds:.2f}s")
    print(f"  Pause time: {result.total_pauses_seconds:.2f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="End-to-end Vietnamese audiobook narration pipeline."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input text file (TXT, CSV with 'source_id,text', or JSONL).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for all results.",
    )
    parser.add_argument(
        "--style",
        choices=sorted(READING_STYLES),
        default="normal",
        help="Reading style preset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit to first N records (0 = all).",
    )

    args = parser.parse_args()

    try:
        run_pipeline(
            input_file=args.input,
            output_dir=args.output,
            reading_style=args.style,
            only_first_n=args.limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error(f"Error: {exc}")
        sys.exit(1)
