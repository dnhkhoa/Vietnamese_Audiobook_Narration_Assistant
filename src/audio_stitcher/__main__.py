"""CLI for audio stitching and pause prediction.

Examples::

    # Stitch a normal-speed audiobook with default pause config
    python -m audio_stitcher stitch \
        --records data/processed/processed_records.jsonl \
        --audio-dir data/audio/normal \
        --output data/audiobook/audiobook_normal.wav

    # Stitch with custom pause configuration
    python -m audio_stitcher stitch \
        --records data/processed/processed_records.jsonl \
        --audio-dir data/audio/normal \
        --output data/audiobook/audiobook_normal.wav \
        --pause-period 0.30 --pause-paragraph 0.50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from audio_stitcher.audio_merger import stitch_from_files
from audio_stitcher.schemas import PauseConfig

LOGGER = logging.getLogger(__name__)


def _configure_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _stitch_command(args: argparse.Namespace) -> int:
    pause_config = PauseConfig(
        pause_comma=args.pause_comma,
        pause_period=args.pause_period,
        pause_semicolon=args.pause_semicolon,
        pause_paragraph=args.pause_paragraph,
        pause_dialogue=args.pause_dialogue,
        pause_title=args.pause_title,
        pause_default=args.pause_default,
    )

    try:
        result = stitch_from_files(
            records_path=args.records,
            audio_dir=args.audio_dir,
            output_path=args.output,
            pause_config=pause_config,
            apply_fade=args.apply_fade,
        )

        print("Stitching complete:")
        print(result.model_dump_json(indent=2))
        return 0

    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m audio_stitcher",
        description="Audio stitching and pause prediction for Vietnamese audiobooks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    stitch = subparsers.add_parser("stitch", help="Stitch WAV files into audiobook with pauses.")
    stitch.add_argument(
        "--records",
        required=True,
        help="Path to processed_records.csv or processed_records.jsonl from text frontend.",
    )
    stitch.add_argument(
        "--audio-dir",
        required=True,
        help="Directory containing per-sentence WAV files.",
    )
    stitch.add_argument(
        "--output",
        required=True,
        help="Output path for final audiobook WAV.",
    )
    stitch.add_argument(
        "--pause-comma",
        type=float,
        default=0.12,
        help="Pause after comma in seconds.",
    )
    stitch.add_argument(
        "--pause-period",
        type=float,
        default=0.22,
        help="Pause after period/question/exclamation in seconds.",
    )
    stitch.add_argument(
        "--pause-semicolon",
        type=float,
        default=0.18,
        help="Pause after semicolon/colon in seconds.",
    )
    stitch.add_argument(
        "--pause-paragraph",
        type=float,
        default=0.45,
        help="Pause at paragraph boundary in seconds.",
    )
    stitch.add_argument(
        "--pause-dialogue",
        type=float,
        default=0.25,
        help="Pause after dialogue in seconds.",
    )
    stitch.add_argument(
        "--pause-title",
        type=float,
        default=0.40,
        help="Pause after title/section in seconds.",
    )
    stitch.add_argument(
        "--pause-default",
        type=float,
        default=0.08,
        help="Default pause in seconds.",
    )
    stitch.add_argument(
        "--apply-fade",
        action="store_true",
        default=True,
        help="Apply fade-in/fade-out to reduce clicks.",
    )
    stitch.set_defaults(func=_stitch_command)

    return parser


def main() -> int:
    _configure_logging()
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except AttributeError:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
