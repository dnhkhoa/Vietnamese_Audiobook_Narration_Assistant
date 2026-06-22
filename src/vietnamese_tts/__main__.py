"""CLI for Vietnamese sentence-level TTS synthesis and prosody control.

Examples::

    # Synthesize a processed dataset at normal speed
    python -m vietnamese_tts synthesize \
        --input data/processed/processed_records.jsonl \
        --output data/audio/normal --style normal

    # Produce the normal/slow/fast comparison required for evaluation
    python -m vietnamese_tts compare \
        --input data/processed/processed_records.jsonl \
        --output data/audio --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys

from vietnamese_tts.generator import AudiobookGenerator, summarize
from vietnamese_tts.loader import load_sentence_records
from vietnamese_tts.prosody import READING_STYLES, ProsodyConfig, reading_style
from vietnamese_tts.schemas import SynthesisResult


def _resolve_prosody(args: argparse.Namespace) -> ProsodyConfig:
    base = reading_style(args.style)
    return ProsodyConfig(
        speaking_rate=args.rate if args.rate is not None else base.speaking_rate,
        pitch_steps=args.pitch if args.pitch is not None else base.pitch_steps,
        energy_gain=args.gain if args.gain is not None else base.energy_gain,
    )


def _synthesize_command(args: argparse.Namespace) -> int:
    records = load_sentence_records(args.input)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("No sentence records found.")
        return 1

    from vietnamese_tts.engine import VietnameseTTSEngine

    engine = VietnameseTTSEngine(model_name=args.model)
    generator = AudiobookGenerator(engine=engine, style=args.style, prosody=_resolve_prosody(args))
    results = generator.generate_records(records, args.output)

    print(f"Synthesized {len(results)} sentence(s) -> {args.output}")
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2))
    return 0


def _compare_command(args: argparse.Namespace) -> int:
    records = load_sentence_records(args.input)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("No sentence records found.")
        return 1

    from vietnamese_tts.engine import VietnameseTTSEngine

    engine = VietnameseTTSEngine(model_name=args.model)
    all_summaries: dict[str, dict] = {}
    for style in READING_STYLES:
        generator = AudiobookGenerator(engine=engine, style=style)
        results: list[SynthesisResult] = generator.generate_records(
            records, f"{args.output}/{style}"
        )
        all_summaries[style] = summarize(results)
        print(f"[{style}] {len(results)} sentence(s) -> {args.output}/{style}")

    print(json.dumps(all_summaries, ensure_ascii=False, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vietnamese_tts",
        description="Vietnamese sentence-level TTS synthesis with prosody control.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--input", required=True, help="Processed CSV or JSONL from the text frontend."
    )
    common.add_argument(
        "--output", required=True, help="Output directory for WAV files and metrics."
    )
    common.add_argument(
        "--model", default="facebook/mms-tts-vie", help="Hugging Face TTS model id."
    )
    common.add_argument(
        "--limit", type=int, default=0, help="Only synthesize the first N records (0 = all)."
    )

    synth = sub.add_parser("synthesize", parents=[common], help="Synthesize one reading style.")
    synth.add_argument(
        "--style", default="normal", choices=sorted(READING_STYLES), help="Reading-style preset."
    )
    synth.add_argument(
        "--rate", type=float, default=None, help="Override speaking rate (>1 faster)."
    )
    synth.add_argument(
        "--pitch", type=float, default=None, help="Override pitch shift in semitones."
    )
    synth.add_argument("--gain", type=float, default=None, help="Override energy gain.")
    synth.set_defaults(func=_synthesize_command)

    compare = sub.add_parser(
        "compare", parents=[common], help="Synthesize normal/slow/fast for comparison."
    )
    compare.set_defaults(func=_compare_command)
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
