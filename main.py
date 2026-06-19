"""Command-line interface for the Vietnamese audiobook text frontend."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from vietnamese_audiobook_text_frontend.cleaner import clean_text
from vietnamese_audiobook_text_frontend.dataset_builder import build_dataset
from vietnamese_audiobook_text_frontend.normalizer import normalize_text
from vietnamese_audiobook_text_frontend.pipeline import build_sentence_records

LOGGER = logging.getLogger(__name__)


def _configure_logging() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _normalize_command(args: argparse.Namespace) -> int:
    cleaned = clean_text(args.text)
    normalization = normalize_text(cleaned)
    records = build_sentence_records(args.source_id, cleaned)

    print("Cleaned text:")
    print(cleaned)
    print()
    print("Normalized text:")
    print(normalization.normalized_text)
    print()
    print("Normalization actions:")
    print(json.dumps(normalization.actions, ensure_ascii=False, indent=2))
    print()
    print("Warnings:")
    print(json.dumps(normalization.warnings, ensure_ascii=False, indent=2))
    print()
    print("Structured sentence records:")
    print(
        json.dumps(
            [record.model_dump(mode="json") for record in records],
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _process_command(args: argparse.Namespace) -> int:
    summary = build_dataset(args.input, args.output)
    print("Processing summary:")
    print(summary.model_dump_json(indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vietnamese text frontend for audiobook-oriented TTS pipelines."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    normalize_parser = subparsers.add_parser("normalize", help="Clean and normalize text.")
    normalize_parser.add_argument("--text", required=True, help="Text to normalize.")
    normalize_parser.add_argument("--source-id", default="cli-input", help="Source identifier.")
    normalize_parser.set_defaults(func=_normalize_command)

    process_parser = subparsers.add_parser("process", help="Process a TXT, CSV, or JSONL file.")
    process_parser.add_argument("--input", required=True, help="Input TXT, CSV, or JSONL path.")
    process_parser.add_argument("--output", required=True, help="Output directory.")
    process_parser.set_defaults(func=_process_command)
    return parser


def main() -> int:
    _configure_logging()
    parser = _build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
