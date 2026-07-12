#!/usr/bin/env python
"""Inspect the Reliable Man local Hugging Face dataset for MMS/VITS TTS."""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional

import datasets
import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk


TEXT_CANDIDATES = ["text", "sentence", "transcript", "normalized_text", "raw_text"]
AUDIO_CANDIDATES = ["audio", "audio_path", "path", "file", "wav", "audio_filepath"]
SPEAKER_CANDIDATES = ["speaker_id", "speaker", "client_id", "voice_id"]


def jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, np.ndarray):
        return {"array_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 20:
            return [jsonable(v) for v in value[:20]] + [f"... {len(value) - 20} more"]
        return [jsonable(v) for v in value]
    return str(value)


def get_splits(dataset: Dataset | DatasetDict) -> Dict[str, Dataset]:
    if isinstance(dataset, DatasetDict):
        return dict(dataset)
    if isinstance(dataset, Dataset):
        return {"train": dataset}
    raise TypeError(f"Unsupported dataset type from load_from_disk: {type(dataset)}")


def detect_column(columns: Iterable[str], candidates: List[str], kind: str) -> Optional[str]:
    columns = list(columns)
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for column in columns:
        normalized = column.lower()
        if any(candidate in normalized for candidate in candidates):
            return column
    print(f"[WARN] Could not detect {kind} column from candidates {candidates}. Available columns: {columns}")
    return None


def summarize_durations(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "p95": None}
    sorted_values = sorted(values)
    p95_index = min(len(sorted_values) - 1, int(len(sorted_values) * 0.95))
    return {
        "count": len(values),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(mean(values), 4),
        "median": round(median(values), 4),
        "p95": round(sorted_values[p95_index], 4),
    }


def inspect_split(
    name: str,
    split: Dataset,
    text_column: Optional[str],
    audio_column: Optional[str],
    speaker_column: Optional[str],
    max_audio_checks: int,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "num_rows": len(split),
        "column_names": list(split.column_names),
        "features": {key: str(value) for key, value in split.features.items()},
    }
    result["sample_row"] = jsonable(split[0]) if len(split) else None

    if text_column:
        missing_text = 0
        short_text = 0
        for value in split[text_column]:
            text = "" if value is None else str(value).strip()
            missing_text += int(not text)
            short_text += int(0 < len(text) < 2)
        result["missing_text_count"] = missing_text
        result["too_short_text_count"] = short_text

    if speaker_column:
        speaker_values = split[speaker_column]
        speaker_counts = Counter(str(v) for v in speaker_values if v is not None)
        result["speaker_count"] = len(speaker_counts)
        result["speaker_distribution_top20"] = speaker_counts.most_common(20)

    if audio_column:
        audio_feature = split.features.get(audio_column)
        if not isinstance(audio_feature, datasets.Audio):
            split = split.cast_column(audio_column, datasets.Audio())

        durations: List[float] = []
        sampling_rates = Counter()
        missing_audio = 0
        decode_errors = []
        checks = min(len(split), max_audio_checks)
        for idx in range(checks):
            try:
                audio = split[idx][audio_column]
                if audio is None:
                    missing_audio += 1
                    continue
                array = audio.get("array") if isinstance(audio, dict) else None
                sampling_rate = audio.get("sampling_rate") if isinstance(audio, dict) else None
                if array is None or sampling_rate is None or len(array) == 0:
                    missing_audio += 1
                    continue
                durations.append(float(len(array)) / float(sampling_rate))
                sampling_rates[str(sampling_rate)] += 1
            except Exception as exc:
                decode_errors.append({"index": idx, "error": repr(exc)})
                if len(decode_errors) >= 10:
                    break

        result["audio_checked_count"] = checks
        result["missing_audio_count_in_checked"] = missing_audio
        result["audio_decode_errors"] = decode_errors
        result["sampling_rate_counts_in_checked"] = dict(sampling_rates)
        result["duration_seconds_in_checked"] = summarize_durations(durations)

    print(f"\n=== Split: {name} ===")
    print(f"rows: {result['num_rows']}")
    print(f"columns: {result['column_names']}")
    if speaker_column and "speaker_distribution_top20" in result:
        print(f"speakers top: {result['speaker_distribution_top20'][:5]}")
    if audio_column and "duration_seconds_in_checked" in result:
        print(f"sampling rates checked: {result['sampling_rate_counts_in_checked']}")
        print(f"duration seconds checked: {result['duration_seconds_in_checked']}")
        if result["audio_decode_errors"]:
            print(f"audio decode errors: {result['audio_decode_errors']}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_path",
        default="/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset",
        help="Path passed to datasets.load_from_disk.",
    )
    parser.add_argument(
        "--output_json",
        "--output_path",
        dest="output_json",
        default="/kaggle/working/dataset_inspection.json",
        help="Path for the inspection JSON report.",
    )
    parser.add_argument("--max_audio_checks", type=int, default=300)
    args = parser.parse_args()

    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(
            f"Dataset path does not exist: {args.dataset_path}. "
            "Attach the Kaggle dataset to the notebook input and verify the path."
        )

    dataset = load_from_disk(args.dataset_path)
    splits = get_splits(dataset)
    first_split = next(iter(splits.values()))
    columns = list(first_split.column_names)

    text_column = detect_column(columns, TEXT_CANDIDATES, "text")
    audio_column = detect_column(columns, AUDIO_CANDIDATES, "audio")
    speaker_column = detect_column(columns, SPEAKER_CANDIDATES, "speaker")

    if text_column is None:
        raise ValueError(f"Text column not found. Available columns: {columns}")
    if audio_column is None:
        raise ValueError(f"Audio column not found. Available columns: {columns}")

    report: Dict[str, Any] = {
        "dataset_path": args.dataset_path,
        "dataset_type": type(dataset).__name__,
        "split_names": list(splits.keys()),
        "detected_columns": {
            "text_column_name": text_column,
            "audio_column_name": audio_column,
            "speaker_id_column_name": speaker_column,
        },
        "splits": {},
    }

    print(dataset)
    print(f"dataset type: {type(dataset).__name__}")
    print(f"split names: {list(splits.keys())}")
    print(f"detected text column: {text_column}")
    print(f"detected audio column: {audio_column}")
    print(f"detected speaker column: {speaker_column}")

    for name, split in splits.items():
        report["splits"][name] = inspect_split(
            name,
            split,
            text_column=text_column,
            audio_column=audio_column,
            speaker_column=speaker_column,
            max_audio_checks=args.max_audio_checks,
        )

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nWrote inspection report to {args.output_json}")


if __name__ == "__main__":
    main()
