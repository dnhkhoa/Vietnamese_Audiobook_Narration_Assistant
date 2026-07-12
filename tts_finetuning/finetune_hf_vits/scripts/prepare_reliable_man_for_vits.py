#!/usr/bin/env python
"""Prepare the Reliable Man dataset for MMS/VITS fine-tuning."""

import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import datasets
from datasets import Dataset, DatasetDict, load_from_disk


TEXT_CANDIDATES = ["text", "sentence", "transcript", "normalized_text", "raw_text"]
AUDIO_CANDIDATES = ["audio", "audio_path", "path", "file", "wav", "audio_filepath"]
SPEAKER_CANDIDATES = ["speaker_id", "speaker", "client_id", "voice_id"]
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"\s+")


def clean_vietnamese_text(text: str, enabled: bool = True) -> str:
    """Minimal TTS-safe Vietnamese cleanup. Does not translate, lowercase, or strip diacritics."""
    if text is None:
        return ""
    text = str(text)
    if not enabled:
        return text
    text = unicodedata.normalize("NFC", text)
    text = CONTROL_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def get_splits(dataset: Dataset | DatasetDict) -> Dict[str, Dataset]:
    if isinstance(dataset, DatasetDict):
        return dict(dataset)
    if isinstance(dataset, Dataset):
        return {"train": dataset}
    raise TypeError(f"Unsupported dataset type from load_from_disk: {type(dataset)}")


def detect_column(columns: List[str], candidates: List[str], explicit: Optional[str], kind: str) -> Optional[str]:
    if explicit:
        if explicit not in columns:
            raise ValueError(f"Requested {kind} column '{explicit}' not found. Available columns: {columns}")
        return explicit
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for column in columns:
        normalized = column.lower()
        if any(candidate in normalized for candidate in candidates):
            return column
    return None


def ensure_split_dict(dataset: Dataset | DatasetDict, validation_split_ratio: float, seed: int) -> DatasetDict:
    splits = get_splits(dataset)
    if "train" not in splits:
        if len(splits) == 1:
            only_name, only_split = next(iter(splits.items()))
            print(f"[WARN] No train split found. Treating the only split '{only_name}' as train.")
            splits = {"train": only_split}
        else:
            raise ValueError(f"No train split exists. Available splits: {list(splits)}")

    if "validation" not in splits and "eval" in splits:
        splits["validation"] = splits["eval"]

    if "validation" not in splits:
        train = splits["train"]
        if len(train) < 2:
            raise ValueError("Cannot create validation split from fewer than 2 rows.")
        test_size = max(1, int(len(train) * validation_split_ratio))
        test_size = min(test_size, len(train) - 1)
        split = train.train_test_split(test_size=test_size, seed=seed)
        splits["train"] = split["train"]
        splits["validation"] = split["test"]
        print(f"[INFO] Created validation split with {len(splits['validation'])} rows.")

    return DatasetDict({"train": splits["train"], "validation": splits["validation"]})


def standardize_columns(
    dataset: DatasetDict,
    text_column: str,
    audio_column: str,
    speaker_column: Optional[str],
    normalize_text: bool,
) -> DatasetDict:
    result = DatasetDict()
    for split_name, split in dataset.items():
        split = split.cast_column(audio_column, datasets.Audio())
        rename_map = {}
        if text_column != "text":
            rename_map[text_column] = "text"
        if audio_column != "audio":
            rename_map[audio_column] = "audio"
        if speaker_column and speaker_column != "speaker_id":
            rename_map[speaker_column] = "speaker_id"
        for old_name, new_name in rename_map.items():
            split = split.rename_column(old_name, new_name)

        keep_columns = ["text", "audio"]
        if speaker_column:
            keep_columns.append("speaker_id")
        remove_columns = [column for column in split.column_names if column not in keep_columns]
        if remove_columns:
            split = split.remove_columns(remove_columns)

        split = split.map(lambda row: {"text": clean_vietnamese_text(row["text"], normalize_text)})
        result[split_name] = split
    return result


def choose_target_speaker(dataset: DatasetDict, target_speaker_id: Optional[str]) -> Optional[str]:
    if "speaker_id" not in dataset["train"].column_names:
        return None
    if target_speaker_id is None:
        return None
    counts = Counter(str(v) for v in dataset["train"]["speaker_id"] if v is not None)
    if not counts:
        return None
    if target_speaker_id.upper() == "AUTO":
        target, count = counts.most_common(1)[0]
        print(f"[INFO] AUTO selected most frequent speaker_id={target} with {count} rows.")
        return target
    return target_speaker_id


def filter_speaker(
    dataset: DatasetDict,
    target_speaker_id: Optional[str],
    validation_split_ratio: float,
    seed: int,
) -> DatasetDict:
    if target_speaker_id is None or "speaker_id" not in dataset["train"].column_names:
        return dataset
    result = DatasetDict()
    for split_name, split in dataset.items():
        before = len(split)
        split = split.filter(lambda speaker_id: str(speaker_id) == str(target_speaker_id), input_columns=["speaker_id"])
        print(f"[INFO] Speaker filter {target_speaker_id}: {split_name} {before} -> {len(split)}")
        result[split_name] = split
    if len(result["train"]) < 2:
        raise ValueError(f"Speaker filter {target_speaker_id} left fewer than 2 train rows.")
    if len(result.get("validation", [])) == 0:
        test_size = max(1, int(len(result["train"]) * validation_split_ratio))
        test_size = min(test_size, len(result["train"]) - 1)
        split = result["train"].train_test_split(test_size=test_size, seed=seed)
        result["train"] = split["train"]
        result["validation"] = split["test"]
        print(
            f"[WARN] Speaker filter left validation empty. Recreated validation with "
            f"{len(result['validation'])} rows from filtered train."
        )
    return result


def validate_audio_and_text(
    dataset: DatasetDict,
    min_duration: float,
    max_duration: float,
    min_text_chars: int,
    max_text_chars: int,
) -> tuple[DatasetDict, Dict[str, Dict[str, int]]]:
    cleaned = DatasetDict()
    removal_summary: Dict[str, Dict[str, int]] = {}
    for split_name, split in dataset.items():
        keep_indices: List[int] = []
        reasons = defaultdict(int)
        for idx in range(len(split)):
            try:
                row = split[idx]
                text = clean_vietnamese_text(row.get("text"))
                if not text:
                    reasons["missing_text"] += 1
                    continue
                if len(text) < min_text_chars:
                    reasons["text_too_short"] += 1
                    continue
                if len(text) > max_text_chars:
                    reasons["text_too_long"] += 1
                    continue
                audio = row.get("audio")
                if not audio or audio.get("array") is None or audio.get("sampling_rate") is None:
                    reasons["missing_audio"] += 1
                    continue
                if len(audio["array"]) == 0:
                    reasons["empty_audio"] += 1
                    continue
                duration = len(audio["array"]) / float(audio["sampling_rate"])
                if duration < min_duration:
                    reasons["audio_too_short"] += 1
                    continue
                if duration > max_duration:
                    reasons["audio_too_long"] += 1
                    continue
                keep_indices.append(idx)
            except Exception as exc:
                reasons[f"decode_error:{type(exc).__name__}"] += 1
        cleaned[split_name] = split.select(keep_indices)
        removal_summary[split_name] = dict(reasons)
        print(f"[INFO] Validated {split_name}: {len(split)} -> {len(cleaned[split_name])}; removed {dict(reasons)}")
    return cleaned, removal_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", default="/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset")
    parser.add_argument("--output_path", default="/kaggle/working/reliable_man_vits_prepared")
    parser.add_argument("--summary_json", default="/kaggle/working/training_summary.json")
    parser.add_argument("--text_column_name", default=None)
    parser.add_argument("--audio_column_name", default=None)
    parser.add_argument("--speaker_id_column_name", default=None)
    parser.add_argument("--target_speaker_id", default=None, help="Use a value, AUTO, or omit to keep all speakers.")
    parser.add_argument("--validation_split_ratio", type=float, default=0.02)
    parser.add_argument("--min_duration_in_seconds", type=float, default=1.0)
    parser.add_argument("--max_duration_in_seconds", type=float, default=20.0)
    parser.add_argument("--min_text_chars", type=int, default=2)
    parser.add_argument("--max_text_chars", type=int, default=500)
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--disable_text_normalization", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"Dataset path does not exist: {args.dataset_path}")

    dataset = load_from_disk(args.dataset_path)
    splits = get_splits(dataset)
    first_split = next(iter(splits.values()))
    columns = list(first_split.column_names)
    text_column = detect_column(columns, TEXT_CANDIDATES, args.text_column_name, "text")
    audio_column = detect_column(columns, AUDIO_CANDIDATES, args.audio_column_name, "audio")
    speaker_column = detect_column(columns, SPEAKER_CANDIDATES, args.speaker_id_column_name, "speaker")

    if text_column is None:
        raise ValueError(f"Text column not found. Available columns: {columns}")
    if audio_column is None:
        raise ValueError(f"Audio column not found. Available columns: {columns}")

    dataset = ensure_split_dict(dataset, args.validation_split_ratio, args.seed)
    dataset = standardize_columns(dataset, text_column, audio_column, speaker_column, not args.disable_text_normalization)
    target_speaker_id = choose_target_speaker(dataset, args.target_speaker_id)
    dataset = filter_speaker(dataset, target_speaker_id, args.validation_split_ratio, args.seed)
    dataset, removal_summary = validate_audio_and_text(
        dataset,
        min_duration=args.min_duration_in_seconds,
        max_duration=args.max_duration_in_seconds,
        min_text_chars=args.min_text_chars,
        max_text_chars=args.max_text_chars,
    )

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(args.output_path)

    summary = {
        "source_dataset_path": args.dataset_path,
        "prepared_dataset_path": args.output_path,
        "detected_columns": {
            "text_column_name": text_column,
            "audio_column_name": audio_column,
            "speaker_id_column_name": speaker_column,
        },
        "target_speaker_id": target_speaker_id,
        "prepared_columns": list(dataset["train"].column_names),
        "split_sizes": {name: len(split) for name, split in dataset.items()},
        "removal_summary": removal_summary,
        "text_normalization": "NFC + strip + collapse spaces + remove control chars",
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[INFO] Prepared dataset saved to {args.output_path}")
    print(f"[INFO] Training summary saved to {args.summary_json}")


if __name__ == "__main__":
    main()
