#!/usr/bin/env python
"""Run Vietnamese MMS/VITS inference and save WAV samples."""

import argparse
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel, pipeline


DEFAULT_SENTENCES = [
    "Xin chào, đây là hệ thống kể chuyện sách nói tiếng Việt.",
    "Chương hai bắt đầu vào một buổi sáng yên tĩnh.",
    "Ngày hôm nay, chúng ta thử nghiệm mô hình tổng hợp tiếng nói.",
]


def pick_model_path(explicit_path: str | None) -> str:
    candidates = [
        explicit_path,
        "/kaggle/working/vits-vie-reliable-man-dev",
        "/kaggle/working/vits-vie-reliable-man-smoke",
        "/kaggle/working/mms-tts-vie-train",
        "facebook/mms-tts-vie",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isdir(candidate) or "/" in candidate:
            return candidate
    raise ValueError("No model path was provided and no default checkpoint candidate was found.")


def normalize_audio(audio) -> np.ndarray:
    audio = np.asarray(audio)
    audio = np.squeeze(audio)
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    return audio


def run_with_pipeline(model_path: str, sentences: List[str], output_dir: Path, device: int) -> List[dict]:
    synthesizer = pipeline("text-to-speech", model=model_path, device=device)
    records = []
    for idx, sentence in enumerate(sentences, start=1):
        speech = synthesizer(sentence)
        audio = normalize_audio(speech["audio"])
        sampling_rate = int(speech["sampling_rate"])
        out_path = output_dir / f"sample_{idx:02d}_pipeline.wav"
        sf.write(out_path, audio, sampling_rate)
        records.append({"text": sentence, "path": str(out_path), "sampling_rate": sampling_rate, "backend": "pipeline"})
    return records


def run_with_vits_model(model_path: str, sentences: List[str], output_dir: Path, device: torch.device) -> List[dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = VitsModel.from_pretrained(model_path).to(device)
    model.eval()
    sampling_rate = int(getattr(model.config, "sampling_rate", 16000))
    records = []
    for idx, sentence in enumerate(sentences, start=1):
        inputs = tokenizer(sentence, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = model(**inputs)
        audio = normalize_audio(output.waveform[0].detach().cpu().numpy())
        out_path = output_dir / f"sample_{idx:02d}_vitsmodel.wav"
        sf.write(out_path, audio, sampling_rate)
        records.append({"text": sentence, "path": str(out_path), "sampling_rate": sampling_rate, "backend": "VitsModel"})
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--output_dir", default="/kaggle/working/inference_samples")
    parser.add_argument("--sentences", nargs="*", default=DEFAULT_SENTENCES)
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    model_path = pick_model_path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cuda_available = torch.cuda.is_available() and not args.force_cpu
    device_index = 0 if cuda_available else -1
    torch_device = torch.device("cuda:0" if cuda_available else "cpu")
    print(f"[INFO] Loading model from {model_path}")
    print(f"[INFO] Inference device: {torch_device}")

    try:
        records = run_with_pipeline(model_path, args.sentences, output_dir, device_index)
    except Exception as exc:
        print(f"[WARN] pipeline inference failed: {repr(exc)}")
        print("[INFO] Falling back to AutoTokenizer + VitsModel.")
        records = run_with_vits_model(model_path, args.sentences, output_dir, torch_device)

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Wrote {len(records)} WAV files under {output_dir}")
    print(f"[INFO] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
