# Vietnamese TTS synthesis and prosody layer

This package is the **TTS synthesis and prosody-control** stage of the
audiobook pipeline (member: Võ Hữu Lộc). It consumes the structured
`SentenceRecord` output of the text frontend and produces sentence-level
Vietnamese speech with controllable reading styles, plus timing and
output-stability metrics for evaluation.

## Pipeline position

```text
text frontend  ->  processed_records.jsonl  ->  [THIS PACKAGE]  ->  per-sentence WAV  ->  pause + stitching (other member)
```

This package only produces per-sentence WAV files named
`<paragraph_id>_<sentence_id>.wav` so the downstream pause/stitching step can
consume and merge them directly.

## Engine

- Model: [`facebook/mms-tts-vie`](https://huggingface.co/facebook/mms-tts-vie)
  — Meta MMS Vietnamese, a **VITS** architecture served via 🤗 `transformers`.
- Pure Vietnamese, single speaker, 16 kHz, runs on CPU, no reference voice.
- This matches the proposal's VITS direction and the "use a pretrained engine"
  model strategy.

> The proposal draft referenced `tts_models/vi/vivos/vits`, but Coqui TTS has
> no Vietnamese model in its registry, so that identifier fails to load. The
> MMS VITS model replaces it.

## Prosody control

Prosody is split into two stages:

| Control        | Where            | How |
|----------------|------------------|-----|
| Speaking rate  | engine (native)  | VITS `speaking_rate` — pitch-preserving; larger = faster |
| Pitch          | post-processing  | `torchaudio.functional.pitch_shift` (semitones) |
| Energy         | post-processing  | linear gain with peak limiting |

### Reading-style presets

| Style    | `speaking_rate` |
|----------|-----------------|
| `normal` | 1.00 |
| `slow`   | 0.85 |
| `fast`   | 1.18 |

## CLI

Synthesize one reading style:

```bash
python -m vietnamese_tts synthesize \
    --input data/processed/processed_records.jsonl \
    --output data/audio/normal --style normal
```

Produce the normal/slow/fast comparison required by the evaluation plan:

```bash
python -m vietnamese_tts compare \
    --input data/processed/processed_records.jsonl \
    --output data/audio --limit 5
```

Manual prosody overrides on `synthesize`: `--rate`, `--pitch`, `--gain`.
Use `--limit N` for quick tests.

## Outputs and evaluation metrics

Each run writes, into the output directory:

- `<paragraph_id>_<sentence_id>.wav` — one file per sentence.
- `synthesis_metrics.jsonl` — per-sentence metrics.
- `synthesis_summary.json` — aggregate metrics.

Per-sentence metrics (`SynthesisResult`) cover the member's evaluation
responsibility — inference time and output stability:

- `inference_seconds`, `real_time_factor` (inference / audio duration),
- `duration_seconds`, `sample_rate`,
- `peak_amplitude`, `is_clipped`, `is_silent`,
- the applied `speaking_rate`, `pitch_steps`, `energy_gain`.

## Install

The TTS layer needs the optional `tts` extra (torch, transformers, torchaudio,
librosa, soundfile):

```bash
python -m pip install -e ".[dev,tts]"
```

## Notes / known environment issue

On Windows with a pinned `numpy`/MKL build, PyTorch's native DLLs must load
before pandas's, otherwise torch raises a "DLL initialization routine failed"
error. The package and the test `conftest.py` import torch first to guarantee
the load order. (Not an issue on Linux CI.)
