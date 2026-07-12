# Kaggle Reliable Man MMS/VITS Fine-Tuning Guide

This guide describes the Kaggle workflow for fine-tuning Vietnamese MMS/VITS TTS on the local Hugging Face dataset:

```python
from datasets import load_from_disk

dataset = load_from_disk(
    "/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset"
)
print(dataset)
```

## 1. Dataset Path

Use this Kaggle input path:

```text
/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset
```

The preparation script writes a standardized training dataset to:

```text
/kaggle/working/reliable_man_vits_prepared
```

All checkpoints, reports, generated WAV files, and zip artifacts are written under `/kaggle/working`.

## 2. Expected Columns

The helper scripts do not assume exact column names. They detect:

- Text candidates: `text`, `sentence`, `transcript`, `normalized_text`, `raw_text`
- Audio candidates: `audio`, `audio_path`, `path`, `file`, `wav`, `audio_filepath`
- Speaker candidates: `speaker_id`, `speaker`, `client_id`, `voice_id`

After preparation, training uses:

- `text`
- `audio`
- optional `speaker_id`

Vietnamese text cleaning is intentionally light: Unicode NFC, strip, repeated-space collapse, and invalid control-character removal. It does not translate, lowercase, remove diacritics, or normalize numbers into English.

## 3. Inspect The Dataset

Run:

```bash
python scripts/inspect_reliable_man_dataset.py \
  --dataset_path /kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset \
  --output_json /kaggle/working/dataset_inspection.json
```

The report prints and saves:

- Dataset type: `Dataset` or `DatasetDict`
- Split names and row counts
- Column names and features
- Sample row
- Detected text/audio/speaker columns
- Speaker distribution, if present
- Audio sampling-rate counts and duration summary for checked rows
- Missing text/audio and decode errors

## 4. Prepare And Validate The Dataset

Run:

```bash
python scripts/prepare_reliable_man_for_vits.py \
  --dataset_path /kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset \
  --output_path /kaggle/working/reliable_man_vits_prepared \
  --summary_json /kaggle/working/training_summary.json \
  --min_duration_in_seconds 1.0 \
  --max_duration_in_seconds 20.0
```

To force the most frequent speaker for a reliable single-speaker first run:

```bash
python scripts/prepare_reliable_man_for_vits.py \
  --dataset_path /kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset \
  --output_path /kaggle/working/reliable_man_vits_prepared \
  --summary_json /kaggle/working/training_summary.json \
  --target_speaker_id AUTO
```

If `TARGET_SPEAKER_ID=None`, all prepared data is kept. If the dataset has multiple speakers and early output sounds unstable, rerun preparation with `AUTO` or a concrete speaker id.

## 5. Build `monotonic_align`

The VITS alignment extension is required:

```bash
cd monotonic_align
mkdir -p monotonic_align
python setup.py build_ext --inplace
cd ..
```

Confirm a compiled `.so` file exists under `monotonic_align/`. If it does not, check Cython/compiler errors.

## 6. Convert Vietnamese MMS Training Checkpoint

The inference checkpoint `facebook/mms-tts-vie` does not include the discriminator needed for GAN fine-tuning. Convert it locally:

```bash
python convert_original_discriminator_checkpoint.py \
  --language_code vie \
  --pytorch_dump_folder_path /kaggle/working/mms-tts-vie-train
```

No Hugging Face login or token is required unless you choose to push a model later.

## 7. Run Smoke Training

Run smoke training before development training:

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_smoke.json
```

Smoke defaults:

- 120 train rows
- 20 eval rows
- 1 epoch
- batch size 4
- gradient accumulation 4
- output: `/kaggle/working/vits-vie-reliable-man-smoke`

Smoke training proves the wiring works. It does not prove model quality.

## 8. Run Development Training

After smoke training and inference succeed:

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_dev.json
```

Development defaults:

- Full prepared train split
- Up to 100 eval rows
- 3 epochs
- output: `/kaggle/working/vits-vie-reliable-man-dev`

For audiobook-style stability, the next reasonable settings are 5 epochs, max duration 15 to 20 seconds, and a single speaker if the dataset is multi-speaker.

## 9. Resume From Checkpoint

Use:

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_dev.json \
  --resume_from_checkpoint latest
```

If resuming from a specific checkpoint:

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_dev.json \
  --resume_from_checkpoint /kaggle/working/vits-vie-reliable-man-dev/checkpoint-100
```

## 10. Run Inference

Smoke checkpoint:

```bash
python scripts/test_inference_vits.py \
  --model_path /kaggle/working/vits-vie-reliable-man-smoke \
  --output_dir /kaggle/working/inference_samples
```

Development checkpoint:

```bash
python scripts/test_inference_vits.py \
  --model_path /kaggle/working/vits-vie-reliable-man-dev \
  --output_dir /kaggle/working/inference_samples
```

The script tries `transformers.pipeline("text-to-speech")` first and falls back to `AutoTokenizer` plus `VitsModel` if pipeline loading fails.

## 11. Download Output Files

Expected outputs:

```text
/kaggle/working/vits-vie-reliable-man-smoke
/kaggle/working/vits-vie-reliable-man-dev
/kaggle/working/inference_samples
/kaggle/working/dataset_inspection.json
/kaggle/working/training_summary.json
/kaggle/working/vits_vie_reliable_man_outputs.zip
```

In Kaggle, use the output panel to download `vits_vie_reliable_man_outputs.zip` or individual folders/files.

## 12. Common Errors

`dataset_path does not exist`
: Attach the Kaggle dataset to the notebook input and verify the exact path.

`Text column not found` or `Audio column not found`
: Inspect available columns in `/kaggle/working/dataset_inspection.json`, then rerun preparation with `--text_column_name` or `--audio_column_name`.

`Audio cannot be decoded`
: Check that audio paths are valid inside the saved Hugging Face dataset and that `datasets[audio]`, `soundfile`, and decoding backends are installed.

`monotonic_align did not compile`
: Reinstall `Cython`, rerun the build cell, and verify the compiled `.so` file exists.

`CUDA is unavailable`
: Enable GPU in Kaggle notebook settings. CPU training is not practical for this workflow.

`checkpoint conversion fails`
: Check internet access and try again. The conversion downloads MMS assets and writes the local training checkpoint.

`pipeline inference failed`
: The inference script automatically falls back to `VitsModel`. If both fail, verify that training saved `config.json`, tokenizer files, and model weights.

## 13. Out-Of-Memory Fixes

Use one or more of:

- Reduce `per_device_train_batch_size` from 4 to 2 or 1.
- Increase `gradient_accumulation_steps` to keep the effective batch size.
- Lower `max_duration_in_seconds` to 12 or 15.
- Set `max_train_samples` during debugging.
- Set `gradient_checkpointing` to `true`.
- Reduce `preprocessing_num_workers` and `dataloader_num_workers`.

## 14. MMS-TTS vs VITS

VITS is the base architecture: a text encoder, posterior encoder, flow, decoder, duration predictor, and discriminator for GAN-based training.

MMS-TTS is a multilingual extension of VITS with MMS tokenizers and checkpoints for many languages. For Vietnamese, use an MMS-based checkpoint because it already has Vietnamese character/token coverage and speech priors.

## 15. License And Quality Notes

MMS checkpoints are licensed under CC BY-NC 4.0. Fine-tuned models derived from MMS inherit that constraint. This setup does not make any commercial-use claim.

Smoke training is only a wiring test. It does not demonstrate production quality, dataset cleanliness, or perfect Vietnamese audiobook prosody.
