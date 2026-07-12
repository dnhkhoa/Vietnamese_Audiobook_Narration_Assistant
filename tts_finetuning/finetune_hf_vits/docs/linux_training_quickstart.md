# Linux/WSL2 Training Quickstart

This guide runs the Vietnamese MMS/VITS fine-tuning workflow on Linux or WSL2.

## 1. Create A Virtual Environment

```bash
cd tts_finetuning/finetune_hf_vits

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 2. Install PyTorch CUDA

Install the PyTorch build that matches your CUDA driver. For a common CUDA 12.1 setup:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If your machine uses another CUDA version, use the command from:

https://pytorch.org/get-started/locally/

Check CUDA:

```bash
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
```

## 3. Install Project Dependencies

```bash
pip install -r requirements.txt
pip install accelerate datasets transformers soundfile librosa scipy evaluate jiwer tensorboard
```

## 4. Build `monotonic_align`

```bash
cd monotonic_align
mkdir -p monotonic_align
python setup.py build_ext --inplace
cd ..
```

Verify the compiled extension:

```bash
find monotonic_align -name "*.so" -print
```

## 5. Use A Local Dataset Path

Kaggle configs default to:

```json
"dataset_path": "/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset"
```

For Linux/WSL2, copy one of the local placeholder configs and update:

```json
"dataset_path": "/path/to/reliable_man_hf_dataset",
"model_name_or_path": "./outputs/mms-tts-vie-train",
"output_dir": "./outputs/vits-vie-reliable-man-smoke"
```

Inspect the local dataset:

```bash
python scripts/inspect_reliable_man_dataset.py \
  --dataset_path /path/to/reliable_man_hf_dataset \
  --output_path ./outputs/dataset_inspection.json
```

## 6. Convert Vietnamese MMS Checkpoint

```bash
mkdir -p outputs

python convert_original_discriminator_checkpoint.py \
  --language_code vie \
  --pytorch_dump_folder_path ./outputs/mms-tts-vie-train
```

## 7. RTX 3060 12GB Safe Settings

Use these local config values for a safer first run:

```json
"per_device_train_batch_size": 1,
"per_device_eval_batch_size": 1,
"gradient_accumulation_steps": 16,
"max_duration_in_seconds": 10.0,
"fp16": true,
"learning_rate": 2e-5
```

If memory allows, raise `max_duration_in_seconds` to `15.0`.

## 8. Run Smoke Training

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_local_smoke.json
```

## 9. Run Inference

```bash
python scripts/test_inference_vits.py \
  --model_path ./outputs/vits-vie-reliable-man-smoke \
  --output_dir ./outputs/inference_samples
```

## 10. Run Development Training

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_local_dev.json
```

Resume:

```bash
accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_local_dev.json \
  --resume_from_checkpoint latest
```

## 11. OOM Fixes

- Set `per_device_train_batch_size` to `1`.
- Increase `gradient_accumulation_steps` to `16` or `32`.
- Lower `max_duration_in_seconds` to `10.0`.
- Set `max_train_samples` for debugging.
- Set `gradient_checkpointing` to `true`.
- Lower `preprocessing_num_workers` and `dataloader_num_workers` to `1`.
- Close other GPU processes and check `nvidia-smi`.

Smoke training only verifies that the pipeline runs. Do not treat it as a quality result.
