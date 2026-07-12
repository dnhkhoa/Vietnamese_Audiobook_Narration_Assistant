# Vietnamese MMS/VITS TTS Fine-Tuning

This module contains a practical workflow for fine-tuning Vietnamese MMS/VITS text-to-speech models.

It is based on the upstream project:

https://github.com/ylacombe/finetune-hf-vits

The dataset is expected to be a local Hugging Face dataset loaded with `datasets.load_from_disk`.

Default Kaggle dataset path:

```text
/kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset
```

If you run outside Kaggle, update `dataset_path` in the training config to your local dataset path. Do not commit datasets, checkpoints, generated audio, cache folders, or model weights.

## Run Order

1. Install dependencies
2. Build `monotonic_align`
3. Inspect dataset
4. Convert MMS Vietnamese checkpoint
5. Run smoke training
6. Run inference
7. Run development training

## Commands

```bash
cd tts_finetuning/finetune_hf_vits

pip install -r requirements.txt
pip install accelerate datasets transformers soundfile librosa scipy evaluate jiwer tensorboard

cd monotonic_align
mkdir -p monotonic_align
python setup.py build_ext --inplace
cd ..

python scripts/inspect_reliable_man_dataset.py \
  --dataset_path /kaggle/input/reliable-man-dataset/reliable_man_dataset/hf_dataset \
  --output_path /kaggle/working/dataset_inspection.json

python convert_original_discriminator_checkpoint.py \
  --language_code vie \
  --pytorch_dump_folder_path /kaggle/working/mms-tts-vie-train

accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_smoke.json

python scripts/test_inference_vits.py \
  --model_path /kaggle/working/vits-vie-reliable-man-smoke \
  --output_dir /kaggle/working/inference_samples

accelerate launch run_vits_finetuning.py \
  training_config_examples/finetune_mms_tts_vie_reliable_man_dev.json
```

For Kaggle, the notebook entry point is:

```text
tts_finetuning/finetune_hf_vits/notebooks/finetune_mms_tts_vie_reliable_man_kaggle.ipynb
```
