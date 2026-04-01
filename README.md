# Fault Diagnosis (MMP)

This repository is organized around the MMP milling-process dataset and two main experiment tracks:

- `temporal_frequency_gcn` on `mmp_wearbin_w256_s64_k32_uniform`
- `conv_patch_transformer` on `mmp_wearbin_lomo_m3`

The comparison baselines in this repository are:

- `cnn1d`
- `lstm`
- `transformer`

## Layout

- `dataset/`: raw datasets
- `data_processed/`: processed arrays and metadata (ignored by git)
- `checkpoints/`: saved checkpoints and run metadata (ignored by git)
- `logs/`: inference outputs and generated figures (ignored by git)
- `scripts/`: CLI entrypoints and visualization tools
- `src/fdd/`: models, training, inference, and shared utilities

## Dataset

This workflow uses the Mendeley milling dataset. Raw data is not stored in this repository; download it separately and place it under `dataset/`.

- raw data dir:
  `dataset/Multivariate time series data of milling processes with varying tool wear and machine tools`
- dataset download link:
  `https://data.mendeley.com/datasets/zpxs87bjt8/3`
- note:
  keep the extracted raw dataset under the path above before running `scripts/preprocess_mmp.py`

The main processed datasets used in this repository are:

- `data_processed/mmp_wearbin_w256_s64_k32_uniform`
  pure few-shot setting with `4` wear classes and `32` train windows per class
- `data_processed/mmp_wearbin_lomo_m3`
  leave-one-machine-out generalization setting with machine `3` held out as test domain

## Quickstart

### 1) Preprocess MMP

Base processed dataset:

```bash
python3 scripts/preprocess_mmp.py \
  --name mmp_wearbin_w256_s64 \
  --window-length 256 \
  --stride 64 \
  --label-mode wear_bin \
  --wear-bin-thresholds 60,90,120 \
  --split-mode temporal \
  --sensor-downsample auto
```

Leave-one-machine-out dataset:

```bash
python3 scripts/preprocess_mmp.py \
  --name mmp_wearbin_lomo_m3 \
  --window-length 256 \
  --stride 64 \
  --label-mode wear_bin \
  --wear-bin-thresholds 60,90,120 \
  --split-mode leave_one_machine_out \
  --heldout-machine 3 \
  --sensor-downsample auto
```

Create a pure few-shot subset from the base processed dataset:

```bash
python3 scripts/create_fewshot_dataset.py \
  --src-dir data_processed/mmp_wearbin_w256_s64 \
  --out-root data_processed \
  --name mmp_wearbin_w256_s64_k32_uniform \
  --k-per-class 32 \
  --selection uniform \
  --overwrite
```

### 2) Train

Main method 1: `temporal_frequency_gcn` on pure few-shot MMP

```bash
python3 scripts/train.py \
  --data-dir data_processed/mmp_wearbin_w256_s64_k32_uniform \
  --model temporal_frequency_gcn \
  --epochs 80 --batch-size 16 --lr 5e-4 --weight-decay 5e-4 \
  --seed 42 \
  --early-stop-patience 10 --early-stop-metric val/acc \
  --num-workers 12 \
  --amp auto \
  --use-wandb --wandb-project mmp-fdd
```

Main method 2: `conv_patch_transformer` on leave-one-machine-out MMP

```bash
python3 scripts/train.py \
  --data-dir data_processed/mmp_wearbin_lomo_m3 \
  --model conv_patch_transformer \
  --epochs 80 --batch-size 128 --lr 5e-4 --weight-decay 5e-4 \
  --seed 42 \
  --early-stop-patience 10 --early-stop-metric val/acc \
  --num-workers 12 \
  --amp auto \
  --use-wandb --wandb-project mmp-fdd
```

Baselines:

```bash
python3 scripts/train.py \
  --data-dir data_processed/mmp_wearbin_w256_s64_k32_uniform \
  --model cnn1d \
  --epochs 80 --batch-size 16 --lr 5e-4 --weight-decay 5e-4 \
  --seed 42 \
  --run-name mmp_k32_cnn1d_seed42 \
  --early-stop-patience 10 --early-stop-metric val/acc \
  --num-workers 12 \
  --amp auto \
  --use-wandb --wandb-project mmp-fdd
```

```bash
python3 scripts/train.py \
  --data-dir data_processed/mmp_wearbin_w256_s64_k32_uniform \
  --model lstm \
  --epochs 80 --batch-size 16 --lr 5e-4 --weight-decay 5e-4 \
  --seed 42 \
  --early-stop-patience 10 --early-stop-metric val/acc \
  --num-workers 12 \
  --amp auto \
  --use-wandb --wandb-project mmp-fdd
```

```bash
python3 scripts/train.py \
  --data-dir data_processed/mmp_wearbin_w256_s64_k32_uniform \
  --model transformer \
  --epochs 80 --batch-size 16 --lr 5e-4 --weight-decay 5e-4 \
  --seed 42 \
  --early-stop-patience 10 --early-stop-metric val/acc \
  --num-workers 12 \
  --amp auto \
  --use-wandb --wandb-project mmp-fdd
```

### 3) Plot Comparison Curves

Single-model example:

```bash
python3 scripts/plot_comparison.py \
  --models conv_patch_transformer \
  --metric acc \
  --split val \
  --out-dir logs/figures
```

Multi-model example:

```bash
python3 scripts/plot_comparison.py \
  --models temporal_frequency_gcn cnn1d transformer lstm \
  --metric loss \
  --split val \
  --max-runs 5 \
  --out-dir logs/figures
```

### 4) Inference

Pure few-shot TFGCN:

```bash
python3 scripts/infer.py \
  --data-dir data_processed/mmp_wearbin_w256_s64_k32_uniform \
  --checkpoint checkpoints/<run_id>/best.pt \
  --split test \
  --confmat --normalize true \
  --out-dir logs/mmp_k32
```

Leave-one-machine-out conv-patch transformer:

```bash
python3 scripts/infer.py \
  --data-dir data_processed/mmp_wearbin_lomo_m3 \
  --checkpoint checkpoints/<run_id>/best.pt \
  --split test \
  --confmat --normalize true \
  --out-dir logs/mmp_lomo_m3
```

## Metrics

- `acc_window`: window-level classification accuracy on the evaluated split
- `loss_ce`: cross-entropy loss on the evaluated split
- `loss_ce_weighted_train`: cross-entropy computed with training-set class weights

## Notes

- This repository is centered on the MMP workflow.
- The processed datasets under `data_processed/` are generated artifacts and are ignored by git.
- The visualization scripts under `scripts/` are designed to support paper/patent figures for the MMP experiments.
