# UniNILM — Training Code

Code accompanying the paper *UniNILM: A Lightweight Multi-Output Network with Bidirectional Mamba and Day-Type Adaptive Gating for Edge NILM*. The repository contains the UniNILM model and the training/evaluation script used to produce the main results.

---

## Repository Layout

```
UniNILM/
├── README.md                          # This file
├── train_uninilm.py                   # UniNILM model + training/evaluation script
├── data/                              # Datasets (not included; see "How to Run")
└── trained_models/                    # Checkpoints (not included; produced by training)
```

---

## Script: `train_uninilm.py`

This is the core script of the repository. It defines the data pipeline, the UniNILM model, and the training/evaluation protocol used to produce the main results.

**Data pipeline.** `NILMDataset` loads the aligned aggregate-power file (`SP` column) together with the per-appliance columns, builds sliding windows of length `SEQ_LENGTH = 480` (8 hours at 1-minute resolution), and computes the day-type feature vector `[weekday, weekend flag, weekday flag, hour, minute]` (5 dimensions) from the Unix timestamps. Normalization statistics are computed on the training split only. The split is unified across all experiments: the first 4 weeks (40,320 samples) for training, the next 4 weeks for validation, and the remainder for testing; the 8-week setting (`--train-weeks 8`, the default) doubles the training and validation partitions while keeping the test partition unchanged.

**Model.** `UniNILM` is a multi-output network: a 3-channel input projection (normalized power, difference, log-power), a local convolutional stem (`ResidualConvBlock`), three bidirectional Mamba layers, and a day-type adaptive gate that fuses the Mamba features with the projected day-type vector before a shared output head predicts all appliances jointly. The bidirectional Mamba layers are implemented with the official `mamba_ssm` CUDA kernels.

**Training protocol.** Masked MSE loss (NaN ground-truth entries are ignored), AdamW with `lr = 1e-4` and `weight_decay = 1e-2`, cosine annealing with warm restarts (`T_0 = 10`), 40 epochs, batch size 128, gradient clipping at norm 1.0, and FP32 training. The best checkpoint is selected on the validation split, and the test split is evaluated once with that checkpoint. Training resumes automatically from `<ckpt>_ckpt.pt` if an interrupted run is restarted.

**Usage.**

```bash
# Train and evaluate on the default AMPds2 file (8-week split)
python train_uninilm.py

# The 4-week configuration used for the reported results
python train_uninilm.py --train-weeks 4 --ckpt trained_models/uninilm_ampds2_week4.pt

# UKDALE (House 1) with the five selected appliances
python train_uninilm.py --data data/house_1_prepared.csv \
    --appliances dishwasher hairdryer kettle microwave toaster \
    --train-weeks 4 --ckpt trained_models/uninilm_ukdale_week4.pt
```

Optional arguments: `--data` (aligned CSV), `--appliances` (target columns), `--epochs`, `--lr`, `--batch-size`, `--train-weeks`, `--ckpt` (checkpoint path), `--prefix` (log prefix), `--force-train` (discard existing checkpoints).

**Outputs.** Checkpoints are written to the path given by `--ckpt` (default `trained_models/best_UniNILM.pt`), and a JSON summary of the test results to `trained_models/uninilm_results.json`.

---

## How to Run

**Dependencies.** Python 3.10+, PyTorch with CUDA, NumPy, Pandas, and `mamba_ssm`. `mamba_ssm` is **required** (not optional): the bidirectional Mamba layers are built on its CUDA kernels, and there is no CPU or pure-PyTorch substitute. Install it with:

```bash
pip install mamba-ssm
```

Building `mamba_ssm` requires a CUDA toolkit and a CUDA-capable GPU, so training must run on a GPU machine.

**Data.** Dataset files are not distributed with this repository. Place the aligned CSVs under `data/`, or point the environment variables to them:

```bash
export AMPDS2_PATH=/path/to/ampds2_aligned.csv
export UKDALE_PATH=/path/to/house_5_prepared.csv
```

The aligned AMPds2 file is expected to contain a `unix_ts` column, the aggregate active power in `SP`, and the eight appliance columns `BME, DWE, FGE, TVE, RSE, DNE, HPE, CWE`. The UKDALE files follow the same layout with the five selected appliance columns.

**Checkpoints.** Pretrained weights are not included; train the model with `train_uninilm.py` (`--ckpt` can be used to write any path).

```bash
python train_uninilm.py --train-weeks 4 --ckpt trained_models/uninilm_ampds2_week4.pt
```

---

## Notes

1. A CUDA-capable GPU with a working `mamba_ssm` installation is required; the script selects CUDA automatically and does not provide a CPU-only path.
2. `--train-weeks 4` reproduces the 4-week split (40,320 training / 40,320 validation samples) used for the reported results; the test partition is identical in both the 4-week and 8-week settings.
