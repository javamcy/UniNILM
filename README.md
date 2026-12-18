# UniNILM — Training and Supplementary Evaluation Code

Code accompanying the paper *UniNILM: A Lightweight Multi-Output Network with Bidirectional Mamba and Day-Type Adaptive Gating for Edge NILM*. The repository contains the training/evaluation script of UniNILM and a set of supplementary evaluation scripts covering on/off (event) detection, robustness to data-transmission drops, concurrent-load analysis, and cross-household generalization.

---

## Repository Layout

```
UniNILM/
├── README.md                          # This file
├── train_uninilm.py                   # UniNILM model + training/evaluation script
├── evaluation/                        # Supplementary evaluation scripts
│   ├── concurrent_analysis.py         # Concurrent-load analysis (AMPds2 week4)
│   ├── make_concurrent_figure.py      # Figure: MAE vs. number of concurrently active appliances
│   ├── compute_onoff_metrics.py       # On/off metrics with a fixed 10 W threshold
│   ├── compute_onoff_calibrated.py    # On/off metrics with per-appliance calibrated thresholds
│   ├── atp_itp_calibrated.py          # Event-level ATP/ITP under calibrated thresholds
│   ├── dropout_sim.py                 # Robustness to data-transmission drops
│   ├── cross_rerun.py                 # Cross-household (UKDALE House1 -> House5) evaluation
│   └── verify_ukdale_mae.py           # Per-appliance UKDALE MAE sanity check
├── data/                              # Datasets (not included; see "How to Run")
├── trained_models/                    # Checkpoints (not included; produced by training)
└── results/                           # JSON outputs and figures (created at run time)
```

---

## Main Script: `train_uninilm.py`

This is the core script of the repository. It defines the data pipeline, the UniNILM model, and the training/evaluation protocol used to produce the main results.

**Data pipeline.** `NILMDataset` loads the aligned aggregate-power file (`SP` column) together with the per-appliance columns, builds sliding windows of length `SEQ_LENGTH = 480` (8 hours at 1-minute resolution), and computes the day-type feature vector `[weekday, weekend flag, weekday flag, hour, minute]` (5 dimensions) from the Unix timestamps. Normalization statistics are computed on the training split only. The split is unified across all experiments: the first 4 weeks (40,320 samples) for training, the next 4 weeks for validation, and the remainder for testing; the 8-week setting (`--train-weeks 8`, the default) doubles the training and validation partitions while keeping the test partition unchanged.

**Model.** `UniNILM` is a multi-output network: a 3-channel input projection (normalized power, difference, log-power), a local convolutional stem (`ResidualConvBlock`), three bidirectional Mamba layers, and a day-type adaptive gate that fuses the Mamba features with the projected day-type vector before a shared output head predicts all appliances jointly. When `mamba_ssm` is unavailable, a pure-PyTorch SSM block is used as a drop-in replacement.

**Training protocol.** Masked MSE loss (NaN ground-truth entries are ignored), AdamW with `lr = 1e-4` and `weight_decay = 1e-2`, cosine annealing with warm restarts (`T_0 = 10`), 40 epochs, batch size 128, gradient clipping at norm 1.0, and FP32 training. The best checkpoint is selected on the validation split, and the test split is evaluated once with that checkpoint. Training resumes automatically from `<ckpt>_ckpt.pt` if an interrupted run is restarted.

**Usage.**

```bash
# Train and evaluate on the default AMPds2 file (8-week split)
python train_uninilm.py

# The 4-week configuration used by the evaluation scripts below
python train_uninilm.py --train-weeks 4 --ckpt trained_models/uninilm_ampds2_week4.pt

# UKDALE (House 1) with the five selected appliances
python train_uninilm.py --data data/house_1_prepared.csv \
    --appliances dishwasher hairdryer kettle microwave toaster \
    --train-weeks 4 --ckpt trained_models/uninilm_ukdale_week4.pt
```

Optional arguments: `--data` (aligned CSV), `--appliances` (target columns), `--epochs`, `--lr`, `--batch-size`, `--train-weeks`, `--ckpt` (checkpoint path), `--prefix` (log prefix), `--force-train` (discard existing checkpoints).

---

## Supplementary Evaluation Scripts

All scripts read the test split with `train_size = val_size = 40320` (4-week configuration) and load the UniNILM checkpoint from `trained_models/uninilm_ampds2_week4.pt` (override with the `UNINILM_AMPDS2_CKPT` environment variable; the UKDALE scripts use `UNINILM_UKDALE_CKPT`, default `trained_models/uninilm_ukdale_week4.pt`).

### 1) Concurrent-load analysis

| Script | Description |
|---|---|
| `concurrent_analysis.py` | MAE per number of concurrently active appliances (10 W on-threshold, non-overlapping 480-step windows). Reports fine-grained values (0–8 concurrent appliances) and grouped values (isolated 0–1 / light 2–3 / busy ≥ 4). |
| `make_concurrent_figure.py` | Builds `results/concurrent_analysis.pdf` and `.png` from the JSON output. |

### 2) On/off detection metrics

| Script | Description |
|---|---|
| `compute_onoff_metrics.py` | Step-level F1/precision/recall and event-level ATP/ITP at a fixed 10 W threshold. |
| `compute_onoff_calibrated.py` | Per-appliance thresholds selected on the **validation set** (grid search 5–100 W, F1-maximizing) and then applied to the test set. |
| `atp_itp_calibrated.py` | Event-level ATP/ITP/miss/FP counts under the calibrated thresholds written by `compute_onoff_calibrated.py`. |

### 3) Drop robustness

| Script | Description |
|---|---|
| `dropout_sim.py` | Randomly zeroes 5/10/20% of the input time steps at inference and measures MAE degradation on the test split. |

### 4) Cross-household generalization

| Script | Description |
|---|---|
| `cross_rerun.py` | UKDALE House 1 (training) to House 5 (testing) cross-household experiment. Normalization statistics come from the first 4 weeks of House 5, appliances that are missing in House 5 are excluded, and the MAE is weighted by the number of valid samples per appliance. |
| `verify_ukdale_mae.py` | Per-appliance MAE sanity check for the UKDALE model. |

---

## How to Run

**Dependencies.** Python 3.10+, PyTorch (CUDA recommended), NumPy, Pandas, Matplotlib, and `mamba_ssm` (optional; without it the pure-PyTorch SSM fallback is used).

**Data.** Dataset files are not distributed with this repository. Place the aligned CSVs under `data/`, or point the environment variables to them:

```bash
export AMPDS2_PATH=/path/to/ampds2_aligned.csv
export UKDALE_PATH=/path/to/house_5_prepared.csv
```

The aligned AMPds2 file is expected to contain a `unix_ts` column, the aggregate active power in `SP`, and the eight appliance columns `BME, DWE, FGE, TVE, RSE, DNE, HPE, CWE`. The UKDALE files follow the same layout with the five selected appliance columns.

**Checkpoints.** Pretrained weights are not included. Train the model with `train_uninilm.py`; the evaluation scripts expect the checkpoint paths described above (`--ckpt` can be used to write any path).

**Outputs.** Every evaluation script writes its JSON output and any generated figure to `results/`, which is created automatically.

```bash
python train_uninilm.py --train-weeks 4 --ckpt trained_models/uninilm_ampds2_week4.pt
python evaluation/concurrent_analysis.py
python evaluation/make_concurrent_figure.py
python evaluation/compute_onoff_metrics.py
python evaluation/compute_onoff_calibrated.py
python evaluation/atp_itp_calibrated.py
python evaluation/dropout_sim.py
```

---

## Notes

1. Per-appliance threshold calibration (grid 5–100 W, step 5 W) is performed on the **validation split only**; the test split is used solely to report the metrics for the selected thresholds.
2. `dropout_sim.py` masks input time steps at inference only; the model is not retrained or adapted.
3. In `cross_rerun.py`, `train_size = 40320` corresponds to the first 4 weeks of House 5 used for normalization statistics.
4. All scripts fall back to CPU when CUDA is unavailable, but full training runs are intended for a GPU.
