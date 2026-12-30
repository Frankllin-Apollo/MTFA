# MTFA: Multivariate Time Series Anomaly Detection via Structured Spectral Interaction and Frequency-Conditioned Association Learning

Official PyTorch implementation of **MTFA**.

## Overview

MTFA is a dual-branch unsupervised anomaly detection framework for multivariate time series that couples multiscale temporal modeling with structured complex-spectral interaction:

- **Multiscale Temporal Modeling (MTM)**: Extracts complementary short-range and wider local temporal dynamics via parallel circular-padded depthwise convolutions (`k = 2, 7`), followed by temporal self-attention in a shared encoder.
- **Learnable Frequency-Band Multi-Head Attention (LFMA)**: Applies orthonormal `rfft` to preserve both amplitude and phase, partitions complex Fourier coefficients into `(B, M)` frequency bands (`B = 3, M = 17` for `L = 100`), and models parallel intra-band and inter-band spectral interactions before mapping back via `irfft`.
- **Frequency-Conditioned Association Learning (FCM)**: Uses the spectrally refined representation to query multiscale temporal features through cross-attention inside a parameter-shared encoder.
- **Symmetric Cross-View JS Alignment**: Trains both branches jointly with dual-branch reconstruction loss and symmetric Jensen-Shannon (JS) divergence between temporal and frequency-conditioned attention distributions (`lambda_js = 1.0`).
- **Dual-Axis Spectral Consistency Scoring**: Combines dual-branch reconstruction error, cross-view JS discrepancy, and parameter-free intra-band / inter-band spectral consistency of the reconstructed series at inference time.

## Repository Structure

```text
MTFA/
├── model/
│   ├── __init__.py
│   ├── attention.py           # Scaled dot-product attention & multi-head projection
│   ├── js_divergence.py       # Symmetric Jensen-Shannon divergence
│   ├── lfma.py                # Complex Fourier embedding & dual-axis LFMA
│   ├── multiscale_conv.py     # Dual-scale circular depthwise convolution (k=2, 7)
│   └── mtfa.py                # Shared encoder & full MTFA architecture
├── utils/
│   ├── __init__.py
│   ├── data_loader.py         # Loaders for the 6 benchmarks (single-read 80/20 split, StandardScaler)
│   ├── metrics.py             # Original official evaluation (scikit-learn, TSB-AD, VUS, affiliation)
│   ├── summarize_results.py   # Multi-seed Mean +/- Std aggregator
│   └── tools.py               # Seeding, checkpointing, and early stopping
├── scripts/
│   ├── prepare_hai.py         # HAI 21.03 leak-free preprocessing (removes 43,202 overlapping rows)
│   ├── SMD.sh
│   ├── MSL.sh
│   ├── SWaT.sh
│   ├── PSM.sh
│   ├── HAI.sh
│   ├── SWAN.sh
│   └── run_all_seeds.sh       # Batch 5-seed runner (2027-2031) + summary
├── trainer.py                 # Training, strict checkpoint loading, score caching, and evaluation
├── run.py                     # Command-line entry point & dataset profiles
├── requirements.txt
└── README.md
```

## Installation

1. Install Python dependencies (verified with Python 3.8 / 3.10, PyTorch `2.4.1` / `2.5.0`, NumPy `1.24+`, Pandas `2.0+`, scikit-learn `1.3+`):

```bash
pip install -r requirements.txt
```

2. Install the official original evaluation libraries invoked by `utils/metrics.py` (strictly no point adjustment; checked upfront before test inference begins):

```bash
# Required: Official TSB-AD evaluator for primary VUS-ROC and VUS-PR (buffer=200, thre=250)
git clone https://github.com/TheDatumOrg/TSB-AD.git
pip install -e ./TSB-AD

# Optional (for full 8-metric Table 4 reproduction with --require_all_metrics):
# Official VUS library for Range-AUC-ROC and Range-AUC-PR (window=200)
git clone https://github.com/TheDatumOrg/VUS.git
pip install -e ./VUS

# Official Affiliation library for Aff-F1
pip install git+https://github.com/ahstat/affiliation-metrics-py.git
```

> **Reproducibility note on Range-AUC:** Primary metrics (`VUS-ROC`, `VUS-PR`) match the official `TSB-AD` `basic_metricor.RangeAUC_volume_opt` implementation within floating-point precision ($<10^{-15}$). For the auxiliary `Range-AUC-ROC / Range-AUC-PR` columns in Table 4, `TheDatumOrg/VUS` (`main`) differs from the paper's Table 4 evaluation boundary by 1 sample on the right anomaly margin; for MTFA, the observed differences in five-seed mean Range-AUC scores across the four datasets are below $0.03$ percentage points. This implementation difference does not affect the primary VUS-ROC or VUS-PR metrics.

## Datasets

Place the six public benchmarks under `./dataset/` (or pass a custom root via `--data_path`):

```text
dataset/
├── SMD/
│   ├── SMD_train.npy
│   ├── SMD_test.npy
│   └── SMD_test_label.npy
├── MSL/
│   ├── MSL_train.npy
│   ├── MSL_test.npy
│   └── MSL_test_label.npy
├── SWaT/
│   ├── SWaT_train.npy
│   ├── SWaT_test.npy
│   └── SWaT_test_label.npy
├── PSM/
│   ├── train.csv
│   ├── test.csv
│   └── test_label.csv
├── HAI/
│   └── prepared_v1/
│       ├── manifest.json
│       ├── train_*.npy
│       ├── valid_*.npy
│       ├── test_*.npy
│       └── test_*_label.npy
└── NIPS_TS_Swan/
    ├── NIPS_TS_Swan_train.npy
    ├── NIPS_TS_Swan_test.npy
    └── NIPS_TS_Swan_test_label.npy
```

For single-sequence benchmarks (`SMD`, `MSL`, `SWaT`, `PSM`, `NIPS_TS_Swan`), the training series is split chronologically into 80% training / 20% unlabeled validation at `L = 100` boundaries, and `StandardScaler` is fit strictly on the training split.

### Preparing HAI (`dataset/HAI/prepared_v1/`)

We use **HAI 21.03** (79 sensor channels, 1-second sampling) and remove `43,202` training samples whose timestamps overlap with the official test recordings (from `921,603` original training samples). The remaining `878,401` samples are chronologically partitioned into `702,700` optimization samples (**3 training recordings**, `7,026` non-overlapping windows) and `175,701` validation samples (**1 validation recording**, `1,757` windows), paired with **5 test recordings** (`402,000` evaluated steps / `4,020` windows). Standardization is fitted exclusively on the optimization partition, and incomplete trailing windows (`< 100` steps) are discarded independently for each segment so windows and segment-level VUS / Range-AUC / Aff-F1 evaluations never cross recording boundaries.

To generate `dataset/HAI/prepared_v1/` directly from the official HAI 21.03 CSV files (`train1..3.csv` and `test1..5.csv`, or `.csv.gz`), run:

```bash
python scripts/prepare_hai.py \
  --raw_dir ./dataset/HAI/21.03 \
  --output_dir ./dataset/HAI/prepared_v1
```

This creates the segment arrays alongside `manifest.json`:

```json
{
  "channels": 79,
  "train": [
    {"data": "train_train1_0.npy"},
    {"data": "train_train2_0.npy"},
    {"data": "train_train3_0.npy"}
  ],
  "valid": [
    {"data": "valid_train3_0.npy"}
  ],
  "test": [
    {"data": "test_test1.npy", "labels": "test_test1_label.npy"},
    {"data": "test_test2.npy", "labels": "test_test2_label.npy"},
    {"data": "test_test3.npy", "labels": "test_test3_label.npy"},
    {"data": "test_test4.npy", "labels": "test_test4_label.npy"},
    {"data": "test_test5.npy", "labels": "test_test5_label.npy"}
  ]
}
```

## Quick Start

Run single-seed training and evaluation with the provided dataset scripts (optional first argument sets the random seed, default `2027`):

```bash
bash scripts/SWaT.sh 2027
bash scripts/SMD.sh 2027
bash scripts/PSM.sh 2027
bash scripts/HAI.sh 2027
bash scripts/MSL.sh 2027
bash scripts/SWAN.sh 2027
```

Run the full five-seed benchmark suite (`2027`–`2031`) and print `Mean +/- Std` summaries:

```bash
bash scripts/run_all_seeds.sh
```

Or evaluate an existing checkpoint directly (saves `scores.npz` and `test_metrics.json`):

```bash
python run.py \
  --dataset PSM \
  --mode test \
  --seed 2027 \
  --checkpoint_path ./checkpoints/seed2027/PSM/checkpoint.pth \
  --require_all_metrics
```

## Five-Seed Benchmark Results

Averaged over five independent random seeds (`2027`–`2031`) under strict non-point-adjusted evaluation (official TSB-AD VUS with maximum buffer `200` and `250` thresholds):

| Dataset | VUS-ROC (%) | VUS-PR (%) |
|---|---:|---:|
| SWaT | 67.42 | 48.59 |
| SMD | 87.32 | 21.74 |
| PSM | 80.85 | 61.44 |
| HAI | 98.92 | 84.29 |
| MSL | 69.18 | 19.97 |
| SWAN | 96.87 | 94.36 |
| **Average** | **83.43** | **55.07** |
