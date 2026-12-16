# Fingerprint Enhancement & Minutiae Extraction Pipeline

A modular, reproducible Digital Image Processing (DIP) pipeline in Python and OpenCV for fingerprint segmentation, Gabor + CLAHE ridge enhancement, Zhang–Suen skeletonization, and Crossing Number ($CN$) minutiae extraction.

## Pipeline Stages
1. **Preprocessing (`src/preprocess.py`):** Block-wise variance foreground segmentation, morphological cleanup, and percentile contrast stretching.
2. **Orientation & Frequency Estimation (`src/enhancement.py`):** Sobel structure-tensor local ridge orientation and FFT-based ridge frequency estimation.
3. **Ridge Enhancement (`src/enhancement.py`):** Orientation-selective 2D Gabor filter bank followed by mask-constrained CLAHE.
4. **Binarization & Thinning (`src/thinning.py`):** Adaptive Gaussian ridge thresholding and iterative Zhang–Suen 1-pixel skeletonization.
5. **Minutiae Extraction & Pruning (`src/minutiae.py`):** 8-neighbor Crossing Number detection ($CN=1$ endings, $CN=3$ bifurcations) with border and Euclidean distance pruning (`min_dist=14.0`).
6. **Evaluation & Sweeps (`src/evaluate.py`, `src/pipeline.py`):** Foreground PSNR/SSIM, KD-Tree ground-truth Precision/Recall/F1 matching, and automated parameter trade-off sweeps.

## Benchmark Results (FVC DB1)
| Dataset | Images | PSNR (dB) | SSIM | Avg Pruned Minutiae | Avg Time / Image |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `subset_50` | 50 | 10.92 | 0.3798 | 8.74 | 0.90 s |
| `DB1` (Full) | 160 | 11.56 | 0.4388 | 7.61 | 0.89 s |

## Project Structure
```text
fingerprint-dip/
├── data/
│   ├── ground_truth/        # JSON minutiae annotations
│   ├── raw/                 # Full FVC DB1 dataset
│   └── subset_50/           # 50-image validation subset
├── outputs/
│   ├── figures/             # Stage visualizations & trade-off plots
│   └── logs/                # Metrics & parameter sweep CSVs
├── src/
│   ├── annotate_gt.py       # Interactive ground-truth annotation tool
│   ├── enhancement.py       # Orientation, frequency, Gabor & CLAHE
│   ├── evaluate.py          # PSNR, SSIM & KD-Tree minutiae matching
│   ├── minutiae.py          # Crossing Number detection & spur pruning
│   ├── pipeline.py          # End-to-end runner & parameter sweeps
│   ├── preprocess.py        # Segmentation & contrast stretching
│   └── thinning.py          # Adaptive binarization & Zhang-Suen thinning
├── README.md
└── REPORT.md