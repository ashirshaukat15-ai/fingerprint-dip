---

### `README.md`

```markdown
# Fingerprint DIP Enhancement, Minutiae Extraction & ADB Store

A reproducible **Digital Image Processing (DIP)** pipeline for fingerprint enhancement, thinning, minutiae extraction, and benchmark evaluation—integrated with an **Advanced Database (ADB)** SQLite store using **B-tree** and **R-tree** spatial indexes.

## Features
* **Preprocessing (`src/preprocess.py`):** Foreground segmentation via variance thresholding and contrast stretching.
* **Ridge Enhancement (`src/enhancement.py`):** Block-wise orientation & frequency field estimation, oriented Gabor filter bank, and CLAHE refinement.
* **Thinning (`src/thinning.py`):** Adaptive binarization and Zhang–Suen skeletonization.
* **Minutiae Extraction (`src/minutiae.py`):** Crossing Number (CN) ending/bifurcation detection with border masking and minimum-distance suppression.
* **Evaluation & Parameter Sweeps (`src/evaluate.py`, `src/pipeline.py`):** Computes PSNR, SSIM, Precision, Recall, F1 (against JSON ground truth), runtime breakdowns, and 4 trade-off sweeps.
* **Indexed Feature & Minutiae Store (`src/db.py`):** Normalized SQLite schema (`fingerprints`, `runs`, `minutiae`) with B-tree indexes and an R-tree virtual table (`minutiae_rtree`) for $O(\log N)$ bounding-box spatial queries.

## Project Structure
```text
fingerprint-dip/
├── data/
│   ├── ground_truth/         # Manual minutiae JSON annotations
│   ├── raw/                  # Full DB1 benchmark dataset (ignored/local if large)
│   └── subset_50/            # 50-image FVC DB1/DB4 subset
├── outputs/
│   ├── figures/              # Step-by-step visualizations & sweep plots
│   ├── logs/                 # Evaluation & parameter sweep CSV logs
│   └── fingerprint_adb.sqlite # Indexed SQLite feature & run database
├── src/
│   ├── annotate_gt.py        # Ground-truth annotation helper
│   ├── check_data.py         # Dataset verification script
│   ├── db.py                 # SQLite schema, B-tree/R-tree indexes & queries
│   ├── enhancement.py        # Orientation, frequency, Gabor & CLAHE
│   ├── evaluate.py           # PSNR, SSIM & minutiae matching metrics
│   ├── minutiae.py           # Crossing number extraction & filtering
│   ├── pipeline.py           # End-to-end runner & parameter sweeps
│   ├── preprocess.py         # Segmentation & contrast stretching
│   └── thinning.py           # Binarization & Zhang–Suen thinning
├── README.md
├── REPORT.md
└── test_env.py