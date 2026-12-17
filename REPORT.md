# Fingerprint Enhancement, Minutiae Extraction & Indexed Feature Store

**Author:** Ashir Shaukat (`ashirshaukat15-ai`)  
**Repository:** [ashirshaukat15-ai/fingerprint-dip](https://github.com/ashirshaukat15-ai/fingerprint-dip)  
**Course / Lab:** Digital Image Processing (DIP) & Advanced Database (ADB) Integration

---

## 1. Objective
Design and implement a reproducible, end-to-end fingerprint enhancement and minutiae extraction pipeline in Python/OpenCV, evaluate image enhancement quality and detection accuracy across FVC benchmark subsets, and persist all metadata, run metrics, and spatial minutiae features in a normalized, indexed SQLite database.

---

## 2. System Architecture
The codebase under `src/` is structured into modular stages:

1. **Preprocessing (`src/preprocess.py`):** Converts raw fingerprint scans to grayscale, segments foreground ridge regions from background using block-wise variance thresholding, and applies contrast stretching.
2. **Enhancement (`src/enhancement.py`):**
   * Estimates local ridge **orientation field** and **frequency field** per block.
   * Applies an oriented **Gabor filter bank** to enhance ridge-valley clarity while suppressing noise.
   * Refines local contrast with **CLAHE** (Contrast Limited Adaptive Histogram Equalization).
3. **Binarization & Thinning (`src/thinning.py`):** Performs adaptive thresholding (`block_size=15`, `c_offset=-3.0`) followed by **Zhang–Suen thinning** to reduce ridges to 1-pixel-wide skeletons.
4. **Minutiae Extraction (`src/minutiae.py`):** Computes **Crossing Numbers (CN)** over the skeletonized image to classify ridge **endings** and **bifurcations**, filtering false candidates via foreground masks and minimum Euclidean distance suppression (`min_dist=14.0`).
5. **Evaluation & Sweeps (`src/evaluate.py`, `src/pipeline.py`):** Measures enhancement quality (**PSNR**, **SSIM**), minutiae matching accuracy (**Precision**, **Recall**, **F1** against ground-truth JSON annotations in `data/ground_truth/`), execution latency, and multi-parameter trade-off sweeps.
6. **ADB Persistence (`src/db.py`):** Stores unique fingerprint metadata, per-image run metrics, and extracted minutiae inside an ACID-compliant SQLite store (`outputs/fingerprint_adb.sqlite`) with **B-tree** and **R-tree** spatial indexes.

---

## 3. Experimental Setup & Benchmarks
* **Datasets:**
  * `data/subset_50/`: 50-image representative subset from FVC DB1 and DB4.
  * `data/raw/`: Full DB1 benchmark split (160 `.tif` images).
  * `data/ground_truth/`: Manually annotated JSON files (`db1_101_1.json`, `db1_102_1.json`, `db1_103_1.json`).
* **Default Pipeline Parameters:**
  * `block_size`: `16`
  * `var_threshold`: `150.0`
  * `num_orientations`: `8`
  * `c_offset`: `-3.0`
  * `min_dist`: `14.0`

---

## 4. Quantitative Results

### 4.1 Baseline Evaluation Summary
| Dataset Split | Images | Avg PSNR (dB) | Avg SSIM | Avg Detected Minutiae | Avg Runtime / Image (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`subset_50`** | 50 | `10.9241` | `0.3798` | `8.7400` | `1.0359` |
| **`db1`** | 160 | `11.5586` | `0.4388` | `7.6125` | `1.1857` |

*(Detailed per-image metrics are logged to `outputs/logs/subset_metrics.csv` and `outputs/logs/db1_metrics.csv`.)*

### 4.2 Parameter Trade-Off Sweeps
Four systematic sweeps were executed over the sample set and visualized in `outputs/figures/step7_tradeoffs.png`:
* **Gabor Orientations (`num_orientations` ∈ {4, 6, 8, 12, 16}):** Logged in `outputs/logs/sweep_orientations.csv`. Increasing orientation resolution increases enhancement time linearly while refining ridge alignment.
* **Adaptive Threshold Offset (`c_offset` ∈ {-8, -5, -3, -1, 1, 3}):** Logged in `outputs/logs/sweep_threshold.csv`. Lower/higher offsets directly control ridge thickness and resulting spurious minutiae counts.
* **Block Size (`block_size` ∈ {8, 12, 16, 24}):** Logged in `outputs/logs/sweep_block_size.csv`. Balances local orientation sensitivity against SSIM smoothness.
* **Minimum Distance (`min_dist` ∈ {6, 10, 14, 18}):** Logged in `outputs/logs/sweep_min_dist.csv`. Suppresses clustered false minutiae near ridge breaks and borders.

---

## 5. Visual Outputs
All intermediate and final figures are saved under `outputs/figures/`:
* `step3_preprocess.png` — Raw input, foreground mask, and contrast-stretched image.
* `step4_orient_freq.png` — Estimated ridge orientation and frequency fields.
* `step4_gabor_clahe.png` — Gabor-enhanced vs. CLAHE-refined outputs.
* `step5_thinning.png` — Adaptive binarized ridges and Zhang–Suen skeleton.
* `step6_minutiae.png` — Detected ridge endings and bifurcations overlaid on the skeleton.
* `step7_tradeoffs.png` — 2×2 parameter sweep trade-off plots.

---

## 6. Advanced Database (ADB) Integration — Indexed Feature & Minutiae Store

To persist pipeline outputs for structured querying and fast spatial retrieval, the project integrates a normalized SQLite database (`src/db.py` → `outputs/fingerprint_adb.sqlite`). All writes run inside atomic transactions with `PRAGMA foreign_keys = ON`, `ON DELETE CASCADE` integrity, and `UPSERT` (`ON CONFLICT DO UPDATE`) semantics so re-running the pipeline stays idempotent without creating duplicate records.

### 6.1 Normalized Relational Schema
| Table | Purpose | Key Columns & Constraints |
| :--- | :--- | :--- |
| **`fingerprints`** | Unique fingerprint image metadata | `fingerprint_id` (PK), `filename` (`UNIQUE`), `dataset_split`, `width`, `height` |
| **`runs`** | Per-image evaluation metrics & parameters | `run_id` (PK), `fingerprint_id` (FK), `split_name`, `block_size`, `var_threshold`, `num_orientations`, `c_offset`, `min_dist`, `psnr`, `ssim`, `detected_count`, `gt_count`, `precision`, `recall`, `f1`, `endings`, `bifurcations`, `t_total` |
| **`minutiae`** | Extracted ridge features | `minutiae_id` (PK), `run_id` (FK), `fingerprint_id` (FK), `x`, `y`, `m_type` (`CHECK IN ('ending', 'bifurcation')`), `orientation` |
| **`minutiae_rtree`** | 2D spatial virtual table (R-tree) | `id` (linked to `minutiae_id`), `min_x`, `max_x`, `min_y`, `max_y` |

### 6.2 Indexing Strategy
* **B-Tree Indexes** for fast attribute lookups, joins, and filtering:
  * `idx_fingerprints_split` on `fingerprints(dataset_split)`
  * `idx_runs_split_fp` on `runs(split_name, fingerprint_id)`
  * `idx_minutiae_fp_type` on `minutiae(fingerprint_id, m_type)`
  * `idx_minutiae_run` on `minutiae(run_id)`
* **R-Tree Spatial Index (`minutiae_rtree`)** for $O(\log N)$ bounding-box queries over `(x, y)` coordinates, kept synchronized with `minutiae` on every insert and run replacement.

### 6.3 Verification Summary
* **Stored Records:** `130` unique fingerprints, `130` evaluation runs, `972` minutiae rows, and `972` synchronized `minutiae_rtree` entries.
* **Example Spatial Query (`query_minutiae_in_region`):**
  ```sql
  SELECT m.minutiae_id, f.filename, m.x, m.y, m.m_type, m.orientation
  FROM minutiae m
  JOIN fingerprints f ON m.fingerprint_id = f.fingerprint_id
  JOIN minutiae_rtree r ON m.minutiae_id = r.id
  WHERE f.filename = 'db1_101_1.tif'
    AND r.min_x >= 0 AND r.max_x <= 200
    AND r.min_y >= 0 AND r.max_y <= 200
  ORDER BY m.minutiae_id;