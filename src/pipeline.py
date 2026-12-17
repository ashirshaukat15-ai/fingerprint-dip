import glob
import json
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from enhancement import apply_clahe, estimate_frequency, estimate_orientation, gabor_enhance
from evaluate import compute_enhancement_metrics, match_minutiae_metrics
from minutiae import compute_crossing_numbers, filter_minutiae
from preprocess import preprocess_fingerprint
from thinning import binarize_ridges, zhang_suen_thinning
from db import init_db, insert_run_and_minutiae, query_minutiae_in_region


def load_ground_truth(image_path: str, gt_dir: str = "data/ground_truth") -> list[dict] | None:
    stem = os.path.splitext(os.path.basename(image_path))[0]
    gt_path = os.path.join(gt_dir, f"{stem}.json")
    if not os.path.exists(gt_path):
        return None
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if data else None


def run_single(
    gray: np.ndarray,
    block_size: int = 16,
    var_threshold: float = 150.0,
    num_orientations: int = 8,
    c_offset: float = -3.0,
    min_dist: float = 14.0,
    gt_minutiae: list[dict] | None = None,
) -> dict:
    timings = {}

    t0 = time.perf_counter()
    prep = preprocess_fingerprint(gray, block_size=block_size, var_threshold=var_threshold)
    timings["t_preprocess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    orient = estimate_orientation(prep["masked_stretched"], block_size=block_size)
    freq = estimate_frequency(prep["masked_stretched"], orient, block_size=block_size)
    gabor_out = gabor_enhance(
        prep["masked_stretched"], orient, freq, num_orientations=num_orientations
    )
    clahe_out = apply_clahe(gabor_out, mask=prep["mask"])
    timings["t_enhancement"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    binary = binarize_ridges(clahe_out, mask=prep["mask"], block_size=15, c_offset=c_offset)
    skeleton = zhang_suen_thinning(binary)
    timings["t_thinning"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cn = compute_crossing_numbers(skeleton)
    minutiae = filter_minutiae(cn, mask=prep["mask"], orient=orient, min_dist=min_dist)
    timings["t_minutiae"] = time.perf_counter() - t0

    timings["t_total"] = sum(timings.values())
    enh_metrics = compute_enhancement_metrics(prep["masked_stretched"], clahe_out, mask=prep["mask"])
    min_metrics = match_minutiae_metrics(minutiae, gt_minutiae)

    return {
        "minutiae": minutiae,
        "skeleton": skeleton,
        "clahe_out": clahe_out,
        "row": {
            **enh_metrics,
            **min_metrics,
            "endings": sum(1 for m in minutiae if m["type"] == "ending"),
            "bifurcations": sum(1 for m in minutiae if m["type"] == "bifurcation"),
            **timings,
        },
    }


def run_tradeoff_sweeps(files: list[str], out_dir: str = "outputs") -> None:
    os.makedirs(f"{out_dir}/logs", exist_ok=True)
    os.makedirs(f"{out_dir}/figures", exist_ok=True)

    sample_imgs = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in files[:10]]

    # Sweep 1: Gabor filter-bank orientations vs runtime & SSIM
    ori_rows = []
    for n_ori in [4, 6, 8, 12, 16]:
        for img in sample_imgs:
            out = run_single(img, num_orientations=n_ori)
            ori_rows.append(
                {
                    "num_orientations": n_ori,
                    "psnr": out["row"]["psnr"],
                    "ssim": out["row"]["ssim"],
                    "t_enhancement": out["row"]["t_enhancement"],
                }
            )
    df_ori = pd.DataFrame(ori_rows).groupby("num_orientations", as_index=False).mean()
    df_ori.to_csv(f"{out_dir}/logs/sweep_orientations.csv", index=False)

    # Sweep 2: Adaptive threshold offset vs minutiae count
    th_rows = []
    for c_val in [-8.0, -5.0, -3.0, -1.0, 1.0, 3.0]:
        for img in sample_imgs:
            out = run_single(img, c_offset=c_val)
            th_rows.append(
                {
                    "c_offset": c_val,
                    "detected_count": out["row"]["detected_count"],
                    "endings": out["row"]["endings"],
                    "bifurcations": out["row"]["bifurcations"],
                }
            )
    df_th = pd.DataFrame(th_rows).groupby("c_offset", as_index=False).mean()
    df_th.to_csv(f"{out_dir}/logs/sweep_threshold.csv", index=False)

    # Sweep 3: Orientation block size vs runtime & SSIM
    blk_rows = []
    for blk in [8, 12, 16, 24]:
        for img in sample_imgs:
            out = run_single(img, block_size=blk)
            blk_rows.append(
                {
                    "block_size": blk,
                    "ssim": out["row"]["ssim"],
                    "detected_count": out["row"]["detected_count"],
                    "t_total": out["row"]["t_total"],
                }
            )
    df_blk = pd.DataFrame(blk_rows).groupby("block_size", as_index=False).mean()
    df_blk.to_csv(f"{out_dir}/logs/sweep_block_size.csv", index=False)

    # Sweep 4: Minutiae minimum distance vs detected count
    dist_rows = []
    for dist in [6.0, 10.0, 14.0, 18.0]:
        for img in sample_imgs:
            out = run_single(img, min_dist=dist)
            dist_rows.append(
                {
                    "min_dist": dist,
                    "detected_count": out["row"]["detected_count"],
                    "endings": out["row"]["endings"],
                    "bifurcations": out["row"]["bifurcations"],
                }
            )
    df_dist = pd.DataFrame(dist_rows).groupby("min_dist", as_index=False).mean()
    df_dist.to_csv(f"{out_dir}/logs/sweep_min_dist.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(df_ori["num_orientations"], df_ori["t_enhancement"], marker="o")
    axes[0, 0].set_title("Gabor Orientations vs Enhancement Time (s)")
    axes[0, 0].set_xlabel("num_orientations")

    axes[0, 1].plot(df_th["c_offset"], df_th["detected_count"], marker="s", color="crimson")
    axes[0, 1].set_title("Threshold Offset vs Avg Minutiae")
    axes[0, 1].set_xlabel("c_offset")

    axes[1, 0].plot(df_blk["block_size"], df_blk["ssim"], marker="^", color="seagreen")
    axes[1, 0].set_title("Block Size vs SSIM")
    axes[1, 0].set_xlabel("block_size")

    axes[1, 1].plot(df_dist["min_dist"], df_dist["detected_count"], marker="d", color="darkorange")
    axes[1, 1].set_title("min_dist vs Avg Minutiae")
    axes[1, 1].set_xlabel("min_dist")

    plt.tight_layout()
    plt.savefig(f"{out_dir}/figures/step7_tradeoffs.png", dpi=150)
    plt.close(fig)


def evaluate_files(
    files: list[str],
    out_csv: str,
    split_name: str,
    db_path: str = "outputs/fingerprint_adb.sqlite",
) -> pd.DataFrame:
    records = []
    default_params = {
        "block_size": 16,
        "var_threshold": 150.0,
        "num_orientations": 8,
        "c_offset": -3.0,
        "min_dist": 14.0,
    }
    for path in files:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        gt = load_ground_truth(path)
        res = run_single(img, gt_minutiae=gt)
        fname = os.path.basename(path)
        h, w = img.shape[:2]
        insert_run_and_minutiae(
            db_path=db_path,
            filename=fname,
            split_name=split_name,
            width=w,
            height=h,
            params=default_params,
            row_metrics=res["row"],
            minutiae_list=res["minutiae"],
        )
        records.append({"file": fname, **res["row"]})
    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    os.makedirs("outputs/logs", exist_ok=True)
    init_db()

    subset_files = sorted(glob.glob("data/subset_50/*.*"))
    df_sub = evaluate_files(
        subset_files,
        "outputs/logs/subset_metrics.csv",
        split_name="subset_50",
    )
    print("Saved outputs/logs/subset_metrics.csv")
    print(df_sub[["psnr", "ssim", "detected_count", "t_total"]].mean().round(4))

    db1_files = sorted(glob.glob("data/raw/**/*.*", recursive=True))
    db1_files = [
        p
        for p in db1_files
        if os.path.splitext(p)[1].lower() in {".tif", ".tiff", ".png", ".bmp"}
    ]
    if db1_files:
        df_db1 = evaluate_files(
            db1_files,
            "outputs/logs/db1_metrics.csv",
            split_name="db1",
        )
        print(f"\nSaved outputs/logs/db1_metrics.csv ({len(df_db1)} images)")
        print(df_db1[["psnr", "ssim", "detected_count", "t_total"]].mean().round(4))

    gt_df = df_sub.dropna(subset=["precision", "recall", "f1"])
    if not gt_df.empty:
        print("\nGround-truth annotated images:")
        print(
            gt_df[
                ["file", "detected_count", "gt_count", "precision", "recall", "f1"]
            ].round(4)
        )

    run_tradeoff_sweeps(db1_files if db1_files else subset_files)
    print("Saved trade-off CSVs and outputs/figures/step7_tradeoffs.png")