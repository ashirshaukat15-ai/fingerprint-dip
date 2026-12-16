import numpy as np
from scipy.spatial import cKDTree
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_enhancement_metrics(
    raw_u8: np.ndarray,
    enhanced_u8: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    if mask is not None and np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        ref_crop = raw_u8[y0:y1, x0:x1]
        enh_crop = enhanced_u8[y0:y1, x0:x1]
    else:
        ref_crop = raw_u8
        enh_crop = enhanced_u8

    psnr = float(peak_signal_noise_ratio(ref_crop, enh_crop, data_range=255))
    ssim = float(structural_similarity(ref_crop, enh_crop, data_range=255))
    return {"psnr": psnr, "ssim": ssim}


def match_minutiae_metrics(
    detected: list[dict],
    ground_truth: list[dict] | None,
    tolerance_px: float = 10.0,
) -> dict:
    if not ground_truth:
        return {
            "detected_count": len(detected),
            "gt_count": 0,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
        }

    if not detected:
        return {
            "detected_count": 0,
            "gt_count": len(ground_truth),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    det_pts = np.array([[m["x"], m["y"]] for m in detected], dtype=np.float64)
    gt_pts = np.array([[m["x"], m["y"]] for m in ground_truth], dtype=np.float64)

    tree = cKDTree(gt_pts)
    dists, idxs = tree.query(det_pts, distance_upper_bound=tolerance_px)

    matched_gt = set()
    tp = 0
    for d_i, (dist, gt_i) in enumerate(zip(dists, idxs)):
        if np.isfinite(dist) and gt_i not in matched_gt:
            gt_type = ground_truth[gt_i].get("type")
            if gt_type is None or gt_type == detected[d_i].get("type"):
                matched_gt.add(gt_i)
                tp += 1

    precision = tp / len(detected) if len(detected) > 0 else 0.0
    recall = tp / len(ground_truth) if len(ground_truth) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "detected_count": len(detected),
        "gt_count": len(ground_truth),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }