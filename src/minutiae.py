import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np
from enhancement import apply_clahe, estimate_frequency, estimate_orientation, gabor_enhance
from preprocess import preprocess_fingerprint
from thinning import binarize_ridges, zhang_suen_thinning


def compute_crossing_numbers(skeleton: np.ndarray) -> np.ndarray:
    skel = (skeleton > 0).astype(np.uint8)
    h, w = skel.shape
    cn = np.zeros((h, w), dtype=np.uint8)

    p2 = skel[0:-2, 1:-1]
    p3 = skel[0:-2, 2:]
    p4 = skel[1:-1, 2:]
    p5 = skel[2:, 2:]
    p6 = skel[2:, 1:-1]
    p7 = skel[2:, 0:-2]
    p8 = skel[1:-1, 0:-2]
    p9 = skel[0:-2, 0:-2]
    p1 = skel[1:-1, 1:-1]

    ring = [p2, p3, p4, p5, p6, p7, p8, p9]
    transitions = np.zeros_like(p1, dtype=np.uint8)
    for i in range(8):
        a = ring[i]
        b = ring[(i + 1) % 8]
        transitions += np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)

    cn_inner = (transitions // 2).astype(np.uint8)
    cn[1:-1, 1:-1] = np.where(p1 == 1, cn_inner, 0)
    return cn


def filter_minutiae(
    cn: np.ndarray,
    mask: np.ndarray | None = None,
    orient: np.ndarray | None = None,
    min_dist: float = 14.0,
    border_margin: int = 16,
) -> list[dict]:
    h, w = cn.shape
    candidates = []

    ys, xs = np.where((cn == 1) | (cn == 3))
    for y, x in zip(ys, xs):
        if x < border_margin or x >= w - border_margin or y < border_margin or y >= h - border_margin:
            continue
        if mask is not None:
            y0, y1 = max(0, y - 4), min(h, y + 5)
            x0, x1 = max(0, x - 4), min(w, x + 5)
            if not np.all(mask[y0:y1, x0:x1] > 0):
                continue

        m_type = "ending" if cn[y, x] == 1 else "bifurcation"
        ang = float(orient[y, x]) if orient is not None else 0.0
        candidates.append({"x": int(x), "y": int(y), "type": m_type, "orientation": ang})

    kept = []
    for i, m1 in enumerate(candidates):
        too_close = False
        for j, m2 in enumerate(candidates):
            if i == j:
                continue
            if np.hypot(m1["x"] - m2["x"], m1["y"] - m2["y"]) < min_dist:
                too_close = True
                break
        if not too_close:
            kept.append(m1)

    return kept


if __name__ == "__main__":
    files = sorted(glob.glob("data/subset_50/*.*"))
    img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
    prep = preprocess_fingerprint(img, block_size=16, var_threshold=150.0)
    orient = estimate_orientation(prep["masked_stretched"], block_size=16)
    freq = estimate_frequency(prep["masked_stretched"], orient, block_size=16)
    gabor_out = gabor_enhance(prep["masked_stretched"], orient, freq, num_orientations=8)
    clahe_out = apply_clahe(gabor_out, mask=prep["mask"])
    binary = binarize_ridges(clahe_out, mask=prep["mask"], block_size=15, c_offset=-3.0)
    skeleton = zhang_suen_thinning(binary)

    cn = compute_crossing_numbers(skeleton)
    minutiae = filter_minutiae(cn, mask=prep["mask"], orient=orient, min_dist=14.0)

    endings = [m for m in minutiae if m["type"] == "ending"]
    bifurcations = [m for m in minutiae if m["type"] == "bifurcation"]
    print(f"Detected {len(minutiae)} minutiae: {len(endings)} endings, {len(bifurcations)} bifurcations")

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(skeleton, cmap="gray")
    if endings:
        ax.scatter([m["x"] for m in endings], [m["y"] for m in endings], c="red", s=25, label="Ending (CN=1)")
    if bifurcations:
        ax.scatter([m["x"] for m in bifurcations], [m["y"] for m in bifurcations], c="cyan", s=25, label="Bifurcation (CN=3)")
    ax.legend(loc="upper right")
    ax.set_title("Extracted Minutiae on Skeleton")
    ax.axis("off")

    plt.tight_layout()
    out_path = "outputs/figures/step6_minutiae.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")