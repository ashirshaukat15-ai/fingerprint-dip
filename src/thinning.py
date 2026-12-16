import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np
from enhancement import apply_clahe, estimate_frequency, estimate_orientation, gabor_enhance
from preprocess import preprocess_fingerprint


def binarize_ridges(
    enhanced_u8: np.ndarray,
    mask: np.ndarray | None = None,
    block_size: int = 15,
    c_offset: float = -3.0,
) -> np.ndarray:
    # Ridges are brighter after Gabor/CLAHE; adaptive threshold produces binary ridges (0/1)
    th = cv2.adaptiveThreshold(
        enhanced_u8,
        1,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_offset,
    )
    if mask is not None:
        th = np.where(mask > 0, th, 0).astype(np.uint8)
    return (th > 0).astype(np.uint8)


def zhang_suen_thinning(binary_img: np.ndarray) -> np.ndarray:
    img = (binary_img > 0).astype(np.uint8)
    changing1 = changing2 = True

    while changing1 or changing2:
        # Step 1
        changing1 = False
        p2 = img[0:-2, 1:-1]
        p3 = img[0:-2, 2:]
        p4 = img[1:-1, 2:]
        p5 = img[2:, 2:]
        p6 = img[2:, 1:-1]
        p7 = img[2:, 0:-2]
        p8 = img[1:-1, 0:-2]
        p9 = img[0:-2, 0:-2]
        p1 = img[1:-1, 1:-1]

        neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        transitions = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )

        cond1 = (p1 == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
        cond2 = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
        del1 = cond1 & cond2

        if np.any(del1):
            changing1 = True
            img[1:-1, 1:-1][del1] = 0

        # Step 2
        changing2 = False
        p2 = img[0:-2, 1:-1]
        p3 = img[0:-2, 2:]
        p4 = img[1:-1, 2:]
        p5 = img[2:, 2:]
        p6 = img[2:, 1:-1]
        p7 = img[2:, 0:-2]
        p8 = img[1:-1, 0:-2]
        p9 = img[0:-2, 0:-2]
        p1 = img[1:-1, 1:-1]

        neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        transitions = (
            ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
        )

        cond1 = (p1 == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
        cond2 = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
        del2 = cond1 & cond2

        if np.any(del2):
            changing2 = True
            img[1:-1, 1:-1][del2] = 0

    return img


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

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(clahe_out, cmap="gray")
    axes[0].set_title("Enhanced (CLAHE)")
    axes[1].imshow(binary, cmap="gray")
    axes[1].set_title("Adaptive Binarized")
    axes[2].imshow(skeleton, cmap="gray")
    axes[2].set_title("Zhang-Suen Skeleton")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = "outputs/figures/step5_thinning.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")