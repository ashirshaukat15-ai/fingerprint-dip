import glob
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def normalize_image(gray: np.ndarray) -> np.ndarray:
    img = gray.astype(np.float64)
    mean = np.mean(img)
    std = np.std(img)
    if std < 1e-6:
        return np.zeros_like(img, dtype=np.float64)
    return (img - mean) / std


def variance_segmentation_mask(
    gray: np.ndarray, block_size: int = 16, var_threshold: float = 150.0
) -> np.ndarray:
    h, w = gray.shape
    img = gray.astype(np.float64)
    mask = np.zeros((h, w), dtype=np.uint8)

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = img[y : min(y + block_size, h), x : min(x + block_size, w)]
            if np.var(block) >= var_threshold:
                mask[y : min(y + block_size, h), x : min(x + block_size, w)] = 1

    return mask


def contrast_stretch(gray: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    img = gray.astype(np.float64)
    pixels = img[mask > 0] if (mask is not None and np.any(mask > 0)) else img.ravel()
    p_low, p_high = np.percentile(pixels, (2, 98))
    if p_high - p_low < 1e-6:
        return gray.copy()
    stretched = (img - p_low) / (p_high - p_low) * 255.0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def preprocess_fingerprint(
    gray: np.ndarray, block_size: int = 16, var_threshold: float = 150.0
) -> dict:
    gray_u8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
    norm = normalize_image(gray_u8)
    mask = variance_segmentation_mask(gray_u8, block_size=block_size, var_threshold=var_threshold)
    stretched = contrast_stretch(gray_u8, mask=mask)
    masked_stretched = cv2.bitwise_and(stretched, stretched, mask=mask * 255)
    return {
        "gray": gray_u8,
        "normalized": norm,
        "mask": mask,
        "stretched": stretched,
        "masked_stretched": masked_stretched,
    }


if __name__ == "__main__":
    files = sorted(glob.glob("data/subset_50/*.*"))
    sample_files = files[:4]

    fig, axes = plt.subplots(len(sample_files), 3, figsize=(10, 3 * len(sample_files)))
    for row, path in enumerate(sample_files):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        res = preprocess_fingerprint(img, block_size=16, var_threshold=150.0)

        axes[row, 0].imshow(res["gray"], cmap="gray")
        axes[row, 0].set_title(f"Raw: {os.path.basename(path)}")
        axes[row, 1].imshow(res["mask"], cmap="gray")
        axes[row, 1].set_title("Variance Mask")
        axes[row, 2].imshow(res["masked_stretched"], cmap="gray")
        axes[row, 2].set_title("Segmented + Stretched")

        for col in range(3):
            axes[row, col].axis("off")

    plt.tight_layout()
    out_path = "outputs/figures/step3_preprocess.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")