import glob
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from preprocess import preprocess_fingerprint


def estimate_orientation(
    gray: np.ndarray, block_size: int = 16, smooth_sigma: float = 2.0
) -> np.ndarray:
    img = gray.astype(np.float64)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    gxx = gaussian_filter(gx * gx, sigma=smooth_sigma)
    gyy = gaussian_filter(gy * gy, sigma=smooth_sigma)
    gxy = gaussian_filter(gx * gy, sigma=smooth_sigma)

    h, w = gray.shape
    orient = np.zeros((h, w), dtype=np.float64)

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            y2 = min(y + block_size, h)
            x2 = min(x + block_size, w)
            vxx = np.sum(gxx[y:y2, x:x2])
            vyy = np.sum(gyy[y:y2, x:x2])
            vxy = np.sum(gxy[y:y2, x:x2])

            theta = 0.5 * np.arctan2(2.0 * vxy, vxx - vyy) + np.pi / 2.0
            if theta >= np.pi:
                theta -= np.pi
            orient[y:y2, x:x2] = theta

    return orient


def estimate_frequency(
    gray: np.ndarray,
    orient: np.ndarray,
    block_size: int = 16,
    min_wavelength: float = 4.0,
    max_wavelength: float = 18.0,
) -> np.ndarray:
    h, w = gray.shape
    freq = np.zeros((h, w), dtype=np.float64)
    default_freq = 1.0 / 9.0

    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            y2 = min(y + block_size, h)
            x2 = min(x + block_size, w)
            patch = gray[y:y2, x:x2].astype(np.float64)
            if patch.size < 16 or np.std(patch) < 1e-5:
                freq[y:y2, x:x2] = default_freq
                continue

            theta = orient[y, x]
            orth_angle = theta + np.pi / 2.0
            py, px = np.mgrid[0 : (y2 - y), 0 : (x2 - x)]
            cy = (y2 - y) / 2.0
            cx = (x2 - x) / 2.0
            proj_coord = (px - cx) * np.cos(orth_angle) + (py - cy) * np.sin(orth_angle)

            bins = max(8, int(np.ceil(proj_coord.max() - proj_coord.min())))
            hist, _ = np.histogram(proj_coord, bins=bins, weights=patch)
            counts, _ = np.histogram(proj_coord, bins=bins)
            sig = np.where(counts > 0, hist / np.maximum(counts, 1), np.mean(patch))
            sig = sig - np.mean(sig)

            spectrum = np.abs(np.fft.rfft(sig))
            freqs = np.fft.rfftfreq(len(sig), d=1.0)
            valid = (
                (freqs > 0)
                & (freqs >= 1.0 / max_wavelength)
                & (freqs <= 1.0 / min_wavelength)
            )

            if np.any(valid):
                best_idx = np.argmax(spectrum[valid])
                freq[y:y2, x:x2] = freqs[valid][best_idx]
            else:
                freq[y:y2, x:x2] = default_freq

    return gaussian_filter(freq, sigma=1.5)


def build_gabor_kernel(
    theta: float,
    freq: float,
    sigma_x: float = 4.0,
    sigma_y: float = 4.0,
    kernel_size: int = 25,
) -> np.ndarray:
    half = kernel_size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    env = np.exp(-0.5 * ((x_theta / sigma_x) ** 2 + (y_theta / sigma_y) ** 2))
    wave = np.cos(2.0 * np.pi * freq * x_theta)
    kernel = env * wave
    kernel -= np.mean(kernel)
    norm = np.linalg.norm(kernel)
    return kernel / norm if norm > 1e-8 else kernel


def gabor_enhance(
    gray: np.ndarray,
    orient: np.ndarray,
    freq: np.ndarray,
    num_orientations: int = 8,
    sigma_x: float = 4.0,
    sigma_y: float = 4.0,
    kernel_size: int = 25,
) -> np.ndarray:
    img = gray.astype(np.float64)
    h, w = img.shape
    orient_bins = np.linspace(0.0, np.pi, num_orientations, endpoint=False)
    quantized_idx = np.argmin(np.abs(orient[..., None] - orient_bins[None, None, :]), axis=-1)

    freq_rounded = np.clip(np.round(freq, 2), 0.04, 0.25)
    unique_keys = {
        (int(o_idx), float(f_val))
        for o_idx, f_val in zip(quantized_idx.ravel(), freq_rounded.ravel())
    }

    responses = {}
    for o_idx, f_val in unique_keys:
        kernel = build_gabor_kernel(
            theta=orient_bins[o_idx],
            freq=f_val,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            kernel_size=kernel_size,
        )
        responses[(o_idx, f_val)] = cv2.filter2D(img, cv2.CV_64F, kernel)

    enhanced = np.zeros((h, w), dtype=np.float64)
    for o_idx, f_val in unique_keys:
        pixel_mask = (quantized_idx == o_idx) & (freq_rounded == f_val)
        enhanced[pixel_mask] = responses[(o_idx, f_val)][pixel_mask]

    return enhanced


def apply_clahe(
    enhanced: np.ndarray,
    mask: np.ndarray | None = None,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    scaled = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    out = clahe.apply(scaled)
    if mask is not None:
        out = cv2.bitwise_and(out, out, mask=mask.astype(np.uint8) * 255)
    return out


def plot_orientation_quiver(
    ax, orient: np.ndarray, mask: np.ndarray, step: int = 16
) -> None:
    h, w = orient.shape
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    valid = mask[ys, xs] > 0
    ys_v = ys[valid]
    xs_v = xs[valid]
    ang_v = orient[ys_v, xs_v]
    u = np.cos(ang_v)
    v = -np.sin(ang_v)
    ax.quiver(
        xs_v,
        ys_v,
        u,
        v,
        color="lime",
        angles="xy",
        scale_units="xy",
        scale=1.2,
        width=0.004,
    )


if __name__ == "__main__":
    files = sorted(glob.glob("data/subset_50/*.*"))
    img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
    prep = preprocess_fingerprint(img, block_size=16, var_threshold=150.0)
    orient = estimate_orientation(prep["masked_stretched"], block_size=16)
    freq = estimate_frequency(prep["masked_stretched"], orient, block_size=16)
    gabor_out = gabor_enhance(prep["masked_stretched"], orient, freq, num_orientations=8)
    clahe_out = apply_clahe(gabor_out, mask=prep["mask"])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(prep["masked_stretched"], cmap="gray")
    axes[0].set_title("Preprocessed")
    axes[1].imshow(gabor_out, cmap="gray")
    axes[1].set_title("Gabor Enhanced")
    axes[2].imshow(clahe_out, cmap="gray")
    axes[2].set_title("Gabor + CLAHE")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = "outputs/figures/step4_gabor_clahe.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")