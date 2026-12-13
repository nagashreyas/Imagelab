"""Module 1B & 2A: Spatial Linear, Non-Linear, and Neighborhood Filtering."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_quality_metrics


FILTERING_TECHNIQUES = [
    "Mean filter",
    "Gaussian filter",
    "Median filter",
    "Max filter",
    "Min filter",
    "Bilateral filter",
    "Laplacian filter",
    "Sharpening filter",
    "High-pass filter",
    "Low-pass filter",
    "Custom convolution kernel",
]

CUSTOM_KERNEL_PRESETS: Dict[str, np.ndarray] = {
    "Box Blur (3×3)": np.ones((3, 3), dtype=np.float32) / 9.0,
    "Sharpen (3×3)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
    "Edge Detect (3×3)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    "Emboss (3×3)": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32),
    "Sobel Horizontal": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
}


def _frequency_mask(shape: Tuple[int, int], d0: float, high_pass: bool, kind: str = "Gaussian", order: int = 2) -> np.ndarray:
    rows, cols = shape
    crow, ccol = rows / 2.0, cols / 2.0
    u = np.arange(rows)[:, None] - crow
    v = np.arange(cols)[None, :] - ccol
    d = np.sqrt(u ** 2 + v ** 2)
    d0 = max(1.0, float(d0))

    if kind == "Ideal":
        lpf = (d <= d0).astype(np.float32)
    elif kind == "Butterworth":
        lpf = 1.0 / (1.0 + (d / d0) ** (2 * max(1, order)))
    else:
        lpf = np.exp(-(d ** 2) / (2.0 * (d0 ** 2)))

    return (1.0 - lpf) if high_pass else lpf


def _apply_freq_filter_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for ch in range(3):
        f = np.fft.fft2(rgb[:, :, ch].astype(np.float32))
        fshift = np.fft.fftshift(f)
        filtered = np.fft.ifft2(np.fft.ifftshift(fshift * mask))
        out[:, :, ch] = np.real(filtered)
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_pixel_patch(before_img: np.ndarray, after_img: np.ndarray, size: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a center grayscale pixel patch (size×size) from before and after images."""
    b_gray = ensure_gray(before_img)
    a_gray = ensure_gray(after_img)
    h, w = b_gray.shape
    cy, cx = h // 2, w // 2
    half = size // 2
    y0, y1 = max(0, cy - half), min(h, cy + half + 1)
    x0, x1 = max(0, cx - half), min(w, cx + half + 1)
    return b_gray[y0:y1, x0:x1], a_gray[y0:y1, x0:x1]


def apply_filter(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]:
    """
    Apply spatial, neighborhood, or custom convolution filtering.

    Returns (filtered_rgb, amplified_difference_rgb, metrics_dict, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    ksize = max(3, int(params.get("ksize", 5)) | 1)
    t0 = time.perf_counter()

    if technique == "Mean filter":
        out = cv2.blur(rgb, (ksize, ksize))
        note = f"Uniform linear averaging kernel ({ksize}×{ksize}) smoothing pixel neighborhoods."

    elif technique == "Gaussian filter":
        sigma = float(params.get("sigma", 1.5))
        out = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        note = f"Weighted Gaussian smoothing ({ksize}×{ksize}, σ={sigma:.2f}) suppressing high-frequency noise."

    elif technique == "Median filter":
        out = cv2.medianBlur(rgb, ksize)
        note = f"Non-linear Median rank filter ({ksize}×{ksize}) eliminating impulse outliers while preserving edges."

    elif technique == "Max filter":
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        out = cv2.dilate(rgb, kernel)
        note = f"Non-linear Maximum filter ({ksize}×{ksize}) assigning each pixel the brightest neighbor (removes pepper noise)."

    elif technique == "Min filter":
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        out = cv2.erode(rgb, kernel)
        note = f"Non-linear Minimum filter ({ksize}×{ksize}) assigning each pixel the darkest neighbor (removes salt noise)."

    elif technique == "Bilateral filter":
        d = int(params.get("ksize", 7))
        sigma_color = float(params.get("sigma_color", 55.0))
        sigma_space = float(params.get("sigma_space", 55.0))
        out = cv2.bilateralFilter(rgb, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        note = f"Edge-preserving Bilateral filter (d={d}, σ_color={sigma_color:.0f}, σ_space={sigma_space:.0f})."

    elif technique == "Laplacian filter":
        lap_mode = str(params.get("laplacian_mode", "Sharpened Overlay"))
        lap_k = max(1, min(7, int(params.get("ksize", 3)) | 1))
        weight = float(params.get("lap_weight", 0.45))
        lap = cv2.Laplacian(rgb.astype(np.float32), cv2.CV_32F, ksize=lap_k)
        if lap_mode == "Edge Response Only":
            abs_lap = np.abs(lap)
            max_v = max(float(abs_lap.max()), 1e-6)
            out = np.clip((abs_lap / max_v) * 255.0, 0, 255).astype(np.uint8)
        else:
            out = np.clip(rgb.astype(np.float32) - weight * lap, 0, 255).astype(np.uint8)
        note = f"Second-order Laplacian operator ({lap_k}×{lap_k}, mode={lap_mode}) highlighting/enhancing fine discontinuities."

    elif technique == "Sharpening filter":
        strength = float(params.get("strength", 1.2))
        sigma = float(params.get("sigma", 1.2))
        blurred = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma)
        out = cv2.addWeighted(rgb, 1.0 + strength, blurred, -strength, 0)
        note = f"Unsharp mask sharpening (k={ksize}, strength α={strength:.2f}, σ={sigma:.1f})."

    elif technique == "High-pass filter":
        cutoff = float(params.get("cutoff_d0", 30.0))
        freq_type = str(params.get("freq_type", "Gaussian"))
        order = int(params.get("butterworth_order", 2))
        mask = _frequency_mask(rgb.shape[:2], cutoff, high_pass=True, kind=freq_type, order=order)
        out_raw = np.zeros_like(rgb, dtype=np.float32)
        for ch in range(3):
            fshift = np.fft.fftshift(np.fft.fft2(rgb[:, :, ch].astype(np.float32)))
            out_raw[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
        out = np.clip(np.abs(out_raw) * 2.2, 0, 255).astype(np.uint8)
        note = f"{freq_type} High-Pass Filter (cutoff D0={cutoff:.0f}) isolating fine edges and high-frequency structure."

    elif technique == "Low-pass filter":
        cutoff = float(params.get("cutoff_d0", 45.0))
        freq_type = str(params.get("freq_type", "Gaussian"))
        order = int(params.get("butterworth_order", 2))
        mask = _frequency_mask(rgb.shape[:2], cutoff, high_pass=False, kind=freq_type, order=order)
        out = _apply_freq_filter_rgb(rgb, mask)
        note = f"{freq_type} Low-Pass Filter (cutoff D0={cutoff:.0f}) attenuating noise and sharp transitions."

    elif technique == "Custom convolution kernel":
        kernel = np.array(params.get("kernel", CUSTOM_KERNEL_PRESETS["Sharpen (3×3)"]), dtype=np.float32)
        normalize = bool(params.get("normalize_kernel", False))
        if normalize and abs(float(kernel.sum())) > 1e-6:
            kernel = kernel / float(kernel.sum())
        out_f = cv2.filter2D(rgb.astype(np.float32), -1, kernel)
        out = np.clip(out_f, 0, 255).astype(np.uint8)
        note = f"2D spatial convolution with custom {kernel.shape[0]}×{kernel.shape[1]} kernel (sum={kernel.sum():.2f})."

    else:
        raise ValueError(f"Unknown filtering technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    abs_diff = cv2.absdiff(rgb, out)
    diff_gray = cv2.cvtColor(abs_diff, cv2.COLOR_RGB2GRAY)
    diff_amp = np.clip(diff_gray.astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
    diff_heatmap = cv2.cvtColor(cv2.applyColorMap(diff_amp, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

    qual = compute_quality_metrics(rgb, out)
    metrics = {
        "processing_time_ms": elapsed_ms,
        "mean_abs_difference": round(float(np.mean(abs_diff)), 3),
        "max_abs_difference": int(np.max(abs_diff)),
        "psnr_vs_original_db": qual["psnr_db"],
        "ssim_vs_original": qual["ssim"],
    }
    return out, diff_heatmap, metrics, note
