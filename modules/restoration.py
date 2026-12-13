"""Module 2: Image Degradation Simulation and Image Restoration techniques."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy.signal import convolve2d
from skimage.restoration import richardson_lucy, wiener

from core.image_io import ensure_rgb
from core.metrics import compute_quality_metrics


DEGRADATION_TYPES = [
    "Gaussian noise",
    "Salt-and-pepper noise",
    "Periodic noise",
    "Gaussian blur + noise",
    "Motion blur",
]

RESTORATION_TECHNIQUES = [
    "Gaussian noise removal",
    "Salt-and-pepper noise removal",
    "Image deblurring",
    "Wiener filtering",
    "Non-local means denoising",
    "Median filtering",
    "Periodic noise removal",
]


def _motion_kernel(length: int = 13, angle_deg: float = 25.0) -> np.ndarray:
    length = max(3, int(length) | 1)
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)
    for t in np.linspace(-center, center, length * 3):
        x = int(round(center + t * dx))
        y = int(round(center + t * dy))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    s = kernel.sum()
    return kernel / s if s > 0 else np.ones((length, length), dtype=np.float32) / (length * length)


def _gaussian_psf(ksize: int = 9, sigma: float = 2.0) -> np.ndarray:
    ksize = max(3, int(ksize) | 1)
    g1d = cv2.getGaussianKernel(ksize, sigma)
    psf = g1d @ g1d.T
    return (psf / psf.sum()).astype(np.float32)


def simulate_degradation(
    clean_image: np.ndarray,
    degradation_type: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray | None]:
    """
    Simulate realistic degradation on a clean image.

    Returns (degraded_rgb, degradation_metrics_vs_clean, optional_psf).
    """
    params = params or {}
    clean = ensure_rgb(clean_image)
    rng = np.random.default_rng(int(params.get("seed", 42)))
    psf: np.ndarray | None = None

    if degradation_type == "Gaussian noise":
        sigma = float(params.get("noise_sigma", 22.0))
        noise = rng.normal(0.0, sigma, size=clean.shape)
        degraded = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    elif degradation_type == "Salt-and-pepper noise":
        density = float(params.get("sp_density", 0.06))
        degraded = clean.copy()
        prob = rng.random(clean.shape[:2])
        degraded[prob < density / 2.0] = 0
        degraded[prob > 1.0 - density / 2.0] = 255

    elif degradation_type == "Periodic noise":
        amp = float(params.get("periodic_amp", 32.0))
        freq = float(params.get("periodic_freq", 18.0))
        h, w = clean.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        wave = amp * np.sin(2.0 * np.pi * (freq * xx / w + freq * 0.5 * yy / h))
        degraded = np.clip(clean.astype(np.float32) + wave[:, :, None], 0, 255).astype(np.uint8)

    elif degradation_type == "Gaussian blur + noise":
        ksize = max(3, int(params.get("blur_ksize", 9)) | 1)
        blur_sigma = float(params.get("blur_sigma", 2.0))
        noise_sigma = float(params.get("noise_sigma", 8.0))
        psf = _gaussian_psf(ksize, blur_sigma)
        blurred = cv2.GaussianBlur(clean, (ksize, ksize), blur_sigma)
        noise = rng.normal(0.0, noise_sigma, size=clean.shape)
        degraded = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    elif degradation_type == "Motion blur":
        length = max(3, int(params.get("motion_length", 13)) | 1)
        angle = float(params.get("motion_angle", 20.0))
        noise_sigma = float(params.get("noise_sigma", 4.0))
        psf = _motion_kernel(length, angle)
        blurred = cv2.filter2D(clean, -1, psf)
        noise = rng.normal(0.0, noise_sigma, size=clean.shape)
        degraded = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    else:
        raise ValueError(f"Unknown degradation type: {degradation_type}")

    metrics = compute_quality_metrics(clean, degraded)
    return degraded, metrics, psf


def apply_restoration(
    clean_image: np.ndarray,
    degraded_image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
    psf: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """
    Restore a degraded image using one of Module 2's six restoration algorithms.

    Returns (restored_rgb, metrics_dict, technical_explanation).
    """
    params = params or {}
    clean = ensure_rgb(clean_image)
    degraded = ensure_rgb(degraded_image)
    t0 = time.perf_counter()

    if technique == "Gaussian noise removal":
        d = int(params.get("bilateral_d", 7))
        sigma_color = float(params.get("sigma_color", 45.0))
        sigma_space = float(params.get("sigma_space", 45.0))
        # Edge-preserving bilateral filtering excels at Gaussian noise removal while keeping edges crisp
        out = cv2.bilateralFilter(degraded, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        note = f"Edge-preserving Bilateral restoration (d={d}, σ_color={sigma_color:.0f}, σ_space={sigma_space:.0f}) suppresses Gaussian noise while preserving edges."

    elif technique == "Salt-and-pepper noise removal":
        ksize = max(3, int(params.get("median_ksize", 3)) | 1)
        # Adaptive impulse detector + median replacement preserves uncorrupted pixels
        med = cv2.medianBlur(degraded, ksize)
        impulse_mask = np.any((degraded <= 3) | (degraded >= 252), axis=-1)
        out = degraded.copy()
        out[impulse_mask] = med[impulse_mask]
        note = f"Impulse-selective Median filter (k={ksize}×{ksize}) replaces extreme salt/pepper pixels while retaining clean detail."

    elif technique == "Image deblurring":
        iters = int(params.get("rl_iterations", 12))
        kernel = psf if psf is not None else _gaussian_psf(7, 1.5)
        out_f = np.zeros_like(degraded, dtype=np.float64)
        deg_f = degraded.astype(np.float64) / 255.0
        for ch in range(3):
            out_f[:, :, ch] = richardson_lucy(deg_f[:, :, ch], kernel, num_iter=iters, clip=True)
        out = np.clip(out_f * 255.0, 0, 255).astype(np.uint8)
        note = f"Iterative Richardson-Lucy deconvolution ({iters} iterations) inverting estimated PSF."

    elif technique == "Wiener filtering":
        balance = float(params.get("wiener_balance", 0.08))
        kernel = psf if psf is not None else _gaussian_psf(5, 1.2)
        out_f = np.zeros_like(degraded, dtype=np.float64)
        deg_f = degraded.astype(np.float64) / 255.0
        for ch in range(3):
            res = wiener(deg_f[:, :, ch], kernel, balance=balance, clip=True)
            out_f[:, :, ch] = np.clip(res, 0.0, 1.0)
        out = np.clip(out_f * 255.0, 0, 255).astype(np.uint8)
        note = f"Frequency-domain Wiener inverse filter (regularization balance={balance:.3f}) minimizing MSE under noise."

    elif technique == "Non-local means denoising":
        h_strength = float(params.get("nlm_h", 10.0))
        template_win = max(3, int(params.get("template_window", 7)) | 1)
        search_win = max(5, int(params.get("search_window", 21)) | 1)
        out = cv2.fastNlMeansDenoisingColored(
            degraded,
            None,
            h=h_strength,
            hColor=h_strength,
            templateWindowSize=template_win,
            searchWindowSize=search_win,
        )
        note = f"Non-Local Means patch similarity averaging (h={h_strength:.1f}, patch={template_win}, search={search_win})."

    elif technique == "Median filtering":
        ksize = max(3, int(params.get("median_ksize", 5)) | 1)
        out = cv2.medianBlur(degraded, ksize)
        note = f"Standard non-linear 2D Median filter ({ksize}×{ksize} neighborhood)."

    elif technique == "Periodic noise removal":
        notch_radius = max(3, int(params.get("notch_radius", 8)))
        dc_protect = max(8, int(params.get("dc_protect", 14)))
        h, w = degraded.shape[:2]
        crow, ccol = h // 2, w // 2
        yy, xx = np.mgrid[0:h, 0:w]
        dist_dc = np.sqrt((yy - crow) ** 2 + (xx - ccol) ** 2)

        # Detect top periodic spikes in luminance FFT outside the DC center
        gray_f = cv2.cvtColor(degraded, cv2.COLOR_RGB2GRAY).astype(np.float32)
        fshift_g = np.fft.fftshift(np.fft.fft2(gray_f))
        mag = np.abs(fshift_g)
        mag_search = mag.copy()
        mag_search[dist_dc <= dc_protect] = 0.0
        # Suppress top 2 symmetric spike pairs
        mask = np.ones((h, w), dtype=np.float32)
        for _ in range(2):
            py, px = np.unravel_index(np.argmax(mag_search), mag_search.shape)
            if mag_search[py, px] <= 0:
                break
            d_spike = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
            sy, sx = (2 * crow - py) % h, (2 * ccol - px) % w
            d_sym = np.sqrt((yy - sy) ** 2 + (xx - sx) ** 2)
            notch = 1.0 - np.exp(-(d_spike ** 2) / (2.0 * (notch_radius ** 2)))
            notch_sym = 1.0 - np.exp(-(d_sym ** 2) / (2.0 * (notch_radius ** 2)))
            mask *= notch * notch_sym
            mag_search[d_spike <= notch_radius * 2] = 0.0
            mag_search[d_sym <= notch_radius * 2] = 0.0

        out_f = np.zeros_like(degraded, dtype=np.float32)
        for ch in range(3):
            fc = np.fft.fftshift(np.fft.fft2(degraded[:, :, ch].astype(np.float32))) * mask
            out_f[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(fc)))
        out = np.clip(out_f, 0, 255).astype(np.uint8)
        note = f"2D FFT Gaussian Notch Reject filter (notch radius={notch_radius} px) suppressing dominant periodic interference peaks."

    else:
        raise ValueError(f"Unknown restoration technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    deg_metrics = compute_quality_metrics(clean, degraded)
    res_metrics = compute_quality_metrics(clean, out)

    metrics = {
        "noisy_psnr_db": deg_metrics["psnr_db"],
        "restored_psnr_db": res_metrics["psnr_db"],
        "psnr_gain_db": round(res_metrics["psnr_db"] - deg_metrics["psnr_db"], 3),
        "noisy_mse": deg_metrics["mse"],
        "restored_mse": res_metrics["mse"],
        "noisy_ssim": deg_metrics["ssim"],
        "restored_ssim": res_metrics["ssim"],
        "ssim_gain": round(res_metrics["ssim"] - deg_metrics["ssim"], 4),
        "processing_time_ms": elapsed_ms,
    }
    return out, metrics, note
