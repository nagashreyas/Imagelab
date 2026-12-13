"""Module 2B & 2C: Frequency Domain Processing (2D FFT), Image Pyramids & Wavelets."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_quality_metrics


def compute_fourier_analysis(
    image: np.ndarray,
    filter_mode: str = "None (Full Spectrum)",
    filter_shape: str = "Gaussian",
    cutoff_d0: float = 40.0,
    butterworth_order: int = 2,
) -> Dict[str, Any]:
    """
    Compute 2D Discrete Fourier Transform (magnitude & phase spectra) and optionally
    apply low-pass or high-pass frequency filtering with inverse reconstruction.
    """
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb).astype(np.float32)
    rows, cols = gray.shape
    t0 = time.perf_counter()

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    # Log magnitude spectrum & phase spectrum
    mag_log = 20.0 * np.log1p(np.abs(fshift))
    mag_u8 = np.clip((mag_log / max(float(mag_log.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    mag_vis = cv2.cvtColor(cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    phase = np.angle(fshift)  # [-pi, pi]
    phase_u8 = np.clip(((phase + np.pi) / (2.0 * np.pi)) * 255.0, 0, 255).astype(np.uint8)
    phase_vis = ensure_rgb(phase_u8)

    # Distance grid from centered DC frequency
    crow, ccol = rows / 2.0, cols / 2.0
    u = np.arange(rows)[:, None] - crow
    v = np.arange(cols)[None, :] - ccol
    d = np.sqrt(u ** 2 + v ** 2)
    d0 = max(1.0, float(cutoff_d0))

    if filter_shape == "Ideal":
        lpf = (d <= d0).astype(np.float32)
    elif filter_shape == "Butterworth":
        lpf = 1.0 / (1.0 + (d / d0) ** (2 * max(1, butterworth_order)))
    else:
        lpf = np.exp(-(d ** 2) / (2.0 * (d0 ** 2)))

    if filter_mode == "Low-Pass Filter":
        mask = lpf
    elif filter_mode == "High-Pass Filter":
        mask = 1.0 - lpf
    else:
        mask = np.ones((rows, cols), dtype=np.float32)

    filtered_fshift = fshift * mask
    filt_mag = 20.0 * np.log1p(np.abs(filtered_fshift))
    filt_mag_u8 = np.clip((filt_mag / max(float(mag_log.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    filtered_mag_vis = cv2.cvtColor(cv2.applyColorMap(filt_mag_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    # Inverse 2D FFT across RGB channels if preserving color, or grayscale
    rec_rgb = np.zeros_like(rgb, dtype=np.float32)
    for ch in range(3):
        fc = np.fft.fftshift(np.fft.fft2(rgb[:, :, ch].astype(np.float32))) * mask
        rec_ch = np.real(np.fft.ifft2(np.fft.ifftshift(fc)))
        if filter_mode == "High-Pass Filter":
            rec_ch = np.abs(rec_ch) * 2.2
        rec_rgb[:, :, ch] = rec_ch
    reconstructed = np.clip(rec_rgb, 0, 255).astype(np.uint8)

    mask_vis = ensure_rgb(np.clip(mask * 255.0, 0, 255).astype(np.uint8))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    qual = compute_quality_metrics(rgb, reconstructed)

    dc_energy_pct = round(float((np.sum(np.abs(filtered_fshift) ** 2) / max(np.sum(np.abs(fshift) ** 2), 1e-8)) * 100.0), 2)
    metrics = {
        "spectrum_energy_retained_pct": dc_energy_pct,
        "psnr_vs_original_db": qual["psnr_db"],
        "mse_vs_original": qual["mse"],
        "ssim_vs_original": qual["ssim"],
        "processing_time_ms": elapsed_ms,
    }
    return {
        "magnitude_spectrum": mag_vis,
        "phase_spectrum": phase_vis,
        "filter_mask": mask_vis,
        "filtered_spectrum": filtered_mag_vis,
        "reconstructed": reconstructed,
        "metrics": metrics,
    }


def compute_gaussian_pyramid(image: np.ndarray, levels: int = 4) -> List[np.ndarray]:
    """Generate a multi-resolution Gaussian pyramid."""
    cur = ensure_rgb(image)
    pyr = [cur]
    for _ in range(max(1, levels - 1)):
        if min(cur.shape[:2]) < 16:
            break
        cur = cv2.pyrDown(cur)
        pyr.append(cur)
    return pyr


def compute_laplacian_pyramid(image: np.ndarray, levels: int = 4) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Build a Laplacian pyramid (band-pass detail levels + coarse base) and reconstruct
    back to verify near-lossless pyramid synthesis.
    """
    gauss = compute_gaussian_pyramid(image, levels=levels)
    lap_vis: List[np.ndarray] = []
    lap_raw: List[np.ndarray] = []

    for i in range(len(gauss) - 1):
        target_size = (gauss[i].shape[1], gauss[i].shape[0])
        up = cv2.pyrUp(gauss[i + 1], dstsize=target_size)
        diff = gauss[i].astype(np.float32) - up.astype(np.float32)
        lap_raw.append(diff)
        # Shift by +128 for clean visualization of positive/negative detail bands
        vis = np.clip(diff * 2.0 + 128.0, 0, 255).astype(np.uint8)
        lap_vis.append(vis)

    lap_raw.append(gauss[-1].astype(np.float32))
    lap_vis.append(gauss[-1])

    # Reconstruct from top coarse base downward
    rec = lap_raw[-1].copy()
    for i in range(len(lap_raw) - 2, -1, -1):
        target_size = (lap_raw[i].shape[1], lap_raw[i].shape[0])
        rec = cv2.pyrUp(rec.astype(np.uint8), dstsize=target_size).astype(np.float32) + lap_raw[i]
    reconstructed = np.clip(rec, 0, 255).astype(np.uint8)
    return lap_vis, reconstructed


def compute_resample_comparison(
    image: np.ndarray,
    factor: int = 2,
    interpolation: str = "bicubic",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Downsample by factor and upsample back to inspect resolution loss & aliasing."""
    rgb = ensure_rgb(image)
    h, w = rgb.shape[:2]
    factor = max(2, min(8, int(factor)))
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    flag = interp_map.get(interpolation.lower(), cv2.INTER_CUBIC)
    down = cv2.resize(rgb, (max(8, w // factor), max(8, h // factor)), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=flag)
    qual = compute_quality_metrics(rgb, up)
    metrics = {
        "downsampled_dimensions": f"{down.shape[1]}×{down.shape[0]}",
        "scale_factor": f"1/{factor}× → {factor}×",
        "psnr_db": qual["psnr_db"],
        "ssim": qual["ssim"],
    }
    return down, up, metrics


def _haar_2d_single_level(channel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthonormal 2D Haar DWT returning (LL, LH, HL, HH) float32 subbands."""
    h, w = channel.shape
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    img = channel[:h2, :w2].astype(np.float32)

    # Row transform
    even_c = img[:, 0::2]
    odd_c = img[:, 1::2]
    low_row = (even_c + odd_c) / np.sqrt(2.0)
    high_row = (even_c - odd_c) / np.sqrt(2.0)

    # Column transform
    ll = (low_row[0::2, :] + low_row[1::2, :]) / np.sqrt(2.0)
    lh = (low_row[0::2, :] - low_row[1::2, :]) / np.sqrt(2.0)
    hl = (high_row[0::2, :] + high_row[1::2, :]) / np.sqrt(2.0)
    hh = (high_row[0::2, :] - high_row[1::2, :]) / np.sqrt(2.0)
    return ll, lh, hl, hh


def _ihaar_2d_single_level(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray) -> np.ndarray:
    """Exact inverse 2D Haar DWT."""
    h_sub, w_sub = ll.shape
    low_row = np.zeros((h_sub * 2, w_sub), dtype=np.float32)
    high_row = np.zeros((h_sub * 2, w_sub), dtype=np.float32)
    low_row[0::2, :] = (ll + lh) / np.sqrt(2.0)
    low_row[1::2, :] = (ll - lh) / np.sqrt(2.0)
    high_row[0::2, :] = (hl + hh) / np.sqrt(2.0)
    high_row[1::2, :] = (hl - hh) / np.sqrt(2.0)

    out = np.zeros((h_sub * 2, w_sub * 2), dtype=np.float32)
    out[:, 0::2] = (low_row + high_row) / np.sqrt(2.0)
    out[:, 1::2] = (low_row - high_row) / np.sqrt(2.0)
    return out


def compute_haar_wavelet(image: np.ndarray, zero_detail: bool = False) -> Dict[str, Any]:
    """
    Compute 1-level 2D Haar Discrete Wavelet Transform (LL, LH, HL, HH)
    and reconstruct the image (optionally dropping detail bands for compression demo).
    """
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb).astype(np.float32)
    ll, lh, hl, hh = _haar_2d_single_level(gray)

    def _norm_band(arr: np.ndarray, is_ll: bool = False) -> np.ndarray:
        if is_ll:
            scaled = (arr / max(float(arr.max()), 1.0)) * 255.0
            return ensure_rgb(np.clip(scaled, 0, 255).astype(np.uint8))
        mag = np.abs(arr)
        p99 = max(float(np.percentile(mag, 99.0)), 1.0)
        return ensure_rgb(np.clip((mag / p99) * 255.0, 0, 255).astype(np.uint8))

    ll_vis = _norm_band(ll, is_ll=True)
    lh_vis = _norm_band(lh)
    hl_vis = _norm_band(hl)
    hh_vis = _norm_band(hh)

    top = np.hstack([ll_vis, hl_vis])
    bot = np.hstack([lh_vis, hh_vis])
    quad_canvas = np.vstack([top, bot])
    # Draw subtle quadrant separator lines
    qh, qw = quad_canvas.shape[:2]
    cv2.line(quad_canvas, (qw // 2, 0), (qw // 2, qh - 1), (59, 130, 246), 2)
    cv2.line(quad_canvas, (0, qh // 2), (qw - 1, qh // 2), (59, 130, 246), 2)

    # Reconstruct RGB
    rec_channels = []
    for ch in range(3):
        c_ll, c_lh, c_hl, c_hh = _haar_2d_single_level(rgb[:, :, ch])
        if zero_detail:
            c_lh = np.zeros_like(c_lh)
            c_hl = np.zeros_like(c_hl)
            c_hh = np.zeros_like(c_hh)
        rec_c = _ihaar_2d_single_level(c_ll, c_lh, c_hl, c_hh)
        rec_channels.append(np.clip(rec_c, 0, 255).astype(np.uint8))
    reconstructed = np.stack(rec_channels, axis=-1)
    h2, w2 = reconstructed.shape[:2]
    qual = compute_quality_metrics(rgb[:h2, :w2], reconstructed)

    return {
        "quad_canvas": quad_canvas,
        "LL": ll_vis,
        "LH": lh_vis,
        "HL": hl_vis,
        "HH": hh_vis,
        "reconstructed": reconstructed,
        "metrics": {
            "ll_subband_size": f"{ll.shape[1]}×{ll.shape[0]}",
            "reconstruction_psnr_db": qual["psnr_db"],
            "reconstruction_ssim": qual["ssim"],
        },
    }
