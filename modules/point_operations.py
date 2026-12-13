"""Module 1A: Point Operations (pixel-by-pixel intensity transformations)."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_brightness_contrast, compute_quality_metrics


POINT_OPERATION_TECHNIQUES = [
    "Image negative",
    "Log transformation",
    "Power-law (gamma) transformation",
    "Contrast stretching",
    "Thresholding",
    "Brightness adjustment",
    "Contrast adjustment",
    "Intensity-level slicing",
    "Bit-plane slicing",
]


def apply_point_operation(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]:
    """
    Apply a Point Operation to an image.

    Returns (output_rgb, mapping_curve_0_to_255, metrics_dict, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    r_axis = np.arange(256, dtype=np.float32)
    t0 = time.perf_counter()

    if technique == "Image negative":
        out = 255 - rgb
        lut = (255 - r_axis).astype(np.uint8)
        note = "Inverts intensities via s = 255 - r."

    elif technique == "Log transformation":
        gain = float(params.get("log_gain", 1.5))
        r_norm = rgb.astype(np.float32) / 255.0
        scale = max(0.1, gain * 10.0)
        out = np.clip((np.log1p(r_norm * scale) / np.log1p(scale)) * 255.0, 0, 255).astype(np.uint8)
        lut = np.clip((np.log1p((r_axis / 255.0) * scale) / np.log1p(scale)) * 255.0, 0, 255).astype(np.uint8)
        note = f"Logarithmic compression s = c·log(1 + k·r) expanding dark pixels (gain={gain:.1f})."

    elif technique == "Power-law (gamma) transformation":
        gamma = max(0.05, float(params.get("gamma", 0.65)))
        lut = np.clip(((r_axis / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(rgb, lut)
        note = f"Power-law curve s = 255·(r/255)^{gamma:.2f}; γ < 1 brightens shadows, γ > 1 darkens midtones."

    elif technique == "Contrast stretching":
        r1 = float(params.get("r_min", 40.0))
        r2 = float(params.get("r_max", 210.0))
        if r2 <= r1:
            r2 = min(255.0, r1 + 5.0)
        lut_f = np.clip(((r_axis - r1) / (r2 - r1)) * 255.0, 0, 255)
        lut = lut_f.astype(np.uint8)
        out = cv2.LUT(rgb, lut)
        note = f"Linearly stretches intensity window [{r1:.0f}, {r2:.0f}] to full [0, 255] dynamic range."

    elif technique == "Thresholding":
        thresh = int(params.get("threshold", 127))
        invert = bool(params.get("invert", False))
        lut = np.where(r_axis >= thresh, 0 if invert else 255, 255 if invert else 0).astype(np.uint8)
        mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, thresh, 255, mode)
        out = ensure_rgb(binary)
        note = f"Binary step mapping at threshold T={thresh} ({'inverted' if invert else 'standard'})."

    elif technique == "Brightness adjustment":
        beta = float(params.get("beta", 35.0))
        lut = np.clip(r_axis + beta, 0, 255).astype(np.uint8)
        out = cv2.LUT(rgb, lut)
        note = f"Uniform intensity offset s = clip(r + ({beta:+.0f}))."

    elif technique == "Contrast adjustment":
        alpha = float(params.get("alpha", 1.35))
        lut = np.clip(127.5 + alpha * (r_axis - 127.5), 0, 255).astype(np.uint8)
        out = cv2.LUT(rgb, lut)
        note = f"Centered contrast scaling s = clip(127.5 + {alpha:.2f}·(r - 127.5))."

    elif technique == "Intensity-level slicing":
        low = int(params.get("slice_low", 90))
        high = int(params.get("slice_high", 180))
        if high < low:
            high = low
        preserve_bg = bool(params.get("preserve_background", True))
        lut = np.zeros(256, dtype=np.uint8)
        for v in range(256):
            if low <= v <= high:
                lut[v] = 255
            else:
                lut[v] = v if preserve_bg else 0
        if preserve_bg:
            mask = (gray >= low) & (gray <= high)
            out = rgb.copy()
            out[mask] = [255, 220, 40]  # Highlight target band cleanly while keeping context
        else:
            sliced = np.where((gray >= low) & (gray <= high), 255, 0).astype(np.uint8)
            out = ensure_rgb(sliced)
        note = f"Highlights intensity band [{low}, {high}] ({'preserving' if preserve_bg else 'zeroing'} background)."

    elif technique == "Bit-plane slicing":
        bit_plane = int(params.get("bit_plane", 7))
        bit_plane = max(0, min(7, bit_plane))
        reconstruct_msb = bool(params.get("reconstruct_top_bits", False))
        if reconstruct_msb:
            # Keep bit_plane..7 (e.g. bits 4..7)
            mask_bits = sum(1 << b for b in range(bit_plane, 8))
            plane = (gray & mask_bits).astype(np.uint8)
            lut = np.array([v & mask_bits for v in range(256)], dtype=np.uint8)
            note = f"Reconstructed image using bit planes {bit_plane}–7 (MSB contribution)."
        else:
            plane = (((gray >> bit_plane) & 1) * 255).astype(np.uint8)
            lut = np.array([((v >> bit_plane) & 1) * 255 for v in range(256)], dtype=np.uint8)
            note = f"Binary visualization of Bit Plane {bit_plane} ({'MSB' if bit_plane >= 6 else 'LSB' if bit_plane <= 1 else 'Mid-bit'})."
        out = ensure_rgb(plane)

    else:
        raise ValueError(f"Unknown point operation: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    b_stats = compute_brightness_contrast(rgb)
    a_stats = compute_brightness_contrast(out)
    qual = compute_quality_metrics(rgb, out)

    metrics = {
        "before_brightness": b_stats["mean_brightness"],
        "after_brightness": a_stats["mean_brightness"],
        "brightness_delta": round(a_stats["mean_brightness"] - b_stats["mean_brightness"], 2),
        "before_contrast_rms": b_stats["rms_contrast"],
        "after_contrast_rms": a_stats["rms_contrast"],
        "entropy_bits": a_stats["entropy_bits"],
        "psnr_db": qual["psnr_db"],
        "ssim": qual["ssim"],
        "processing_time_ms": elapsed_ms,
    }
    return out, lut, metrics, note
