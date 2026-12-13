"""Module 1: Image Enhancement techniques and quantitative analysis."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.image_io import ensure_rgb
from core.metrics import compute_brightness_contrast, compute_quality_metrics


ENHANCEMENT_TECHNIQUES = [
    "Brightness adjustment",
    "Contrast enhancement",
    "Histogram equalization",
    "Adaptive histogram equalization (CLAHE)",
    "Gamma correction",
    "Contrast stretching",
    "Negative transformation",
    "Log transformation",
]


def apply_enhancement(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """
    Apply a Module 1 Image Enhancement technique.

    Returns (enhanced_rgb_image, metrics_dict, technical_explanation).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    t0 = time.perf_counter()

    if technique == "Brightness adjustment":
        beta = float(params.get("beta", 35))
        out = np.clip(rgb.astype(np.float32) + beta, 0, 255).astype(np.uint8)
        note = f"Linear intensity shift g(x,y) = clip(f(x,y) + ({beta:+.0f}))."

    elif technique == "Contrast enhancement":
        alpha = float(params.get("alpha", 1.35))
        # Pivot around mid-gray (127.5) so contrast scales symmetrically
        out = np.clip(127.5 + alpha * (rgb.astype(np.float32) - 127.5), 0, 255).astype(np.uint8)
        note = f"Linear contrast gain g = clip(127.5 + {alpha:.2f} × (f - 127.5))."

    elif technique == "Histogram equalization":
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        note = "Global CDF mapping on luminance channel (Y) in YCrCb space to preserve hue."

    elif technique == "Adaptive histogram equalization (CLAHE)":
        clip_limit = float(params.get("clip_limit", 2.5))
        tile_size = int(params.get("tile_size", 8))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        note = f"Contrast-Limited Adaptive Histogram Equalization (clip={clip_limit:.1f}, grid={tile_size}×{tile_size}) on LAB L*."

    elif technique == "Gamma correction":
        gamma = max(0.05, float(params.get("gamma", 0.65)))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(rgb, lut)
        note = f"Power-law transform s = 255 × (r/255)^{gamma:.2f}; γ<1 brightens shadows, γ>1 deepens darks."

    elif technique == "Contrast stretching":
        low_pct = float(params.get("low_percentile", 2.0))
        high_pct = float(params.get("high_percentile", 98.0))
        if high_pct <= low_pct:
            high_pct = min(100.0, low_pct + 1.0)
        out = np.zeros_like(rgb)
        for ch in range(3):
            p_low, p_high = np.percentile(rgb[:, :, ch], (low_pct, high_pct))
            if p_high - p_low < 1e-5:
                out[:, :, ch] = rgb[:, :, ch]
            else:
                scaled = (rgb[:, :, ch].astype(np.float32) - p_low) * (255.0 / (p_high - p_low))
                out[:, :, ch] = np.clip(scaled, 0, 255).astype(np.uint8)
        note = f"Piecewise linear min-max normalization between {low_pct:.1f}% and {high_pct:.1f}% intensity percentiles."

    elif technique == "Negative transformation":
        out = 255 - rgb
        note = "Photographic inversion s = (L - 1) - r = 255 - r."

    elif technique == "Log transformation":
        gain = float(params.get("log_gain", 1.0))
        r_norm = rgb.astype(np.float32) / 255.0
        c = 255.0 / np.log1p(gain * 255.0) if gain > 1 else 255.0 / np.log1p(1.0)
        if gain <= 1.0:
            s = (np.log1p(r_norm * 10.0 * gain) / np.log1p(10.0 * gain)) * 255.0
        else:
            s = (np.log1p(r_norm * gain * 10.0) / np.log1p(gain * 10.0)) * 255.0
        out = np.clip(s, 0, 255).astype(np.uint8)
        note = f"Logarithmic dynamic-range compression s = c·log(1 + k·r) with gain factor k={gain:.2f}."

    else:
        raise ValueError(f"Unknown enhancement technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    before_stats = compute_brightness_contrast(rgb)
    after_stats = compute_brightness_contrast(out)
    qual = compute_quality_metrics(rgb, out)

    metrics = {
        "before_brightness": before_stats["mean_brightness"],
        "after_brightness": after_stats["mean_brightness"],
        "brightness_delta": round(after_stats["mean_brightness"] - before_stats["mean_brightness"], 3),
        "before_contrast_rms": before_stats["rms_contrast"],
        "after_contrast_rms": after_stats["rms_contrast"],
        "contrast_delta": round(after_stats["rms_contrast"] - before_stats["rms_contrast"], 3),
        "before_entropy": before_stats["entropy_bits"],
        "after_entropy": after_stats["entropy_bits"],
        "psnr_vs_input_db": qual["psnr_db"],
        "ssim_vs_input": qual["ssim"],
        "processing_time_ms": elapsed_ms,
    }
    return out, metrics, note
