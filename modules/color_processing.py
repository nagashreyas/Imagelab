"""Module 7: Color Image Processing techniques, color models, and color analysis."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_quality_metrics
from core.preprocessing import convert_color_space


COLOR_TECHNIQUES = [
    "RGB color model",
    "HSV color model",
    "HSL color model",
    "LAB color model",
    "YCrCb color model",
    "Pseudocolor image processing",
    "Full-color image processing",
    "Color transformations",
    "Color image smoothing",
    "Color image sharpening",
    "Color-based image segmentation",
    "Noise in color images",
]

PSEUDO_COLORMAPS = {
    "JET": cv2.COLORMAP_JET,
    "TURBO": cv2.COLORMAP_TURBO,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    "PLASMA": cv2.COLORMAP_PLASMA,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "HOT": cv2.COLORMAP_HOT,
    "OCEAN": cv2.COLORMAP_OCEAN,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
}


def separate_rgb_planes(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return R, G, B false-color tinted channel images."""
    rgb = ensure_rgb(image)
    r_plane = np.zeros_like(rgb)
    g_plane = np.zeros_like(rgb)
    b_plane = np.zeros_like(rgb)
    r_plane[:, :, 0] = rgb[:, :, 0]
    g_plane[:, :, 1] = rgb[:, :, 1]
    b_plane[:, :, 2] = rgb[:, :, 2]
    return r_plane, g_plane, b_plane


def extract_dominant_colors(image: np.ndarray, k: int = 5) -> List[Tuple[int, int, int, float]]:
    """Return top-k dominant RGB colors and their coverage percentages."""
    rgb = ensure_rgb(image)
    small = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
    pixels = small.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    total = float(counts.sum())
    result = []
    for idx in order:
        r, g, b = [int(v) for v in centers[idx]]
        pct = round((counts[idx] / total) * 100.0, 1)
        result.append((r, g, b, pct))
    return result


def apply_color_processing(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Tuple[str, str, str], np.ndarray, Dict[str, Any], str]:
    """
    Apply any of Module 7's 12 Color Image Processing techniques.

    Returns:
      - processed_rgb: Primary processed image (RGB uint8)
      - channel_planes: Dict mapping channel name -> visualization image (RGB uint8)
      - channel_labels: Tuple of 3 channel names for histogram plotting
      - color_diff_map: Visual color difference map (RGB uint8)
      - metrics: Dictionary of quantitative measurements
      - note: Technical explanation
    """
    params = params or {}
    rgb = ensure_rgb(image)
    t0 = time.perf_counter()

    channel_planes: Dict[str, np.ndarray] = {}
    channel_labels = ("Red", "Green", "Blue")

    if technique == "RGB color model":
        r_gain = float(params.get("r_gain", 1.0))
        g_gain = float(params.get("g_gain", 1.0))
        b_gain = float(params.get("b_gain", 1.0))
        out = np.zeros_like(rgb)
        out[:, :, 0] = np.clip(rgb[:, :, 0] * r_gain, 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(rgb[:, :, 1] * g_gain, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(rgb[:, :, 2] * b_gain, 0, 255).astype(np.uint8)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        channel_labels = ("Red", "Green", "Blue")
        hist_source = out
        note = f"Additive RGB color model channel scaling (R×{r_gain:.2f}, G×{g_gain:.2f}, B×{b_gain:.2f})."

    elif technique in ("HSV color model", "HSL color model", "LAB color model", "YCrCb color model"):
        space_key = technique.split()[0]
        converted, channel_labels = convert_color_space(rgb, space_key)
        # Visualization of individual channels as 3-channel grayscale + converted composite
        for idx, cname in enumerate(channel_labels):
            ch_img = converted[:, :, idx]
            if space_key in ("HSV", "HSL") and idx == 0:
                # Render Hue using HSV color wheel for intuitive inspection
                hsv_vis = np.full_like(rgb, 255)
                hsv_vis[:, :, 0] = ch_img
                channel_planes[cname] = cv2.cvtColor(hsv_vis, cv2.COLOR_HSV2RGB)
            else:
                channel_planes[cname] = ensure_rgb(ch_img)
        out = converted  # Display converted space encoding (or back-converted if adjusted)
        hist_source = converted
        note = f"{space_key} perceptual/luminance-chrominance decomposition separating intensity from chromatic components."

    elif technique == "Pseudocolor image processing":
        cmap_name = str(params.get("colormap", "TURBO"))
        cmap_id = PSEUDO_COLORMAPS.get(cmap_name, cv2.COLORMAP_TURBO)
        gray = ensure_gray(rgb)
        colored_bgr = cv2.applyColorMap(gray, cmap_id)
        out = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        hist_source = out
        note = f"Intensity-to-color mapping (Pseudocoloring) using {cmap_name} LUT on grayscale luminance."

    elif technique == "Full-color image processing":
        eq_strength = float(params.get("intensity_boost", 1.0))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=max(1.0, 2.0 * eq_strength), tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        # Mild chroma boost in a*, b* around neutral 128
        chroma_boost = float(params.get("chroma_boost", 1.15))
        lab_f = lab.astype(np.float32)
        lab_f[:, :, 1] = np.clip(128.0 + chroma_boost * (lab_f[:, :, 1] - 128.0), 0, 255)
        lab_f[:, :, 2] = np.clip(128.0 + chroma_boost * (lab_f[:, :, 2] - 128.0), 0, 255)
        out = cv2.cvtColor(lab_f.astype(np.uint8), cv2.COLOR_LAB2RGB)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        hist_source = out
        note = f"True full-color vector processing in CIELAB space (L* CLAHE + chroma gain ×{chroma_boost:.2f}) avoiding hue distortion."

    elif technique == "Color transformations":
        hue_shift = int(params.get("hue_shift", 15))
        sat_scale = float(params.get("sat_scale", 1.25))
        val_scale = float(params.get("val_scale", 1.05))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_scale, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        hist_source = out
        note = f"Cylindrical HSV transformation: Hue Δ={hue_shift:+d}°, Saturation ×{sat_scale:.2f}, Value ×{val_scale:.2f}."

    elif technique == "Color image smoothing":
        ksize = max(3, int(params.get("ksize", 7)) | 1)
        mode = str(params.get("color_smooth_mode", "LAB Luminance-Preserving"))
        if mode == "LAB Luminance-Preserving":
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.GaussianBlur(lab[:, :, 0], (ksize, ksize), 0)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            out = cv2.bilateralFilter(rgb, d=ksize, sigmaColor=55, sigmaSpace=55)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        hist_source = out
        note = f"Color image smoothing ({mode}, kernel={ksize}×{ksize}) reducing spatial color fluctuations."

    elif technique == "Color image sharpening":
        amount = float(params.get("sharp_amount", 1.3))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch = lab[:, :, 0].astype(np.float32)
        l_blur = cv2.GaussianBlur(l_ch, (5, 5), 1.2)
        lab[:, :, 0] = np.clip(l_ch + amount * (l_ch - l_blur), 0, 255).astype(np.uint8)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Red Plane": r_p, "Green Plane": g_p, "Blue Plane": b_p}
        hist_source = out
        note = f"Chromaticity-preserving color sharpening on LAB L* channel (unsharp weight α={amount:.2f}) preventing color fringes."

    elif technique == "Color-based image segmentation":
        hue_min = int(params.get("hue_min", 0))
        hue_max = int(params.get("hue_max", 40))
        sat_min = int(params.get("sat_min", 60))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if hue_min <= hue_max:
            mask = cv2.inRange(hsv, np.array([hue_min, sat_min, 40]), np.array([hue_max, 255, 255]))
        else:
            m1 = cv2.inRange(hsv, np.array([hue_min, sat_min, 40]), np.array([179, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([0, sat_min, 40]), np.array([hue_max, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        out = cv2.bitwise_and(rgb, rgb, mask=mask)
        bg_only = cv2.bitwise_and(rgb, rgb, mask=cv2.bitwise_not(mask))
        channel_planes = {
            "Binary Mask": ensure_rgb(mask),
            "Segmented Target": out,
            "Excluded Background": bg_only,
        }
        hist_source = out
        note = f"HSV chromatic mask segmentation (H∈[{hue_min},{hue_max}], S≥{sat_min}) isolating target hues."

    elif technique == "Noise in color images":
        noise_kind = str(params.get("color_noise_type", "Gaussian RGB"))
        sigma = float(params.get("noise_sigma", 25.0))
        rng = np.random.default_rng(7)
        if noise_kind == "Gaussian RGB":
            noise = rng.normal(0.0, sigma, size=rgb.shape)
            out = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        elif noise_kind == "Blue-Channel Chromatic Noise":
            out = rgb.copy().astype(np.float32)
            out[:, :, 2] += rng.normal(0.0, sigma * 1.6, size=rgb.shape[:2])
            out = np.clip(out, 0, 255).astype(np.uint8)
        else:  # Salt & Pepper per channel
            out = rgb.copy()
            density = min(0.25, sigma / 250.0)
            for c in range(3):
                p = rng.random(rgb.shape[:2])
                out[:, :, c][p < density / 2] = 0
                out[:, :, c][p > 1 - density / 2] = 255
        r_p, g_p, b_p = separate_rgb_planes(out)
        channel_planes = {"Noisy Red": r_p, "Noisy Green": g_p, "Noisy Blue": b_p}
        hist_source = out
        note = f"Simulated {noise_kind} corruption (σ={sigma:.1f}) demonstrating per-channel noise impact."

    else:
        raise ValueError(f"Unknown color processing technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Color difference visualization (Euclidean Delta in RGB/LAB-approx)
    diff = np.linalg.norm(rgb.astype(np.float32) - out.astype(np.float32), axis=-1)
    diff_u8 = np.clip((diff / max(diff.max(), 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    color_diff_map = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)

    qual = compute_quality_metrics(rgb, out)
    metrics: Dict[str, Any] = {
        "mean_color_delta_e_rgb": round(float(np.mean(diff)), 3),
        "psnr_db": qual["psnr_db"],
        "ssim": qual["ssim"],
        "processing_time_ms": elapsed_ms,
        "dominant_colors_count": 5,
    }
    # Attach hist_source via channel_planes metadata key? Better return or compute separately; we return out & hist_source=out
    # Wait: for HSV/LAB/YCrCb models, `out` IS the converted 3-channel matrix, so histogramming `out` directly gives channel histograms!
    _ = hist_source
    return out, channel_planes, channel_labels, color_diff_map, metrics, note
