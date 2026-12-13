"""Module 3: Image Segmentation techniques."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from skimage.segmentation import slic, mark_boundaries

from core.image_io import ensure_gray, ensure_rgb


SEGMENTATION_TECHNIQUES = [
    "Binary thresholding",
    "Adaptive thresholding",
    "Otsu thresholding",
    "K-means clustering",
    "Region-based segmentation",
    "Region growing",
    "Watershed segmentation",
    "Color-based segmentation",
]


def _colorize_labels(labels: np.ndarray, background_zero: bool = True) -> np.ndarray:
    """Map integer region labels to distinct pleasant RGB colors."""
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    unique_ids = np.unique(labels)
    rng = np.random.default_rng(123)
    palette = {}
    for uid in unique_ids:
        if background_zero and uid <= 0:
            palette[uid] = np.array([18, 22, 30], dtype=np.uint8)
        else:
            palette[uid] = rng.integers(55, 245, size=3, dtype=np.uint8)
    for uid, col in palette.items():
        out[labels == uid] = col
    return out


def apply_segmentation(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, int], str]:
    """
    Apply a Module 3 Image Segmentation algorithm.

    Returns (segmented_preview_rgb, regions_map_rgb, metrics_dict, region_counts, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    t0 = time.perf_counter()

    region_counts: Dict[str, int] = {}
    num_regions = 0

    if technique == "Binary thresholding":
        thresh = int(params.get("threshold", 127))
        invert = bool(params.get("invert", False))
        mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, binary = cv2.threshold(gray, thresh, 255, mode)
        n_labels, labels = cv2.connectedComponents((binary > 0).astype(np.uint8))
        num_regions = max(0, n_labels - 1)
        seg_preview = ensure_rgb(binary)
        regions_map = _colorize_labels(labels, background_zero=True)
        fg_pct = round(float(np.mean(binary > 0) * 100.0), 2)
        region_counts = {
            "Foreground": int(np.sum(binary > 0)),
            "Background": int(np.sum(binary == 0)),
        }
        note = f"Global binary threshold at T={thresh} ({'inverted' if invert else 'standard'}); {num_regions} connected foreground components."
        extra = {"threshold_used": thresh, "foreground_coverage_pct": fg_pct}

    elif technique == "Adaptive thresholding":
        method_name = params.get("adaptive_method", "Gaussian")
        block_size = max(3, int(params.get("block_size", 15)) | 1)
        c_val = int(params.get("c_constant", 4))
        adapt_flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method_name == "Gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
        binary = cv2.adaptiveThreshold(gray, 255, adapt_flag, cv2.THRESH_BINARY, block_size, c_val)
        n_labels, labels = cv2.connectedComponents((binary > 0).astype(np.uint8))
        num_regions = max(0, n_labels - 1)
        seg_preview = ensure_rgb(binary)
        regions_map = _colorize_labels(labels, background_zero=True)
        fg_pct = round(float(np.mean(binary > 0) * 100.0), 2)
        region_counts = {"Foreground": int(np.sum(binary > 0)), "Background": int(np.sum(binary == 0))}
        note = f"Local {method_name} adaptive thresholding (block={block_size}, C={c_val}) handling uneven illumination."
        extra = {"block_size": block_size, "foreground_coverage_pct": fg_pct}

    elif technique == "Otsu thresholding":
        blur_pre = bool(params.get("gaussian_preblur", True))
        src = cv2.GaussianBlur(gray, (5, 5), 0) if blur_pre else gray
        otsu_t, binary = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n_labels, labels = cv2.connectedComponents((binary > 0).astype(np.uint8))
        num_regions = max(0, n_labels - 1)
        seg_preview = ensure_rgb(binary)
        regions_map = _colorize_labels(labels, background_zero=True)
        fg_pct = round(float(np.mean(binary > 0) * 100.0), 2)
        region_counts = {"Foreground": int(np.sum(binary > 0)), "Background": int(np.sum(binary == 0))}
        note = f"Otsu variance-minimizing automatic threshold computed at T*={otsu_t:.1f}; {num_regions} connected regions."
        extra = {"otsu_optimal_threshold": round(float(otsu_t), 2), "foreground_coverage_pct": fg_pct}

    elif technique == "K-means clustering":
        k = max(2, min(12, int(params.get("k_clusters", 4))))
        attempts = int(params.get("attempts", 5))
        pixel_vals = rgb.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        _, labels_flat, centers = cv2.kmeans(pixel_vals, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
        centers_u8 = np.uint8(centers)
        seg_preview = centers_u8[labels_flat.flatten()].reshape(rgb.shape)
        labels_2d = labels_flat.reshape(gray.shape)
        regions_map = _colorize_labels(labels_2d, background_zero=False)
        num_regions = k
        for cid in range(k):
            region_counts[f"Cluster {cid + 1}"] = int(np.sum(labels_2d == cid))
        note = f"K-means clustering in 3D RGB feature space with K={k} clusters using k-means++ initialization."
        extra = {"k_clusters": k, "foreground_coverage_pct": 100.0}

    elif technique == "Region-based segmentation":
        n_segments = max(10, int(params.get("n_superpixels", 60)))
        compactness = float(params.get("compactness", 15.0))
        labels = slic(rgb, n_segments=n_segments, compactness=compactness, start_label=1, channel_axis=-1)
        unique_ids = np.unique(labels)
        num_regions = int(len(unique_ids))
        # Mean-color region fill + boundary overlay
        mean_fill = np.zeros_like(rgb)
        areas: list[Tuple[int, int]] = []
        for uid in unique_ids:
            mask = labels == uid
            mean_fill[mask] = np.mean(rgb[mask], axis=0).astype(np.uint8)
            areas.append((int(uid), int(np.sum(mask))))
        seg_preview = (mark_boundaries(mean_fill, labels, color=(1.0, 0.9, 0.2)) * 255).astype(np.uint8)
        regions_map = _colorize_labels(labels, background_zero=False)
        areas.sort(key=lambda x: x[1], reverse=True)
        for uid, area in areas[:10]:
            region_counts[f"Region {uid}"] = area
        note = f"SLIC region-based superpixel clustering producing {num_regions} spatially coherent homogeneous regions."
        extra = {"target_regions": n_segments, "compactness": compactness}

    elif technique == "Watershed segmentation":
        dist_ratio = float(params.get("dist_ratio", 0.35))
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Ensure foreground is minority or bright objects
        if np.mean(thresh > 0) > 0.65:
            thresh = cv2.bitwise_not(thresh)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        max_d = dist_transform.max() if dist_transform.size > 0 else 0.0
        _, sure_fg = cv2.threshold(dist_transform, dist_ratio * max_d, 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        n_markers, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers_ws = cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
        seg_preview = rgb.copy()
        seg_preview[markers_ws == -1] = [255, 45, 85]  # highlight watershed boundaries in crimson
        regions_map = _colorize_labels(np.where(markers_ws > 1, markers_ws - 1, 0), background_zero=True)
        unique_fg = [int(m) for m in np.unique(markers_ws) if m > 1]
        num_regions = len(unique_fg)
        for idx, m in enumerate(unique_fg[:10], start=1):
            region_counts[f"Basin {idx}"] = int(np.sum(markers_ws == m))
        note = f"Marker-controlled Watershed segmentation (dist ratio={dist_ratio:.2f}) separating touching objects into {num_regions} basins."
        extra = {"watershed_basins": num_regions, "boundary_pixels": int(np.sum(markers_ws == -1))}

    elif technique == "Color-based segmentation":
        hue_min = int(params.get("hue_min", 0))
        hue_max = int(params.get("hue_max", 179))
        sat_min = int(params.get("sat_min", 60))
        val_min = int(params.get("val_min", 50))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if hue_min <= hue_max:
            mask = cv2.inRange(hsv, np.array([hue_min, sat_min, val_min]), np.array([hue_max, 255, 255]))
        else:
            # Wrap-around hue range (e.g., red)
            m1 = cv2.inRange(hsv, np.array([hue_min, sat_min, val_min]), np.array([179, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([0, sat_min, val_min]), np.array([hue_max, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        seg_preview = cv2.bitwise_and(rgb, rgb, mask=mask)
        n_labels, labels = cv2.connectedComponents((mask > 0).astype(np.uint8))
        num_regions = max(0, n_labels - 1)
        regions_map = _colorize_labels(labels, background_zero=True)
        fg_pct = round(float(np.mean(mask > 0) * 100.0), 2)
        region_counts = {"Selected Color": int(np.sum(mask > 0)), "Excluded": int(np.sum(mask == 0))}
        note = f"HSV color-space range segmentation H∈[{hue_min},{hue_max}], S≥{sat_min}, V≥{val_min}; {num_regions} color blobs detected."
        extra = {"selected_coverage_pct": fg_pct}

    elif technique == "Region growing":
        h, w = gray.shape
        seed_x = int(np.clip(params.get("seed_x", w // 2), 0, w - 1))
        seed_y = int(np.clip(params.get("seed_y", h // 2), 0, h - 1))
        tolerance = int(params.get("tolerance", 22))
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        work = gray.copy()
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        cv2.floodFill(work, ff_mask, (seed_x, seed_y), 255, loDiff=(tolerance,), upDiff=(tolerance,), flags=flags)
        region_mask = ff_mask[1:-1, 1:-1] > 0
        seg_preview = rgb.copy()
        seg_preview[~region_mask] = (seg_preview[~region_mask].astype(np.float32) * 0.2).astype(np.uint8)
        cv2.drawMarker(seg_preview, (seed_x, seed_y), (56, 189, 248), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
        regions_map = np.where(region_mask[:, :, None], np.array([56, 189, 248], dtype=np.uint8), np.array([15, 23, 42], dtype=np.uint8))
        num_regions = 1
        px_count = int(np.sum(region_mask))
        pct = round((px_count / float(gray.size)) * 100.0, 2)
        region_counts = {"Grown Region": px_count, "Background": int(gray.size - px_count)}
        note = f"Seed-based region growing from ({seed_x}, {seed_y}) with intensity tolerance ±{tolerance} ({pct}% area)."
        extra = {"seed_point": f"({seed_x}, {seed_y})", "region_coverage_pct": pct}

    else:
        raise ValueError(f"Unknown segmentation technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics: Dict[str, Any] = {
        "detected_regions_or_clusters": num_regions,
        "processing_time_ms": elapsed_ms,
        **extra,
    }
    return seg_preview, regions_map, metrics, region_counts, note
