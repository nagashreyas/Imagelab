"""Module 6: Morphological Image Processing techniques and boundary/shape comparison."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb


MORPHOLOGY_TECHNIQUES = [
    "Erosion",
    "Dilation",
    "Opening",
    "Closing",
    "Morphological gradient",
    "Top-hat transformation",
    "Black-hat transformation",
]


def _get_structuring_element(shape_name: str, ksize: int) -> np.ndarray:
    k = max(3, int(ksize) | 1)
    shape_map = {
        "Rectangle": cv2.MORPH_RECT,
        "Ellipse": cv2.MORPH_ELLIPSE,
        "Cross": cv2.MORPH_CROSS,
    }
    return cv2.getStructuringElement(shape_map.get(shape_name, cv2.MORPH_RECT), (k, k))


def _extract_boundary(binary_img: np.ndarray) -> np.ndarray:
    k3 = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(binary_img, cv2.MORPH_GRADIENT, k3)


def apply_morphology(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], str]:
    """
    Apply a Module 6 Morphological Image Processing operation.

    Returns (binary_input_rgb, processed_binary_rgb, boundary_comparison_rgb, metrics_dict, note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    ksize = max(3, int(params.get("ksize", 5)) | 1)
    iterations = max(1, int(params.get("iterations", 1)))
    shape_name = str(params.get("se_shape", "Ellipse"))
    bin_mode = str(params.get("binarize_mode", "Otsu Auto"))
    thresh_val = int(params.get("threshold", 127))
    invert = bool(params.get("invert", False))

    t0 = time.perf_counter()

    if bin_mode == "Otsu Auto":
        _, binary_in = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary_in = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    if invert:
        binary_in = cv2.bitwise_not(binary_in)

    kernel = _get_structuring_element(shape_name, ksize)

    op_map = {
        "Erosion": lambda img: cv2.erode(img, kernel, iterations=iterations),
        "Dilation": lambda img: cv2.dilate(img, kernel, iterations=iterations),
        "Opening": lambda img: cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=iterations),
        "Closing": lambda img: cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=iterations),
        "Morphological gradient": lambda img: cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel, iterations=iterations),
        "Top-hat transformation": lambda img: cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel, iterations=iterations),
        "Black-hat transformation": lambda img: cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel, iterations=iterations),
    }

    if technique not in op_map:
        raise ValueError(f"Unknown morphology technique: {technique}")

    processed_bin = op_map[technique](binary_in)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Boundary & shape comparison image:
    # Cyan = original object boundary, Magenta = processed object boundary, White = overlapping boundary
    b_orig = _extract_boundary(binary_in) > 0
    b_proc = _extract_boundary(processed_bin) > 0

    comparison = np.zeros_like(rgb)
    # Faint fill of processed binary mask in slate blue
    comparison[processed_bin > 0] = [30, 45, 70]
    comparison[b_orig] = [0, 220, 255]      # Original boundary (Cyan)
    comparison[b_proc] = [255, 65, 165]     # Processed boundary (Magenta)
    comparison[b_orig & b_proc] = [255, 255, 255]  # Unchanged overlap (White)

    n_orig, _ = cv2.connectedComponents((binary_in > 0).astype(np.uint8))
    n_proc, _ = cv2.connectedComponents((processed_bin > 0).astype(np.uint8))
    area_orig = int(np.sum(binary_in > 0))
    area_proc = int(np.sum(processed_bin > 0))
    area_change_pct = round(((area_proc - area_orig) / max(area_orig, 1)) * 100.0, 2)

    metrics = {
        "structuring_element": f"{shape_name} ({ksize}×{ksize})",
        "iterations": iterations,
        "original_fg_pixels": area_orig,
        "processed_fg_pixels": area_proc,
        "area_change_pct": area_change_pct,
        "original_components": max(0, n_orig - 1),
        "processed_components": max(0, n_proc - 1),
        "original_boundary_pixels": int(np.sum(b_orig)),
        "processed_boundary_pixels": int(np.sum(b_proc)),
        "processing_time_ms": elapsed_ms,
    }

    note = (
        f"{technique} using {shape_name} structuring element ({ksize}×{ksize}, {iterations} iter). "
        f"Cyan = original boundary, Magenta = processed boundary, White = invariant boundary."
    )
    return ensure_rgb(binary_in), ensure_rgb(processed_bin), comparison, metrics, note
