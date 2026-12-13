"""Geometric Transformations: Translation, Rotation, Scaling, Shearing, Flipping, Perspective."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from core.image_io import ensure_rgb
from core.metrics import compute_quality_metrics


GEOMETRIC_TECHNIQUES = [
    "Rotation",
    "Translation",
    "Scaling & Interpolation",
    "Shearing",
    "Flipping",
    "Perspective warp",
]


def apply_geometric_transform(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]:
    """
    Apply a 2D geometric transformation to an image.

    Returns (transformed_rgb, transform_matrix_3x3, metrics_dict, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    h, w = rgb.shape[:2]
    interp_name = str(params.get("interpolation", "Bilinear"))
    interp_map = {
        "Nearest": cv2.INTER_NEAREST,
        "Bilinear": cv2.INTER_LINEAR,
        "Bicubic": cv2.INTER_CUBIC,
        "Lanczos": cv2.INTER_LANCZOS4,
    }
    flag = interp_map.get(interp_name, cv2.INTER_LINEAR)
    t0 = time.perf_counter()

    if technique == "Rotation":
        angle = float(params.get("angle", 25.0))
        scale = float(params.get("scale", 1.0))
        m23 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(rgb, m23, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 24, 36))
        mat3 = np.vstack([m23, [0.0, 0.0, 1.0]])
        note = f"Rotates coordinates by {angle:+.1f}° around center with scale {scale:.2f} ({interp_name} interpolation)."

    elif technique == "Translation":
        dx = float(params.get("dx", 45.0))
        dy = float(params.get("dy", 30.0))
        m23 = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        out = cv2.warpAffine(rgb, m23, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 24, 36))
        mat3 = np.vstack([m23, [0.0, 0.0, 1.0]])
        note = f"Shifts every pixel coordinate by (Δx={dx:+.0f}, Δy={dy:+.0f}) pixels."

    elif technique == "Scaling & Interpolation":
        sx = float(params.get("scale_x", 0.75))
        sy = float(params.get("scale_y", 0.75))
        nw = max(16, int(round(w * sx)))
        nh = max(16, int(round(h * sy)))
        out = cv2.resize(rgb, (nw, nh), interpolation=flag)
        mat3 = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        note = f"Resizes spatial grid by ({sx:.2f}×, {sy:.2f}×) to {nw}×{nh} px using {interp_name} interpolation."

    elif technique == "Shearing":
        shx = float(params.get("shear_x", 0.25))
        shy = float(params.get("shear_y", 0.0))
        # Center-compensated shear so image remains inside viewport
        tx = -shx * (h / 2.0)
        ty = -shy * (w / 2.0)
        m23 = np.float32([[1.0, shx, tx], [shy, 1.0, ty]])
        out = cv2.warpAffine(rgb, m23, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 24, 36))
        mat3 = np.vstack([m23, [0.0, 0.0, 1.0]])
        note = f"Slants image axes with affine shear factors (sh_x={shx:.2f}, sh_y={shy:.2f})."

    elif technique == "Flipping":
        flip_mode = str(params.get("flip_mode", "Horizontal (Mirror)"))
        code = 1 if "Horizontal" in flip_mode else (0 if "Vertical" in flip_mode else -1)
        out = cv2.flip(rgb, code)
        if code == 1:
            mat3 = np.array([[-1.0, 0.0, float(w - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        elif code == 0:
            mat3 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]], dtype=np.float32)
        else:
            mat3 = np.array([[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]], dtype=np.float32)
        note = f"Reflects pixel coordinates across axis ({flip_mode})."

    elif technique == "Perspective warp":
        tilt = float(params.get("perspective_tilt", 0.18))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dx = w * tilt
        dy = h * (tilt * 0.45)
        dst = np.float32([[dx, dy], [w - 1 - dx, dy], [w - 1, h - 1], [0, h - 1]])
        mat3 = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(rgb, mat3, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 24, 36))
        note = f"Projective homography warp simulating 3D camera tilt ({tilt:.2f}) via 3×3 perspective matrix."

    else:
        raise ValueError(f"Unknown geometric transformation: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    qual = compute_quality_metrics(rgb, out)
    metrics = {
        "output_dimensions": f"{out.shape[1]}×{out.shape[0]}",
        "interpolation": interp_name,
        "ssim_vs_original": qual["ssim"],
        "processing_time_ms": elapsed_ms,
    }
    return out, np.round(mat3, 4), metrics, note
