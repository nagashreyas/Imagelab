"""Pattern Classification: Shape Recognition, Feature-Space Pixel Classification & Template Matching."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pandas as pd

from core.image_io import ensure_gray, ensure_rgb


CLASSIFICATION_TECHNIQUES = [
    "Shape & object classifier",
    "Color-texture pixel classifier",
    "Template pattern matcher",
]


def _classify_shape_contour(cnt: np.ndarray) -> Tuple[str, float, float]:
    area = float(cv2.contourArea(cnt))
    perim = max(float(cv2.arcLength(cnt, True)), 1e-5)
    circularity = (4.0 * np.pi * area) / (perim ** 2)
    approx = cv2.approxPolyDP(cnt, 0.035 * perim, True)
    verts = len(approx)
    x, y, w, h = cv2.boundingRect(approx)
    aspect = w / max(float(h), 1.0)

    if verts == 3:
        label = "Triangle"
    elif verts == 4:
        label = "Square" if 0.85 <= aspect <= 1.15 else "Rectangle"
    elif 5 <= verts <= 7 and circularity < 0.78:
        label = "Polygon / Star"
    elif circularity >= 0.78 or verts > 7:
        label = "Circle / Ellipse"
    else:
        label = "Irregular Shape"
    return label, circularity, aspect


def apply_pattern_classification(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, Any], str]:
    """
    Apply a Pattern Classification method.

    Returns (annotated_output_rgb, classification_table_df, metrics_dict, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    t0 = time.perf_counter()

    if technique == "Shape & object classifier":
        min_area = int(params.get("min_area", 200))
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary > 0) > 0.65:
            binary = cv2.bitwise_not(binary)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotated = rgb.copy()
        rows = []
        color_map = {
            "Triangle": (245, 158, 11),
            "Square": (16, 185, 129),
            "Rectangle": (59, 130, 246),
            "Polygon / Star": (168, 85, 247),
            "Circle / Ellipse": (239, 68, 68),
            "Irregular Shape": (148, 163, 184),
        }

        idx = 0
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            idx += 1
            label, circ, aspect = _classify_shape_contour(cnt)
            col = color_map.get(label, (255, 255, 255))
            x, y, bw, bh = cv2.boundingRect(cnt)
            cv2.drawContours(annotated, [cnt], -1, col, 2)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), col, 2)
            cv2.putText(annotated, f"#{idx} {label}", (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2, cv2.LINE_AA)
            rows.append(
                {
                    "Object": f"#{idx}",
                    "Predicted Class": label,
                    "Area (px)": int(area),
                    "Circularity": round(circ, 3),
                    "Aspect Ratio": round(aspect, 2),
                }
            )

        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Object", "Predicted Class", "Area (px)", "Circularity", "Aspect Ratio"])
        class_counts = df["Predicted Class"].value_counts().to_dict() if not df.empty else {}
        metrics = {
            "classified_objects": len(rows),
            "unique_classes": len(class_counts),
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        note = f"Geometric rule + invariant feature classifier categorized {len(rows)} objects across {len(class_counts)} shape classes."
        return annotated, df, metrics, note

    elif technique == "Color-texture pixel classifier":
        n_classes = max(2, min(8, int(params.get("n_classes", 4))))
        # 5D feature vector per pixel: (L*, a*, b*, local_mean_texture, local_std_texture)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        g_f = gray.astype(np.float32)
        loc_mean = cv2.blur(g_f, (7, 7))
        loc_std = np.sqrt(np.maximum(cv2.blur(g_f ** 2, (7, 7)) - loc_mean ** 2, 0.0))

        feat = np.dstack([lab[:, :, 0], lab[:, :, 1], lab[:, :, 2], loc_mean * 0.5, loc_std * 2.0])
        h, w, d = feat.shape
        samples = feat.reshape((-1, d)).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 35, 0.2)
        _, labels_flat, centers = cv2.kmeans(samples, n_classes, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
        labels_2d = labels_flat.reshape((h, w))

        # Colorize predicted pixel classes cleanly
        palette = np.array(
            [
                [37, 99, 235],
                [16, 185, 129],
                [245, 158, 11],
                [239, 68, 68],
                [139, 92, 246],
                [6, 182, 212],
                [236, 72, 153],
                [100, 116, 139],
            ],
            dtype=np.uint8,
        )
        classified_map = palette[labels_2d % len(palette)]
        blended = cv2.addWeighted(rgb, 0.35, classified_map, 0.65, 0)

        rows = []
        total_px = float(h * w)
        for cid in range(n_classes):
            cnt = int(np.sum(labels_2d == cid))
            rows.append(
                {
                    "Class": f"Class {cid + 1}",
                    "Pixel Count": cnt,
                    "Coverage (%)": round((cnt / total_px) * 100.0, 2),
                    "Mean L*": round(float(centers[cid, 0]), 1),
                    "Mean Texture Std": round(float(centers[cid, 4] / 2.0), 2),
                }
            )
        df = pd.DataFrame(rows).sort_values("Pixel Count", ascending=False).reset_index(drop=True)
        metrics = {
            "classes": n_classes,
            "feature_dimensions": 5,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        note = f"Unsupervised 5D (CIELAB + Local Texture) feature-space classifier assigning pixels into {n_classes} classes."
        return blended, df, metrics, note

    elif technique == "Template pattern matcher":
        # Extract a template patch from user-selected center/offset and match via NCC
        h, w = gray.shape
        patch_pct = float(params.get("patch_pct", 0.22))
        pw = max(24, int(w * patch_pct))
        ph = max(24, int(h * patch_pct))
        cx = int(params.get("patch_x_pct", 0.5) * (w - pw))
        cy = int(params.get("patch_y_pct", 0.5) * (h - ph))
        cx = max(0, min(w - pw, cx))
        cy = max(0, min(h - ph, cy))

        template = gray[cy : cy + ph, cx : cx + pw]
        res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        annotated = rgb.copy()
        # Draw top match box in bright emerald
        mx, my = max_loc
        cv2.rectangle(annotated, (mx, my), (mx + pw, my + ph), (16, 185, 129), 3)
        cv2.putText(annotated, f"Match {max_val:.2f}", (mx, max(18, my - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)

        # Find secondary local peaks above 0.65
        thresh = float(params.get("match_threshold", 0.70))
        ys, xs = np.where(res >= thresh)
        match_pts = len(xs)

        df = pd.DataFrame(
            [
                {
                    "Template Size": f"{pw}×{ph}",
                    "Best Match Location": f"({mx}, {my})",
                    "Peak NCC Score": round(float(max_val), 4),
                    "High-Score Pixels (≥ thresh)": match_pts,
                }
            ]
        )
        metrics = {
            "peak_correlation": round(float(max_val), 4),
            "template_size": f"{pw}×{ph}",
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        note = f"Normalized Cross-Correlation (NCC) template pattern matcher locating target patch ({pw}×{ph}) with score {max_val:.3f}."
        return annotated, df, metrics, note

    else:
        raise ValueError(f"Unknown pattern classification technique: {technique}")
