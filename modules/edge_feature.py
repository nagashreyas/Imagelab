"""Feature Extraction: Edges, Corners, Keypoints, Shape Descriptors & GLCM Texture."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

from core.image_io import ensure_gray, ensure_rgb


EDGE_FEATURE_TECHNIQUES = [
    "Sobel operator",
    "Prewitt operator",
    "Roberts operator",
    "Canny edge detection",
    "Laplacian operator",
    "Point detection",
    "Line detection",
    "Harris corner detection",
    "ORB feature detection",
    "Shape & contour descriptors",
    "GLCM texture analysis",
]


def apply_edge_or_feature(
    image: np.ndarray,
    technique: str,
    params: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]:
    """
    Apply Edge Detection or Feature Extraction.

    Returns (primary_rgb, overlay_rgb, metrics_dict, technical_note).
    """
    params = params or {}
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    total_pixels = int(gray.size)
    t0 = time.perf_counter()

    if technique == "Sobel operator":
        ksize = int(params.get("ksize", 3))
        if ksize not in (1, 3, 5, 7):
            ksize = 3
        edge_thresh = int(params.get("edge_threshold", 50))
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag_u8 = np.clip((mag / max(mag.max(), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        edge_mask = mag_u8 >= edge_thresh
        edge_count = int(np.sum(edge_mask))
        primary = ensure_rgb(mag_u8)
        overlay = rgb.copy()
        overlay[edge_mask] = [0, 255, 180]
        metrics = {
            "edge_pixel_count": edge_count,
            "edge_density_pct": round((edge_count / total_pixels) * 100.0, 3),
            "mean_gradient_mag": round(float(np.mean(mag_u8)), 2),
            "feature_count": edge_count,
        }
        note = f"Sobel gradient magnitude √(Gx² + Gy²) with {ksize}×{ksize} kernel and threshold ≥{edge_thresh}."

    elif technique == "Prewitt operator":
        edge_thresh = int(params.get("edge_threshold", 50))
        kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), -1, kx)
        gy = cv2.filter2D(gray.astype(np.float32), -1, ky)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag_u8 = np.clip((mag / max(mag.max(), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        edge_mask = mag_u8 >= edge_thresh
        edge_count = int(np.sum(edge_mask))
        primary = ensure_rgb(mag_u8)
        overlay = rgb.copy()
        overlay[edge_mask] = [56, 189, 248]
        metrics = {
            "edge_pixel_count": edge_count,
            "edge_density_pct": round((edge_count / total_pixels) * 100.0, 3),
            "mean_gradient_mag": round(float(np.mean(mag_u8)), 2),
            "feature_count": edge_count,
        }
        note = f"Prewitt 3×3 gradient operator with threshold ≥{edge_thresh}."

    elif technique == "Roberts operator":
        edge_thresh = int(params.get("edge_threshold", 35))
        kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        gx = cv2.filter2D(gray.astype(np.float32), -1, kx)
        gy = cv2.filter2D(gray.astype(np.float32), -1, ky)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag_u8 = np.clip((mag / max(mag.max(), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        edge_mask = mag_u8 >= edge_thresh
        edge_count = int(np.sum(edge_mask))
        primary = ensure_rgb(mag_u8)
        overlay = rgb.copy()
        overlay[edge_mask] = [16, 185, 129]
        metrics = {
            "edge_pixel_count": edge_count,
            "edge_density_pct": round((edge_count / total_pixels) * 100.0, 3),
            "mean_gradient_mag": round(float(np.mean(mag_u8)), 2),
            "feature_count": edge_count,
        }
        note = f"Roberts cross 2×2 diagonal gradient operator with threshold ≥{edge_thresh}."

    elif technique == "Canny edge detection":
        t1 = int(params.get("threshold1", 60))
        t2 = int(params.get("threshold2", 150))
        if t2 <= t1:
            t2 = min(255, t1 + 20)
        l2 = bool(params.get("l2_gradient", True))
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred, threshold1=t1, threshold2=t2, L2gradient=l2)
        edge_count = int(np.sum(edges > 0))
        primary = ensure_rgb(edges)
        overlay = rgb.copy()
        overlay[edges > 0] = [255, 80, 120]
        metrics = {
            "edge_pixel_count": edge_count,
            "edge_density_pct": round((edge_count / total_pixels) * 100.0, 3),
            "low_threshold": t1,
            "high_threshold": t2,
            "feature_count": edge_count,
        }
        note = f"Multi-stage Canny edge detector (Gaussian smoothing, NMS, hysteresis T1={t1}, T2={t2})."

    elif technique == "Laplacian operator":
        ksize = int(params.get("ksize", 3))
        if ksize not in (1, 3, 5, 7):
            ksize = 3
        edge_thresh = int(params.get("edge_threshold", 40))
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        lap = cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize)
        abs_lap = np.abs(lap)
        lap_u8 = np.clip((abs_lap / max(abs_lap.max(), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        edge_mask = lap_u8 >= edge_thresh
        edge_count = int(np.sum(edge_mask))
        primary = ensure_rgb(lap_u8)
        overlay = rgb.copy()
        overlay[edge_mask] = [250, 204, 21]
        metrics = {
            "edge_pixel_count": edge_count,
            "edge_density_pct": round((edge_count / total_pixels) * 100.0, 3),
            "laplacian_variance": round(float(np.var(lap)), 2),
            "feature_count": edge_count,
        }
        note = f"Second-order isotropic Laplacian (ksize={ksize}) detecting zero-crossings & rapid curvature."

    elif technique == "Harris corner detection":
        block_size = int(params.get("block_size", 2))
        ksize = int(params.get("ksize", 3))
        if ksize not in (3, 5, 7):
            ksize = 3
        harris_k = float(params.get("harris_k", 0.04))
        resp_ratio = float(params.get("response_ratio", 0.01))
        dst = cv2.cornerHarris(np.float32(gray), blockSize=block_size, ksize=ksize, k=harris_k)
        dst_dil = cv2.dilate(dst, None)
        thresh_val = resp_ratio * dst.max() if dst.max() > 0 else 1.0
        corner_mask = dst > thresh_val
        n_corners, _, _, centroids = cv2.connectedComponentsWithStats(corner_mask.astype(np.uint8))
        corner_count = max(0, n_corners - 1)

        resp_norm = np.clip(((dst_dil - dst_dil.min()) / max(dst_dil.max() - dst_dil.min(), 1e-6)) * 255, 0, 255).astype(np.uint8)
        primary = cv2.cvtColor(cv2.applyColorMap(resp_norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        overlay = rgb.copy()
        for cx, cy in centroids[1:]:
            cv2.circle(overlay, (int(round(cx)), int(round(cy))), 4, (255, 40, 60), -1)
            cv2.circle(overlay, (int(round(cx)), int(round(cy))), 6, (255, 255, 255), 1)
        metrics = {
            "detected_corners": corner_count,
            "corner_pixels": int(np.sum(corner_mask)),
            "edge_pixel_count": corner_count,
            "feature_count": corner_count,
        }
        note = f"Harris corner response (block={block_size}, k={harris_k:.3f}) located {corner_count} distinct corners."

    elif technique == "ORB feature detection":
        n_features = int(params.get("n_features", 350))
        scale_factor = float(params.get("scale_factor", 1.2))
        orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=scale_factor)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        kp_count = len(keypoints)
        overlay_bgr = cv2.drawKeypoints(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            keypoints,
            None,
            color=(0, 230, 120),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        kp_map_bgr = cv2.drawKeypoints(
            np.full_like(rgb, 18),
            keypoints,
            None,
            color=(56, 189, 248),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        primary = cv2.cvtColor(kp_map_bgr, cv2.COLOR_BGR2RGB)
        mean_resp = round(float(np.mean([kp.response for kp in keypoints])), 5) if kp_count else 0.0
        metrics = {
            "detected_keypoints": kp_count,
            "descriptor_shape": str(descriptors.shape) if descriptors is not None else "None",
            "mean_keypoint_response": mean_resp,
            "edge_pixel_count": kp_count,
            "feature_count": kp_count,
        }
        note = f"ORB (Oriented FAST & Rotated BRIEF) extracted {kp_count} scale/rotation-invariant keypoints."

    elif technique == "Shape & contour descriptors":
        min_area = int(params.get("min_area", 120))
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary > 0) > 0.65:
            binary = cv2.bitwise_not(binary)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= min_area]
        overlay = rgb.copy()
        primary = np.full_like(rgb, 16)
        areas, circs = [], []
        for idx, cnt in enumerate(valid, start=1):
            area = float(cv2.contourArea(cnt))
            perim = max(float(cv2.arcLength(cnt, True)), 1e-5)
            circ = (4.0 * np.pi * area) / (perim ** 2)
            x, y, bw, bh = cv2.boundingRect(cnt)
            areas.append(area)
            circs.append(circ)
            cv2.drawContours(overlay, [cnt], -1, (34, 197, 94), 2)
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (59, 130, 246), 1)
            cv2.putText(overlay, f"#{idx}", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.drawContours(primary, [cnt], -1, (56, 189, 248), -1)

        metrics = {
            "detected_shapes": len(valid),
            "mean_area_px": round(float(np.mean(areas)), 1) if areas else 0.0,
            "mean_circularity": round(float(np.mean(circs)), 3) if circs else 0.0,
            "edge_pixel_count": len(valid),
            "feature_count": len(valid),
        }
        note = f"Extracted {len(valid)} external contours (area ≥ {min_area} px) with bounding boxes and circularity."

    elif technique == "GLCM texture analysis":
        dist = int(params.get("glcm_distance", 2))
        levels = 32
        quantized = np.clip((gray.astype(np.float32) / 256.0) * levels, 0, levels - 1).astype(np.uint8)
        glcm = graycomatrix(quantized, distances=[dist], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True, normed=True)

        contrast = float(np.mean(graycoprops(glcm, "contrast")))
        homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
        energy = float(np.mean(graycoprops(glcm, "energy")))
        correlation = float(np.mean(graycoprops(glcm, "correlation")))

        # Render GLCM co-occurrence matrix averaged across angles as heatmap
        glcm_mean = np.mean(glcm[:, :, 0, :], axis=-1)
        glcm_log = np.log1p(glcm_mean * 1000.0)
        glcm_u8 = np.clip((glcm_log / max(float(glcm_log.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        glcm_big = cv2.resize(glcm_u8, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        primary = cv2.cvtColor(cv2.applyColorMap(glcm_big, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

        # Local texture variance map for overlay
        local_mean = cv2.blur(gray.astype(np.float32), (9, 9))
        local_sq = cv2.blur(gray.astype(np.float32) ** 2, (9, 9))
        local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))
        std_u8 = np.clip((local_std / max(float(local_std.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        overlay = cv2.cvtColor(cv2.applyColorMap(std_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        metrics = {
            "glcm_contrast": round(contrast, 3),
            "glcm_homogeneity": round(homogeneity, 4),
            "glcm_energy": round(energy, 4),
            "glcm_correlation": round(correlation, 4),
            "edge_pixel_count": int(round(contrast * 100)),
            "feature_count": int(round(contrast * 100)),
        }
        note = f"Gray-Level Co-occurrence Matrix (d={dist} px, 4 orientations) measuring Contrast, Homogeneity, Energy & Correlation."

    elif technique == "Point detection":
        thresh = int(params.get("point_threshold", 90))
        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32)
        resp = np.abs(cv2.filter2D(gray.astype(np.float32), -1, kernel))
        resp_u8 = np.clip((resp / max(float(resp.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        mask = resp_u8 >= thresh
        cnt = int(np.sum(mask))
        primary = ensure_rgb(np.where(mask, 255, 0).astype(np.uint8))
        overlay = rgb.copy()
        overlay[mask] = [255, 59, 48]
        metrics = {
            "edge_pixel_count": cnt,
            "edge_density_pct": round((cnt / total_pixels) * 100.0, 2),
            "threshold": thresh,
            "feature_count": cnt,
        }
        note = f"3×3 Laplacian point-detection mask (|R| ≥ {thresh}) isolating sharp isolated intensity points."

    elif technique == "Line detection":
        direction = str(params.get("line_direction", "All Directions"))
        thresh = int(params.get("line_threshold", 70))
        kernels = {
            "Horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float32),
            "Vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float32),
            "+45° Diagonal": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float32),
            "-45° Diagonal": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float32),
        }
        gf = gray.astype(np.float32)
        if direction == "All Directions":
            resps = [np.abs(cv2.filter2D(gf, -1, k)) for k in kernels.values()]
            resp = np.maximum.reduce(resps)
        else:
            resp = np.abs(cv2.filter2D(gf, -1, kernels.get(direction, kernels["Horizontal"])))
        resp_u8 = np.clip((resp / max(float(resp.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        mask = resp_u8 >= thresh
        cnt = int(np.sum(mask))
        primary = ensure_rgb(np.where(mask, 255, 0).astype(np.uint8))
        overlay = rgb.copy()
        overlay[mask] = [56, 189, 248]
        metrics = {
            "edge_pixel_count": cnt,
            "edge_density_pct": round((cnt / total_pixels) * 100.0, 2),
            "direction": direction,
            "feature_count": cnt,
        }
        note = f"3×3 directional line-detection mask ({direction}, threshold={thresh}) highlighting linear structures."

    else:
        raise ValueError(f"Unknown edge/feature technique: {technique}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics["processing_time_ms"] = elapsed_ms
    return primary, overlay, metrics, note
