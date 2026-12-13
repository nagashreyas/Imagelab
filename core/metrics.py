"""Quantitative image quality metrics, statistical measures, and analytical report generators."""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from core.image_io import ensure_gray, ensure_rgb


def compute_brightness_contrast(image: np.ndarray) -> Dict[str, float]:
    """Compute brightness, RMS contrast, Michelson contrast, dynamic range, and Shannon entropy."""
    gray = ensure_gray(image).astype(np.float64)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    min_val = float(np.min(gray))
    max_val = float(np.max(gray))
    denom = max_val + min_val
    michelson = float((max_val - min_val) / denom) if denom > 1e-8 else 0.0

    # Shannon entropy of 256-bin histogram
    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(hist.sum(), 1.0)
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    return {
        "mean_brightness": round(mean_val, 3),
        "rms_contrast": round(std_val, 3),
        "michelson_contrast": round(michelson, 4),
        "min_intensity": round(min_val, 1),
        "max_intensity": round(max_val, 1),
        "dynamic_range": round(max_val - min_val, 1),
        "entropy_bits": round(entropy, 4),
    }


def compute_quality_metrics(reference: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute MSE, RMSE, PSNR, and SSIM between reference and target images."""
    ref_rgb = ensure_rgb(reference)
    tgt_rgb = ensure_rgb(target)
    if ref_rgb.shape != tgt_rgb.shape:
        tgt_rgb = cv2.resize(tgt_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    ref_f = ref_rgb.astype(np.float64)
    tgt_f = tgt_rgb.astype(np.float64)
    mse = float(np.mean((ref_f - tgt_f) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(ref_f - tgt_f)))

    if mse < 1e-10:
        psnr = 100.0
    else:
        psnr = float(peak_signal_noise_ratio(ref_rgb, tgt_rgb, data_range=255))

    min_dim = min(ref_rgb.shape[0], ref_rgb.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    win_size = max(3, win_size)
    ssim = float(
        structural_similarity(
            ref_rgb,
            tgt_rgb,
            channel_axis=-1,
            data_range=255,
            win_size=win_size,
        )
    )

    return {
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "psnr_db": round(psnr, 3),
        "ssim": round(ssim, 4),
    }


def compute_histogram_arrays(image: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute 256-bin histograms for grayscale and RGB channels."""
    rgb = ensure_rgb(image)
    gray = ensure_gray(image)
    return {
        "bins": np.arange(256),
        "Gray": cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel(),
        "Red": cv2.calcHist([rgb], [0], None, [256], [0, 256]).ravel(),
        "Green": cv2.calcHist([rgb], [1], None, [256], [0, 256]).ravel(),
        "Blue": cv2.calcHist([rgb], [2], None, [256], [0, 256]).ravel(),
    }


def _array_to_base64_png(image: np.ndarray, max_width: int = 480) -> str:
    img = np.clip(image, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    if pil_img.width > max_width:
        ratio = max_width / pil_img.width
        pil_img = pil_img.resize((max_width, max(1, int(pil_img.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_markdown_report(
    module_name: str,
    technique_name: str,
    parameters: Dict[str, Any],
    metrics: Dict[str, Any],
    image_meta: Dict[str, Any],
    notes: str = "",
    history_df: Optional[pd.DataFrame] = None,
) -> str:
    """Generate a structured Markdown analytical report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# ImageLab Analytical Report",
        f"**Generated:** {ts}",
        f"**Module:** {module_name}",
        f"**Technique:** {technique_name}",
        "",
        "## 1. Input Image Metadata",
        "| Property | Value |",
        "|---|---|",
    ]
    for k, v in image_meta.items():
        lines.append(f"| {k} | {v} |")

    lines.extend(["", "## 2. Algorithm Parameters", "| Parameter | Value |", "|---|---|"])
    if parameters:
        for k, v in parameters.items():
            lines.append(f"| {k} | {v} |")
    else:
        lines.append("| Default | No custom parameters |")

    lines.extend(["", "## 3. Quantitative Measurements", "| Metric | Value |", "|---|---|"])
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} |")

    if notes:
        lines.extend(["", "## 4. Technical Interpretation", notes])

    if history_df is not None and not history_df.empty:
        cols = [str(c) for c in history_df.columns]
        lines.extend(
            [
                "",
                "## 5. Session Comparative History",
                "| " + " | ".join(cols) + " |",
                "|" + "|".join(["---"] * len(cols)) + "|",
            ]
        )
        for _, row in history_df.iterrows():
            vals = [str(row[c]).replace("|", "\\|") for c in history_df.columns]
            lines.append("| " + " | ".join(vals) + " |")

    return "\n".join(lines)


def build_html_report(
    module_name: str,
    technique_name: str,
    parameters: Dict[str, Any],
    metrics: Dict[str, Any],
    image_meta: Dict[str, Any],
    original_image: np.ndarray,
    processed_image: np.ndarray,
    notes: str = "",
    comparison_df: Optional[pd.DataFrame] = None,
) -> str:
    """Generate a self-contained HTML analytical report with embedded visual comparison."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    orig_b64 = _array_to_base64_png(original_image)
    proc_b64 = _array_to_base64_png(processed_image)

    def dict_rows(d: Dict[str, Any]) -> str:
        return "".join(
            f"<tr><td>{html_lib.escape(str(k))}</td><td>{html_lib.escape(str(v))}</td></tr>"
            for k, v in d.items()
        )

    comp_section = ""
    if comparison_df is not None and not comparison_df.empty:
        comp_section = f"<h2>Algorithm Benchmark Comparison</h2>{comparison_df.to_html(index=False, classes='tbl')}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ImageLab Report - {html_lib.escape(technique_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px auto; max-width: 1080px; color: #1e293b; background: #f8fafc; }}
  .header {{ background: linear-gradient(135deg, #0f172a, #1d4ed8); color: #fff; padding: 24px 28px; border-radius: 12px; }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .meta {{ font-size: 13px; opacity: 0.9; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 22px 0; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 2px 6px rgba(15,23,42,0.05); }}
  .card img {{ width: 100%; border-radius: 6px; border: 1px solid #cbd5e1; }}
  h2 {{ font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; margin-top: 24px; }}
  table.tbl, table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #e2e8f0; font-size: 13px; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; border-radius: 6px; margin-top: 16px; }}
</style>
</head>
<body>
  <div class="header">
    <h1>ImageLab – Digital Image Processing Analytical Report</h1>
    <div class="meta">Module: <b>{html_lib.escape(module_name)}</b> &nbsp;|&nbsp; Technique: <b>{html_lib.escape(technique_name)}</b> &nbsp;|&nbsp; Generated: {ts}</div>
  </div>
  <div class="grid">
    <div class="card"><h3>Input / Reference Image</h3><img src="data:image/png;base64,{orig_b64}" alt="Original"></div>
    <div class="card"><h3>Processed Output Image</h3><img src="data:image/png;base64,{proc_b64}" alt="Processed"></div>
  </div>
  <div class="grid">
    <div class="card"><h2>Image Metadata</h2><table><tr><th>Property</th><th>Value</th></tr>{dict_rows(image_meta)}</table></div>
    <div class="card"><h2>Parameters</h2><table><tr><th>Parameter</th><th>Value</th></tr>{dict_rows(parameters or {"Mode": "Default"})}</table></div>
  </div>
  <div class="card">
    <h2>Quantitative Measurements</h2>
    <table><tr><th>Metric</th><th>Value</th></tr>{dict_rows(metrics)}</table>
    {"<div class='note'><b>Technical Notes:</b> " + html_lib.escape(notes) + "</div>" if notes else ""}
  </div>
  {f"<div class='card' style='margin-top:20px;'>{comp_section}</div>" if comp_section else ""}
</body>
</html>"""


def build_json_report(
    module_name: str,
    technique_name: str,
    parameters: Dict[str, Any],
    metrics: Dict[str, Any],
    image_meta: Dict[str, Any],
) -> str:
    payload = {
        "application": "ImageLab",
        "generated_at": datetime.now().isoformat(),
        "module": module_name,
        "technique": technique_name,
        "image_metadata": image_meta,
        "parameters": parameters,
        "metrics": metrics,
    }
    return json.dumps(payload, indent=2, default=str)
