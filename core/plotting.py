"""Interactive Plotly and Matplotlib visualization helpers for ImageLab."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_histogram_arrays


def plot_before_after_histograms(
    original: np.ndarray,
    processed: np.ndarray,
    mode: str = "RGB + Luminance",
    title: str = "Intensity Histogram Comparison",
) -> go.Figure:
    """Create an interactive Plotly comparison of before and after intensity histograms."""
    h_orig = compute_histogram_arrays(original)
    h_proc = compute_histogram_arrays(processed)
    bins = h_orig["bins"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Before (Input Image)", "After (Processed Image)"),
        horizontal_spacing=0.08,
    )

    if mode == "Luminance Only":
        fig.add_trace(
            go.Scatter(x=bins, y=h_orig["Gray"], name="Before Gray", fill="tozeroy", line=dict(color="#64748b", width=2)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=bins, y=h_proc["Gray"], name="After Gray", fill="tozeroy", line=dict(color="#2563eb", width=2)),
            row=1,
            col=2,
        )
    else:
        palette = [("Red", "#ef4444"), ("Green", "#22c55e"), ("Blue", "#3b82f6"), ("Gray", "#94a3b8")]
        for ch_name, color in palette:
            dash = "dot" if ch_name == "Gray" else "solid"
            fig.add_trace(
                go.Scatter(
                    x=bins,
                    y=h_orig[ch_name],
                    name=f"{ch_name} (Before)",
                    line=dict(color=color, width=1.8, dash=dash),
                    legendgroup=ch_name,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=bins,
                    y=h_proc[ch_name],
                    name=f"{ch_name} (After)",
                    line=dict(color=color, width=1.8, dash=dash),
                    legendgroup=ch_name,
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

    fig.update_layout(
        title=title,
        height=340,
        margin=dict(l=20, r=20, t=55, b=35),
        template="plotly_dark",
        paper_bgcolor="rgba(13,17,23,0)",
        plot_bgcolor="rgba(19,25,34,0.9)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Pixel Intensity (0–255)", range=[0, 255])
    fig.update_yaxes(title_text="Pixel Count", row=1, col=1)
    return fig


def plot_single_image_channel_histograms(
    image: np.ndarray,
    channel_names: Tuple[str, str, str] = ("Red", "Green", "Blue"),
    colors: Tuple[str, str, str] = ("#ef4444", "#22c55e", "#3b82f6"),
    title: str = "Channel Histogram Distribution",
) -> go.Figure:
    """Plot 3-channel histogram for any 3-channel image (RGB, HSV, HSL, LAB, YCrCb)."""
    rgb = ensure_rgb(image)
    bins = np.arange(256)
    fig = go.Figure()
    for idx, (name, col) in enumerate(zip(channel_names, colors)):
        hist = cv2.calcHist([rgb], [idx], None, [256], [0, 256]).ravel()
        fig.add_trace(go.Scatter(x=bins, y=hist, name=name, line=dict(color=col, width=2), fill="tozeroy", opacity=0.28))

    fig.update_layout(
        title=title,
        height=310,
        margin=dict(l=20, r=20, t=45, b=35),
        template="plotly_dark",
        paper_bgcolor="rgba(13,17,23,0)",
        plot_bgcolor="rgba(19,25,34,0.9)",
        hovermode="x unified",
        xaxis_title="Channel Value (0–255)",
        yaxis_title="Pixel Count",
    )
    return fig


def plot_grayscale_intensity_histogram(
    original: np.ndarray,
    processed: np.ndarray,
    title: str = "Grayscale Intensity Histogram (Original vs Processed)",
) -> go.Figure:
    """Compare actual grayscale luminance histograms (0–255) of original and processed images."""
    h_orig = compute_histogram_arrays(original)
    h_proc = compute_histogram_arrays(processed)
    bins = h_orig["bins"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bins,
            y=h_orig["Gray"],
            name="Original Grayscale",
            fill="tozeroy",
            line=dict(color="#94a3b8", width=2),
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bins,
            y=h_proc["Gray"],
            name="Processed Grayscale",
            fill="tozeroy",
            line=dict(color="#38bdf8", width=2.2),
            opacity=0.65,
        )
    )
    fig.update_layout(
        title=title,
        height=330,
        margin=dict(l=20, r=20, t=48, b=35),
        template="plotly_dark",
        paper_bgcolor="rgba(13,17,23,0)",
        plot_bgcolor="rgba(19,25,34,0.9)",
        hovermode="x unified",
        xaxis_title="Grayscale Intensity (0–255)",
        yaxis_title="Pixel Count",
        xaxis=dict(range=[0, 255]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def plot_pixel_intensity_distribution(
    original: np.ndarray,
    processed: np.ndarray,
    title: str = "Cumulative Pixel Intensity Distribution (CDF)",
) -> go.Figure:
    """Compute and plot actual normalized Cumulative Distribution Function (0–100%) of pixel intensities."""
    h_orig = compute_histogram_arrays(original)["Gray"].astype(np.float64)
    h_proc = compute_histogram_arrays(processed)["Gray"].astype(np.float64)
    cdf_orig = (np.cumsum(h_orig) / max(1.0, h_orig.sum())) * 100.0
    cdf_proc = (np.cumsum(h_proc) / max(1.0, h_proc.sum())) * 100.0
    bins = np.arange(256)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bins,
            y=cdf_orig,
            name="Original CDF (%)",
            line=dict(color="#94a3b8", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bins,
            y=cdf_proc,
            name="Processed CDF (%)",
            line=dict(color="#8b5cf6", width=2.5),
        )
    )
    fig.update_layout(
        title=title,
        height=330,
        margin=dict(l=20, r=20, t=48, b=35),
        template="plotly_dark",
        paper_bgcolor="rgba(13,17,23,0)",
        plot_bgcolor="rgba(19,25,34,0.9)",
        hovermode="x unified",
        xaxis_title="Pixel Intensity (0–255)",
        yaxis_title="Cumulative Pixels (%)",
        xaxis=dict(range=[0, 255]),
        yaxis=dict(range=[0, 102]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def plot_noise_comparison(clean: np.ndarray, noisy: np.ndarray, restored: np.ndarray) -> go.Figure:
    """Plot residual error distribution (Noisy - Clean vs Restored - Clean)."""
    c = ensure_gray(clean).astype(np.float32)
    n = ensure_gray(noisy).astype(np.float32)
    r = ensure_gray(restored).astype(np.float32)

    err_noisy = (n - c).ravel()
    err_restored = (r - c).ravel()

    # Subsample for snappy histogram rendering on large images
    if err_noisy.size > 80_000:
        step = err_noisy.size // 80_000
        err_noisy = err_noisy[::step]
        err_restored = err_restored[::step]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=err_noisy, name="Degraded Residual (Noisy - Clean)", marker_color="#ef4444", opacity=0.55, nbinsx=60)
    )
    fig.add_trace(
        go.Histogram(x=err_restored, name="Restored Residual (Restored - Clean)", marker_color="#10b981", opacity=0.65, nbinsx=60)
    )
    fig.update_layout(
        title="Residual Error Distribution Around Zero (Closer to 0 is Better)",
        barmode="overlay",
        height=320,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=48, b=35),
        xaxis_title="Intensity Residual (Δ)",
        yaxis_title="Frequency",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def plot_region_distribution(region_counts: Dict[str, int], title: str = "Detected Region Pixel Distribution") -> go.Figure:
    """Bar chart of pixel areas across segmented regions/clusters."""
    labels = list(region_counts.keys())
    values = list(region_counts.values())
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color="#3b82f6",
                text=[f"{v:,}" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=300,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=45, b=35),
        xaxis_title="Region / Cluster",
        yaxis_title="Pixel Area",
    )
    return fig


def plot_benchmark_comparison(df: pd.DataFrame, metric_cols: List[str], title: str = "Algorithm Benchmark") -> go.Figure:
    """Plot a multi-metric grouped bar comparison across algorithms."""
    if df.empty or not metric_cols:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=len(metric_cols),
        subplot_titles=metric_cols,
        horizontal_spacing=0.09,
    )
    palette = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444"]
    for i, col in enumerate(metric_cols):
        fig.add_trace(
            go.Bar(
                x=df["Algorithm"],
                y=df[col],
                name=col,
                marker_color=palette[i % len(palette)],
                text=[f"{v:.2f}" if isinstance(v, float) else str(v) for v in df[col]],
                textposition="auto",
                showlegend=False,
            ),
            row=1,
            col=i + 1,
        )
        fig.update_xaxes(tickangle=-30, row=1, col=i + 1)

    fig.update_layout(
        title=title,
        height=360,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=60, b=65),
    )
    return fig


def plot_matplotlib_frequency_spectrum(image: np.ndarray) -> plt.Figure:
    """Compute and render 2D FFT log-magnitude spectrum using Matplotlib."""
    gray = ensure_gray(image).astype(np.float32)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = 20 * np.log(np.abs(fshift) + 1.0)

    fig, ax = plt.subplots(figsize=(5, 3.8), dpi=120)
    im = ax.imshow(mag, cmap="inferno")
    ax.set_title("2D FFT Log-Magnitude Spectrum", fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_point_mapping_curve(lut: np.ndarray, technique: str) -> go.Figure:
    """Plot input intensity (r) vs transformed intensity (s) mapping curve."""
    r = np.arange(256)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r, y=r, name="Identity (y = x)", line=dict(color="#94a3b8", dash="dot", width=1.5)))
    fig.add_trace(go.Scatter(x=r, y=lut, name=technique, line=dict(color="#2563eb", width=2.6)))
    fig.update_layout(
        title=f"Intensity Transfer Curve ({technique})",
        height=290,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=42, b=35),
        xaxis_title="Input Intensity (r)",
        yaxis_title="Output Intensity (s)",
        xaxis=dict(range=[0, 255]),
        yaxis=dict(range=[0, 255]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
    )
    return fig
