"""Clean reusable UI components for ImageLab."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.image_io import ImageMetadata, ensure_rgb, image_to_bytes
from core.metrics import build_html_report, build_json_report, build_markdown_report
from modules.diff_explainer import compute_visual_diff_overlay, summarize_pixel_change
from ui.styles import render_takeaway


def record_history(
    module_name: str,
    technique_name: str,
    parameters: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    """Append an experiment run to session_state.history (deduplicating immediate identical runs)."""
    if "history" not in st.session_state:
        st.session_state.history = []

    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Module": module_name,
        "Technique": technique_name,
        "Parameters": ", ".join(f"{k}={v}" for k, v in parameters.items()) if parameters else "Default",
        "Time (ms)": metrics.get("processing_time_ms", "-"),
        "Key Metrics": ", ".join(
            f"{k}={v}"
            for k, v in list(metrics.items())[:4]
            if k != "processing_time_ms"
        ),
    }

    if st.session_state.history:
        last = st.session_state.history[-1]
        if (
            last["Module"] == entry["Module"]
            and last["Technique"] == entry["Technique"]
            and last["Parameters"] == entry["Parameters"]
        ):
            st.session_state.history[-1] = entry
            return

    st.session_state.history.append(entry)


def make_split_wipe_image(before_img: np.ndarray, after_img: np.ndarray, split_pct: int = 50) -> np.ndarray:
    """Compose a split-screen before/after image with a crisp divider line."""
    b = ensure_rgb(before_img)
    a = ensure_rgb(after_img)
    if b.shape != a.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)

    h, w = b.shape[:2]
    x_split = max(1, min(w - 1, int(round(w * (split_pct / 100.0)))))
    composite = a.copy()
    composite[:, :x_split] = b[:, :x_split]
    cv2.line(composite, (x_split, 0), (x_split, h - 1), (255, 255, 255), 2)
    cv2.putText(composite, "BEFORE", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(composite, "AFTER", (max(12, w - 85), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return composite


def render_clean_stage(
    category: str,
    technique: str,
    params: Dict[str, Any],
    metrics: Dict[str, Any],
    before_img: np.ndarray,
    after_img: np.ndarray,
    note: str,
    key_prefix: str,
    before_label: str = "Original",
    after_label: str = "Processed",
    extra_img: Optional[np.ndarray] = None,
    extra_label: Optional[str] = None,
    kpi_keys: Optional[list[tuple[str, str]]] = None,
    chart_fn: Optional[Callable[[], Any]] = None,
    extra_details_fn: Optional[Callable[[], None]] = None,
) -> None:
    """
    Unified, clutter-free stage for every operation:
      1) Large visual comparison (Side-by-Side | Split Slider | Pixel Diff | Optional Extra View)
      2) Plain-English takeaway + 4 key metrics
      3) Clean 1-row action bar (Download PNG + Use as Input)
      4) Collapsible Details drawer (Charts, All Metrics, Analytical Reports)
    """
    view_modes = ["Side-by-Side", "Split Slider", "Pixel Diff"]
    if extra_img is not None and extra_label:
        view_modes.append(extra_label)

    selected_view = st.radio(
        "View",
        view_modes,
        horizontal=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_view",
    )

    if selected_view == "Side-by-Side":
        c1, c2 = st.columns(2, gap="medium")
        c1.image(before_img, caption=before_label, width="stretch")
        c2.image(after_img, caption=after_label, width="stretch")

    elif selected_view == "Split Slider":
        split_pct = st.slider("Slide to compare (%)", 5, 95, 50, key=f"{key_prefix}_split")
        wipe = make_split_wipe_image(before_img, after_img, split_pct)
        st.image(wipe, caption=f"{before_label} ({split_pct}%)  |  {after_label} ({100 - split_pct}%)", width="stretch")

    elif selected_view == "Pixel Diff":
        heatmap, overlay = compute_visual_diff_overlay(before_img, after_img)
        d1, d2 = st.columns(2, gap="medium")
        d1.image(heatmap, caption="Difference Heatmap (Blue = Same, Red = Changed)", width="stretch")
        d2.image(overlay, caption="Changed Pixels Highlighted", width="stretch")

    elif extra_img is not None and selected_view == extra_label:
        c1, c2 = st.columns(2, gap="medium")
        c1.image(before_img, caption=before_label, width="stretch")
        c2.image(extra_img, caption=extra_label, width="stretch")

    # Plain-English takeaway
    info = summarize_pixel_change(category, technique, before_img, after_img)
    # Convert **bold** markdown to HTML <b> for clean box rendering
    summary_html = info["summary"]
    while "**" in summary_html:
        summary_html = summary_html.replace("**", "<b>", 1).replace("**", "</b>", 1)
    render_takeaway(summary_html, info["goal"], info["pixel_effect"])

    # Focused KPI strip (at most 4 clean metrics)
    if kpi_keys:
        cols = st.columns(len(kpi_keys))
        for col, (mkey, mlabel) in zip(cols, kpi_keys):
            val = metrics.get(mkey, "-")
            col.metric(mlabel, f"{val:,}" if isinstance(val, int) else str(val))

    # Clean action bar: Download Image + Chain + Technical Details expander
    safe_name = technique.lower().replace(" ", "_").replace("(", "").replace(")", "")
    png_bytes = image_to_bytes(after_img, ext="PNG")

    a1, a2, a3 = st.columns([1.2, 1.2, 2.2])
    with a1:
        st.download_button(
            "⬇ Download Result (PNG)",
            data=png_bytes,
            file_name=f"imagelab_{safe_name}.png",
            mime="image/png",
            width="stretch",
            key=f"{key_prefix}_dl_png",
        )
    with a2:
        if st.button("🔗 Apply to Working Image", width="stretch", key=f"{key_prefix}_apply"):
            st.session_state.working_image = after_img.copy()
            st.session_state.preprocessing_log.append(f"{category}: {technique}")
            st.toast(f"Updated working image with {technique}", icon="✅")
            st.rerun()
    with a3:
        st.caption(f"⏱ Processed in **{metrics.get('processing_time_ms', 0)} ms** • {note}")

    # Optional deeper analytics & multi-format reports hidden neatly until expanded
    with st.expander("📊 Histograms, Full Metrics & Analytical Reports", expanded=False):
        if chart_fn is not None:
            st.plotly_chart(chart_fn(), width="stretch")
        if extra_details_fn is not None:
            extra_details_fn()

        st.markdown("**All Quantitative Measurements**")
        m_df = pd.DataFrame([{"Metric": k.replace("_", " ").title(), "Value": str(v)} for k, v in metrics.items()])
        st.dataframe(m_df, width="stretch", hide_index=True)

        st.markdown("**Export Other Formats & Reports**")
        meta_dict = st.session_state.image_meta.to_dict()
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.download_button(
            "JPG",
            data=image_to_bytes(after_img, "JPG"),
            file_name=f"imagelab_{safe_name}.jpg",
            mime="image/jpeg",
            width="stretch",
            key=f"{key_prefix}_dl_jpg",
        )
        e2.download_button(
            "BMP",
            data=image_to_bytes(after_img, "BMP"),
            file_name=f"imagelab_{safe_name}.bmp",
            mime="image/bmp",
            width="stretch",
            key=f"{key_prefix}_dl_bmp",
        )
        e3.download_button(
            "HTML Report",
            data=build_html_report(category, technique, params, metrics, meta_dict, before_img, after_img, notes=note),
            file_name=f"imagelab_report_{safe_name}.html",
            mime="text/html",
            width="stretch",
            key=f"{key_prefix}_dl_html",
        )
        e4.download_button(
            "Markdown",
            data=build_markdown_report(category, technique, params, metrics, meta_dict, notes=note),
            file_name=f"imagelab_report_{safe_name}.md",
            mime="text/markdown",
            width="stretch",
            key=f"{key_prefix}_dl_md",
        )
        e5.download_button(
            "JSON",
            data=build_json_report(category, technique, params, metrics, meta_dict),
            file_name=f"imagelab_metrics_{safe_name}.json",
            mime="application/json",
            width="stretch",
            key=f"{key_prefix}_dl_json",
        )
