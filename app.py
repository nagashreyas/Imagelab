"""
ImageLab – Digital Image Processing Workbench
"""

from __future__ import annotations

import time
import cv2
import numpy as np
import streamlit as st

from core.image_io import (
    ensure_gray,
    ensure_rgb,
    extract_metadata,
    get_sample_gallery_items,
    image_to_bytes,
    load_image_from_bytes,
)
from core.metrics import compute_brightness_contrast, compute_quality_metrics
from core.plotting import (
    plot_before_after_histograms,
    plot_grayscale_intensity_histogram,
    plot_single_image_channel_histograms,
)
from modules.color_processing import PSEUDO_COLORMAPS, separate_rgb_planes
from modules.diff_explainer import compute_visual_diff_overlay, generate_representation_comparison
from ui.canvas import render_interactive_before_after_slider, render_zoomable_image_panel
from ui.styles import (
    inject_studio_css,
    render_page_header,
    render_sidebar_brand,
)


st.set_page_config(
    page_title="ImageLab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_studio_css()


PROCESSING_OPTIONS = [
    ("Binary Image Processing", "Uses only black and white pixels (0 or 255)."),
    ("Grayscale Image Processing", "Uses different shades of gray (0–255 intensity levels)."),
    ("Color Image Processing (RGB)", "Uses multiple color channels (Red, Green, Blue)."),
    ("Multispectral Image Processing", "Uses multiple distinct wavelength bands (RGB + NIR)."),
    ("Hyperspectral Image Processing", "Uses many narrow continuous spectral bands."),
]

OPTION_NAMES = [p[0] for p in PROCESSING_OPTIONS]

NAV_ITEMS = [
    "Home",
    "Upload Image",
    *OPTION_NAMES,
    "Comparison",
]

UPLOAD_EXTENSIONS = ("jpg", "jpeg", "png", "bmp")

GUIDES = {
    "Binary Image Processing": {
        "definition": "Represents an image using only two intensity values: black (0) and white (255).",
        "purpose": "Separates foreground objects from the background for shape and area analysis.",
        "principle": "Compares each pixel intensity against a threshold T (manual or Otsu automatic).",
        "formula": "g(x,y) = 255 if f(x,y) >= T else 0",
        "application": "Document scanning (OCR), barcode reading, and industrial silhouette inspection.",
    },
    "Grayscale Image Processing": {
        "definition": "Represents an image using a single channel of gray shades from black (0) to white (255).",
        "purpose": "Simplifies intensity, contrast, and structural analysis without color complexity.",
        "principle": "Combines Red, Green, and Blue channels using luminance weights or equal averaging.",
        "formula": "Y = 0.299R + 0.587G + 0.114B",
        "application": "Medical X-ray imaging, edge detection, and security surveillance.",
    },
    "Color Image Processing (RGB)": {
        "definition": "Processes images composed of three additive primary color channels: Red, Green, and Blue.",
        "purpose": "Controls color balance, channel gain, and chromatic visual quality.",
        "principle": "Each pixel stores a 3-tuple (R, G, B) that can be scaled or inspected independently.",
        "formula": "C(x,y) = (r·R, g·G, b·B)",
        "application": "Digital photography, display calibration, and color object recognition.",
    },
    "Multispectral Image Processing": {
        "definition": "Processes images captured across multiple distinct wavelength bands (RGB + Near-Infrared).",
        "purpose": "Reveals material and vegetation reflectance invisible to standard human vision.",
        "principle": "Combines visible bands with a simulated Near-Infrared (NIR) band into a false-color composite.",
        "formula": "Composite = [NIR, Red, Green]",
        "application": "Satellite Earth observation, precision agriculture, and environmental monitoring.",
    },
    "Hyperspectral Image Processing": {
        "definition": "Analyzes images across dozens or hundreds of narrow, contiguous spectral bands.",
        "purpose": "Identifies unique spectral signatures of materials, crops, or minerals per pixel.",
        "principle": "Computes a narrow-band spectral reflectance index and maps it to a perceptual colormap.",
        "formula": "Index = (Band_NIR - Band_Red) / (Band_NIR + Band_Red)",
        "application": "Mineral exploration, food quality inspection, and medical tissue diagnostics.",
    },
}


@st.cache_data(show_spinner=False)
def _cached_samples() -> list[dict]:
    return get_sample_gallery_items()


def _init_state() -> None:
    samples = _cached_samples()
    default_item = next((s for s in samples if s["name"] == "Lena"), samples[0])

    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Home"
    if "original_image" not in st.session_state:
        img = default_item["image"]
        st.session_state.original_image = img.copy()
        st.session_state.processed_image = img.copy()
        st.session_state.image_meta = extract_metadata(img, format_name="PNG")
        st.session_state.source_name = default_item["name"]
        st.session_state.upload_token = f"sample::{default_item['name']}"
    if "last_option" not in st.session_state:
        st.session_state.last_option = None
    if "last_time_ms" not in st.session_state:
        st.session_state.last_time_ms = None
    if "is_reset_state" not in st.session_state:
        st.session_state.is_reset_state = False


def _load_new_image(arr: np.ndarray, meta, name: str, token: str) -> None:
    st.session_state.original_image = arr.copy()
    st.session_state.processed_image = arr.copy()
    st.session_state.image_meta = meta
    st.session_state.source_name = name
    st.session_state.upload_token = token
    st.session_state.last_option = None
    st.session_state.last_time_ms = None
    st.session_state.is_reset_state = False


def _render_sidebar() -> str:
    with st.sidebar:
        render_sidebar_brand()

        idx = NAV_ITEMS.index(st.session_state.nav_page) if st.session_state.nav_page in NAV_ITEMS else 0
        chosen = st.radio("Navigation", NAV_ITEMS, index=idx, label_visibility="collapsed")
        if chosen != st.session_state.nav_page:
            st.session_state.nav_page = chosen
            st.session_state.is_reset_state = False
            st.rerun()

        st.divider()
        if st.session_state.original_image is not None:
            meta = st.session_state.image_meta
            st.caption("ACTIVE IMAGE")
            st.markdown(f"**{st.session_state.source_name}**")
            st.caption(f"{meta.width} × {meta.height} px · {meta.color_mode}")
            if st.button("Reset Image", width="stretch", key="sb_reset"):
                st.session_state.processed_image = st.session_state.original_image.copy()
                st.session_state.last_option = None
                st.session_state.last_time_ms = None
                st.session_state.is_reset_state = True
                st.toast("Reset to original image.", icon="🔄")
                st.rerun()
    return st.session_state.nav_page


def _page_home() -> None:
    meta = st.session_state.image_meta
    render_page_header(
        "ImageLab",
        "Select an image representation mode from the workspace or upload a new image to begin.",
        badge_text=f"{st.session_state.source_name} · {meta.width}×{meta.height}",
    )

    col_left, col_right = st.columns([1.45, 1.0], gap="large")

    with col_left:
        st.markdown("##### Processing Modes")
        for name, desc in PROCESSING_OPTIONS:
            r_text, r_btn = st.columns([3.2, 1.0], vertical_alignment="center")
            with r_text:
                st.markdown(
                    f"""
                    <div class="mode-row">
                        <div class="mode-title">{name}</div>
                        <div class="mode-desc">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r_btn:
                if st.button("Open", key=f"home_opt_{name}", width="stretch"):
                    st.session_state.nav_page = name
                    st.session_state.is_reset_state = False
                    st.rerun()

    with col_right:
        st.markdown("##### Active Image")
        st.image(st.session_state.original_image, width="stretch")
        m1, m2, m3 = st.columns(3)
        m1.metric("Dimensions", f"{meta.width}×{meta.height}")
        m2.metric("Channels", str(meta.channels))
        m3.metric("Size", meta.file_size_human)

        st.write("")
        b1, b2 = st.columns(2)
        if b1.button("Upload Image", type="primary", width="stretch", key="home_up"):
            st.session_state.nav_page = "Upload Image"
            st.rerun()
        if b2.button("Comparison", width="stretch", key="home_cmp"):
            st.session_state.nav_page = "Comparison"
            st.rerun()


def _page_upload() -> None:
    meta = st.session_state.image_meta
    render_page_header(
        "Upload Image",
        "Load a local JPG, JPEG, PNG, or BMP file, or select a built-in reference image.",
        badge_text=f"{meta.width}×{meta.height} · {meta.format_name}",
    )

    col_up, col_smp = st.columns([1.45, 1.0], gap="large")
    with col_up:
        uploaded = st.file_uploader(
            "Image file (JPG, JPEG, PNG, BMP)",
            type=list(UPLOAD_EXTENSIONS),
            key="main_image_uploader",
        )
        if uploaded is not None:
            token = f"upload::{uploaded.name}::{uploaded.size}"
            if st.session_state.upload_token != token:
                try:
                    ext = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
                    if ext not in UPLOAD_EXTENSIONS:
                        raise ValueError("Unsupported format. Please upload JPG, JPEG, PNG, or BMP.")
                    arr, new_meta = load_image_from_bytes(uploaded.getvalue(), uploaded.name)
                    _load_new_image(arr, new_meta, uploaded.name, token)
                    st.toast(f"Loaded {uploaded.name}", icon="✅")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load image: {exc}")

    with col_smp:
        st.markdown("##### Reference Samples")
        samples = _cached_samples()
        sample_names = [s["name"] for s in samples[:8]]
        chosen_sample = st.selectbox("Sample image", sample_names)
        if st.button("Load Sample", width="stretch", key="up_load_sample"):
            item = next(s for s in samples if s["name"] == chosen_sample)
            new_meta = extract_metadata(item["image"], format_name="PNG")
            _load_new_image(item["image"], new_meta, item["name"], f"sample::{item['name']}")
            st.toast(f"Loaded '{item['name']}'", icon="✅")
            st.rerun()

    st.divider()
    orig = st.session_state.original_image
    meta = st.session_state.image_meta
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source", st.session_state.source_name[:22])
    c2.metric("Dimensions", f"{meta.width} × {meta.height} px")
    c3.metric("Channels", str(meta.channels), meta.color_mode)
    c4.metric("File Size", meta.file_size_human, meta.format_name)

    st.write("")
    render_zoomable_image_panel(orig, "ACTIVE IMAGE", "canvas-badge-proc", zoom_pct=100)


def _run_option(option_name: str, orig: np.ndarray, params: dict) -> tuple[np.ndarray, str, dict]:
    rgb = ensure_rgb(orig)
    gray = ensure_gray(rgb)

    if option_name == "Binary Image Processing":
        mode = params.get("bin_mode", "Otsu (Automatic)")
        invert = bool(params.get("invert", False))
        if mode == "Otsu (Automatic)":
            t_val, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            t_val = int(params.get("threshold", 127))
            _, bw = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
        if invert:
            bw = 255 - bw
        out = ensure_rgb(bw)
        fg_pct = round(float(np.mean(bw > 0) * 100.0), 2)
        note = f"Binary thresholding (T={int(t_val)}, invert={invert}): {fg_pct}% white pixels."
        metrics = {"Threshold": int(t_val), "White (%)": fg_pct, "Black (%)": round(100.0 - fg_pct, 2)}
        return out, note, metrics

    if option_name == "Grayscale Image Processing":
        weight_mode = params.get("gray_mode", "Standard Luminance (BT.601)")
        if weight_mode == "Equal Channel Average":
            g = np.mean(rgb.astype(np.float32), axis=2).astype(np.uint8)
        else:
            g = gray
        out = ensure_rgb(g)
        stats = compute_brightness_contrast(out)
        note = f"Converted to 8-bit grayscale using {weight_mode}."
        metrics = {"Channels": "1 (Grayscale)", "Mean Intensity": stats["mean_brightness"], "RMS Contrast": stats["rms_contrast"]}
        return out, note, metrics

    if option_name == "Color Image Processing (RGB)":
        r_gain = float(params.get("r_gain", 1.0))
        g_gain = float(params.get("g_gain", 1.0))
        b_gain = float(params.get("b_gain", 1.0))
        out = np.zeros_like(rgb)
        out[:, :, 0] = np.clip(rgb[:, :, 0] * r_gain, 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(rgb[:, :, 1] * g_gain, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(rgb[:, :, 2] * b_gain, 0, 255).astype(np.uint8)
        q = compute_quality_metrics(rgb, out)
        note = f"RGB channel scaling applied (R×{r_gain:.2f}, G×{g_gain:.2f}, B×{b_gain:.2f})."
        metrics = {"Channels": "3 (RGB)", "MSE": q["mse"], "PSNR (dB)": q["psnr_db"], "SSIM": q["ssim"]}
        return out, note, metrics

    if option_name == "Multispectral Image Processing":
        nir_weight = float(params.get("nir_weight", 1.0))
        view = params.get("ms_view", "False-Color Composite (NIR-R-G)")
        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)
        nir_sim = np.clip((0.55 * g + 0.45 * r - 0.15 * b) * nir_weight, 0, 255).astype(np.uint8)
        if view == "Simulated NIR Band Only":
            out = ensure_rgb(nir_sim)
        else:
            out = np.stack([nir_sim, rgb[:, :, 0], rgb[:, :, 1]], axis=-1)
        note = f"Simulated 4-band multispectral representation ({view})."
        metrics = {"Bands": "4 (RGB + NIR)", "Mean NIR": round(float(np.mean(nir_sim)), 2)}
        return out, note, metrics

    # Hyperspectral Image Processing
    cmap_name = params.get("cmap", "VIRIDIS")
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    nir_sim = np.clip(0.55 * g + 0.45 * r - 0.15 * b, 0, 255)
    idx = (nir_sim - r) / (nir_sim + r + 1.0)
    idx_u8 = np.clip(((idx + 1.0) / 2.0) * 255.0, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.applyColorMap(idx_u8, PSEUDO_COLORMAPS.get(cmap_name, cv2.COLORMAP_VIRIDIS)), cv2.COLOR_BGR2RGB)
    note = f"Narrow-band spectral reflectance index mapped with {cmap_name} colormap."
    metrics = {"Bands": "128 Narrow", "Colormap": cmap_name, "Mean Index": round(float(np.mean(idx)), 3)}
    return out, note, metrics


def _page_option(option_name: str) -> None:
    desc = next(d for n, d in PROCESSING_OPTIONS if n == option_name)
    render_page_header(option_name, desc, badge_text=st.session_state.source_name)

    orig = st.session_state.original_image
    left_col, right_col = st.columns([1.0, 2.1], gap="large")

    with left_col:
        st.markdown("##### Parameters")
        params: dict = {}
        if option_name == "Binary Image Processing":
            params["bin_mode"] = st.radio("Thresholding Mode", ["Otsu (Automatic)", "Manual Threshold"], horizontal=True)
            if params["bin_mode"] == "Manual Threshold":
                params["threshold"] = st.slider("Threshold Cutoff", 0, 255, 127)
            params["invert"] = st.checkbox("Invert Black & White", value=False)
        elif option_name == "Grayscale Image Processing":
            params["gray_mode"] = st.radio("Conversion Method", ["Standard Luminance (BT.601)", "Equal Channel Average"])
        elif option_name == "Color Image Processing (RGB)":
            params["r_gain"] = st.slider("Red Channel Gain", 0.0, 2.0, 1.0, step=0.05)
            params["g_gain"] = st.slider("Green Channel Gain", 0.0, 2.0, 1.0, step=0.05)
            params["b_gain"] = st.slider("Blue Channel Gain", 0.0, 2.0, 1.0, step=0.05)
        elif option_name == "Multispectral Image Processing":
            params["ms_view"] = st.radio("Band Output", ["False-Color Composite (NIR-R-G)", "Simulated NIR Band Only"])
            params["nir_weight"] = st.slider("NIR Band Gain", 0.5, 1.5, 1.0, step=0.05)
        elif option_name == "Hyperspectral Image Processing":
            params["cmap"] = st.selectbox("Spectral Colormap", list(PSEUDO_COLORMAPS.keys()))

        b_apply, b_reset = st.columns(2)
        apply_clicked = b_apply.button("Apply", type="primary", width="stretch", key=f"apply_{option_name}")
        reset_clicked = b_reset.button("Reset", width="stretch", key=f"reset_{option_name}")

        if reset_clicked:
            st.session_state.processed_image = orig.copy()
            st.session_state.last_option = None
            st.session_state.last_time_ms = None
            st.session_state.is_reset_state = True
            st.toast("Reset to original image.", icon="🔄")
            st.rerun()

        if apply_clicked:
            st.session_state.is_reset_state = False

        if not st.session_state.is_reset_state and (apply_clicked or st.session_state.last_option != option_name):
            t0 = time.perf_counter()
            out, note, metrics = _run_option(option_name, orig, params)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st.session_state.processed_image = out
            st.session_state.last_option = option_name
            st.session_state.last_time_ms = elapsed_ms
            st.session_state[f"note_{option_name}"] = note
            st.session_state[f"metrics_{option_name}"] = metrics
            if apply_clicked:
                st.toast(f"Applied {option_name}", icon="✅")

    with right_col:
        proc = st.session_state.processed_image
        proc_lbl = "RESET (ORIGINAL)" if st.session_state.is_reset_state else f"PROCESSED · {option_name.upper()}"
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            render_zoomable_image_panel(orig, "ORIGINAL", "canvas-badge-orig", zoom_pct=100)
        with p2:
            render_zoomable_image_panel(proc, proc_lbl, "canvas-badge-proc", zoom_pct=100)

        if option_name == "Color Image Processing (RGB)" and not st.session_state.is_reset_state:
            r_p, g_p, b_p = separate_rgb_planes(proc)
            with st.expander("Separated R, G, B Channels", expanded=False):
                c_r, c_g, c_b = st.columns(3, gap="small")
                c_r.image(r_p, caption="Red Channel", width="stretch")
                c_g.image(g_p, caption="Green Channel", width="stretch")
                c_b.image(b_p, caption="Blue Channel", width="stretch")

        dl1, dl2 = st.columns([1.0, 2.0])
        dl1.download_button(
            "Download PNG",
            data=image_to_bytes(proc, ext="PNG"),
            file_name=f"imagelab_{option_name.lower().replace(' ', '_')}.png",
            mime="image/png",
            width="stretch",
        )
        note = st.session_state.get(f"note_{option_name}", "")
        if note and not st.session_state.is_reset_state:
            dl2.markdown(f'<div class="insight-strip">{note}</div>', unsafe_allow_html=True)

        metrics = st.session_state.get(f"metrics_{option_name}", {})
        if metrics and not st.session_state.is_reset_state:
            m_cols = st.columns(len(metrics) + 1)
            m_cols[0].metric("Processing Time", f"{st.session_state.last_time_ms or 0:.2f} ms")
            for col, (k, v) in zip(m_cols[1:], metrics.items()):
                col.metric(k, str(v))

        guide = GUIDES[option_name]
        with st.expander(f"Technical Reference — {option_name}", expanded=False):
            st.markdown(
                f"""
                <div class="ref-list">
                    <div class="ref-item"><div class="ref-key">Definition</div><div class="ref-val">{guide['definition']}</div></div>
                    <div class="ref-item"><div class="ref-key">Purpose</div><div class="ref-val">{guide['purpose']}</div></div>
                    <div class="ref-item"><div class="ref-key">Principle</div><div class="ref-val">{guide['principle']}</div></div>
                    <div class="ref-item"><div class="ref-key">Formula</div><div class="ref-val"><span class="edu-formula">{guide['formula']}</span></div></div>
                    <div class="ref-item"><div class="ref-key">Application</div><div class="ref-val">{guide['application']}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _page_comparison() -> None:
    label = st.session_state.last_option or "Original"
    render_page_header(
        "Comparison & Histograms",
        "Inspect side-by-side outputs, interactive wipe slider, intensity histograms, and all 5 representations.",
        badge_text=f"{st.session_state.source_name} · {label}",
    )

    orig = st.session_state.original_image
    proc = st.session_state.processed_image

    t1, t2, t3, t4, t5 = st.tabs([
        "Side-by-Side",
        "Slider",
        "Histograms",
        "Difference",
        "All 5 Representations",
    ])

    with t1:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            render_zoomable_image_panel(orig, "ORIGINAL", "canvas-badge-orig", zoom_pct=100)
        with c2:
            render_zoomable_image_panel(proc, f"PROCESSED · {label.upper()}", "canvas-badge-proc", zoom_pct=100)

    with t2:
        render_interactive_before_after_slider(orig, proc, before_label="ORIGINAL", after_label=label.upper(), zoom_pct=100)

    with t3:
        st.plotly_chart(plot_before_after_histograms(orig, proc), width="stretch")
        st.plotly_chart(plot_grayscale_intensity_histogram(orig, proc), width="stretch")
        c_rgb1, c_rgb2 = st.columns(2, gap="medium")
        with c_rgb1:
            st.plotly_chart(plot_single_image_channel_histograms(orig, title="Original RGB Histograms"), width="stretch")
        with c_rgb2:
            st.plotly_chart(plot_single_image_channel_histograms(proc, title="Processed RGB Histograms"), width="stretch")

    with t4:
        heatmap, overlay = compute_visual_diff_overlay(orig, proc)
        d1, d2 = st.columns(2, gap="medium")
        with d1:
            render_zoomable_image_panel(heatmap, "ABSOLUTE DIFFERENCE HEATMAP", "canvas-badge-proc", zoom_pct=100)
        with d2:
            render_zoomable_image_panel(overlay, "CHANGED REGIONS OVERLAY", "canvas-badge-orig", zoom_pct=100)

    with t5:
        rep_items, rep_df = generate_representation_comparison(orig)
        r_cols = st.columns(len(rep_items), gap="small")
        for col, item in zip(r_cols, rep_items):
            with col:
                st.image(item["image"], caption=item["type"], width="stretch")
                st.caption(f"{item['bits_per_pixel']} · {item['description']}")
        st.table(rep_df)


def main() -> None:
    _init_state()
    page = _render_sidebar()

    try:
        if page == "Home":
            _page_home()
        elif page == "Upload Image":
            _page_upload()
        elif page in OPTION_NAMES:
            _page_option(page)
        elif page == "Comparison":
            _page_comparison()
    except Exception as exc:
        st.error(f"An unexpected error occurred: {exc}")


if __name__ == "__main__":
    main()
