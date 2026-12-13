"""Educational visual & quantitative difference analyzer across DIP categories and representations."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from core.image_io import ensure_gray, ensure_rgb
from core.metrics import compute_brightness_contrast, compute_quality_metrics
from modules.color_processing import apply_color_processing
from modules.edge_feature import apply_edge_or_feature
from modules.enhancement import apply_enhancement
from modules.filtering import apply_filter
from modules.morphology import apply_morphology
from modules.restoration import apply_restoration, simulate_degradation
from modules.segmentation import apply_segmentation


CATEGORY_GUIDE: Dict[str, Dict[str, str]] = {
    "Point Operations": {
        "goal": "Transform individual pixel intensities independently",
        "pixel_effect": "Applies pixel-by-pixel intensity mapping (negative, log, gamma, slicing, bit-planes).",
        "output_type": "Intensity-Remapped Image",
        "use_case": "Shadow recovery, contrast enhancement, watermark/bit-plane inspection",
    },
    "Image Enhancement": {
        "goal": "Improve visual appearance & contrast for human viewing",
        "pixel_effect": "Remaps pixel intensity values (brightness, contrast, gamma, histogram) without removing content.",
        "output_type": "Enhanced Grayscale / Color Image",
        "use_case": "Underexposed photos, medical X-rays, low-contrast satellite views",
    },
    "Image Restoration": {
        "goal": "Recover original clean image from known degradation",
        "pixel_effect": "Reverses noise or blur mathematically using noise/PSF models to maximize PSNR & SSIM.",
        "output_type": "Denoised / Deblurred Image",
        "use_case": "Sensor noise removal, motion-blurred plates, old photo recovery",
    },
    "Image Segmentation": {
        "goal": "Partition image into meaningful objects or regions",
        "pixel_effect": "Groups pixels by intensity, color, or texture into discrete masks, clusters, or labeled basins.",
        "output_type": "Binary Mask / Region Label Map",
        "use_case": "Foreground extraction, industrial inspection, cell counting",
    },
    "Edge & Feature Extraction": {
        "goal": "Extract structural boundaries, corners, shapes & texture features",
        "pixel_effect": "Suppresses flat regions and highlights gradients, corners, keypoints, and texture descriptors.",
        "output_type": "Edge Map / Keypoints / Feature Table",
        "use_case": "Object matching, robotics navigation, shape & texture inspection",
    },
    "Image Filtering": {
        "goal": "Modify local neighborhoods using linear or non-linear kernels",
        "pixel_effect": "Convolves pixel neighborhoods (or rank orders) to smooth, blur, sharpen, or detect edges.",
        "output_type": "Filtered Image + Residual Map",
        "use_case": "Noise smoothing, anti-aliasing, detail sharpening, custom kernel testing",
    },
    "Frequency Domain Processing": {
        "goal": "Analyze and filter spatial frequencies, pyramids & wavelets",
        "pixel_effect": "Transforms spatial pixels into frequency spectrum (FFT) or multi-scale wavelet/pyramid bands.",
        "output_type": "Spectrum / Subbands / Filtered Reconstruction",
        "use_case": "Periodic noise removal, multi-scale compression, frequency filtering",
    },
    "Geometric Transformations": {
        "goal": "Reshape spatial coordinates and image geometry",
        "pixel_effect": "Warps pixel positions via affine/perspective matrices and interpolates resampled intensities.",
        "output_type": "Geometrically Transformed Image",
        "use_case": "Camera calibration, skew correction, perspective rectification, augmentation",
    },
    "Morphological Processing": {
        "goal": "Analyze and reshape object geometry & boundaries",
        "pixel_effect": "Slides a structuring element over binary shapes to shrink, expand, fill holes, or extract outlines.",
        "output_type": "Refined Binary Shape / Boundary",
        "use_case": "Removing specks, separating touching objects, OCR cleanup",
    },
    "Color Image Processing": {
        "goal": "Manipulate chromatic & perceptual color spaces",
        "pixel_effect": "Separates luminance from hue/saturation (HSV/LAB/YCrCb) or applies false-color/color transforms.",
        "output_type": "Color-Transformed / Split Channels",
        "use_case": "Color grading, thermal pseudocoloring, color-based tracking",
    },
    "Pattern Classification": {
        "goal": "Assign pixels, regions, or shapes to distinct semantic classes",
        "pixel_effect": "Extracts feature vectors (color, texture, geometry) and classifies objects/pixels into labeled classes.",
        "output_type": "Classified Overlay & Class Distribution",
        "use_case": "Automated sorting, defect detection, shape & pattern recognition",
    },
}


def compute_visual_diff_overlay(before_img: np.ndarray, after_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create two intuitive difference visuals:
    1) Amplified heatmap of pixel change magnitude
    2) Structural overlay highlighting changed pixels in bright cyan/amber over dimmed original
    """
    b = ensure_rgb(before_img)
    a = ensure_rgb(after_img)
    if b.shape != a.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)

    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    mag = np.mean(diff, axis=-1)
    max_m = max(float(np.percentile(mag, 99.5)), 1.0)
    norm_u8 = np.clip((mag / max_m) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.cvtColor(cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

    # Overlay: dim original + tint changed areas
    overlay = (b.astype(np.float32) * 0.45).astype(np.uint8)
    changed = mag > 12.0
    overlay[changed] = np.clip(
        0.35 * overlay[changed].astype(np.float32) + 0.65 * heatmap[changed].astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    return heatmap, overlay


def summarize_pixel_change(
    category: str,
    technique: str,
    before_img: np.ndarray,
    after_img: np.ndarray,
) -> Dict[str, str]:
    """Generate a plain-English explanation of what changed between before_img and after_img."""
    b_stats = compute_brightness_contrast(before_img)
    a_stats = compute_brightness_contrast(after_img)
    qual = compute_quality_metrics(before_img, after_img)

    b_delta = a_stats["mean_brightness"] - b_stats["mean_brightness"]
    c_delta = a_stats["rms_contrast"] - b_stats["rms_contrast"]
    e_delta = a_stats["entropy_bits"] - b_stats["entropy_bits"]

    bright_txt = (
        f"brighter by {b_delta:+.1f}" if b_delta > 2 else (f"darker by {b_delta:+.1f}" if b_delta < -2 else "nearly unchanged in brightness")
    )
    contrast_txt = (
        f"higher contrast ({c_delta:+.1f} RMS)" if c_delta > 2 else (f"softer contrast ({c_delta:+.1f} RMS)" if c_delta < -2 else "similar contrast")
    )
    struct_pct = round(max(0.0, min(100.0, qual["ssim"] * 100.0)), 1)

    summary = (
        f"**{technique}** made the image **{bright_txt}** with **{contrast_txt}**, "
        f"retaining **{struct_pct}%** structural similarity (SSIM = {qual['ssim']:.3f}) "
        f"and shifting information entropy by **{e_delta:+.2f} bits**."
    )

    guide = CATEGORY_GUIDE.get(category, {})
    return {
        "summary": summary,
        "goal": guide.get("goal", ""),
        "pixel_effect": guide.get("pixel_effect", ""),
        "output_type": guide.get("output_type", ""),
        "use_case": guide.get("use_case", ""),
    }


def generate_all_types_showcase(image: np.ndarray) -> Tuple[List[Dict[str, object]], pd.DataFrame]:
    """
    Process the same input image across all 7 DIP processing types so users can
    immediately see the visual & conceptual difference between each processing type.
    """
    rgb = ensure_rgb(image)
    entries: List[Dict[str, object]] = []

    enh_out, _, _ = apply_enhancement(rgb, "Adaptive histogram equalization (CLAHE)")
    deg_img, _, psf = simulate_degradation(rgb, "Gaussian noise", {"noise_sigma": 20.0})
    res_out, _, _ = apply_restoration(rgb, deg_img, "Non-local means denoising", psf=psf)
    seg_out, seg_map, _, _, _ = apply_segmentation(rgb, "K-means clustering", {"k_clusters": 4})
    edge_out, edge_overlay, _, _ = apply_edge_or_feature(rgb, "Canny edge detection")
    flt_out, _, _, _ = apply_filter(rgb, "Gaussian filter", {"ksize": 7, "sigma": 2.0})
    _, morph_out, _, _, _ = apply_morphology(rgb, "Morphological gradient", {"ksize": 5})
    col_out, _, _, _, _, _ = apply_color_processing(rgb, "Pseudocolor image processing", {"colormap": "TURBO"})

    showcase_items = [
        ("Image Enhancement", "CLAHE Contrast Boost", enh_out),
        ("Image Restoration", "Non-Local Means Denoising", res_out),
        ("Image Segmentation", "K-Means Regions (K=4)", seg_map),
        ("Edge & Feature Extraction", "Canny Edge Overlay", edge_overlay),
        ("Image Filtering", "Gaussian Smoothing (7×7)", flt_out),
        ("Morphological Processing", "Morphological Gradient", morph_out),
        ("Color Image Processing", "Pseudocolor (TURBO)", col_out),
    ]

    rows = []
    for cat, method, out_img in showcase_items:
        q = compute_quality_metrics(rgb, out_img)
        st_b = compute_brightness_contrast(out_img)
        guide = CATEGORY_GUIDE[cat]
        entries.append(
            {
                "category": cat,
                "method": method,
                "image": out_img,
                "goal": guide["goal"],
                "pixel_effect": guide["pixel_effect"],
                "output_type": guide["output_type"],
                "ssim": q["ssim"],
                "entropy": st_b["entropy_bits"],
            }
        )
        rows.append(
            {
                "Processing Type": cat,
                "Example Technique": method,
                "What It Changes": guide["pixel_effect"],
                "Output Form": guide["output_type"],
                "Best Use Case": guide["use_case"],
                "SSIM vs Input": q["ssim"],
                "Entropy (bits)": st_b["entropy_bits"],
            }
        )

    return entries, pd.DataFrame(rows)


def generate_representation_comparison(image: np.ndarray) -> Tuple[List[Dict[str, object]], pd.DataFrame]:
    """
    Demonstrate classification based on image representation:
    Binary, Grayscale, Color (RGB), Multispectral (4 simulated spectral bands),
    and Hyperspectral (narrow-band spectral signature visualization).
    """
    rgb = ensure_rgb(image)
    gray = ensure_gray(rgb)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_rgb = ensure_rgb(binary)
    gray_rgb = ensure_rgb(gray)

    # Simulated Multispectral False-Color Composite (e.g., Synthetic NIR = 0.6*G + 0.4*(255-B), R, G)
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    nir_sim = np.clip(0.55 * g + 0.45 * r - 0.15 * b, 0, 255).astype(np.uint8)
    multispectral_fcc = np.stack([nir_sim, rgb[:, :, 0], rgb[:, :, 1]], axis=-1)

    # Simulated Hyperspectral Narrow-Band Slice (Heat-weighted narrow band index)
    ndvi_like = ((nir_sim.astype(np.float32) - r) / (nir_sim.astype(np.float32) + r + 1.0))
    hyper_u8 = np.clip(((ndvi_like + 1.0) / 2.0) * 255.0, 0, 255).astype(np.uint8)
    hyperspectral_vis = cv2.cvtColor(cv2.applyColorMap(hyper_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

    h, w = gray.shape
    px = h * w
    items = [
        {
            "type": "Binary Image",
            "bits_per_pixel": "1 bit (0 or 255)",
            "channels": 1,
            "raw_memory_kb": round(px / (8 * 1024), 1),
            "description": "Only pure black & white pixels. Ideal for shape geometry, OCR, and morphology.",
            "image": binary_rgb,
        },
        {
            "type": "Grayscale Image",
            "bits_per_pixel": "8 bits (0–255 shades)",
            "channels": 1,
            "raw_memory_kb": round(px / 1024, 1),
            "description": "Single intensity channel capturing luminance, edges, and textures without hue.",
            "image": gray_rgb,
        },
        {
            "type": "Color Image (RGB)",
            "bits_per_pixel": "24 bits (3 × 8-bit)",
            "channels": 3,
            "raw_memory_kb": round((px * 3) / 1024, 1),
            "description": "Three primary color channels (Red, Green, Blue) encoding human-visible chromaticity.",
            "image": rgb,
        },
        {
            "type": "Multispectral (4-Band Sim.)",
            "bits_per_pixel": "32 bits (R, G, B + NIR)",
            "channels": 4,
            "raw_memory_kb": round((px * 4) / 1024, 1),
            "description": "Multiple distinct wavelength bands (false-color NIR composite reveals reflectance differences).",
            "image": multispectral_fcc,
        },
        {
            "type": "Hyperspectral (Narrow-Band Sim.)",
            "bits_per_pixel": "100+ narrow spectral bands",
            "channels": 128,
            "raw_memory_kb": round((px * 128) / 1024, 1),
            "description": "Captures continuous narrow spectral signatures per pixel (visualized via spectral band index).",
            "image": hyperspectral_vis,
        },
    ]

    df = pd.DataFrame(
        [
            {
                "Representation Type": it["type"],
                "Channels": it["channels"],
                "Bit Depth / Bands": it["bits_per_pixel"],
                "Est. Uncompressed Size (KB)": it["raw_memory_kb"],
                "Primary Purpose": it["description"],
            }
            for it in items
        ]
    )
    return items, df
