"""Unified catalog and execution engine for ImageLab laboratory techniques."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.image_io import ensure_rgb
from core.metrics import compute_quality_metrics
from core.preprocessing import convert_color_space, convert_to_grayscale
from modules.color_processing import apply_color_processing
from modules.edge_feature import apply_edge_or_feature
from modules.enhancement import apply_enhancement
from modules.filtering import apply_filter
from modules.frequency_wavelets import compute_fourier_analysis
from modules.morphology import apply_morphology
from modules.restoration import apply_restoration, simulate_degradation
from modules.segmentation import apply_segmentation


@dataclass(frozen=True)
class TechniqueSpec:
    id: str
    category: str
    name: str
    icon: str
    description: str


CATEGORIES: List[Tuple[str, str, str]] = [
    ("Image Enhancement", "✨", "Point transformations and histogram-based contrast enhancement."),
    ("Filtering", "🧪", "Spatial neighborhood smoothing, sharpening, and derivative filtering."),
    ("Frequency Domain", "🌊", "2D Fourier Transform, magnitude spectra, and frequency-domain filtering."),
    ("Image Restoration", "🩹", "Degradation modeling and noise/blur restoration filters."),
    ("Segmentation", "🧩", "Point/line/edge detection, thresholding, and region growing."),
    ("Color Processing", "🎨", "Color models, space transformations, pseudocolor, and color filtering."),
    ("Morphological Processing", "🔷", "Structuring-element operations for binary and grayscale shapes."),
    ("Image Feature Extraction", "🔍", "Extract shape, texture, and keypoint characteristics from images."),
]


TECHNIQUE_CATALOG: List[TechniqueSpec] = [
    # A. Image Enhancement
    TechniqueSpec("enh_neg", "Image Enhancement", "Image Negative", "🌓", "Invert intensity values using s = 255 - r."),
    TechniqueSpec("enh_log", "Image Enhancement", "Log Transformation", "📉", "Expand dark pixel intensities and compress bright highlights."),
    TechniqueSpec("enh_gamma", "Image Enhancement", "Power-Law (Gamma) Transformation", "⚡", "Apply non-linear gamma curve s = c · r^γ to adjust midtones."),
    TechniqueSpec("enh_stretch", "Image Enhancement", "Contrast Stretching", "📈", "Linearly stretch intensity range to span [0, 255]."),
    TechniqueSpec("enh_histeq", "Image Enhancement", "Histogram Equalization", "📊", "Redistribute intensities via CDF to enhance global contrast."),
    # B. Image Filtering and Smoothing
    TechniqueSpec("flt_mean", "Filtering", "Mean Filter", "▦", "Smooth noise by averaging pixel values in an N×N neighborhood."),
    TechniqueSpec("flt_gaussian", "Filtering", "Gaussian Filter", "🔔", "Weighted bell-curve spatial smoothing without harsh artifacts."),
    TechniqueSpec("flt_median", "Filtering", "Median Filter", "🎯", "Non-linear rank filter removing impulse noise while keeping edges."),
    TechniqueSpec("flt_laplacian", "Filtering", "Laplacian Filter", "⚡", "Second-order spatial derivative highlighting rapid intensity changes."),
    TechniqueSpec("flt_sharpen", "Filtering", "Image Sharpening", "🔪", "Boost fine edge transitions using spatial high-boost filtering."),
    # C. Frequency Domain Processing
    TechniqueSpec("freq_fft", "Frequency Domain", "2D Fourier Transform", "🌊", "Decompose spatial pixels into 2D frequency components (magnitude & phase)."),
    TechniqueSpec("freq_mag", "Frequency Domain", "Magnitude Spectrum", "🔆", "Visualize the log-scaled 2D FFT power distribution centered at DC."),
    TechniqueSpec("freq_lpf", "Frequency Domain", "Low-Pass Filtering", "🔉", "Retain low frequencies to smooth fine detail in the Fourier domain."),
    TechniqueSpec("freq_hpf", "Frequency Domain", "High-Pass Filtering", "🔊", "Suppress low frequencies to isolate sharp edges and fine textures."),
    TechniqueSpec("freq_ifft", "Frequency Domain", "Inverse Fourier Transform", "🔄", "Reconstruct the spatial image from filtered frequency components."),
    # D. Image Restoration
    TechniqueSpec("rst_gaussian", "Image Restoration", "Gaussian Noise Removal", "🛡️", "Simulate or remove additive Gaussian noise with edge-preserving restoration."),
    TechniqueSpec("rst_sp", "Image Restoration", "Salt-and-Pepper Noise Removal", "🧂", "Simulate or remove random impulse spikes using adaptive median filtering."),
    TechniqueSpec("rst_wiener", "Image Restoration", "Wiener Filtering", "📐", "Frequency-domain inverse filtering minimizing mean square error."),
    TechniqueSpec("rst_periodic", "Image Restoration", "Periodic Noise Removal", "〰️", "Suppress sinusoidal interference peaks with a 2D FFT notch-reject filter."),
    # E. Image Segmentation and Edge Detection
    TechniqueSpec("seg_point", "Segmentation", "Point Detection", "📍", "Detect isolated high-contrast points using a 3×3 Laplacian mask."),
    TechniqueSpec("seg_line", "Segmentation", "Line Detection", "📏", "Detect horizontal, vertical, and diagonal lines using 3×3 masks."),
    TechniqueSpec("seg_sobel", "Segmentation", "Sobel Edge Detection", "📐", "Compute horizontal and vertical gradient magnitude edges."),
    TechniqueSpec("seg_prewitt", "Segmentation", "Prewitt Edge Detection", "🔲", "Detect directional edges with uniform 3×3 derivative kernels."),
    TechniqueSpec("seg_laplacian", "Segmentation", "Laplacian Edge Detection", "🕸️", "Detect omnidirectional edges via second-order derivatives."),
    TechniqueSpec("seg_canny", "Segmentation", "Canny Edge Detection", "✨", "Multi-stage detector producing thin 1-pixel edges via hysteresis."),
    TechniqueSpec("seg_thresh", "Segmentation", "Thresholding", "⬛", "Partition foreground and background via Binary, Adaptive, or Otsu thresholding."),
    TechniqueSpec("seg_region_grow", "Segmentation", "Region Growing", "🌱", "Grow a connected region outward from a seed point by intensity similarity."),
    # F. Color Image Processing
    TechniqueSpec("col_rgb", "Color Processing", "RGB Color Model", "🟥", "Adjust and inspect additive Red, Green, and Blue channel planes."),
    TechniqueSpec("col_hsv", "Color Processing", "HSV Color Model", "🌈", "Analyze Hue, Saturation, and Value cylindrical color components."),
    TechniqueSpec("col_hsl", "Color Processing", "HSL Color Model", "🎨", "Inspect Hue, Saturation, and Lightness channels."),
    TechniqueSpec("col_lab", "Color Processing", "LAB Color Model", "🧪", "Decompose into perceptual CIELAB (L*, a*, b*) components."),
    TechniqueSpec("col_ycrcb", "Color Processing", "YCrCb Color Model", "📺", "Separate luminance (Y) from chroma differences (Cr, Cb)."),
    TechniqueSpec("col_pseudo", "Color Processing", "Pseudocolor Processing", "🌡️", "Map grayscale intensity levels to false-color colormaps."),
    TechniqueSpec("col_space", "Color Processing", "Color Space Transformation", "🔀", "Convert between RGB, HSV, HSL, LAB, YCrCb, and Grayscale."),
    TechniqueSpec("col_smooth", "Color Processing", "Color Image Smoothing", "🫧", "Apply spatial smoothing across color channels while preserving hue."),
    TechniqueSpec("col_sharp", "Color Processing", "Color Image Sharpening", "🔪", "Sharpen luminance/color details without introducing color fringes."),
    TechniqueSpec("col_seg", "Color Processing", "Color-Based Segmentation", "🎯", "Isolate objects within a target HSV hue and saturation range."),
    TechniqueSpec("col_noise", "Color Processing", "Noise Removal in Color Images", "🧹", "Simulate and denoise color noise across chromatic channels."),
    # G. Morphological Processing
    TechniqueSpec("mrp_erosion", "Morphological Processing", "Erosion", "🔻", "Shrink foreground shapes and remove isolated bright specks."),
    TechniqueSpec("mrp_dilation", "Morphological Processing", "Dilation", "🔺", "Expand foreground shapes and bridge small dark gaps."),
    TechniqueSpec("mrp_opening", "Morphological Processing", "Opening", "🔓", "Erosion followed by Dilation — removes small noise preserving size."),
    TechniqueSpec("mrp_closing", "Morphological Processing", "Closing", "🔒", "Dilation followed by Erosion — fills small interior holes."),
    TechniqueSpec("mrp_gradient", "Morphological Processing", "Morphological Gradient", "⭕", "Dilation minus Erosion — extracts crisp object boundaries."),
    TechniqueSpec("mrp_tophat", "Morphological Processing", "Top-Hat", "🎩", "Original minus Opening — highlights bright details smaller than kernel."),
    TechniqueSpec("mrp_blackhat", "Morphological Processing", "Black-Hat", "🕳️", "Closing minus Original — highlights dark details smaller than kernel."),
    # H. Image Feature Extraction
    TechniqueSpec("feat_shape", "Image Feature Extraction", "Shape Detection", "🔷", "Detect object contours, bounding boxes, area, and circularity."),
    TechniqueSpec("feat_texture", "Image Feature Extraction", "Texture Analysis", "🧶", "Compute GLCM texture contrast, homogeneity, energy, and correlation."),
    TechniqueSpec("feat_points", "Image Feature Extraction", "Feature Points", "📍", "Detect salient corners and ORB keypoints across the image."),
]

TECHNIQUE_BY_ID: Dict[str, TechniqueSpec] = {t.id: t for t in TECHNIQUE_CATALOG}


def get_techniques_by_category(category: str) -> List[TechniqueSpec]:
    return [t for t in TECHNIQUE_CATALOG if t.category == category]


def run_studio_technique(
    image: np.ndarray,
    tech_id: str,
    params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Execute any syllabus technique from TECHNIQUE_CATALOG and return a unified result dict:
      output, extra_img, extra_label, metrics, note, hist_enabled, reference_img
    """
    params = params or {}
    rgb = ensure_rgb(image)
    extra_img: Optional[np.ndarray] = None
    extra_label: Optional[str] = None
    reference_img: Optional[np.ndarray] = rgb
    hist_enabled = True

    # A. Image Enhancement
    if tech_id == "enh_neg":
        out, metrics, note = apply_enhancement(rgb, "Negative transformation", params)
    elif tech_id == "enh_log":
        out, metrics, note = apply_enhancement(rgb, "Log transformation", params)
    elif tech_id == "enh_gamma":
        out, metrics, note = apply_enhancement(rgb, "Gamma correction", params)
    elif tech_id == "enh_stretch":
        out, metrics, note = apply_enhancement(rgb, "Contrast stretching", params)
    elif tech_id == "enh_histeq":
        out, metrics, note = apply_enhancement(rgb, "Histogram equalization", params)

    # B. Image Filtering and Smoothing
    elif tech_id == "flt_mean":
        out, extra_img, metrics, note = apply_filter(rgb, "Mean filter", params)
        extra_label = "Difference Map"
    elif tech_id == "flt_gaussian":
        out, extra_img, metrics, note = apply_filter(rgb, "Gaussian filter", params)
        extra_label = "Difference Map"
    elif tech_id == "flt_median":
        out, extra_img, metrics, note = apply_filter(rgb, "Median filter", params)
        extra_label = "Difference Map"
    elif tech_id == "flt_laplacian":
        out, extra_img, metrics, note = apply_filter(rgb, "Laplacian filter", params)
        extra_label = "Difference Map"
    elif tech_id == "flt_sharpen":
        out, extra_img, metrics, note = apply_filter(rgb, "Sharpening filter", params)
        extra_label = "Difference Map"

    # C. Frequency Domain Processing
    elif tech_id == "freq_fft":
        res = compute_fourier_analysis(rgb, filter_mode="None (Full Spectrum)")
        out = res["magnitude_spectrum"]
        extra_img = res["phase_spectrum"]
        extra_label = "Phase Spectrum"
        metrics = res["metrics"]
        note = "2D Fast Fourier Transform decomposing the spatial image into centered magnitude and phase spectra."
        hist_enabled = False
        reference_img = None
    elif tech_id == "freq_mag":
        res = compute_fourier_analysis(rgb, filter_mode="None (Full Spectrum)")
        out = res["magnitude_spectrum"]
        extra_img = res["reconstructed"]
        extra_label = "Spatial Reconstruction"
        metrics = res["metrics"]
        note = "Log-scaled 2D FFT Magnitude Spectrum (center = low frequencies, outer edges = high frequencies)."
        hist_enabled = False
        reference_img = None
    elif tech_id == "freq_lpf":
        res = compute_fourier_analysis(
            rgb,
            filter_mode="Low-Pass Filter",
            filter_shape=str(params.get("freq_type", "Gaussian")),
            cutoff_d0=float(params.get("cutoff_d0", 40.0)),
            butterworth_order=int(params.get("butterworth_order", 2)),
        )
        out = res["reconstructed"]
        extra_img = res["filtered_spectrum"]
        extra_label = "Filtered Spectrum"
        metrics = res["metrics"]
        note = f"Frequency-domain {params.get('freq_type', 'Gaussian')} Low-Pass Filter (D0={params.get('cutoff_d0', 40)})."
    elif tech_id == "freq_hpf":
        res = compute_fourier_analysis(
            rgb,
            filter_mode="High-Pass Filter",
            filter_shape=str(params.get("freq_type", "Gaussian")),
            cutoff_d0=float(params.get("cutoff_d0", 30.0)),
            butterworth_order=int(params.get("butterworth_order", 2)),
        )
        out = res["reconstructed"]
        extra_img = res["filtered_spectrum"]
        extra_label = "Filtered Spectrum"
        metrics = res["metrics"]
        note = f"Frequency-domain {params.get('freq_type', 'Gaussian')} High-Pass Filter (D0={params.get('cutoff_d0', 30)})."
    elif tech_id == "freq_ifft":
        f_mode = str(params.get("ifft_mode", "Low-Pass Filter"))
        res = compute_fourier_analysis(
            rgb,
            filter_mode=f_mode,
            filter_shape=str(params.get("freq_type", "Gaussian")),
            cutoff_d0=float(params.get("cutoff_d0", 45.0)),
        )
        out = res["reconstructed"]
        extra_img = res["filtered_spectrum"]
        extra_label = "Frequency Spectrum Used"
        metrics = res["metrics"]
        note = f"Inverse 2D Fourier Transform reconstructing spatial pixels from {f_mode} spectrum."

    # D. Image Restoration
    elif tech_id == "rst_gaussian":
        sim = bool(params.get("simulate_noise", True))
        degraded = simulate_degradation(rgb, "Gaussian noise", params)[0] if sim else rgb
        out, metrics, note = apply_restoration(rgb, degraded, "Gaussian noise removal", params)
        extra_img = degraded
        extra_label = "Noisy Input"
    elif tech_id == "rst_sp":
        sim = bool(params.get("simulate_noise", True))
        degraded = simulate_degradation(rgb, "Salt-and-pepper noise", params)[0] if sim else rgb
        out, metrics, note = apply_restoration(rgb, degraded, "Salt-and-pepper noise removal", params)
        extra_img = degraded
        extra_label = "Impulse-Noisy Input"
    elif tech_id == "rst_wiener":
        deg_choice = str(params.get("deg_type", "Gaussian blur + noise"))
        degraded, _, psf = simulate_degradation(rgb, deg_choice, params) if bool(params.get("simulate_noise", True)) else (rgb, {}, None)
        out, metrics, note = apply_restoration(rgb, degraded, "Wiener filtering", params, psf=psf)
        extra_img = degraded
        extra_label = "Degraded Input"
    elif tech_id == "rst_periodic":
        sim = bool(params.get("simulate_noise", True))
        degraded = simulate_degradation(rgb, "Periodic noise", params)[0] if sim else rgb
        out, metrics, note = apply_restoration(rgb, degraded, "Periodic noise removal", params)
        extra_img = degraded
        extra_label = "Periodic-Noisy Input"

    # E. Image Segmentation and Edge Detection
    elif tech_id == "seg_point":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Point detection", params)
        extra_label = "Point Overlay"
        reference_img = None
    elif tech_id == "seg_line":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Line detection", params)
        extra_label = "Line Overlay"
        reference_img = None
    elif tech_id == "seg_sobel":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Sobel operator", params)
        extra_label = "Edges Overlay"
        reference_img = None
    elif tech_id == "seg_prewitt":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Prewitt operator", params)
        extra_label = "Edges Overlay"
        reference_img = None
    elif tech_id == "seg_laplacian":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Laplacian operator", params)
        extra_label = "Edges Overlay"
        reference_img = None
    elif tech_id == "seg_canny":
        out, extra_img, metrics, note = apply_edge_or_feature(rgb, "Canny edge detection", params)
        extra_label = "Edges Overlay"
        reference_img = None
    elif tech_id == "seg_thresh":
        t_mode = str(params.get("thresh_mode", "Otsu thresholding"))
        out, extra_img, metrics, _, note = apply_segmentation(rgb, t_mode, params)
        extra_label = "Region Map"
        reference_img = None
    elif tech_id == "seg_region_grow":
        out, extra_img, metrics, _, note = apply_segmentation(rgb, "Region growing", params)
        extra_label = "Region Mask"
        reference_img = None

    # F. Color Image Processing
    elif tech_id in ("col_rgb", "col_hsv", "col_hsl", "col_lab", "col_ycrcb", "col_pseudo", "col_smooth", "col_sharp", "col_seg", "col_noise"):
        cmap = {
            "col_rgb": "RGB color model",
            "col_hsv": "HSV color model",
            "col_hsl": "HSL color model",
            "col_lab": "LAB color model",
            "col_ycrcb": "YCrCb color model",
            "col_pseudo": "Pseudocolor image processing",
            "col_smooth": "Color image smoothing",
            "col_sharp": "Color image sharpening",
            "col_seg": "Color-based image segmentation",
            "col_noise": "Noise in color images",
        }
        out, _, _, extra_img, metrics, note = apply_color_processing(rgb, cmap[tech_id], params)
        extra_label = "Color Difference Map"
    elif tech_id == "col_space":
        target_space = str(params.get("target_space", "HSV"))
        if target_space == "Grayscale":
            out = ensure_rgb(convert_to_grayscale(rgb))
            q = compute_quality_metrics(rgb, out)
            metrics = {"Target Space": "Grayscale", "PSNR (dB)": q["psnr_db"], "SSIM": q["ssim"]}
            note = "Converted RGB color image to single-channel Grayscale luminance."
        else:
            out, ch_names = convert_color_space(rgb, target_space)
            q = compute_quality_metrics(rgb, out)
            metrics = {"Target Space": target_space, "Channels": ", ".join(ch_names), "PSNR (dB)": q["psnr_db"]}
            note = f"Transformed RGB color space to {target_space} ({', '.join(ch_names)})."
        extra_img = np.clip(np.abs(rgb.astype(np.float32) - out.astype(np.float32)) * 2.0, 0, 255).astype(np.uint8)
        extra_label = "Space Difference Map"

    # G. Morphological Processing
    elif tech_id in ("mrp_erosion", "mrp_dilation", "mrp_opening", "mrp_closing", "mrp_gradient", "mrp_tophat", "mrp_blackhat"):
        mmap = {
            "mrp_erosion": "Erosion",
            "mrp_dilation": "Dilation",
            "mrp_opening": "Opening",
            "mrp_closing": "Closing",
            "mrp_gradient": "Morphological gradient",
            "mrp_tophat": "Top-hat transformation",
            "mrp_blackhat": "Black-hat transformation",
        }
        _, out, extra_img, metrics, note = apply_morphology(rgb, mmap[tech_id], params)
        extra_label = "Boundary Comparison"
        reference_img = None

    # H. Image Feature Extraction
    elif tech_id == "feat_shape":
        extra_img, out, metrics, note = apply_edge_or_feature(rgb, "Shape & contour descriptors", params)
        extra_label = "Filled Shape Mask"
        reference_img = None
    elif tech_id == "feat_texture":
        extra_img, out, metrics, note = apply_edge_or_feature(rgb, "GLCM texture analysis", params)
        extra_label = "GLCM Co-occurrence Matrix"
        reference_img = None
    elif tech_id == "feat_points":
        pt_mode = str(params.get("point_detector", "ORB feature detection"))
        extra_img, out, metrics, note = apply_edge_or_feature(rgb, pt_mode, params)
        extra_label = "Keypoint Response"
        reference_img = None

    else:
        raise ValueError(f"Unsupported technique ID: {tech_id}")

    return {
        "output": out,
        "extra_img": extra_img,
        "extra_label": extra_label,
        "metrics": metrics,
        "note": note,
        "hist_enabled": hist_enabled,
        "reference_img": reference_img,
    }
