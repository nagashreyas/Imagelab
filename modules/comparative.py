"""Comparative Benchmark Suite: evaluate multiple algorithms side-by-side on the same image."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from modules.enhancement import ENHANCEMENT_TECHNIQUES, apply_enhancement
from modules.restoration import RESTORATION_TECHNIQUES, simulate_degradation, apply_restoration
from modules.edge_feature import EDGE_FEATURE_TECHNIQUES, apply_edge_or_feature
from modules.filtering import FILTERING_TECHNIQUES, apply_filter
from modules.morphology import MORPHOLOGY_TECHNIQUES, apply_morphology


def benchmark_category(
    image: np.ndarray,
    category: str,
    selected_techniques: List[str] | None = None,
    restoration_degradation: str = "Gaussian noise",
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Run multiple algorithms in a chosen category on the exact same input image.

    Returns (summary_dataframe, dict_of_output_images).
    """
    rows: List[Dict[str, Any]] = []
    outputs: Dict[str, np.ndarray] = {}

    if category == "Image Enhancement":
        algos = selected_techniques or ENHANCEMENT_TECHNIQUES
        for tech in algos:
            out, m, _ = apply_enhancement(image, tech)
            outputs[tech] = out
            rows.append(
                {
                    "Algorithm": tech,
                    "Brightness (After)": m["after_brightness"],
                    "Contrast RMS": m["after_contrast_rms"],
                    "Entropy (bits)": m["after_entropy"],
                    "PSNR vs Input (dB)": m["psnr_vs_input_db"],
                    "SSIM vs Input": m["ssim_vs_input"],
                    "Time (ms)": m["processing_time_ms"],
                }
            )

    elif category == "Image Restoration":
        algos = selected_techniques or RESTORATION_TECHNIQUES
        degraded, _, psf = simulate_degradation(image, restoration_degradation)
        outputs["Degraded Input"] = degraded
        for tech in algos:
            out, m, _ = apply_restoration(image, degraded, tech, psf=psf)
            outputs[tech] = out
            rows.append(
                {
                    "Algorithm": tech,
                    "Restored PSNR (dB)": m["restored_psnr_db"],
                    "PSNR Gain (dB)": m["psnr_gain_db"],
                    "Restored MSE": m["restored_mse"],
                    "Restored SSIM": m["restored_ssim"],
                    "Time (ms)": m["processing_time_ms"],
                }
            )

    elif category == "Edge & Feature Detection":
        algos = selected_techniques or EDGE_FEATURE_TECHNIQUES
        for tech in algos:
            primary, overlay, m, _ = apply_edge_or_feature(image, tech)
            outputs[tech] = overlay if tech in ("Harris corner detection", "ORB feature detection") else primary
            rows.append(
                {
                    "Algorithm": tech,
                    "Detected Features/Edges": m["feature_count"],
                    "Time (ms)": m["processing_time_ms"],
                }
            )

    elif category == "Image Filtering":
        algos = selected_techniques or FILTERING_TECHNIQUES
        for tech in algos:
            out, _, m, _ = apply_filter(image, tech, {"ksize": 5})
            outputs[tech] = out
            rows.append(
                {
                    "Algorithm": tech,
                    "PSNR vs Original (dB)": m["psnr_vs_original_db"],
                    "SSIM vs Original": m["ssim_vs_original"],
                    "Mean Abs Diff": m["mean_abs_difference"],
                    "Time (ms)": m["processing_time_ms"],
                }
            )

    elif category == "Morphological Processing":
        algos = selected_techniques or MORPHOLOGY_TECHNIQUES
        for tech in algos:
            _, proc_bin, _, m, _ = apply_morphology(image, tech, {"ksize": 5})
            outputs[tech] = proc_bin
            rows.append(
                {
                    "Algorithm": tech,
                    "FG Pixels (After)": m["processed_fg_pixels"],
                    "Area Change (%)": m["area_change_pct"],
                    "Components (After)": m["processed_components"],
                    "Time (ms)": m["processing_time_ms"],
                }
            )

    return pd.DataFrame(rows), outputs
