"""Comprehensive test suite covering ImageLab core utilities and all 7 DIP modules."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.image_io import (
    extract_metadata,
    generate_sample_images,
    image_to_bytes,
    load_image_from_bytes,
)
from core.metrics import (
    build_html_report,
    build_json_report,
    build_markdown_report,
    compute_brightness_contrast,
    compute_quality_metrics,
)
from core.preprocessing import convert_color_space, convert_to_grayscale, crop_image, resize_image
from modules.color_processing import COLOR_TECHNIQUES, apply_color_processing, extract_dominant_colors
from modules.comparative import benchmark_category
from modules.edge_feature import EDGE_FEATURE_TECHNIQUES, apply_edge_or_feature
from modules.enhancement import ENHANCEMENT_TECHNIQUES, apply_enhancement
from modules.filtering import FILTERING_TECHNIQUES, apply_filter
from modules.morphology import MORPHOLOGY_TECHNIQUES, apply_morphology
from modules.restoration import (
    DEGRADATION_TYPES,
    RESTORATION_TECHNIQUES,
    apply_restoration,
    simulate_degradation,
)
from modules.segmentation import SEGMENTATION_TECHNIQUES, apply_segmentation


class TestImageLabAllModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = generate_sample_images()
        cls.img = cls.samples["DIP Calibration Studio"]
        cls.meta = extract_metadata(cls.img)

    def test_image_io_roundtrip_formats(self) -> None:
        for ext in ("PNG", "JPG", "JPEG", "BMP"):
            raw = image_to_bytes(self.img, ext=ext)
            loaded, meta = load_image_from_bytes(raw, f"test.{ext.lower()}")
            self.assertEqual(loaded.shape, self.img.shape)
            self.assertEqual(meta.width, self.img.shape[1])
            self.assertEqual(meta.height, self.img.shape[0])

    def test_preprocessing(self) -> None:
        gray = convert_to_grayscale(self.img)
        self.assertEqual(gray.ndim, 2)
        for space in ("HSV", "LAB", "YCrCb"):
            conv, labels = convert_color_space(self.img, space)
            self.assertEqual(conv.shape, self.img.shape)
            self.assertEqual(len(labels), 3)

        resized = resize_image(self.img, 256, 192, "bilinear")
        self.assertEqual(resized.shape, (192, 256, 3))

        cropped = crop_image(self.img, 20, 15, 120, 90)
        self.assertEqual(cropped.shape, (90, 120, 3))

    def test_module_1_enhancement(self) -> None:
        self.assertEqual(len(ENHANCEMENT_TECHNIQUES), 8)
        for tech in ENHANCEMENT_TECHNIQUES:
            out, metrics, note = apply_enhancement(self.img, tech)
            self.assertEqual(out.shape, self.img.shape)
            self.assertIn("after_brightness", metrics)
            self.assertIn("after_contrast_rms", metrics)
            self.assertTrue(len(note) > 10)

    def test_module_2_restoration(self) -> None:
        self.assertGreaterEqual(len(RESTORATION_TECHNIQUES), 6)
        for deg in DEGRADATION_TYPES:
            degraded, deg_m, psf = simulate_degradation(self.img, deg)
            self.assertEqual(degraded.shape, self.img.shape)
            self.assertIn("psnr_db", deg_m)

        degraded, _, psf = simulate_degradation(self.img, "Gaussian blur + noise")
        for tech in RESTORATION_TECHNIQUES:
            restored, metrics, _ = apply_restoration(self.img, degraded, tech, psf=psf)
            self.assertEqual(restored.shape, self.img.shape)
            self.assertIn("restored_psnr_db", metrics)
            self.assertIn("restored_mse", metrics)
            self.assertIn("restored_ssim", metrics)

    def test_module_3_segmentation(self) -> None:
        self.assertGreaterEqual(len(SEGMENTATION_TECHNIQUES), 7)
        for tech in SEGMENTATION_TECHNIQUES:
            seg, rmap, metrics, rcounts, _ = apply_segmentation(self.img, tech)
            self.assertEqual(seg.shape, self.img.shape)
            self.assertEqual(rmap.shape, self.img.shape)
            self.assertIn("detected_regions_or_clusters", metrics)
            self.assertIsInstance(rcounts, dict)

    def test_module_4_edge_feature(self) -> None:
        self.assertGreaterEqual(len(EDGE_FEATURE_TECHNIQUES), 8)
        for tech in EDGE_FEATURE_TECHNIQUES:
            primary, overlay, metrics, _ = apply_edge_or_feature(self.img, tech)
            self.assertEqual(primary.shape, self.img.shape)
            self.assertEqual(overlay.shape, self.img.shape)
            self.assertIn("edge_pixel_count", metrics)

    def test_module_5_filtering(self) -> None:
        self.assertEqual(len(FILTERING_TECHNIQUES), 11)
        for tech in FILTERING_TECHNIQUES:
            out, diff_map, metrics, _ = apply_filter(self.img, tech, {"ksize": 5})
            self.assertEqual(out.shape, self.img.shape)
            self.assertEqual(diff_map.shape, self.img.shape)
            self.assertGreaterEqual(metrics["processing_time_ms"], 0.0)

    def test_module_6_morphology(self) -> None:
        self.assertEqual(len(MORPHOLOGY_TECHNIQUES), 7)
        for tech in MORPHOLOGY_TECHNIQUES:
            bin_in, proc_bin, cmp_img, metrics, _ = apply_morphology(self.img, tech, {"ksize": 5})
            self.assertEqual(bin_in.shape, self.img.shape)
            self.assertEqual(proc_bin.shape, self.img.shape)
            self.assertEqual(cmp_img.shape, self.img.shape)
            self.assertIn("processed_fg_pixels", metrics)

    def test_module_7_color_processing(self) -> None:
        self.assertEqual(len(COLOR_TECHNIQUES), 12)
        for tech in COLOR_TECHNIQUES:
            out, planes, ch_labels, diff_map, metrics, _ = apply_color_processing(self.img, tech)
            self.assertEqual(out.shape, self.img.shape)
            self.assertEqual(diff_map.shape, self.img.shape)
            self.assertEqual(len(ch_labels), 3)
            self.assertEqual(len(planes), 3)
            self.assertIn("mean_color_delta_e_rgb", metrics)
        swatches = extract_dominant_colors(self.img, k=5)
        self.assertEqual(len(swatches), 5)

    def test_comparative_and_reports(self) -> None:
        for cat in (
            "Image Enhancement",
            "Image Restoration",
            "Edge & Feature Detection",
            "Image Filtering",
            "Morphological Processing",
        ):
            df, outputs = benchmark_category(self.img, cat)
            self.assertFalse(df.empty)
            self.assertTrue(len(outputs) >= 2)

        stats = compute_brightness_contrast(self.img)
        qual = compute_quality_metrics(self.img, self.img)
        self.assertEqual(qual["psnr_db"], 100.0)
        md = build_markdown_report("Test", "Tech", {"a": 1}, stats, self.meta.to_dict(), history_df=df)
        html = build_html_report("Test", "Tech", {"a": 1}, stats, self.meta.to_dict(), self.img, self.img, comparison_df=df)
        js = build_json_report("Test", "Tech", {"a": 1}, stats, self.meta.to_dict())
        self.assertIn("ImageLab Analytical Report", md)
        self.assertIn("Session Comparative History", md)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn('"application": "ImageLab"', js)

    def test_diff_explainer_and_representations(self) -> None:
        from modules.diff_explainer import (
            compute_visual_diff_overlay,
            generate_all_types_showcase,
            generate_representation_comparison,
            summarize_pixel_change,
        )
        from ui.components import make_split_wipe_image

        enhanced, _, _ = apply_enhancement(self.img, "Adaptive histogram equalization (CLAHE)")
        heatmap, overlay = compute_visual_diff_overlay(self.img, enhanced)
        self.assertEqual(heatmap.shape, self.img.shape)
        self.assertEqual(overlay.shape, self.img.shape)

        wipe = make_split_wipe_image(self.img, enhanced, 45)
        self.assertEqual(wipe.shape, self.img.shape)

        summary = summarize_pixel_change("Image Enhancement", "CLAHE", self.img, enhanced)
        self.assertIn("CLAHE", summary["summary"])
        self.assertTrue(len(summary["goal"]) > 5)

        entries, df_types = generate_all_types_showcase(self.img)
        self.assertEqual(len(entries), 7)
        self.assertEqual(len(df_types), 7)

        rep_items, df_rep = generate_representation_comparison(self.img)
        self.assertEqual(len(rep_items), 5)
        self.assertEqual(len(df_rep), 5)

    def test_point_frequency_geometric_classification(self) -> None:
        from modules.point_operations import POINT_OPERATION_TECHNIQUES, apply_point_operation
        from modules.frequency_wavelets import (
            compute_fourier_analysis,
            compute_gaussian_pyramid,
            compute_haar_wavelet,
            compute_laplacian_pyramid,
            compute_resample_comparison,
        )
        from modules.geometric import GEOMETRIC_TECHNIQUES, apply_geometric_transform
        from modules.pattern_classification import CLASSIFICATION_TECHNIQUES, apply_pattern_classification

        self.assertEqual(len(POINT_OPERATION_TECHNIQUES), 9)
        for tech in POINT_OPERATION_TECHNIQUES:
            out, lut, metrics, _ = apply_point_operation(self.img, tech)
            self.assertEqual(out.shape, self.img.shape)
            self.assertEqual(len(lut), 256)
            self.assertIn("ssim", metrics)

        for mode in ("None (Full Spectrum)", "Low-Pass Filter", "High-Pass Filter"):
            fft_res = compute_fourier_analysis(self.img, filter_mode=mode)
            self.assertEqual(fft_res["reconstructed"].shape, self.img.shape)
            self.assertEqual(fft_res["magnitude_spectrum"].shape, self.img.shape)
            self.assertEqual(fft_res["phase_spectrum"].shape, self.img.shape)

        self.assertEqual(len(compute_gaussian_pyramid(self.img, 4)), 4)
        lap_lvls, lap_rec = compute_laplacian_pyramid(self.img, 4)
        self.assertEqual(len(lap_lvls), 4)
        self.assertEqual(lap_rec.shape, self.img.shape)
        down, up, r_m = compute_resample_comparison(self.img, 2, "bicubic")
        self.assertEqual(up.shape, self.img.shape)
        self.assertIn("psnr_db", r_m)
        wav = compute_haar_wavelet(self.img, zero_detail=False)
        self.assertIn("reconstruction_psnr_db", wav["metrics"])

        self.assertEqual(len(GEOMETRIC_TECHNIQUES), 6)
        for tech in GEOMETRIC_TECHNIQUES:
            out, mat3, metrics, _ = apply_geometric_transform(self.img, tech)
            self.assertEqual(mat3.shape, (3, 3))
            self.assertIn("output_dimensions", metrics)

        self.assertEqual(len(CLASSIFICATION_TECHNIQUES), 3)
        for tech in CLASSIFICATION_TECHNIQUES:
            ann, cls_df, metrics, _ = apply_pattern_classification(self.img, tech)
            self.assertEqual(ann.shape, self.img.shape)
            self.assertIsNotNone(cls_df)
            self.assertIn("processing_time_ms", metrics)


if __name__ == "__main__":
    unittest.main(verbosity=2)
