"""Preprocessing utilities: color space conversions, resizing, cropping, and reset."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from core.image_io import ensure_gray, ensure_rgb


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to Grayscale and return 3-channel RGB-compatible gray or 2D gray."""
    return ensure_gray(image)


def convert_color_space(image: np.ndarray, target_space: str) -> Tuple[np.ndarray, Tuple[str, str, str]]:
    """
    Convert an RGB image to HSV, LAB, or YCrCb.

    Returns the converted 3-channel uint8 array along with channel labels.
    """
    rgb = ensure_rgb(image)
    space = target_space.upper()
    if space == "RGB":
        return rgb.copy(), ("Red (R)", "Green (G)", "Blue (B)")
    if space == "HSV":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), ("Hue (H)", "Saturation (S)", "Value (V)")
    if space == "LAB":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), ("Lightness (L*)", "Green-Red (a*)", "Blue-Yellow (b*)")
    if space in ("YCRCB", "YCBCR"):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), ("Luminance (Y)", "Red-Diff (Cr)", "Blue-Diff (Cb)")
    if space in ("HSL", "HLS"):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS), ("Hue (H)", "Lightness (L)", "Saturation (S)")
    if space == "GRAY":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return ensure_rgb(gray), ("Intensity (Gray)", "Intensity (Gray)", "Intensity (Gray)")
    raise ValueError(f"Unsupported color space: {target_space}")


def resize_image(
    image: np.ndarray,
    new_width: int,
    new_height: int,
    interpolation: str = "bilinear",
) -> np.ndarray:
    """Resize image to (new_width, new_height) using the chosen interpolation method."""
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
        "area": cv2.INTER_AREA,
    }
    flag = interp_map.get(interpolation.lower(), cv2.INTER_LINEAR)
    w = max(16, int(new_width))
    h = max(16, int(new_height))
    return cv2.resize(image, (w, h), interpolation=flag)


def crop_image(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Safely crop a region [y:y+height, x:x+width] from an image."""
    img_h, img_w = image.shape[:2]
    x0 = max(0, min(int(x), img_w - 2))
    y0 = max(0, min(int(y), img_h - 2))
    x1 = max(x0 + 1, min(x0 + int(width), img_w))
    y1 = max(y0 + 1, min(y0 + int(height), img_h))
    return image[y0:y1, x0:x1].copy()
