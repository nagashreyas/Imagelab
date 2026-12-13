"""Image I/O, validation, metadata extraction, and built-in test image generation."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = ("jpg", "jpeg", "png", "webp", "bmp")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"


@dataclass
class ImageMetadata:
    width: int
    height: int
    channels: int
    total_pixels: int
    megapixels: float
    file_size_bytes: int
    file_size_human: str
    dtype: str
    color_mode: str
    format_name: str

    def to_dict(self) -> Dict[str, str | int | float]:
        return {
            "Width (px)": self.width,
            "Height (px)": self.height,
            "Dimensions": f"{self.width} × {self.height}",
            "Resolution": f"{self.megapixels:.3f} MP ({self.total_pixels:,} px)",
            "Channels": self.channels,
            "Color Mode": self.color_mode,
            "Data Type": self.dtype,
            "File Size": self.file_size_human,
            "Format": self.format_name,
        }


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def validate_uploaded_file(raw_bytes: bytes, filename: str = "uploaded.png") -> None:
    """Validate uploaded image bytes and filename, raising ValueError with clear user-facing messages."""
    if not raw_bytes:
        raise ValueError("The uploaded file is empty (0 bytes). Please choose a valid image file.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File size ({format_bytes(len(raw_bytes))}) exceeds the {format_bytes(MAX_UPLOAD_BYTES)} limit."
        )
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '.{ext or 'unknown'}'. Please upload JPG, JPEG, PNG, WEBP, or BMP."
        )


def load_image_from_bytes(raw_bytes: bytes, filename: str = "uploaded.png") -> Tuple[np.ndarray, ImageMetadata]:
    """Load an image from uploaded bytes into an RGB uint8 NumPy array."""
    validate_uploaded_file(raw_bytes, filename)
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode '{filename}' as a valid image. The file may be corrupted.") from exc

    fmt = (pil_img.format or filename.split(".")[-1]).upper()
    if pil_img.width < 8 or pil_img.height < 8:
        raise ValueError(f"Image dimensions ({pil_img.width}×{pil_img.height}) are too small. Minimum is 8×8 px.")

    if pil_img.mode == "RGBA":
        # Composite onto white background so transparency is clean
        bg = Image.new("RGB", pil_img.size, (255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_rgb = bg
    elif pil_img.mode == "L":
        pil_rgb = pil_img.convert("RGB")
    elif pil_img.mode != "RGB":
        pil_rgb = pil_img.convert("RGB")
    else:
        pil_rgb = pil_img

    arr = np.array(pil_rgb, dtype=np.uint8)
    orig_channels = 1 if pil_img.mode == "L" else len(pil_img.getbands())
    meta = extract_metadata(arr, file_size_bytes=len(raw_bytes), format_name=fmt, original_channels=orig_channels)
    return arr, meta


def extract_metadata(
    image: np.ndarray,
    file_size_bytes: int | None = None,
    format_name: str = "PNG",
    original_channels: int | None = None,
) -> ImageMetadata:
    """Extract structural metadata from an image array."""
    if image.ndim == 2:
        h, w = image.shape
        c = 1
        mode = "Grayscale (1 ch)"
    else:
        h, w, c = image.shape
        mode = "RGB (3 ch)" if c == 3 else f"Multi-channel ({c} ch)"

    if file_size_bytes is None:
        buf = image_to_bytes(image, ext="PNG")
        file_size_bytes = len(buf)

    disp_channels = original_channels if original_channels is not None else c
    total_px = int(w * h)
    return ImageMetadata(
        width=int(w),
        height=int(h),
        channels=int(disp_channels),
        total_pixels=total_px,
        megapixels=total_px / 1_000_000.0,
        file_size_bytes=int(file_size_bytes),
        file_size_human=format_bytes(int(file_size_bytes)),
        dtype=str(image.dtype),
        color_mode=mode,
        format_name=format_name,
    )


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image is 3-channel RGB uint8."""
    img = np.clip(image, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Ensure image is 2D grayscale uint8."""
    img = np.clip(image, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[:, :, 0]
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def image_to_bytes(image: np.ndarray, ext: str = "PNG") -> bytes:
    """Encode an RGB or grayscale NumPy image into downloadable bytes."""
    ext_upper = ext.upper()
    if ext_upper == "JPG":
        ext_upper = "JPEG"
    img = np.clip(image, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    if ext_upper == "JPEG" and pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    save_kwargs = {"quality": 95} if ext_upper == "JPEG" else {}
    pil_img.save(buf, format=ext_upper, **save_kwargs)
    return buf.getvalue()


def generate_sample_images() -> Dict[str, np.ndarray]:
    """Generate rich, deterministic synthetic test images tailored for DIP demonstrations."""
    samples: Dict[str, np.ndarray] = {}

    # 1. Geometric & Color Calibration Studio (great for edges, corners, morphology, color)
    w, h = 512, 384
    y, x = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(30 + (x / w) * 60, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(35 + (y / h) * 55, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(55 + ((w - x) / w) * 70, 0, 255).astype(np.uint8)

    # Checkerboard corner patch for Harris/ORB
    cb_x0, cb_y0, cell = 36, 36, 22
    for r in range(6):
        for c in range(6):
            color = (240, 240, 240) if (r + c) % 2 == 0 else (30, 30, 35)
            cv2.rectangle(
                bg,
                (cb_x0 + c * cell, cb_y0 + r * cell),
                (cb_x0 + (c + 1) * cell, cb_y0 + (r + 1) * cell),
                color,
                -1,
            )

    # Colorful circles & shapes for color segmentation and morphology
    cv2.circle(bg, (310, 120), 62, (235, 68, 56), -1)
    cv2.circle(bg, (395, 165), 54, (52, 199, 89), -1)
    cv2.circle(bg, (340, 245), 58, (50, 130, 246), -1)
    cv2.rectangle(bg, (50, 215), (195, 340), (245, 185, 45), -1)
    cv2.circle(bg, (122, 277), 32, (25, 28, 38), -1)  # hole inside rectangle for morphology

    # Star polygon
    pts = np.array([[445, 255], [460, 295], [500, 295], [468, 320], [480, 360],
                    [445, 336], [410, 360], [422, 320], [390, 295], [430, 295]], np.int32)
    cv2.fillPoly(bg, [pts], (190, 85, 240))
    cv2.putText(bg, "ImageLab DIP", (215, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
    samples["DIP Calibration Studio"] = bg

    # 2. Low-Contrast Scenic Gradient (ideal for Enhancement: CLAHE, Gamma, Hist Eq)
    scenic = np.zeros((h, w, 3), dtype=np.uint8)
    sky_r = np.clip(95 + 35 * (1 - y / h), 0, 255)
    sky_g = np.clip(110 + 30 * (1 - y / h), 0, 255)
    sky_b = np.clip(130 + 35 * (1 - y / h), 0, 255)
    scenic[:, :, 0] = sky_r.astype(np.uint8)
    scenic[:, :, 1] = sky_g.astype(np.uint8)
    scenic[:, :, 2] = sky_b.astype(np.uint8)
    # Soft sun & mountains in low contrast range [75, 165]
    cv2.circle(scenic, (390, 95), 42, (175, 165, 135), -1)
    mtn1 = np.array([[0, 384], [0, 240], [110, 145], [230, 235], [350, 130], [512, 255], [512, 384]], np.int32)
    mtn2 = np.array([[0, 384], [0, 290], [160, 210], [295, 285], [430, 200], [512, 275], [512, 384]], np.int32)
    cv2.fillPoly(scenic, [mtn1], (92, 102, 112))
    cv2.fillPoly(scenic, [mtn2], (76, 86, 94))
    # Subtle ripples
    for ry in range(305, 380, 12):
        cv2.line(scenic, (30, ry), (480, ry), (112, 122, 132), 2)
    samples["Low-Contrast Landscape"] = scenic

    # 3. Microscopy Cells / Coins Texture (great for Watershed, Morphology, Segmentation, Restoration)
    cells = np.full((h, w, 3), (22, 28, 38), dtype=np.uint8)
    rng = np.random.default_rng(42)
    centers = [
        (95, 85, 38), (162, 105, 34), (255, 80, 42), (370, 92, 44), (448, 125, 32),
        (82, 198, 40), (168, 210, 45), (242, 185, 36), (328, 212, 48), (430, 238, 39),
        (110, 310, 42), (210, 305, 38), (305, 315, 40), (410, 322, 35),
    ]
    for cx, cy, rad in centers:
        c_col = tuple(int(v) for v in rng.integers(150, 245, size=3))
        cv2.circle(cells, (cx, cy), rad, c_col, -1)
        cv2.circle(cells, (cx - rad // 4, cy - rad // 4), max(8, rad // 3), (240, 245, 250), -1)
    # Add fine texture grid
    noise = rng.normal(0, 6, cells.shape)
    cells = np.clip(cells.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    samples["Synthetic Cell Cluster"] = cells

    return samples


def _load_local_sample(filename: str) -> np.ndarray | None:
    path = _SAMPLES_DIR / filename
    if not path.exists():
        return None
    try:
        with Image.open(path) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def get_sample_gallery_items() -> List[Dict[str, Any]]:
    """
    Return a rich, locally stored sample image gallery with categories and descriptions.
    Combines OpenCV standard test images in assets/samples, scikit-image built-in datasets,
    and deterministic synthetic calibration targets.
    """
    from skimage import data as skdata

    items: List[Dict[str, Any]] = []

    def _add(name: str, category: str, description: str, arr: np.ndarray | None, recommended: str = "General CV") -> None:
        if arr is None:
            return
        rgb = ensure_rgb(arr)
        # Keep gallery responsive by capping huge images at 900px max dimension
        h, w = rgb.shape[:2]
        if max(h, w) > 900:
            scale = 900.0 / max(h, w)
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        items.append(
            {
                "name": name,
                "category": category,
                "description": description,
                "recommended": recommended,
                "image": rgb,
                "dimensions": f"{rgb.shape[1]} × {rgb.shape[0]}",
            }
        )

    # Classic OpenCV samples (stored locally in assets/samples)
    _add("Lena", "Classic CV", "Standard computer vision benchmark portrait with smooth skin tones, hat textures, and sharp edges.", _load_local_sample("lena.png"), "Filtering & Enhancement")
    _add("Baboon", "Animals", "High-frequency fur texture and vibrant facial colors — ideal for testing sharpening, FFT, and denoising.", _load_local_sample("baboon.png"), "Frequency & Filtering")
    _add("Fruits", "Everyday Objects", "Richly colored produce with specular highlights — great for HSV/LAB color spaces and segmentation.", _load_local_sample("fruits.png"), "Color & Segmentation")
    _add("Buildings", "Buildings", "Architectural facade with strong horizontal/vertical lines and perspective — ideal for Sobel & Canny edges.", _load_local_sample("building.jpg"), "Edge Detection")
    _add("Butterfly", "Animals", "Intricate wing patterns and natural bokeh — excellent for color segmentation and bilateral filtering.", _load_local_sample("butterfly.jpg"), "Segmentation & Filtering")
    _add("Home Architecture", "Buildings", "Exterior architectural structure with roof geometry, windows, and sky contrast.", _load_local_sample("home.jpg"), "Edges & Geometry")
    _add("Everyday Objects", "Everyday Objects", "Assorted household items with varied textures, shadows, and contours.", _load_local_sample("stuff.jpg"), "Contours & Thresholding")
    _add("Starry Night", "Landscape", "Richly textured night painting with swirling brushstrokes and vivid luminance contrast.", _load_local_sample("starry_night.jpg"), "Frequency & Color")

    # scikit-image built-in datasets (100% local)
    try:
        _add("Cat (Chelsea)", "Animals", "Close-up feline portrait with fine whiskers and warm fur tones.", skdata.chelsea(), "Sharpening & Edges")
    except Exception:
        pass
    try:
        _add("Coffee Cup", "Everyday Objects", "Warm espresso cup on saucer with smooth ceramic gradients and specular highlights.", skdata.coffee(), "Enhancement & Color")
    except Exception:
        pass
    try:
        _add("Rocket Launch", "Vehicles", "High-contrast spacecraft launch plume against sky — great for gamma and dynamic range.", skdata.rocket(), "Enhancement & FFT")
    except Exception:
        pass
    try:
        _add("Lily Flower", "Flowers", "Detailed botanical macro with subtle petal gradients and natural greens.", skdata.lily()[:, :, :3], "Color & Morphology")
    except Exception:
        pass
    try:
        _add("Coins", "Everyday Objects", "Grayscale coin collection on dark slate — classic benchmark for Otsu thresholding & morphology.", skdata.coins(), "Thresholding & Morphology")
    except Exception:
        pass
    try:
        _add("Color Wheel", "Geometric Shapes", "Continuous HSV hue spectrum wheel for validating color space transforms and balance.", skdata.colorwheel(), "Color Processing")
    except Exception:
        pass

    # Deterministic synthetic targets
    synth = generate_sample_images()
    _add("DIP Calibration Studio", "Geometric Shapes", "High-contrast geometric shapes, checkerboard corners, and primary color targets.", synth["DIP Calibration Studio"], "Corners & Morphology")
    _add("Low-Contrast Landscape", "Landscape", "Compressed intensity-range mountain scene designed for histogram equalization and stretching.", synth["Low-Contrast Landscape"], "Histogram Equalization")
    _add("Synthetic Cell Cluster", "Scientific", "Clustered circular cells with subtle noise — ideal for Otsu, watershed, and morphology.", synth["Synthetic Cell Cluster"], "Segmentation & Morphology")

    return items
