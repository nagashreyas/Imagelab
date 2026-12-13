# ImageLab – Interactive Digital Image Processing Laboratory

ImageLab is a clean, interactive educational web application for Digital Image Processing built with **Python, Streamlit, OpenCV, NumPy, Pillow, SciPy, scikit-image, Matplotlib, and Plotly**. All processing runs locally on CPU without paid APIs, API keys, or GPU requirements.

## Navigation & Categories

1. **Home** — Laboratory overview, active image status, and category cards.
2. **Upload Image** — Upload JPG, JPEG, PNG, or BMP images, inspect dimensions and color channels, convert to grayscale, or reset to the preserved original.
3. **Image Enhancement** — Image Negative, Log Transformation, Power-Law (Gamma) Transformation, Contrast Stretching, and Histogram Equalization.
4. **Filtering** — Mean Filter, Gaussian Filter, Median Filter, Laplacian Filter, and Image Sharpening.
5. **Frequency Domain** — 2D Fourier Transform, Magnitude Spectrum, Low-Pass Filtering, High-Pass Filtering, and Inverse Fourier Transform.
6. **Image Restoration** — Gaussian Noise Removal, Salt-and-Pepper Noise Removal, Wiener Filtering, and Periodic Noise Removal.
7. **Segmentation** — Point Detection, Line Detection, Sobel Edge Detection, Prewitt Edge Detection, Laplacian Edge Detection, Canny Edge Detection, Thresholding, and Region Growing.
8. **Color Processing** — RGB, HSV, HSL, LAB, and YCrCb Color Models, Pseudocolor Processing, Color Space Transformation, Color Image Smoothing, Color Image Sharpening, Color-Based Segmentation, and Noise Removal in Color Images.
9. **Morphological Processing** — Erosion, Dilation, Opening, Closing, Morphological Gradient, Top-Hat, and Black-Hat.
10. **Comparison** — Side-by-side view, interactive Before/After slider, original & processed histograms, RGB channel histograms, image difference visualization, processing time, and MSE/PSNR/SSIM metrics.

## Installation & Running Locally

```powershell
cd C:\Users\Asus\.gemini\antigravity\scratch\ImageLab
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Or double-click `run_app.bat`.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
