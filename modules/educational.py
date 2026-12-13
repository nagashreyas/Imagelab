"""Student-friendly educational explanations (Definition, Purpose, Working Principle, Formula, Application)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class EducationalGuide:
    definition: str
    purpose: str
    working_principle: str
    formula: str
    application: str


EDUCATIONAL_GUIDES: Dict[str, EducationalGuide] = {
    # A. Image Enhancement
    "enh_neg": EducationalGuide(
        definition="Reverses the intensity levels of an image to produce a photographic negative.",
        purpose="Enhances white or gray details embedded inside dark regions of an image.",
        working_principle="Subtracts every pixel intensity r from the maximum intensity level (L − 1 = 255).",
        formula="s = (L - 1) - r = 255 - r",
        application="Medical X-ray and mammogram inspection where dark tissue hides bright anomalies.",
    ),
    "enh_log": EducationalGuide(
        definition="Compresses high-intensity values while expanding low-intensity (dark) pixel values.",
        purpose="Brings out details in dark regions and compresses images with very wide dynamic ranges.",
        working_principle="Maps input intensity r through a logarithmic curve scaled by constant c.",
        formula="s = c · log(1 + r)",
        application="Displaying 2D Fourier magnitude spectra where central peaks dwarf outer frequencies.",
    ),
    "enh_gamma": EducationalGuide(
        definition="Applies a non-linear power-law mapping to adjust midtone brightness and shadow detail.",
        purpose="Corrects monitor/camera non-linearity and lifts dark shadows (γ < 1) or deepens highlights (γ > 1).",
        working_principle="Normalizes pixel values to [0, 1], raises them to power γ, and rescales back to [0, 255].",
        formula="s = c · r^γ",
        application="Display calibration, low-light photography, and medical imaging contrast tuning.",
    ),
    "enh_stretch": EducationalGuide(
        definition="Linearly expands a narrow range of pixel intensities to span the full [0, 255] dynamic range.",
        purpose="Improves visibility in washed-out, foggy, or low-contrast images.",
        working_principle="Finds lower and upper percentile bounds (r_min, r_max) and rescales intermediate values linearly.",
        formula="s = 255 · (r - r_min) / (r_max - r_min)",
        application="Satellite remote sensing and microscopy contrast normalization.",
    ),
    "enh_histeq": EducationalGuide(
        definition="Redistributes pixel intensities globally so the output histogram is approximately uniform.",
        purpose="Automatically maximizes global contrast without manual threshold tuning.",
        working_principle="Computes the normalized Cumulative Distribution Function (CDF) of luminance and uses it as a lookup table.",
        formula="s_k = (L - 1) · Σ_{j=0}^{k} (n_j / N)",
        application="Thermal imaging, X-ray enhancement, and backlit scene correction.",
    ),
    # B. Image Filtering and Smoothing
    "flt_mean": EducationalGuide(
        definition="A linear spatial filter that replaces each pixel with the arithmetic average of its neighbors.",
        purpose="Reduces random grain and high-frequency noise.",
        working_principle="Convolves the image with an N×N kernel where every entry equals 1 / N².",
        formula="g(x,y) = (1 / MN) · Σ f(x+s, y+t)",
        application="Quick noise suppression prior to thresholding or background estimation.",
    ),
    "flt_gaussian": EducationalGuide(
        definition="A weighted linear smoothing filter whose kernel weights follow a 2D bell curve.",
        purpose="Smooths noise naturally without introducing the blocky artifacts of a box/mean filter.",
        working_principle="Gives highest weight to the center pixel and exponentially decaying weights to farther neighbors.",
        formula="G(x,y) = (1 / 2πσ²) · exp(-(x² + y²) / 2σ²)",
        application="Preprocessing step before Canny edge detection and multi-scale image pyramids.",
    ),
    "flt_median": EducationalGuide(
        definition="A non-linear rank filter that replaces each pixel with the median intensity in its neighborhood.",
        purpose="Eliminates salt-and-pepper impulse noise while keeping sharp step edges intact.",
        working_principle="Sorts all pixel intensities inside an N×N window and selects the middle value.",
        formula="g(x,y) = median{ f(x+s, y+t) | (s,t) ∈ W }",
        application="Restoring noisy scanner captures, ultrasound images, and old film frames.",
    ),
    "flt_laplacian": EducationalGuide(
        definition="An isotropic second-order spatial derivative filter.",
        purpose="Highlights rapid intensity transitions (edges and fine details) in all directions simultaneously.",
        working_principle="Computes the sum of second derivatives in x and y using a discrete 3×3 or 5×5 mask.",
        formula="∇²f = ∂²f/∂x² + ∂²f/∂y²",
        application="Edge enhancement, focus measurement, and blob detection.",
    ),
    "flt_sharpen": EducationalGuide(
        definition="Enhances fine edges and local contrast to make blurred details appear crisper.",
        purpose="Counteracts optical lens softness or downscaling blur.",
        working_principle="Adds a scaled high-pass / Laplacian detail response back onto the original image.",
        formula="g(x,y) = f(x,y) - k · ∇²f(x,y)",
        application="Photography sharpening, print preparation, and document legibility.",
    ),
    # C. Frequency Domain Processing
    "freq_fft": EducationalGuide(
        definition="Transforms a 2D spatial image into its complex sinusoidal frequency components.",
        purpose="Reveals periodic patterns, directional textures, and global frequency energy.",
        working_principle="Applies the 2D Fast Fourier Transform and shifts the zero-frequency (DC) term to the center.",
        formula="F(u,v) = Σ_x Σ_y f(x,y) · exp(-j2π(ux/M + vy/N))",
        application="Frequency analysis, optical diffraction modeling, and periodic noise diagnosis.",
    ),
    "freq_mag": EducationalGuide(
        definition="Displays the log-compressed amplitude |F(u,v)| of the 2D Fourier Transform.",
        purpose="Visualizes how much energy resides at low frequencies (center) versus high frequencies (outer).",
        working_principle="Computes log(1 + |F(u,v)|) so faint high-frequency components remain visible alongside DC.",
        formula="M(u,v) = log(1 + √(Re(F)² + Im(F)²))",
        application="Inspecting motion blur orientation, JPEG blockiness, and periodic interference.",
    ),
    "freq_lpf": EducationalGuide(
        definition="Passes low spatial frequencies near the spectrum center while attenuating high frequencies.",
        purpose="Smooths fine noise and blurs sharp transitions directly in the frequency domain.",
        working_principle="Multiplies F(u,v) by an Ideal, Butterworth, or Gaussian low-pass transfer function H(u,v).",
        formula="H_gauss(u,v) = exp(-D²(u,v) / (2 · D₀²))",
        application="Anti-aliasing and frequency-domain smoothing.",
    ),
    "freq_hpf": EducationalGuide(
        definition="Blocks low spatial frequencies near the center and retains high-frequency edges and details.",
        purpose="Extracts edges, fine textures, and removes slow illumination gradients.",
        working_principle="Multiplies F(u,v) by H_HP(u,v) = 1 − H_LP(u,v) before inverse transforming.",
        formula="H_HP(u,v) = 1 - H_LP(u,v)",
        application="Shading correction, edge isolation, and defect inspection.",
    ),
    "freq_ifft": EducationalGuide(
        definition="Converts a modified 2D frequency spectrum back into a spatial-domain image.",
        purpose="Visualizes the spatial effect of frequency-domain filtering operations.",
        working_principle="Unshifts the centered spectrum and computes the 2D Inverse FFT, taking the real part.",
        formula="f(x,y) = (1/MN) · Σ_u Σ_v F(u,v) · exp(j2π(ux/M + vy/N))",
        application="Completing any frequency-domain filtering or spectral restoration pipeline.",
    ),
    # D. Image Restoration
    "rst_gaussian": EducationalGuide(
        definition="Removes additive zero-mean Gaussian sensor noise while preserving structural edges.",
        purpose="Improves visual clarity and SNR on noisy low-light or high-ISO captures.",
        working_principle="Applies edge-preserving bilateral filtering that weights neighbors by both distance and intensity similarity.",
        formula="g(x,y) = f(x,y) + η(x,y),  η ~ N(0, σ²)",
        application="Low-light smartphone photography and biomedical imaging.",
    ),
    "rst_sp": EducationalGuide(
        definition="Removes random black (0) and white (255) impulse spikes from an image.",
        purpose="Repairs bit-error corruption without blurring clean surrounding pixels.",
        working_principle="Detects extreme 0/255 impulse pixels and replaces them using a local median filter.",
        formula="f̂(x,y) = median{ g(s,t) } for impulse pixels",
        application="Satellite telemetry error correction and faulty camera sensor repair.",
    ),
    "rst_wiener": EducationalGuide(
        definition="An optimal linear restoration filter that minimizes Mean Square Error under blur and noise.",
        purpose="Simultaneously deblurs an image and suppresses noise amplification.",
        working_principle="Inverts the degradation PSF H(u,v) in the frequency domain regularized by the noise-to-signal ratio K.",
        formula="W(u,v) = H*(u,v) / (|H(u,v)|² + K)",
        application="Astronomical telescope deblurring and motion-blur recovery.",
    ),
    "rst_periodic": EducationalGuide(
        definition="Eliminates repetitive sinusoidal stripes or grid interference from an image.",
        purpose="Cleans electrical or sensor interference without blurring the underlying scene.",
        working_principle="Locates symmetric high-energy peaks in the 2D FFT spectrum and attenuates them with a Gaussian notch-reject mask.",
        formula="H_notch(u,v) = Π (1 - exp(-D_k²(u,v) / 2r²))",
        application="Scanned halftone removal, MRI RF interference cleanup, and astronomy.",
    ),
    # E. Image Segmentation and Edge Detection
    "seg_point": EducationalGuide(
        definition="Identifies isolated single-pixel intensity spikes that differ sharply from their surroundings.",
        purpose="Detects tiny bright/dark anomalies, stars, or dust specks.",
        working_principle="Convolves with an 8-neighbor Laplacian point mask and thresholds |R| ≥ T.",
        formula="R = 8·f(x,y) - Σ_{neighbors} f",
        application="PCB solder defect detection and astronomical star detection.",
    ),
    "seg_line": EducationalGuide(
        definition="Detects thin 1-pixel-wide straight lines at 0°, 90°, +45°, or −45° orientations.",
        purpose="Extracts linear structures such as roads, scratches, or fibers.",
        working_principle="Convolves the image with directional 3×3 line masks and thresholds the maximum response.",
        formula="R_i = Σ w_i(s,t) · f(x+s, y+t),  |R_i| ≥ T",
        application="Crack inspection in concrete, fiber tracking, and fingerprint ridge analysis.",
    ),
    "seg_sobel": EducationalGuide(
        definition="A first-order gradient edge detector using weighted 3×3 horizontal and vertical kernels.",
        purpose="Finds object boundaries while providing slight smoothing against noise.",
        working_principle="Computes Gx and Gy derivatives and combines them into gradient magnitude.",
        formula="G = √(Gx² + Gy²)",
        application="Lane detection, industrial part gauging, and document boundary detection.",
    ),
    "seg_prewitt": EducationalGuide(
        definition="A first-order gradient operator using uniform 3×3 directional derivative masks.",
        purpose="Detects horizontal and vertical edges with equal row/column weighting.",
        working_principle="Convolves with [-1, 0, +1] masks along x and y and thresholds magnitude.",
        formula="G = √(Gx² + Gy²)",
        application="Fast gradient estimation and edge-orientation analysis.",
    ),
    "seg_laplacian": EducationalGuide(
        definition="Detects edges by finding rapid second-order intensity transitions across all directions.",
        purpose="Captures omnidirectional closed edge contours in a single pass.",
        working_principle="Applies the 2D Laplacian operator ∇²f and thresholds high-magnitude responses.",
        formula="∇²f = ∂²f/∂x² + ∂²f/∂y²",
        application="Blob boundary detection and sharpness evaluation.",
    ),
    "seg_canny": EducationalGuide(
        definition="A multi-stage optimal edge detector yielding thin, continuous 1-pixel boundaries.",
        purpose="Produces clean, low-noise edge maps with connected contours.",
        working_principle="Combines Gaussian smoothing, Sobel gradients, non-maximum suppression, and dual-threshold hysteresis.",
        formula="T_low ≤ |∇f| ≤ T_high (hysteresis linking)",
        application="Autonomous vehicle perception, medical organ tracing, and vectorization.",
    ),
    "seg_thresh": EducationalGuide(
        definition="Partitions an image into foreground and background using intensity cutoffs.",
        purpose="Separates objects of interest from background for counting or measurement.",
        working_principle="Supports fixed Binary, local Adaptive, and variance-minimizing Otsu thresholding.",
        formula="g(x,y) = 255 if f(x,y) ≥ T else 0",
        application="Document OCR binarization, cell counting, and barcode scanning.",
    ),
    "seg_region_grow": EducationalGuide(
        definition="Builds a connected region outward from a starting seed pixel based on intensity similarity.",
        purpose="Extracts a single connected object or lesion without segmenting unrelated regions.",
        working_principle="Examines 4-connected neighbors around the seed and adds pixels within ±tolerance of the seed value.",
        formula="|f(p) - f(seed)| ≤ Tolerance",
        application="Interactive medical tumor segmentation and magic-wand selection tools.",
    ),
    # F. Color Image Processing
    "col_rgb": EducationalGuide(
        definition="Represents colors as additive combinations of Red, Green, and Blue primary intensities.",
        purpose="Inspects and scales individual R, G, and B sensor channels.",
        working_principle="Each pixel is a 3-tuple (R, G, B) ∈ [0, 255]³.",
        formula="C = r·R + g·G + b·B",
        application="Digital displays, camera sensors, and channel-wise white balancing.",
    ),
    "col_hsv": EducationalGuide(
        definition="Separates color into Hue (tint), Saturation (purity), and Value (brightness).",
        purpose="Makes color analysis intuitive and resilient to illumination changes.",
        working_principle="Maps the RGB cube onto a cylindrical coordinate system.",
        formula="V = max(R,G,B),  S = (V - min)/V",
        application="Color-based object tracking and artistic color pickers.",
    ),
    "col_hsl": EducationalGuide(
        definition="Represents color via Hue, Saturation, and Lightness (where pure white has L = 1).",
        purpose="Provides symmetric control over tinting toward white or shading toward black.",
        working_principle="Transforms RGB into a bi-cone cylindrical model centered on neutral gray.",
        formula="L = (max(R,G,B) + min(R,G,B)) / 2",
        application="Web CSS color manipulation and graphic design tools.",
    ),
    "col_lab": EducationalGuide(
        definition="A perceptually uniform color space separating Lightness (L*) from opponent colors (a*, b*).",
        purpose="Allows enhancing brightness/contrast on L* without distorting color hue.",
        working_principle="Converts sRGB through CIE XYZ using non-linear cube-root perceptual scaling.",
        formula="ΔE = √(ΔL*² + Δa*² + Δb*²)",
        application="Print color management and perceptual color difference measurement.",
    ),
    "col_ycrcb": EducationalGuide(
        definition="Separates Luminance (Y) from Red-difference (Cr) and Blue-difference (Cb) chrominance.",
        purpose="Enables chroma subsampling and luminance-only histogram equalization.",
        working_principle="Applies a linear ITU-R BT.601 matrix transformation to RGB.",
        formula="Y = 0.299R + 0.587G + 0.114B",
        application="JPEG image compression and H.264/HEVC video encoding.",
    ),
    "col_pseudo": EducationalGuide(
        definition="Maps grayscale intensity values to distinct false colors using a lookup colormap.",
        purpose="Makes subtle grayscale variations dramatically easier for human eyes to distinguish.",
        working_principle="Assigns each intensity [0, 255] to an RGB triplet from JET, VIRIDIS, TURBO, or INFERNO.",
        formula="RGB(x,y) = LUT[ gray(x,y) ]",
        application="Thermal infrared cameras, weather radar, and elevation maps.",
    ),
    "col_space": EducationalGuide(
        definition="Converts pixel representations between RGB, HSV, HSL, LAB, YCrCb, and Grayscale.",
        purpose="Prepares images for algorithms tailored to specific color models.",
        working_principle="Applies standard OpenCV analytical color-space conversion matrices.",
        formula="T: RGB → Target Space",
        application="Computer vision preprocessing pipelines.",
    ),
    "col_smooth": EducationalGuide(
        definition="Reduces noise in color images without introducing false color bleeding.",
        purpose="Smooths noisy color photos while keeping chromatic edges clean.",
        working_principle="Applies bilateral or Gaussian smoothing across color channels.",
        formula="g_c(x,y) = Σ w(s,t) · f_c(x+s, y+t)",
        application="Portrait retouching and camera ISP denoising.",
    ),
    "col_sharp": EducationalGuide(
        definition="Sharpens details in a color image without creating rainbow color artifacts.",
        purpose="Increases perceived crispness while preserving natural hues.",
        working_principle="Sharpens the luminance channel or applies balanced spatial unsharp masking.",
        formula="L_out = L + α · (L - L_blur)",
        application="Editorial photo enhancement and product photography.",
    ),
    "col_seg": EducationalGuide(
        definition="Segments pixels whose Hue and Saturation fall within a chosen color band.",
        purpose="Isolates colored objects (e.g., red signs, green leaves) from complex backgrounds.",
        working_principle="Converts RGB to HSV and applies a range mask H ∈ [H_min, H_max], S ≥ S_min.",
        formula="Mask(x,y) = 1 if H_min ≤ H ≤ H_max and S ≥ S_min",
        application="Chroma-key green screens, fruit sorting, and robotics.",
    ),
    "col_noise": EducationalGuide(
        definition="Simulates and removes chromatic/luminance noise in 3-channel color images.",
        purpose="Demonstrates how Non-Local Means or Median filtering cleans corrupted color captures.",
        working_principle="Averages patches with similar color structure across a local search window.",
        formula="g(p) = Σ w(p,q) · f(q) / Σ w(p,q)",
        application="High-ISO night photography restoration.",
    ),
    # G. Morphological Processing
    "mrp_erosion": EducationalGuide(
        definition="Shrinks foreground objects and removes small isolated bright specks.",
        purpose="Eliminates tiny foreground noise and separates touching objects.",
        working_principle="A pixel remains 1 only if the entire structuring element B fits inside the foreground A.",
        formula="A ⊖ B = { z | (B)_z ⊆ A }",
        application="Particle separation and PCB trace thinning.",
    ),
    "mrp_dilation": EducationalGuide(
        definition="Expands foreground boundaries and bridges small dark gaps.",
        purpose="Repairs broken strokes, connects fragmented edges, and thickens masks.",
        working_principle="A pixel becomes 1 if at least one element of B overlaps foreground A.",
        formula="A ⊕ B = { z | (B̂)_z ∩ A ≠ ∅ }",
        application="Broken OCR character repair and mask padding.",
    ),
    "mrp_opening": EducationalGuide(
        definition="Applies Erosion followed by Dilation using the same structuring element.",
        purpose="Removes small bright noise specks while preserving the original size of larger objects.",
        working_principle="Erosion deletes small protrusions; Dilation restores surviving objects to original scale.",
        formula="A ∘ B = (A ⊖ B) ⊕ B",
        application="Fingerprint ridge cleaning and cell counting.",
    ),
    "mrp_closing": EducationalGuide(
        definition="Applies Dilation followed by Erosion using the same structuring element.",
        purpose="Fills small dark pinholes and narrow cracks inside foreground objects.",
        working_principle="Dilation bridges interior gaps; Erosion restores the outer boundary.",
        formula="A • B = (A ⊕ B) ⊖ B",
        application="Filling holes in binary segmentation masks.",
    ),
    "mrp_gradient": EducationalGuide(
        definition="Computes the difference between Dilation and Erosion of an image.",
        purpose="Extracts crisp, closed object boundaries of controllable thickness.",
        working_principle="Subtracts the eroded interior from the dilated exterior.",
        formula="Grad(A) = (A ⊕ B) - (A ⊖ B)",
        application="Shape perimeter extraction and cell membrane detection.",
    ),
    "mrp_tophat": EducationalGuide(
        definition="Subtracts the morphologically Opened image from the original image.",
        purpose="Extracts bright features smaller than the structuring element on uneven backgrounds.",
        working_principle="Opening estimates the smooth background; subtracting it leaves small bright objects.",
        formula="TopHat(A) = A - (A ∘ B)",
        application="Detecting bright vessels in uneven retinal scans or text on shaded pages.",
    ),
    "mrp_blackhat": EducationalGuide(
        definition="Subtracts the original image from the morphologically Closed image.",
        purpose="Extracts dark features or holes smaller than the structuring element.",
        working_principle="Closing fills small dark valleys; subtracting the original isolates those dark details.",
        formula="BlackHat(A) = (A • B) - A",
        application="Detecting dark defects, cracks, or dark text on textured surfaces.",
    ),
    # H. Image Feature Extraction
    "feat_shape": EducationalGuide(
        definition="Extracts geometric boundaries, bounding boxes, area, and circularity of objects.",
        purpose="Quantifies object shapes for automated sorting, measurement, and recognition.",
        working_principle="Finds external contours on a binarized edge/threshold map and computes area & perimeter.",
        formula="Circularity = 4π · Area / Perimeter²",
        application="Industrial part inspection, cell morphology analysis, and object counting.",
    ),
    "feat_texture": EducationalGuide(
        definition="Quantifies spatial surface patterns using Gray-Level Co-occurrence Matrices (GLCM).",
        purpose="Distinguishes rough, smooth, periodic, or grainy surfaces mathematically.",
        working_principle="Counts how often pairs of pixel intensities occur at a fixed distance and orientation.",
        formula="Contrast = Σ |i - j|² · P(i,j)",
        application="Material defect detection, satellite land-cover classification, and medical tissue grading.",
    ),
    "feat_points": EducationalGuide(
        definition="Locates distinctive, repeatable corner and keypoint landmarks in an image.",
        purpose="Provides stable anchor points for image alignment, stitching, and object matching.",
        working_principle="Computes local intensity corner responses (Harris) or oriented FAST keypoints with BRIEF descriptors (ORB).",
        formula="R = det(M) - k · (trace(M))²",
        application="Panorama stitching, 3D reconstruction, and robotics visual odometry.",
    ),
}


def get_educational_guide(tech_id: str, fallback_desc: str = "") -> EducationalGuide:
    if tech_id in EDUCATIONAL_GUIDES:
        return EDUCATIONAL_GUIDES[tech_id]
    return EducationalGuide(
        definition=fallback_desc or "Applies a digital image processing transformation.",
        purpose="Enhances, filters, or extracts structural information from an image.",
        working_principle="Processes image pixel arrays using OpenCV and NumPy operators.",
        formula="g(x,y) = T[ f(x,y) ]",
        application="General computer vision and image analysis workflows.",
    )
