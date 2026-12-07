"""
Pure Classical Computer Vision Feature Extraction Library
Used identically across Stages 3-7 and the final Web Demo (100% Training-Serving Parity).
ZERO Deep Learning.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

# Pre-build Gabor filter bank once for speed
def _build_gabor_kernels() -> List[np.ndarray]:
    kernels = []
    for theta in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        for lam in (6.0, 12.0):
            k = cv2.getGaborKernel((15, 15), sigma=3.0, theta=theta, lambd=lam, gamma=0.5, psi=0, ktype=cv2.CV_32F)
            k /= (np.abs(k).sum() + 1e-8)
            kernels.append(k)
    return kernels


GABOR_KERNELS = _build_gabor_kernels()


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load any image format (RGB/RGBA/L/P) with EXIF orientation corrected -> uint8 RGB array."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def preprocess_geometry(rgb: np.ndarray, size: int = 128, mode: str = "direct") -> np.ndarray:
    """
    Resize image to (size, size) using one of 3 controlled strategies:
      - 'direct': direct stretch resize
      - 'letterbox': keep aspect ratio + reflect-101 padding (no artificial black bars)
      - 'center_crop': scale shorter edge to `size`, then center crop
    """
    h, w = rgb.shape[:2]
    if mode == "direct":
        interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
        return cv2.resize(rgb, (size, size), interpolation=interp)

    elif mode == "letterbox":
        scale = size / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
        pad_top = (size - nh) // 2
        pad_bottom = size - nh - pad_top
        pad_left = (size - nw) // 2
        pad_right = size - nw - pad_left
        return cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_REFLECT_101
        )

    elif mode == "center_crop":
        scale = size / min(h, w)
        nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
        y0 = (nh - size) // 2
        x0 = (nw - size) // 2
        return resized[y0 : y0 + size, x0 : x0 + size]

    else:
        raise ValueError(f"Unknown resize mode: {mode}")


def standardize_quality(rgb: np.ndarray, quality_mode: str = "none") -> np.ndarray:
    """
    Domain quality standardization to neutralize dataset resolution/JPEG shortcuts.
      - 'none': keep image as-is
      - 'gaussian_s1': mild Gaussian anti-aliasing (sigma=1.0)
      - 'jpeg75_blur': uniform JPEG q=75 re-encoding + mild Gaussian (sigma=0.8)
    """
    if quality_mode == "none":
        return rgb
    elif quality_mode == "gaussian_s1":
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.0)
    elif quality_mode == "jpeg75_blur":
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=0.8)
    else:
        raise ValueError(f"Unknown quality_mode: {quality_mode}")


def simulate_stress_degradation(rgb: np.ndarray, max_side: int = 256, jpeg_q: int = 70) -> np.ndarray:
    """
    Anti-Shortcut Stress Test: downscale high-res images to <=256px & JPEG q=70
    to erase the original resolution/compression difference between classes.
    """
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return rgb


def _channel_stats(ch: np.ndarray) -> List[float]:
    flat = ch.ravel().astype(np.float32)
    m = float(flat.mean())
    s = float(flat.std())
    sk = float(skew(flat)) if s > 1e-6 else 0.0
    p10, p50, p90 = np.percentile(flat, [10, 50, 90])
    return [m, s, sk, float(p10), float(p50), float(p90)]


# =====================================================================
# F1: Color & Illumination Features (HSV + CIE-Lab + RGB ratios)
# =====================================================================
def extract_f1_color(rgb: np.ndarray, prefix: str = "g") -> Tuple[np.ndarray, List[str]]:
    feats: List[float] = []
    names: List[str] = []

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

    # HSV histograms (16, 8, 8)
    for ch_idx, (bins, rng, cname) in enumerate([(16, [0, 180], "H"), (8, [0, 256], "S"), (8, [0, 256], "V")]):
        hist = cv2.calcHist([hsv], [ch_idx], None, [bins], rng).ravel()
        hist = hist / (hist.sum() + 1e-8)
        feats.extend(hist.tolist())
        names.extend([f"{prefix}_f1_hsv_{cname}_bin{b}" for b in range(bins)])

    # HSV moments
    for ch_idx, (scale, cname) in enumerate([(180.0, "H"), (255.0, "S"), (255.0, "V")]):
        st = _channel_stats(hsv[:, :, ch_idx] / scale)
        feats.extend(st)
        names.extend([f"{prefix}_f1_hsv_{cname}_{k}" for k in ("mean", "std", "skew", "p10", "p50", "p90")])

    # CIE-Lab histograms (8, 8, 8)
    for ch_idx, cname in enumerate(("L", "a", "b")):
        hist = cv2.calcHist([lab], [ch_idx], None, [8], [0, 256]).ravel()
        hist = hist / (hist.sum() + 1e-8)
        feats.extend(hist.tolist())
        names.extend([f"{prefix}_f1_lab_{cname}_bin{b}" for b in range(8)])

    # CIE-Lab moments
    for ch_idx, cname in enumerate(("L", "a", "b")):
        st = _channel_stats(lab[:, :, ch_idx] / 255.0)
        feats.extend(st)
        names.extend([f"{prefix}_f1_lab_{cname}_{k}" for k in ("mean", "std", "skew", "p10", "p50", "p90")])

    # RGB moments & chromatic ratios (blue-sky index, warm-sunrise index)
    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    for ch, cname in ((r, "R"), (g, "G"), (b, "B")):
        m = float(ch.mean())
        s = float(ch.std())
        sk = float(skew(ch.ravel())) if s > 1e-6 else 0.0
        feats.extend([m, s, sk])
        names.extend([f"{prefix}_f1_rgb_{cname}_mean", f"{prefix}_f1_rgb_{cname}_std", f"{prefix}_f1_rgb_{cname}_skew"])

    denom = r + g + b + 1e-6
    warm_idx = (r - b) / denom
    blue_idx = (b - 0.5 * (r + g)) / denom
    feats.extend([float(warm_idx.mean()), float(warm_idx.std()), float(blue_idx.mean()), float(blue_idx.std())])
    names.extend([f"{prefix}_f1_warm_mean", f"{prefix}_f1_warm_std", f"{prefix}_f1_blue_mean", f"{prefix}_f1_blue_std"])

    return np.array(feats, dtype=np.float32), names


# =====================================================================
# F2: Atmospheric Haze, Dark Channel Prior, Contrast, Sharpness & FFT
# =====================================================================
def extract_f2_atmosphere(rgb: np.ndarray, prefix: str = "g") -> Tuple[np.ndarray, List[str]]:
    feats: List[float] = []
    names: List[str] = []

    rgb_f = rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

    # 1. Dark Channel Prior at two patch scales (7x7 and 15x15)
    min_rgb = rgb_f.min(axis=2)
    for ksize in (7, 15):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        dcp = cv2.erode(min_rgb, kernel)
        p10, p50, p90 = np.percentile(dcp, [10, 50, 90])
        feats.extend(
            [
                float(dcp.mean()),
                float(dcp.std()),
                float(p10),
                float(p50),
                float(p90),
                float((dcp > 0.45).mean()),
                float((dcp > 0.65).mean()),
            ]
        )
        names.extend(
            [
                f"{prefix}_f2_dcp{ksize}_mean",
                f"{prefix}_f2_dcp{ksize}_std",
                f"{prefix}_f2_dcp{ksize}_p10",
                f"{prefix}_f2_dcp{ksize}_p50",
                f"{prefix}_f2_dcp{ksize}_p90",
                f"{prefix}_f2_dcp{ksize}_gt45",
                f"{prefix}_f2_dcp{ksize}_gt65",
            ]
        )

    # 2. Haze indicator: Value - Saturation (foggy = high V, low S)
    v_minus_s = hsv[:, :, 2] - hsv[:, :, 1]
    feats.extend([float(v_minus_s.mean()), float(v_minus_s.std()), float(np.percentile(v_minus_s, 90)), float((v_minus_s > 0.4).mean())])
    names.extend([f"{prefix}_f2_vms_mean", f"{prefix}_f2_vms_std", f"{prefix}_f2_vms_p90", f"{prefix}_f2_vms_gt40"])

    # 3. Global & Local Contrast + Entropy
    p05, p95 = np.percentile(gray_f, [5, 95])
    michelson = float((p95 - p05) / (p95 + p05 + 1e-6))
    rms_contrast = float(gray_f.std())
    local_mean = cv2.blur(gray_f, (15, 15))
    local_sq_mean = cv2.blur(gray_f * gray_f, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
    hist_g = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
    hist_g = hist_g / (hist_g.sum() + 1e-8)
    entropy = float(-(hist_g[hist_g > 0] * np.log2(hist_g[hist_g > 0])).sum())
    feats.extend([michelson, rms_contrast, float(local_std.mean()), float(local_std.std()), float(np.percentile(local_std, 90)), entropy])
    names.extend([f"{prefix}_f2_michelson", f"{prefix}_f2_rms_contrast", f"{prefix}_f2_locstd_mean", f"{prefix}_f2_locstd_std", f"{prefix}_f2_locstd_p90", f"{prefix}_f2_entropy"])

    # 4. Sharpness & Edge Density (Laplacian, Sobel, Canny)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F)
    lap_var = float(lap.var())
    lap_abs_mean = float(np.abs(lap).mean())
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edges = cv2.Canny(gray, 50, 150)
    feats.extend([lap_var, lap_abs_mean, float(gmag.mean()), float(gmag.std()), float(np.percentile(gmag, 90)), float((edges > 0).mean())])
    names.extend([f"{prefix}_f2_lap_var", f"{prefix}_f2_lap_abs", f"{prefix}_f2_sobel_mean", f"{prefix}_f2_sobel_std", f"{prefix}_f2_sobel_p90", f"{prefix}_f2_canny_density"])

    # 5. Radial 2D FFT Power Spectrum (4 frequency rings: fog attenuates high frequencies)
    h, w = gray_f.shape
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray_f - gray_f.mean())))
    log_mag = np.log1p(fft_mag)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = np.sqrt(cy ** 2 + cx ** 2) + 1e-6
    r_norm = dist / max_r
    total_energy = float(log_mag.sum()) + 1e-8
    bands = [(0.0, 0.15), (0.15, 0.35), (0.35, 0.65), (0.65, 1.01)]
    for b_idx, (r0, r1) in enumerate(bands):
        mask = (r_norm >= r0) & (r_norm < r1)
        band_vals = log_mag[mask]
        feats.extend([float(band_vals.mean()) if band_vals.size else 0.0, float(band_vals.sum() / total_energy)])
        names.extend([f"{prefix}_f2_fft_b{b_idx}_mean", f"{prefix}_f2_fft_b{b_idx}_ratio"])

    return np.array(feats, dtype=np.float32), names


# =====================================================================
# F3: Texture & Micro-Structure (LBP + GLCM + Compact HOG + Gabor)
# =====================================================================
def extract_f3_texture(rgb: np.ndarray, prefix: str = "g") -> Tuple[np.ndarray, List[str]]:
    feats: List[float] = []
    names: List[str] = []

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. Multi-scale Uniform LBP (R=1,P=8 -> 10 bins; R=2,P=16 -> 18 bins)
    for r, p in ((1, 8), (2, 16)):
        lbp = local_binary_pattern(gray, P=p, R=r, method="uniform")
        n_bins = p + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        feats.extend(hist.astype(np.float32).tolist())
        names.extend([f"{prefix}_f3_lbp_r{r}_b{b}" for b in range(n_bins)])

    # 2. GLCM (16 gray levels, distances 1 & 3, averaged over 4 angles)
    gray_q = (gray // 16).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        vals = graycoprops(glcm, prop)  # shape (2, 4)
        for d_idx, d_val in enumerate((1, 3)):
            feats.append(float(vals[d_idx].mean()))
            names.append(f"{prefix}_f3_glcm_d{d_val}_{prop}")

    # 3. Gabor filter bank responses (8 filters -> mean & std = 16 dims)
    gray_f = gray.astype(np.float32) / 255.0
    for k_idx, kernel in enumerate(GABOR_KERNELS):
        resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
        feats.extend([float(np.abs(resp).mean()), float(resp.std())])
        names.extend([f"{prefix}_f3_gabor{k_idx}_absmean", f"{prefix}_f3_gabor{k_idx}_std"])

    # 4. Compact HOG on 64x64 grayscale -> 324 dims (captures global/structural gradients)
    gray_64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    hog_vec = hog(
        gray_64,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    feats.extend(hog_vec.tolist())
    names.extend([f"{prefix}_f3_hog_{i}" for i in range(len(hog_vec))])

    return np.array(feats, dtype=np.float32), names


# =====================================================================
# F4a: Spatial Layout (Sky vs Ground, or 2x2 Grid)
# =====================================================================
def _extract_compact_region(rgb: np.ndarray, prefix: str) -> Tuple[np.ndarray, List[str]]:
    """Compact physical descriptor for a spatial sub-region (Color + DCP + Sharpness)."""
    feats: List[float] = []
    names: List[str] = []

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    rgb_f = rgb.astype(np.float32) / 255.0
    gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Compact HSV H(8), S(4), V(4) histograms
    for ch_idx, (bins, rng, cname) in enumerate([(8, [0, 180], "H"), (4, [0, 256], "S"), (4, [0, 256], "V")]):
        hist = cv2.calcHist([hsv], [ch_idx], None, [bins], rng).ravel()
        hist = hist / (hist.sum() + 1e-8)
        feats.extend(hist.tolist())
        names.extend([f"{prefix}_hsv_{cname}_b{b}" for b in range(bins)])

    # Compact Lab & HSV means/stds
    for ch_idx, (scale, cname) in enumerate([(180.0, "H"), (255.0, "S"), (255.0, "V")]):
        ch = hsv[:, :, ch_idx].astype(np.float32) / scale
        feats.extend([float(ch.mean()), float(ch.std())])
        names.extend([f"{prefix}_hsv_{cname}_m", f"{prefix}_hsv_{cname}_s"])

    for ch_idx, cname in enumerate(("L", "a", "b")):
        ch = lab[:, :, ch_idx].astype(np.float32) / 255.0
        feats.extend([float(ch.mean()), float(ch.std())])
        names.extend([f"{prefix}_lab_{cname}_m", f"{prefix}_lab_{cname}_s"])

    # Warm & Blue sky ratios
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    denom = r + g + b + 1e-6
    feats.extend([float(((r - b) / denom).mean()), float(((b - 0.5 * (r + g)) / denom).mean())])
    names.extend([f"{prefix}_warm_m", f"{prefix}_blue_m"])

    # DCP + V-S haze + sharpness
    min_rgb = rgb_f.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dcp = cv2.erode(min_rgb, kernel)
    vms = hsv[:, :, 2].astype(np.float32) / 255.0 - hsv[:, :, 1].astype(np.float32) / 255.0
    lap_var = float(cv2.Laplacian(gray_f, cv2.CV_32F).var())
    feats.extend([float(dcp.mean()), float(dcp.std()), float(vms.mean()), float(gray_f.std()), lap_var])
    names.extend([f"{prefix}_dcp_m", f"{prefix}_dcp_s", f"{prefix}_vms_m", f"{prefix}_contrast", f"{prefix}_lapvar"])

    return np.array(feats, dtype=np.float32), names


def extract_f4_spatial(rgb: np.ndarray, layout: str = "sky_ground") -> Tuple[np.ndarray, List[str]]:
    """
    layout:
      - 'sky_ground': Top 50% (Sky) + Bottom 50% (Ground) + (Sky - Ground) diff
      - 'grid_2x2': 4 quadrants (TL, TR, BL, BR)
    """
    h, w = rgb.shape[:2]
    mh, mw = h // 2, w // 2
    if layout == "sky_ground":
        f_top, n_top = _extract_compact_region(rgb[:mh, :], "sky")
        f_bot, n_bot = _extract_compact_region(rgb[mh:, :], "gnd")
        f_diff = f_top - f_bot
        n_diff = [n.replace("sky_", "diff_") for n in n_top]
        return np.concatenate([f_top, f_bot, f_diff]), n_top + n_bot + n_diff
    elif layout == "grid_2x2":
        parts = [
            (rgb[:mh, :mw], "qTL"),
            (rgb[:mh, mw:], "qTR"),
            (rgb[mh:, :mw], "qBL"),
            (rgb[mh:, mw:], "qBR"),
        ]
        fs, ns = [], []
        for crop, pfx in parts:
            f, n = _extract_compact_region(crop, pfx)
            fs.append(f)
            ns.extend(n)
        return np.concatenate(fs), ns
    else:
        raise ValueError(f"Unknown spatial layout: {layout}")


# =====================================================================
# F4b: Raw ORB Keypoint Descriptors for Leakage-Free BoVW (fit per fold)
# =====================================================================
def extract_orb_descriptors(rgb: np.ndarray, n_features: int = 120) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=n_features)
    _, des = orb.detectAndCompute(gray, None)
    if des is None or len(des) == 0:
        return np.empty((0, 32), dtype=np.float32)
    return des.astype(np.float32)


def extract_image_features(
    rgb: np.ndarray,
    size: int = 128,
    resize_mode: str = "direct",
    groups: Tuple[str, ...] = ("F1", "F2", "F3", "F4_sky_ground"),
) -> Tuple[np.ndarray, List[str]]:
    img = preprocess_geometry(rgb, size=size, mode=resize_mode)
    vecs: List[np.ndarray] = []
    names: List[str] = []
    for g in groups:
        if g == "F1":
            v, n = extract_f1_color(img)
        elif g == "F2":
            v, n = extract_f2_atmosphere(img)
        elif g == "F3":
            v, n = extract_f3_texture(img)
        elif g == "F4_sky_ground":
            v, n = extract_f4_spatial(img, layout="sky_ground")
        elif g == "F4_grid_2x2":
            v, n = extract_f4_spatial(img, layout="grid_2x2")
        else:
            raise ValueError(f"Unknown feature group: {g}")
        vecs.append(v)
        names.extend(n)
    out = np.concatenate(vecs)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, names
