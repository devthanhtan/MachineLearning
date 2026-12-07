"""
Minimalist FastAPI Backend for Multiclass Weather Classification (Pure Classical ML)
Uses the exact same preprocessing & feature extraction as Stages 3-7 (100% Training-Serving Parity).
"""

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import List

import cv2
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from features import (
    extract_f1_color,
    extract_f2_atmosphere,
    extract_f3_texture,
    extract_f4_spatial,
    extract_orb_descriptors,
    preprocess_geometry,
    standardize_quality,
)

ART_DIR = APP_DIR / "artifacts"
STATIC_DIR = APP_DIR / "static"
SAMPLES_DIR = APP_DIR / "sample_images"

app = FastAPI(title="Mô hình dự báo thời tiết — Thuần Học máy")

# Load packaged compact 200-feature pure-ML artifact & dashboard metrics once at startup
ARTIFACT = joblib.load(ART_DIR / "weather_ml_pipeline.joblib")
with open(ART_DIR / "dashboard_data.json", "r", encoding="utf-8") as f:
    DASHBOARD = json.load(f)

CLASS_NAMES = ARTIFACT["class_names"]
CLASS_NAMES_VI = ARTIFACT["class_names_vi"]
FEATURE_NAMES = ARTIFACT["feature_names"]
SELECTED_IDX = ARTIFACT.get("selected_indices", None)
BOVW_KM = ARTIFACT["bovw_kmeans"]
PT = ARTIFACT["power_transformer"]
MODELS_L1 = ARTIFACT["models_layer1"]
W_MAP = ARTIFACT["weighted_voting_weights"]

WEATHER_ADVISORY = {
    "cloudy": {
        "summary": "Trời râm mát, nhiều mây che phủ — thuận lợi di chuyển, lưu ý khả năng chuyển mưa nếu mây dày tối.",
        "visibility": "Tốt",
        "action": "Hoạt động ngoài trời bình thường; mang theo áo khoác nhẹ hoặc áo mưa dự phòng.",
    },
    "foggy": {
        "summary": "Tầm nhìn bị hạn chế do sương mù dày — cần cẩn trọng khi tham gia giao thông.",
        "visibility": "Hạn chế",
        "action": "Bật đèn sương mù / đèn cốt, giữ khoảng cách an toàn và giảm tốc độ.",
    },
    "rainy": {
        "summary": "Có mưa, mặt đường trơn trượt và giảm độ bám.",
        "visibility": "Trung bình – thấp",
        "action": "Chuẩn bị áo mưa/ô, giảm tốc độ khi lái xe và tránh các tuyến đường dễ ngập.",
    },
    "shine": {
        "summary": "Trời quang đãng, nắng tốt — điều kiện lý tưởng cho di chuyển và hoạt động ngoài trời.",
        "visibility": "Rất tốt",
        "action": "Thuận lợi di chuyển; che nắng, đeo kính râm nếu cường độ sáng cao.",
    },
    "sunrise": {
        "summary": "Khung giờ bình minh, ánh sáng thấp và có thể chói ngang tầm mắt.",
        "visibility": "Trung bình (ngược sáng)",
        "action": "Chú ý chống chói khi lái xe hướng Đông; không khí sáng sớm thường mát/se lạnh.",
    },
}


def _to_png_data_url(img_rgb_or_gray: np.ndarray) -> str:
    if img_rgb_or_gray.ndim == 2:
        pil = Image.fromarray(img_rgb_or_gray, mode="L")
    else:
        pil = Image.fromarray(img_rgb_or_gray, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_visual_previews(img_128: np.ndarray) -> dict:
    """Build 3 compact 128x128 visual diagnostics showing what the classical ML pipeline sees."""
    # 1. Standardized 128x128 (CenterCrop + Gaussian sigma=1.0)
    b64_prep = _to_png_data_url(img_128)

    # 2. Sky / Ground split visualization (crisp horizontal divider at midpoint)
    sg = img_128.copy()
    mid = sg.shape[0] // 2
    sg[mid - 1 : mid + 1, :, :] = 255
    b64_sg = _to_png_data_url(sg)

    # 3. Dark Channel Prior map (brighter = stronger atmospheric haze/fog)
    min_rgb = (img_128.astype(np.float32) / 255.0).min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dcp = cv2.erode(min_rgb, kernel)
    dcp_u8 = np.clip(dcp * 255.0, 0, 255).astype(np.uint8)
    b64_dcp = _to_png_data_url(dcp_u8)

    return {
        "preprocessed": b64_prep,
        "sky_ground": b64_sg,
        "dark_channel": b64_dcp,
    }


def humanize_feature_name(raw_name: str) -> str:
    """Translate technical feature key into concise Vietnamese physical meaning."""
    prefix_map = {
        "g_": "Toàn ảnh",
        "sky_": "Vùng bầu trời (nửa trên)",
        "gnd_": "Vùng mặt đất (nửa dưới)",
        "diff_": "Chênh lệch Trời − Đất",
    }
    region = "Toàn ảnh"
    body = raw_name
    for p, label in prefix_map.items():
        if raw_name.startswith(p):
            region = label
            body = raw_name[len(p):]
            break

    if "dcp" in body:
        return f"{region}: Kênh tối khí quyển (Dark Channel)"
    if "vms" in body:
        return f"{region}: Chỉ số sương mờ (Độ sáng − Bão hòa)"
    if "warm" in body:
        return f"{region}: Tông màu ấm (Đỏ − Xanh dương)"
    if "blue" in body:
        return f"{region}: Chỉ số xanh bầu trời"
    if "lab_b" in body:
        return f"{region}: Trục màu Vàng/Xanh dương (CIE-Lab b*)"
    if "lab_a" in body:
        return f"{region}: Trục màu Đỏ/Lục (CIE-Lab a*)"
    if "lab_L" in body:
        return f"{region}: Độ sáng cảm nhận (CIE-Lab L*)"
    if "hsv_S" in body:
        return f"{region}: Độ bão hòa màu (HSV-S)"
    if "hsv_V" in body:
        return f"{region}: Cường độ sáng (HSV-V)"
    if "hsv_H" in body:
        return f"{region}: Sắc độ màu (HSV-H)"
    if "fft" in body:
        return f"{region}: Năng lượng phổ tần số (FFT)"
    if "lbp" in body:
        return f"{region}: Vi kết cấu bề mặt (LBP)"
    if "glcm" in body:
        return f"{region}: Tương phản/đồng nhất kết cấu (GLCM)"
    if "gabor" in body:
        return f"{region}: Bộ lọc hướng Gabor (vệt mưa/mây)"
    if "hog" in body:
        return f"{region}: Phân bố hướng cạnh (HOG)"
    if "bovw" in body:
        return "Toàn ảnh: Từ điển điểm đặc trưng cục bộ (BoVW-ORB)"
    if "lap" in body or "sobel" in body or "canny" in body:
        return f"{region}: Độ sắc nét & mật độ cạnh"
    if "contrast" in body or "locstd" in body or "michelson" in body or "entropy" in body:
        return f"{region}: Độ tương phản & Entropy"
    return f"{region}: {body}"


def predict_rgb_image(rgb: np.ndarray, include_visuals: bool = True) -> dict:
    t0 = time.perf_counter()
    orig_h, orig_w = rgb.shape[:2]

    # Exact Stage 3 + Stage 4 winning preprocessing
    img = preprocess_geometry(rgb, size=ARTIFACT["image_size"], mode=ARTIFACT["resize_mode"])
    img = standardize_quality(img, quality_mode=ARTIFACT["quality_mode"])

    v1, _ = extract_f1_color(img)
    v2, _ = extract_f2_atmosphere(img)
    v3, _ = extract_f3_texture(img)
    vsg, _ = extract_f4_spatial(img, layout="sky_ground")
    orb = extract_orb_descriptors(img, n_features=120)

    bovw = np.zeros(64, dtype=np.float32)
    if len(orb) > 0:
        words = BOVW_KM.predict(orb)
        hist = np.bincount(words, minlength=64).astype(np.float32)
        bovw = hist / (np.linalg.norm(hist) + 1e-8)

    x_raw = np.nan_to_num(np.concatenate([v1, v2, v3, vsg, bovw]), nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
    x_yj = np.nan_to_num(PT.transform(x_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Apply SelectKBest 200-feature mask if packaged in compact artifact
    if SELECTED_IDX is not None:
        x_raw_model = x_raw[:, SELECTED_IDX]
        x_yj_model = x_yj[:, SELECTED_IDX]
    else:
        x_raw_model = x_raw
        x_yj_model = x_yj
    extract_ms = (time.perf_counter() - t0) * 1000.0

    # Layer-1 predictions
    t1 = time.perf_counter()
    p_lr = MODELS_L1["LogReg"].predict_proba(x_yj_model)[0]
    p_svm = MODELS_L1["SVM_RBF"].predict_proba(x_yj_model)[0]
    p_lgb = MODELS_L1["LightGBM"].predict_proba(x_raw_model)[0]

    # Layer-2 Weighted Voting
    p_final = W_MAP["LightGBM"] * p_lgb + W_MAP["SVM_RBF"] * p_svm + W_MAP["LogReg"] * p_lr
    p_final = p_final / (p_final.sum() + 1e-12)
    infer_ms = (time.perf_counter() - t1) * 1000.0

    pred_idx = int(np.argmax(p_final))
    pred_name = CLASS_NAMES[pred_idx]
    sorted_idx = np.argsort(p_final)[::-1]
    confidence = float(p_final[pred_idx])
    margin = float(p_final[sorted_idx[0]] - p_final[sorted_idx[1]])
    uncertain = confidence < 0.60 or margin < 0.15

    # Exact additive feature contributions via Linear LogReg weights * Yeo-Johnson features
    lr_clf = MODELS_L1["LogReg"]
    contrib = lr_clf.coef_[pred_idx] * x_yj_model[0]
    grouped_contrib = {}
    for fname, val in zip(FEATURE_NAMES, contrib):
        label = humanize_feature_name(fname)
        grouped_contrib[label] = grouped_contrib.get(label, 0.0) + float(val)

    top_factors = sorted(grouped_contrib.items(), key=lambda kv: kv[1], reverse=True)[:5]
    max_abs = max((abs(v) for _, v in top_factors), default=1.0) or 1.0
    explanations = [
        {"factor": k, "score": round(v, 3), "rel_pct": round(max(0.0, v) / max_abs * 100.0, 1)}
        for k, v in top_factors
        if v > 0
    ]

    # Quick physical stats of image for Inspector
    rgb_f = img.astype(np.float32) / 255.0
    brightness = float((0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]).mean())
    cmax, cmin = rgb_f.max(axis=2), rgb_f.min(axis=2)
    sat = float(np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0).mean())
    dcp = float(cmin.mean())

    advisory = dict(WEATHER_ADVISORY[pred_name])
    if uncertain:
        advisory["transition_note"] = (
            f"Ảnh có dấu hiệu giao thoa với {CLASS_NAMES_VI[CLASS_NAMES[int(sorted_idx[1])]]} — nên theo dõi thêm diễn biến."
        )

    out = {
        "prediction": {
            "label": pred_name,
            "label_vi": CLASS_NAMES_VI[pred_name],
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
            "uncertain": uncertain,
            "runner_up": CLASS_NAMES_VI[CLASS_NAMES[int(sorted_idx[1])]],
        },
        "advisory": advisory,
        "probabilities": [
            {
                "label": CLASS_NAMES[i],
                "label_vi": CLASS_NAMES_VI[CLASS_NAMES[i]],
                "prob": round(float(p_final[i]), 4),
            }
            for i in range(5)
        ],
        "layer_breakdown": [
            {
                "model": "LightGBM (Boosting)",
                "weight": round(float(W_MAP["LightGBM"]), 3),
                "pred_vi": CLASS_NAMES_VI[CLASS_NAMES[int(np.argmax(p_lgb))]],
                "conf": round(float(np.max(p_lgb)), 4),
                "probs": [round(float(x), 4) for x in p_lgb],
            },
            {
                "model": "SVM-RBF (Kernel)",
                "weight": round(float(W_MAP["SVM_RBF"]), 3),
                "pred_vi": CLASS_NAMES_VI[CLASS_NAMES[int(np.argmax(p_svm))]],
                "conf": round(float(np.max(p_svm)), 4),
                "probs": [round(float(x), 4) for x in p_svm],
            },
            {
                "model": "Logistic Regression (Linear)",
                "weight": round(float(W_MAP["LogReg"]), 3),
                "pred_vi": CLASS_NAMES_VI[CLASS_NAMES[int(np.argmax(p_lr))]],
                "conf": round(float(np.max(p_lr)), 4),
                "probs": [round(float(x), 4) for x in p_lr],
            },
        ],
        "explanations": explanations,
        "image_info": {
            "orig_size": f"{orig_w}×{orig_h}",
            "brightness": round(brightness, 3),
            "saturation": round(sat, 3),
            "dark_channel": round(dcp, 3),
        },
        "timing_ms": {
            "extract": round(extract_ms, 2),
            "infer": round(infer_ms, 2),
            "total": round(extract_ms + infer_ms, 2),
        },
    }
    if include_visuals:
        out["visuals"] = build_visual_previews(img)
    return out


def decode_upload(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            return np.asarray(img, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc file ảnh: {exc}")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": ARTIFACT["deployment_model"],
        "pipeline_size_mb": DASHBOARD["pipeline_size_mb"],
        "pure_classical_ml": True,
    }


@app.get("/api/dashboard")
def get_dashboard():
    return JSONResponse(DASHBOARD)


@app.get("/api/samples")
def get_samples():
    manifest = SAMPLES_DIR / "samples.json"
    if manifest.exists():
        with open(manifest, "r", encoding="utf-8") as f:
            return JSONResponse(json.load(f))
    return {"samples": []}


@app.post("/api/predict")
async def predict_single(file: UploadFile = File(...)):
    data = await file.read()
    rgb = decode_upload(data)
    res = predict_rgb_image(rgb)
    res["filename"] = file.filename
    return JSONResponse(res)


@app.post("/api/predict-sample/{filename}")
def predict_sample(filename: str):
    target = (SAMPLES_DIR / filename).resolve()
    if not target.exists() or target.parent != SAMPLES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
    with Image.open(target) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
    res = predict_rgb_image(rgb)
    res["filename"] = filename
    return JSONResponse(res)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
