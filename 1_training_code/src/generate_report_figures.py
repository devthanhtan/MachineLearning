"""
Generate 8 high-resolution (200 DPI) Vietnamese-labeled report figures & diagrams
from real experimental logs into ./img/ for the Word report & presentation slides.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent.parent
EXP = ROOT / "1_training_code" / "experiments"
SPLITS = ROOT / "1_training_code" / "data_splits"
ART = ROOT / "2_web_app" / "artifacts"
SAMPLES = ROOT / "2_web_app" / "sample_images"
IMG_DIR = ROOT / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
CLASS_VI = ["Nhiều mây\n(cloudy)", "Sương mù\n(foggy)", "Trời mưa\n(rainy)", "Nắng đẹp\n(shine)", "Bình minh\n(sunrise)"]

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid")

INK = "#18181b"
MUTED = "#71717a"
BLUE = "#2563eb"
SLATE = "#64748b"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"


def fig01_pipeline_diagram():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(7, 5.8, "SƠ ĐỒ TỔNG THỂ QUY TRÌNH HUẤN LUYỆN & ĐÓNG GÓI MÔ HÌNH (100% HỌC MÁY TRUYỀN THỐNG)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.text(7, 5.42, "Mọi lựa chọn đều qua thí nghiệm đối chứng công bằng trên cùng 5-Fold StratifiedGroupKFold (không dùng Deep Learning)",
            ha="center", va="center", fontsize=9.2, color=MUTED)

    boxes_top = [
        (0.4, 3.35, 2.8, 1.55, "GĐ 1–2: EDA & Làm sạch", "1,530 ảnh gốc (5 lớp + alien)\n• Loại 101 ảnh trùng (2 rò rỉ)\n• Bảo vệ 28 cụm gần trùng\n• 1,119 Dev / 280 Test / 30 Alien"),
        (3.8, 3.35, 2.9, 1.55, "GĐ 3: Tiền xử lý & Đặc trưng", "• CenterCrop 128×128\n• F1 Màu (105) + F2 Khí quyển (38)\n• F3 Kết cấu (380) + BoVW (64)\n• F4 Không gian Trời/Đất (105)"),
        (7.3, 3.35, 2.9, 1.55, "GĐ 4: Khử đường tắt & Scale", "• Gaussian σ=1.0 (Drop: 0.07%)\n• Yeo-Johnson cho SVM/LogReg\n• Giữ Raw cho LightGBM/XGB\n• Cân bằng lớp class_weight"),
        (10.8, 3.35, 2.8, 1.55, "GĐ 5: So sánh 8 Thuật toán", "6 họ ML · 15 Optuna trials/model\n• LogReg (0.9205) · SVM (0.9137)\n• XGBoost (0.9128) · LGBM (0.9089)\n• ET · RF · GaussianNB · k-NN"),
    ]

    boxes_bot = [
        (0.8, 0.75, 3.7, 1.65, "GĐ 6: Kết hợp Mô hình Theo Tầng", "Nested 4-Fold OOF chống rò rỉ:\n• Soft Voting vs Weighted Voting\n• 2-Layer Stacking & Multi-View\n• 2-Layer Cascade (foggy ↔ rainy)\n→ Tối ưu SLSQP: 50% LGBM + 46.8% SVM + 3.2% LR"),
        (5.15, 0.75, 3.7, 1.65, "GĐ 7A: Rút gọn & Kiểm định Cuối", "• SelectKBest ANOVA: 692 → 200 chiều (-71%)\n• 5-Fold CV: 0.9185 ± 0.0089 (ổn định nhất)\n• Internal Test (280): 91.43% Acc (F1 0.9119)\n• Alien Test (30): 86.67% Acc (LogLoss 0.2534)"),
        (9.5, 0.75, 3.9, 1.65, "GĐ 7B: Đóng gói & Web Demo", "• File: weather_ml_pipeline.joblib (0.89 MB)\n• Thuần CPU (~20–40 ms/ảnh)\n• FastAPI + Giao diện tối giản (2 tab)\n• Upload / Ctrl+V / Webcam + Khuyến nghị\n• Giải thích 3 ảnh đặc trưng & Top 5 yếu tố"),
    ]

    def draw_box(x, y, w, h, title, body, accent=INK, fill="#ffffff"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                      linewidth=1.3, edgecolor=accent, facecolor=fill)
        ax.add_patch(rect)
        ax.text(x + 0.14, y + h - 0.22, title, ha="left", va="center", fontsize=9.2, fontweight="bold", color=accent)
        ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.42, y + h - 0.42], color="#e4e4e7", lw=0.9)
        ax.text(x + 0.14, y + h - 0.54, body, ha="left", va="top", fontsize=7.8, color="#27272a", linespacing=1.35)

    for b in boxes_top:
        draw_box(*b)
    for i, b in enumerate(boxes_bot):
        draw_box(*b, accent=(BLUE if i == 2 else INK), fill=("#f8fafc" if i == 2 else "#ffffff"))

    # Arrows top row
    for x1, x2 in [(3.28, 3.72), (6.78, 7.22), (10.28, 10.72)]:
        ax.annotate("", xy=(x2, 4.12), xytext=(x1, 4.12), arrowprops=dict(arrowstyle="->", lw=1.6, color=INK))
    # Connector from top right to bottom left
    ax.annotate("", xy=(2.65, 2.48), xytext=(12.2, 3.28),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=SLATE, connectionstyle="bar,fraction=-0.08"))
    # Arrows bottom row
    for x1, x2 in [(4.58, 5.07), (8.93, 9.42)]:
        ax.annotate("", xy=(x2, 1.58), xytext=(x1, 1.58), arrowprops=dict(arrowstyle="->", lw=1.6, color=INK))

    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_quy_trinh_tong_the.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig02_eda_overview():
    df = pd.read_csv(EXP / "01_image_metadata.csv")
    main_df = df[(df["split"] == "main") & (~df["is_corrupt"])]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=200)
    palette = ["#64748b", "#94a3b8", "#3b82f6", "#f59e0b", "#ef4444"]

    counts = main_df["label_name"].value_counts().reindex(CLASS_NAMES)
    axes[0, 0].bar(CLASS_VI, counts.values, color=palette, edgecolor=INK, linewidth=0.7)
    for i, v in enumerate(counts.values):
        axes[0, 0].text(i, v + 7, str(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0, 0].set_title("1. Phân bố số lượng ảnh gốc theo 5 lớp (1,500 ảnh)", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Số lượng ảnh")
    axes[0, 0].set_ylim(0, 410)

    axes[0, 1].scatter(main_df["width"], main_df["height"], alpha=0.35, s=16, color=INK)
    axes[0, 1].set_title("2. Phân tán độ phân giải ảnh (158–6,757 px)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Chiều rộng — Width (px)")
    axes[0, 1].set_ylabel("Chiều cao — Height (px)")

    for idx, cls in enumerate(CLASS_NAMES):
        sub = main_df[main_df["label_name"] == cls]
        axes[1, 0].scatter(sub["brightness_mean"], sub["saturation_mean"], alpha=0.45, s=18, label=cls, color=palette[idx])
    axes[1, 0].set_title("3. Độ sáng vs Độ bão hòa (tách rõ shine/sunrise, chồng lấn 3 lớp xám)", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("Độ sáng trung bình (Brightness)")
    axes[1, 0].set_ylabel("Độ bão hòa màu (Saturation)")
    axes[1, 0].legend(frameon=True, fontsize=8.5)

    data_dc = [main_df[main_df["label_name"] == cls]["dark_channel_mean"].values for cls in CLASS_NAMES]
    bp = axes[1, 1].boxplot(data_dc, tick_labels=CLASS_NAMES, patch_artist=True)
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1, 1].set_title("4. Dark Channel Mean theo lớp (chỉ báo sương mù foggy cao nhất)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_ylabel("Dark Channel Mean")

    plt.suptitle("Giai đoạn 1: Khám phá dữ liệu ảnh thời tiết (EDA)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_eda_phan_bo_du_lieu.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig03_cleaning_and_bias():
    meta = pd.read_csv(EXP / "01_image_metadata.csv")
    main_df = meta[(meta["split"] == "main") & (~meta["is_corrupt"])]
    with open(EXP / "02_split_summary.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Left: Original vs Clean vs Dev vs Internal Test per class
    x = np.arange(len(CLASS_NAMES))
    w = 0.25
    orig = [300, 300, 300, 250, 350]
    dev_c = [sp["class_dist_dev"][c] for c in CLASS_NAMES]
    test_c = [sp["class_dist_internal_test"][c] for c in CLASS_NAMES]

    axes[0].bar(x - w, orig, w, label="Gốc Kaggle (1,500)", color="#cbd5e1", edgecolor=INK, lw=0.6)
    axes[0].bar(x, dev_c, w, label="Dev 5-Fold sạch (1,119)", color=INK, edgecolor=INK, lw=0.6)
    axes[0].bar(x + w, test_c, w, label="Internal Test 20% (280)", color=BLUE, edgecolor=INK, lw=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_VI, fontsize=8.8)
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].set_title("A. Làm sạch (-101 ảnh trùng) & Chia tập StratifiedGroupKFold", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for i in range(5):
        axes[0].text(x[i] - w, orig[i] + 5, str(orig[i]), ha="center", fontsize=7.8)
        axes[0].text(x[i], dev_c[i] + 5, str(dev_c[i]), ha="center", fontsize=7.8, fontweight="bold")
        axes[0].text(x[i] + w, test_c[i] + 5, str(test_c[i]), ha="center", fontsize=7.8, color=BLUE)

    # Right: Median file size (KB) & median width proving dataset source bias!
    med_kb = [main_df[main_df["label_name"] == c]["file_size_kb"].median() for c in CLASS_NAMES]
    med_w = [main_df[main_df["label_name"] == c]["width"].median() for c in CLASS_NAMES]
    colors_b = [AMBER, RED, RED, AMBER, AMBER]
    bars = axes[1].bar(CLASS_VI, med_kb, color=colors_b, edgecolor=INK, lw=0.7, alpha=0.88)
    for i, (kb, pw) in enumerate(zip(med_kb, med_w)):
        axes[1].text(i, kb + 2, f"{kb:.1f} KB\n(~{int(pw)} px)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_ylim(0, max(med_kb) * 1.25)
    axes[1].set_ylabel("Trung vị dung lượng file (KB)")
    axes[1].set_title("B. Phát hiện thiên lệch nguồn ảnh (Metadata-only F1 = 0.456)", fontsize=10.5, fontweight="bold")
    axes[1].annotate("Ảnh lớn, sắc nét\n(dễ gây học vẹt độ nét!)", xy=(1.5, 62), xytext=(2.8, 52),
                     arrowprops=dict(arrowstyle="->", color=RED, lw=1.3), fontsize=8.5, color=RED, fontweight="bold")

    plt.suptitle("Giai đoạn 2 & Kiểm toán dữ liệu: Chống rò rỉ trùng lặp & Phát hiện đường tắt nguồn ảnh", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_lam_sach_va_chia_tap.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig04_stage3_ablation():
    df = pd.read_csv(EXP / "03_preprocessing_features_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Left: Resize + Resolution
    sub_r = df[df["exp_id"].isin(["TN3.1_Resize", "TN3.2_Resolution"])]
    piv_r = sub_r.pivot(index="variant", columns="probe", values="macro_f1_mean").reindex(
        ["letterbox", "direct", "center_crop", "256x256", "128x128"]
    )
    labels_l = ["Letterbox\n(TN3.1)", "Direct\n(TN3.1)", "CenterCrop\n(Chọn TN3.1)", "256×256\n(47.6ms)", "128×128\n(Chọn · 16.5ms)"]
    x = np.arange(len(labels_l))
    w = 0.35
    axes[0].bar(x - w / 2, piv_r["LogReg"], w, label="LogReg (Linear)", color=SLATE, edgecolor=INK, lw=0.6)
    axes[0].bar(x + w / 2, piv_r["LightGBM"], w, label="LightGBM (Tree)", color=INK, edgecolor=INK, lw=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_l, fontsize=8.2)
    axes[0].set_ylim(0.80, 0.94)
    axes[0].set_ylabel("5-Fold Macro-F1")
    axes[0].set_title("A. TN 3.1 (Chiến lược Resize) & TN 3.2 (Độ phân giải)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for i in range(len(labels_l)):
        axes[0].text(x[i] - w / 2, piv_r["LogReg"].iloc[i] + 0.002, f"{piv_r['LogReg'].iloc[i]:.3f}", ha="center", fontsize=7.4)
        axes[0].text(x[i] + w / 2, piv_r["LightGBM"].iloc[i] + 0.002, f"{piv_r['LightGBM'].iloc[i]:.3f}", ha="center", fontsize=7.4, fontweight="bold")

    # Right: Feature progression ablation (TN3.3 + TN3.4)
    order_f = ["F4b_BoVW_ORB64", "F1_Color", "F2_Atmosphere", "F3_Texture", "F1+F2", "F1+F2+F3", "F1+F2+F3+BoVW", "Global+SkyGround"]
    labels_f = ["BoVW\n(64)", "F1 Màu\n(105)", "F2 Khí quyển\n(38)", "F3 Kết cấu\n(380)", "F1+F2\n(143)", "F1+F2+F3\n(523)", "+BoVW\n(587)", "+SkyGround\n(692 · Chọn)"]
    sub_f = df[df["variant"].isin(order_f)].groupby("variant", as_index=False)["macro_f1_mean"].mean().set_index("variant").reindex(order_f)
    vals = sub_f["macro_f1_mean"].values
    cols = ["#cbd5e1"] * 4 + [SLATE, SLATE, BLUE, INK]
    bars = axes[1].barh(labels_f, vals, color=cols, edgecolor=INK, lw=0.6)
    axes[1].set_xlim(0.25, 0.99)
    axes[1].set_xlabel("Trung bình 5-Fold Macro-F1 (LogReg + LightGBM)")
    axes[1].set_title("B. TN 3.3 & 3.4: Bước nhảy hiệu năng khi ghép đặc trưng", fontsize=10.5, fontweight="bold")
    for i, v in enumerate(vals):
        axes[1].text(v + 0.008, i, f"{v:.4f}", va="center", fontsize=8.3, fontweight=("bold" if i == len(vals) - 1 else "normal"))

    plt.suptitle("Giai đoạn 3: Thí nghiệm đối chứng Tiền xử lý & Trích xuất Đặc trưng vật lý", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_ablation_tien_xu_ly_dac_trung.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig05_stage4_antishortcut_scaling():
    df = pd.read_csv(EXP / "04_quality_scaling_reduction_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Left: TN4.0 Anti-Shortcut Stress Test
    s0 = df[df["exp_id"] == "TN4.0_QualityStd"].groupby("variant", as_index=False)[["val_f1_mean", "stress_f1_mean", "shortcut_drop"]].mean()
    s0 = s0.set_index("variant").reindex(["none", "jpeg75_blur", "gaussian_s1"])
    x = np.arange(3)
    w = 0.34
    axes[0].bar(x - w / 2, s0["val_f1_mean"], w, label="Normal Val F1", color=SLATE, edgecolor=INK, lw=0.6)
    axes[0].bar(x + w / 2, s0["stress_f1_mean"], w, label="Stress-Test F1 (xóa độ nét)", color=TEAL, edgecolor=INK, lw=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Ảnh gốc\n(Drop -2.42%)", "JPEG75 + Blur\n(Drop -0.86%)", "Gaussian σ=1.0\n(Chọn · Drop -0.07%)"], fontsize=8.8)
    axes[0].set_ylim(0.86, 0.935)
    axes[0].set_ylabel("Trung bình 5-Fold Macro-F1 (3 họ ML)")
    axes[0].set_title("A. TN 4.0: Kiểm chứng khử lỗi ăn gian độ nét (Stress Test)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for i in range(3):
        axes[0].text(x[i] - w / 2, s0["val_f1_mean"].iloc[i] + 0.0015, f"{s0['val_f1_mean'].iloc[i]:.4f}", ha="center", fontsize=8)
        axes[0].text(x[i] + w / 2, s0["stress_f1_mean"].iloc[i] + 0.0015, f"{s0['stress_f1_mean'].iloc[i]:.4f}", ha="center", fontsize=8, fontweight="bold")

    # Right: TN4.1 Feature Scaling across 3 model families
    s1 = df[df["exp_id"] == "TN4.1_Scaling"].pivot(index="variant", columns="model", values="val_f1_mean").reindex(
        ["none", "robust", "standard", "minmax", "yeo_johnson"]
    )
    x2 = np.arange(5)
    w2 = 0.25
    axes[1].bar(x2 - w2, s1["LogReg"], w2, label="LogReg", color=SLATE, edgecolor=INK, lw=0.6)
    axes[1].bar(x2, s1["SVM_RBF"], w2, label="SVM-RBF", color=BLUE, edgecolor=INK, lw=0.6)
    axes[1].bar(x2 + w2, s1["LightGBM"], w2, label="LightGBM", color=INK, edgecolor=INK, lw=0.6)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Không scale", "Robust\n(SVM vỡ!)", "Standard", "MinMax", "Yeo-Johnson\n(Chọn)"], fontsize=8.5)
    axes[1].set_ylim(0.60, 0.95)
    axes[1].set_ylabel("5-Fold Val Macro-F1")
    axes[1].set_title("B. TN 4.1: Chuẩn hóa đặc trưng công bằng theo từng họ mô hình", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].text(4, s1.loc["yeo_johnson", "SVM_RBF"] + 0.006, "0.9145", ha="center", fontsize=8, fontweight="bold", color=BLUE)

    plt.suptitle("Giai đoạn 4: Đồng nhất chất lượng ảnh (chống học vẹt) & Chuẩn hóa đặc trưng", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_chong_an_gian_va_scaling.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig06_stage5_single_models():
    df = pd.read_csv(EXP / "05_single_models_metrics.csv").sort_values("val_f1_mean", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})

    y_pos = np.arange(len(df))
    labels = [f"{r['model']}\n({r['family']})" for _, r in df.iterrows()]
    h = 0.36
    axes[0].barh(y_pos + h / 2, df["val_f1_mean"], h, xerr=df["val_f1_std"], label="Val Macro-F1 (± Std)",
                 color=INK, edgecolor=INK, lw=0.6, capsize=3)
    axes[0].barh(y_pos - h / 2, df["stress_f1_mean"], h, label="Stress-Test F1", color=TEAL, edgecolor=INK, lw=0.6, alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlim(0.75, 0.96)
    axes[0].set_xlabel("5-Fold Macro-F1")
    axes[0].set_title("A. Xếp hạng 8 thuật toán đơn lẻ (cùng 15 vòng Optuna)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)
    for i, (_, r) in enumerate(df.iterrows()):
        axes[0].text(r["val_f1_mean"] + r["val_f1_std"] + 0.004, i + h / 2, f"{r['val_f1_mean']:.4f}", va="center", fontsize=8, fontweight="bold")

    # Right: Log-Loss (lower is better, cap visual at 2.5)
    ll_colors = [BLUE if v < 0.31 else "#cbd5e1" for v in df["log_loss_mean"]]
    axes[1].barh(y_pos, df["log_loss_mean"], height=0.55, color=ll_colors, edgecolor=INK, lw=0.6)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(df))
    axes[1].set_xlabel("5-Fold Log-Loss (thấp hơn = xác suất tin cậy hơn)")
    axes[1].set_title("B. Chất lượng xác suất (Log-Loss ↓)", fontsize=10.5, fontweight="bold")
    for i, v in enumerate(df["log_loss_mean"]):
        axes[1].text(v + 0.04, i, f"{v:.4f}", va="center", fontsize=8.2, fontweight=("bold" if v < 0.31 else "normal"))
    axes[1].set_xlim(0, 2.75)

    plt.suptitle("Giai đoạn 5: So sánh công bằng 8 thuật toán Học máy truyền thống (6 họ khác nhau)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_so_sanh_8_mo_hinh_don_le.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig07_stage6_7_final_and_compact():
    df7 = pd.read_csv(EXP / "07_final_test_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.45, 1]})

    order = [
        "LogReg", "SVM_RBF", "XGBoost", "LightGBM",
        "Stacking_2Layer_Diverse4", "SoftVoting_Top4",
        "Cascade_2Layer_foggy_rainy", "WeightedVoting_Top4", "WeightedVoting_Compact200"
    ]
    short_names = [
        "LogReg\n(Đơn #1 CV)", "SVM-RBF\n(Đơn #2 CV)", "XGBoost\n(Đơn #3 CV)", "LightGBM\n(Đơn #4 CV)",
        "Stacking 2T\n(692)", "SoftVoting\n(692)", "Cascade 2T\n(692)", "WeightedVoting\n(692)", "Compact-200\n(Chọn · 0.89MB)"
    ]
    sub = df7.set_index("model").reindex(order)
    y = np.arange(len(order))
    h = 0.36
    axes[0].barh(y + h / 2, sub["int_macro_f1"], h, label="Internal Test F1 (280 ảnh)", color=INK, edgecolor=INK, lw=0.6)
    axes[0].barh(y - h / 2, sub["alien_macro_f1"], h, label="External alien_test F1 (30 ảnh)", color=BLUE, edgecolor=INK, lw=0.6, alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_names, fontsize=8.2)
    axes[0].set_xlim(0.70, 0.96)
    axes[0].set_xlabel("Macro-F1 trên 2 tập kiểm thử độc lập")
    axes[0].set_title("A. Đánh giá cuối: Đơn lẻ vs Kết hợp theo tầng vs Bản rút gọn 200", fontsize=10.2, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.2)
    for i, (_, r) in enumerate(sub.iterrows()):
        axes[0].text(r["int_macro_f1"] + 0.003, i + h / 2, f"{r['int_macro_f1']:.3f}", va="center", fontsize=7.5, fontweight="bold")
        axes[0].text(r["alien_macro_f1"] + 0.003, i - h / 2, f"{r['alien_macro_f1']:.3f}", va="center", fontsize=7.5, color=BLUE)

    # Right: Compact 200 vs Full 692 Trade-off (Size & Dims & External Log-Loss)
    metrics_lbl = ["Số chiều\n(÷1000)", "Dung lượng\n(.joblib MB ÷4)", "5-Fold CV\nMacro-F1", "External\nLog-Loss (↓)"]
    v692 = [0.692, 3.40 / 4.0, 0.9147, 0.3185]
    v200 = [0.200, 0.89 / 4.0, 0.9185, 0.2534]
    raw692 = ["692", "3.40 MB", "0.9147", "0.3185"]
    raw200 = ["200 (-71%)", "0.89 MB (-74%)", "0.9185", "0.2534 (Tốt hơn)"]
    x2 = np.arange(4)
    w2 = 0.34
    axes[1].bar(x2 - w2 / 2, v692, w2, label="Bản đầy đủ (692 chiều)", color="#cbd5e1", edgecolor=INK, lw=0.6)
    axes[1].bar(x2 + w2 / 2, v200, w2, label="Bản rút gọn (200 chiều · Chọn)", color=TEAL, edgecolor=INK, lw=0.6)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_lbl, fontsize=8.3)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title("B. Lợi ích bản rút gọn SelectKBest 200 đặc trưng", fontsize=10.2, fontweight="bold")
    axes[1].legend(fontsize=8.2)
    for i in range(4):
        axes[1].text(x2[i] - w2 / 2, v692[i] + 0.025, raw692[i], ha="center", fontsize=7.3, rotation=0)
        axes[1].text(x2[i] + w2 / 2, v200[i] + 0.025, raw200[i], ha="center", fontsize=7.3, fontweight="bold", color=INK)

    plt.suptitle("Giai đoạn 6 & 7: So sánh Mô hình Kết hợp & Đóng gói Bản rút gọn 200 Đặc trưng", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "07_so_sanh_mo_hinh_nhieu_tang_va_rut_gon.png", bbox_inches="tight", facecolor="white")
    plt.close()


def fig08_cm_and_visual_features():
    with open(ART / "dashboard_data.json", "r", encoding="utf-8") as f:
        dash = json.load(f)
    cm_int = np.array(dash["confusion_matrix_internal"])
    cm_ali = np.array(dash["confusion_matrix_alien"])

    fig = plt.figure(figsize=(14, 8.2), dpi=200)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.38, wspace=0.28)

    ax_cm1 = fig.add_subplot(gs[0, :2])
    sns.heatmap(cm_int, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax_cm1, cbar=False, annot_kws={"size": 10, "weight": "bold"})
    ax_cm1.set_title("A. Ma trận nhầm lẫn — Internal Test (280 ảnh · Acc 91.43%)", fontsize=10.8, fontweight="bold")
    ax_cm1.set_xlabel("Dự đoán (Predicted)")
    ax_cm1.set_ylabel("Nhãn thật (True)")

    ax_cm2 = fig.add_subplot(gs[0, 2:])
    sns.heatmap(cm_ali, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax_cm2, cbar=False, annot_kws={"size": 10, "weight": "bold"})
    ax_cm2.set_title("B. Ma trận nhầm lẫn — External alien_test (30 ảnh · Acc 86.67%)", fontsize=10.8, fontweight="bold")
    ax_cm2.set_xlabel("Dự đoán (Predicted)")
    ax_cm2.set_ylabel("Nhãn thật (True)")

    # Bottom row: Visual Feature Pipeline illustration on foggy_1.jpg
    sample_path = SAMPLES / "foggy_1.jpg"
    with Image.open(sample_path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = 128 / min(h, w)
    rz = cv2.resize(rgb, (max(128, int(round(w * scale))), max(128, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    y0, x0 = (rz.shape[0] - 128) // 2, (rz.shape[1] - 128) // 2
    crop = rz[y0 : y0 + 128, x0 : x0 + 128]
    blur = cv2.GaussianBlur(crop, (0, 0), sigmaX=1.0)
    sg = blur.copy()
    sg[63:65, :, :] = 255
    dcp = cv2.erode((blur.astype(np.float32) / 255.0).min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    edges = cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY), 50, 150)

    panels = [
        (rgb, "1. Ảnh gốc đầu vào (foggy_1.jpg)", None),
        (sg, "2. CenterCrop 128 + Gaussian\n& Đường chia Trời / Đất", None),
        (dcp, "3. Bản đồ Dark Channel Prior\n(sáng = sương mù dày)", "gray"),
        (edges, "4. Bản đồ cạnh Canny\n(đo độ sắc nét & kết cấu)", "gray"),
    ]
    for idx, (img_show, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(img_show, cmap=cmap)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Minh chứng đánh giá cuối cùng (WeightedVoting_Compact200) & Cách Học máy nhìn ảnh", fontsize=12.5, fontweight="bold", y=0.99)
    plt.savefig(IMG_DIR / "08_ma_tran_nham_lan_va_minh_hoa_dac_trung.png", bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    fig01_pipeline_diagram()
    fig02_eda_overview()
    fig03_cleaning_and_bias()
    fig04_stage3_ablation()
    fig05_stage4_antishortcut_scaling()
    fig06_stage5_single_models()
    fig07_stage6_7_final_and_compact()
    fig08_cm_and_visual_features()
    files = sorted(IMG_DIR.glob("*.png"))
    print(f"Generated {len(files)} high-res report figures in {IMG_DIR}:")
    for p in files:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
