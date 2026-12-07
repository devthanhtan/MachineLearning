"""
Stage 1: Exploratory Data Analysis (EDA) & Data Quality Audit
Multiclass Weather Dataset (Pure Classical ML Pipeline)
"""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

DATASET_DIR = Path("multiclass-weather-dataset/dataset")
EXP_DIR = Path("experiments")
FIG_DIR = EXP_DIR / "figures"
EXP_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def compute_file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_image(path: Path, split: str, label_name: str, label_id: int) -> dict:
    rec = {
        "path": str(path.as_posix()),
        "filename": path.name,
        "split": split,
        "label_name": label_name,
        "label_id": label_id,
        "ext": path.suffix.lower(),
        "file_size_kb": round(path.stat().st_size / 1024.0, 2),
        "file_md5": compute_file_md5(path),
        "is_corrupt": False,
        "error_msg": "",
    }
    try:
        with Image.open(path) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            rec["orig_mode"] = img.mode
            rec["orig_format"] = img.format or ""
            w, h = img.size
            rec["width"] = w
            rec["height"] = h
            rec["aspect_ratio"] = round(w / h, 4) if h > 0 else np.nan
            rec["pixels"] = w * h

            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            rec["pixel_md5"] = hashlib.md5(arr.tobytes()).hexdigest()
            rec["phash"] = str(imagehash.phash(rgb))
            rec["dhash"] = str(imagehash.dhash(rgb))

            # Basic color & lighting statistics (for EDA understanding)
            arr_f = arr.astype(np.float32) / 255.0
            rec["mean_r"] = round(float(arr_f[:, :, 0].mean()), 4)
            rec["mean_g"] = round(float(arr_f[:, :, 1].mean()), 4)
            rec["mean_b"] = round(float(arr_f[:, :, 2].mean()), 4)

            gray = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
            rec["brightness_mean"] = round(float(gray.mean()), 4)
            rec["contrast_std"] = round(float(gray.std()), 4)

            # HSV saturation & value
            cmax = arr_f.max(axis=2)
            cmin = arr_f.min(axis=2)
            delta = cmax - cmin
            sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
            rec["saturation_mean"] = round(float(sat.mean()), 4)
            rec["dark_channel_mean"] = round(float(cmin.mean()), 4)
    except Exception as e:
        rec["is_corrupt"] = True
        rec["error_msg"] = str(e)
    return rec


def find_duplicates(df: pd.DataFrame, max_hamming: int = 4) -> pd.DataFrame:
    valid = df[~df["is_corrupt"]].reset_index(drop=True)
    p_bits = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in valid["phash"]], dtype=np.uint8)
    d_bits = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in valid["dhash"]], dtype=np.uint8)
    n = len(valid)

    # Vectorized Hamming distance matrix via float32 dot product:
    # For binary vectors a, b in {0, 1}: sum(a != b) = sum(a) + sum(b) - 2 * a.b
    p_f = p_bits.astype(np.float32)
    p_sum = p_f.sum(axis=1, keepdims=True)
    p_dist_mat = np.rint(p_sum + p_sum.T - 2.0 * (p_f @ p_f.T)).astype(np.int32)

    d_f = d_bits.astype(np.float32)
    d_sum = d_f.sum(axis=1, keepdims=True)
    d_dist_mat = np.rint(d_sum + d_sum.T - 2.0 * (d_f @ d_f.T)).astype(np.int32)

    file_md5 = valid["file_md5"].values
    pixel_md5 = valid["pixel_md5"].values

    pairs = []
    # Find candidate pairs (upper triangle)
    iu, ju = np.where(np.triu(p_dist_mat <= max_hamming, k=1))
    cand_set = set(zip(iu.tolist(), ju.tolist()))

    # Also add any exact file or pixel md5 matches
    for col_arr in (file_md5, pixel_md5):
        seen = {}
        for idx, val in enumerate(col_arr):
            if val in seen:
                for prev in seen[val]:
                    cand_set.add((prev, idx))
                seen[val].append(idx)
            else:
                seen[val] = [idx]

    for i, j in sorted(cand_set):
        same_file_md5 = file_md5[i] == file_md5[j]
        same_pixel_md5 = pixel_md5[i] == pixel_md5[j]
        p_dist = int(p_dist_mat[i, j])
        d_dist = int(d_dist_mat[i, j])
        if same_file_md5:
            dup_type = "exact_file"
        elif same_pixel_md5:
            dup_type = "exact_pixel"
        elif p_dist == 0:
            dup_type = "phash_zero"
        else:
            dup_type = "near_duplicate"
        pairs.append(
            {
                "idx_a": int(i),
                "idx_b": int(j),
                "path_a": valid.at[i, "path"],
                "path_b": valid.at[j, "path"],
                "split_a": valid.at[i, "split"],
                "split_b": valid.at[j, "split"],
                "label_a": valid.at[i, "label_name"],
                "label_b": valid.at[j, "label_name"],
                "same_label": valid.at[i, "label_name"] == valid.at[j, "label_name"],
                "same_split": valid.at[i, "split"] == valid.at[j, "split"],
                "phash_dist": p_dist,
                "dhash_dist": d_dist,
                "dup_type": dup_type,
            }
        )
    return pd.DataFrame(pairs)


def make_eda_figure(df: pd.DataFrame) -> None:
    main_df = df[(df["split"] == "main") & (~df["is_corrupt"])]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
    palette = ["#64748b", "#94a3b8", "#3b82f6", "#f59e0b", "#ef4444"]

    # 1. Class distribution
    counts = main_df["label_name"].value_counts().reindex(CLASS_NAMES)
    axes[0, 0].bar(CLASS_NAMES, counts.values, color=palette, edgecolor="#1e293b", linewidth=0.7)
    for i, v in enumerate(counts.values):
        axes[0, 0].text(i, v + 6, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0, 0].set_title("1. Phân bố số lượng ảnh theo lớp (Main Dataset)", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Số lượng ảnh")
    axes[0, 0].set_ylim(0, max(counts.values) * 1.15)

    # 2. Width vs Height
    axes[0, 1].scatter(main_df["width"], main_df["height"], alpha=0.35, s=16, color="#0f172a")
    axes[0, 1].set_title("2. Phân bố kích thước ảnh (Width vs Height)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Width (px)")
    axes[0, 1].set_ylabel("Height (px)")

    # 3. Brightness vs Saturation by class
    for idx, cls in enumerate(CLASS_NAMES):
        sub = main_df[main_df["label_name"] == cls]
        axes[1, 0].scatter(
            sub["brightness_mean"],
            sub["saturation_mean"],
            alpha=0.45,
            s=18,
            label=cls,
            color=palette[idx],
        )
    axes[1, 0].set_title("3. Độ sáng vs Độ bão hòa theo từng lớp", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Brightness Mean")
    axes[1, 0].set_ylabel("Saturation Mean")
    axes[1, 0].legend(frameon=True, fontsize=8)

    # 4. Dark channel mean boxplot by class
    data_dc = [main_df[main_df["label_name"] == cls]["dark_channel_mean"].values for cls in CLASS_NAMES]
    bp = axes[1, 1].boxplot(data_dc, tick_labels=CLASS_NAMES, patch_artist=True)
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1, 1].set_title("4. Phân bố Dark Channel Mean (chỉ báo sương mù/độ mờ)", fontsize=11, fontweight="bold")
    axes[1, 1].set_ylabel("Dark Channel Mean")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_eda_overview.png")
    plt.close()


def main():
    import sys
    meta_path = EXP_DIR / "01_image_metadata.csv"
    dup_path = EXP_DIR / "01_duplicates_report.csv"

    if "--from-cache" in sys.argv and meta_path.exists() and dup_path.exists():
        df = pd.read_csv(meta_path)
        dup_df = pd.read_csv(dup_path)
    else:
        records = []
        # Main dataset (5 folders)
        for cls in CLASS_NAMES:
            cls_dir = DATASET_DIR / cls
            for p in sorted(cls_dir.iterdir()):
                if p.is_file():
                    records.append(analyze_image(p, split="main", label_name=cls, label_id=LABEL_TO_ID[cls]))

        # External alien_test
        test_csv = pd.read_csv(DATASET_DIR / "test.csv")
        for _, row in test_csv.iterrows():
            p = DATASET_DIR / "alien_test" / row["Image_id"]
            lid = int(row["labels"])
            records.append(analyze_image(p, split="alien_test", label_name=ID_TO_LABEL[lid], label_id=lid))

        df = pd.DataFrame(records)
        df.to_csv(meta_path, index=False)

        dup_df = find_duplicates(df, max_hamming=4)
        dup_df.to_csv(dup_path, index=False)

    make_eda_figure(df)

    # Summary statistics
    main_df = df[df["split"] == "main"]
    alien_df = df[df["split"] == "alien_test"]

    summary = {
        "total_images": int(len(df)),
        "main_images": int(len(main_df)),
        "alien_test_images": int(len(alien_df)),
        "corrupt_count": int(df["is_corrupt"].sum()),
        "corrupt_files": df[df["is_corrupt"]]["path"].tolist(),
        "color_modes_main": main_df["orig_mode"].value_counts().to_dict(),
        "color_modes_alien": alien_df["orig_mode"].value_counts().to_dict(),
        "extensions_main": main_df["ext"].value_counts().to_dict(),
        "extensions_alien": alien_df["ext"].value_counts().to_dict(),
        "resolution_stats_main": {
            "width_min": int(main_df["width"].min()),
            "width_median": int(main_df["width"].median()),
            "width_max": int(main_df["width"].max()),
            "height_min": int(main_df["height"].min()),
            "height_median": int(main_df["height"].median()),
            "height_max": int(main_df["height"].max()),
            "aspect_ratio_min": round(float(main_df["aspect_ratio"].min()), 3),
            "aspect_ratio_median": round(float(main_df["aspect_ratio"].median()), 3),
            "aspect_ratio_max": round(float(main_df["aspect_ratio"].max()), 3),
        },
        "class_stats_main": {},
        "duplicates_summary": {
            "total_pairs_le_4": int(len(dup_df)),
            "by_type": dup_df["dup_type"].value_counts().to_dict() if len(dup_df) else {},
            "cross_split_pairs": int((~dup_df["same_split"]).sum()) if len(dup_df) else 0,
            "cross_label_pairs": int((~dup_df["same_label"]).sum()) if len(dup_df) else 0,
            "exact_or_phash0_main": int(
                len(
                    dup_df[
                        (dup_df["split_a"] == "main")
                        & (dup_df["split_b"] == "main")
                        & (dup_df["dup_type"].isin(["exact_file", "exact_pixel", "phash_zero"]))
                    ]
                )
            )
            if len(dup_df)
            else 0,
        },
    }

    for cls in CLASS_NAMES:
        sub = main_df[main_df["label_name"] == cls]
        summary["class_stats_main"][cls] = {
            "count": int(len(sub)),
            "brightness_mean": round(float(sub["brightness_mean"].mean()), 4),
            "contrast_std": round(float(sub["contrast_std"].mean()), 4),
            "saturation_mean": round(float(sub["saturation_mean"].mean()), 4),
            "dark_channel_mean": round(float(sub["dark_channel_mean"].mean()), 4),
        }

    with open(EXP_DIR / "01_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== EDA SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if len(dup_df) > 0:
        print("\n=== TOP DUPLICATE PAIRS (first 25) ===")
        print(
            dup_df[
                ["path_a", "path_b", "label_a", "label_b", "same_split", "phash_dist", "dhash_dist", "dup_type"]
            ]
            .head(25)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
