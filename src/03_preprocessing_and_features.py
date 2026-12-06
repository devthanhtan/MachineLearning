"""
Stage 3: Controlled Preprocessing & Feature Engineering Ablation Experiments
- TN 3.1: Resize strategy (direct vs letterbox vs center_crop)
- TN 3.2: Image resolution (128x128 vs 256x256)
- TN 3.3: Feature group ablation (F1, F2, F3, BoVW, combinations)
- TN 3.4: Spatial layout ablation (Global vs Sky/Ground vs 2x2 Grid)

Evaluated fairly on the exact same 5-Fold CV (data_splits/dev_folds.csv)
using two complementary probes:
  - Probe-L: StandardScaler + LogisticRegression (linear)
  - Probe-T: LightGBM (non-linear tree boosting)
"""

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    extract_f1_color,
    extract_f2_atmosphere,
    extract_f3_texture,
    extract_f4_spatial,
    extract_orb_descriptors,
    load_rgb_image,
    preprocess_geometry,
)

warnings.filterwarnings("ignore")

SPLIT_DIR = Path("data_splits")
EXP_DIR = Path("experiments")
EXP_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
RANDOM_SEED = 42


def evaluate_5fold(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    exp_id: str,
    variant: str,
    extract_ms_per_img: float,
    orb_descs: List[np.ndarray] | None = None,
    bovw_k: int = 64,
) -> List[dict]:
    """Evaluate a feature matrix on fixed 5-Fold CV with Probe-L and Probe-T."""
    results = []
    probes = [
        (
            "LogReg",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)),
                ]
            ),
        ),
        (
            "LightGBM",
            lambda: LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                random_state=RANDOM_SEED,
                verbosity=-1,
                n_jobs=-1,
            ),
        ),
    ]

    # Precompute leakage-free BoVW per fold if requested
    bovw_per_fold: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if orb_descs is not None:
        for f in range(5):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            tr_stack = [orb_descs[i] for i in tr_idx if len(orb_descs[i]) > 0]
            all_tr = np.vstack(tr_stack)
            # Subsample descriptors if huge for speed
            rng = np.random.default_rng(RANDOM_SEED + f)
            if len(all_tr) > 40000:
                sel = rng.choice(len(all_tr), size=40000, replace=False)
                all_tr = all_tr[sel]
            km = MiniBatchKMeans(n_clusters=bovw_k, random_state=RANDOM_SEED + f, batch_size=2048, n_init=3)
            km.fit(all_tr)

            def encode_subset(indices):
                mat = np.zeros((len(indices), bovw_k), dtype=np.float32)
                for row_i, img_i in enumerate(indices):
                    d = orb_descs[img_i]
                    if len(d) > 0:
                        words = km.predict(d)
                        hist = np.bincount(words, minlength=bovw_k).astype(np.float32)
                        norm = np.linalg.norm(hist) + 1e-8
                        mat[row_i] = hist / norm
                return mat

            bovw_per_fold[f] = (encode_subset(tr_idx), encode_subset(va_idx))

    for probe_name, make_model in probes:
        f1s, accs, lls = [], [], []
        oof_preds = np.zeros(len(y), dtype=np.int32)
        oof_probs = np.zeros((len(y), len(CLASS_NAMES)), dtype=np.float64)

        for f in range(5):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]

            if orb_descs is not None:
                b_tr, b_va = bovw_per_fold[f]
                X_tr = np.hstack([X[tr_idx], b_tr]) if X.shape[1] > 0 else b_tr
                X_va = np.hstack([X[va_idx], b_va]) if X.shape[1] > 0 else b_va
            else:
                X_tr, X_va = X[tr_idx], X[va_idx]

            model = make_model()
            model.fit(X_tr, y[tr_idx])
            probs = model.predict_proba(X_va)
            preds = np.argmax(probs, axis=1)

            oof_preds[va_idx] = preds
            oof_probs[va_idx] = probs
            f1s.append(f1_score(y[va_idx], preds, average="macro"))
            accs.append(accuracy_score(y[va_idx], preds))
            lls.append(log_loss(y[va_idx], probs, labels=list(range(len(CLASS_NAMES)))))

        per_cls_f1 = f1_score(y, oof_preds, average=None, labels=list(range(len(CLASS_NAMES))))
        n_dims = X.shape[1] + (bovw_k if orb_descs is not None else 0)
        results.append(
            {
                "exp_id": exp_id,
                "variant": variant,
                "probe": probe_name,
                "n_dims": int(n_dims),
                "extract_ms_img": round(extract_ms_per_img, 2),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
                "acc_mean": round(float(np.mean(accs)), 4),
                "acc_std": round(float(np.std(accs)), 4),
                "log_loss_mean": round(float(np.mean(lls)), 4),
                "f1_cloudy": round(float(per_cls_f1[0]), 4),
                "f1_foggy": round(float(per_cls_f1[1]), 4),
                "f1_rainy": round(float(per_cls_f1[2]), 4),
                "f1_shine": round(float(per_cls_f1[3]), 4),
                "f1_sunrise": round(float(per_cls_f1[4]), 4),
            }
        )
    return results


def avg_probe_f1(rows: List[dict]) -> float:
    return float(np.mean([r["macro_f1_mean"] for r in rows]))


def main():
    dev_df = pd.read_csv(SPLIT_DIR / "dev_folds.csv")
    y = dev_df["label_id"].values
    folds = dev_df["fold"].values
    paths = dev_df["path"].tolist()
    n_imgs = len(paths)

    print(f"Loading {n_imgs} Dev images into RAM once for fair speed & reproducibility...")
    t0 = time.perf_counter()
    raw_imgs = [load_rgb_image(p) for p in paths]
    print(f"Loaded {n_imgs} images in {time.perf_counter() - t0:.1f}s.")

    all_rows: List[dict] = []

    # =========================================================================
    # TN 3.1: Resize Strategy (direct vs letterbox vs center_crop) at 128x128
    # =========================================================================
    print("\n--- Running TN 3.1: Resize Strategy (size=128, F1+F2) ---")
    resize_scores = {}
    for mode in ("direct", "letterbox", "center_crop"):
        ts = time.perf_counter()
        feats = []
        for rgb in raw_imgs:
            img = preprocess_geometry(rgb, size=128, mode=mode)
            f1, _ = extract_f1_color(img)
            f2, _ = extract_f2_atmosphere(img)
            feats.append(np.concatenate([f1, f2]))
        elapsed_ms = (time.perf_counter() - ts) * 1000.0 / n_imgs
        X = np.nan_to_num(np.vstack(feats), nan=0.0, posinf=0.0, neginf=0.0)
        rows = evaluate_5fold(X, y, folds, "TN3.1_Resize", mode, elapsed_ms)
        all_rows.extend(rows)
        resize_scores[mode] = avg_probe_f1(rows)
        print(f"  {mode:12s} | Avg Macro-F1={resize_scores[mode]:.4f} | LogReg={rows[0]['macro_f1_mean']:.4f} | LGBM={rows[1]['macro_f1_mean']:.4f} | {elapsed_ms:.2f} ms/img")

    best_resize = max(resize_scores, key=resize_scores.get)
    print(f"  => Winner TN 3.1: {best_resize} (Avg Macro-F1={resize_scores[best_resize]:.4f})")

    # =========================================================================
    # TN 3.2: Image Resolution (128x128 vs 256x256) with winning resize mode
    # =========================================================================
    print(f"\n--- Running TN 3.2: Resolution (mode={best_resize}, F1+F2+F3) ---")
    res_scores = {}
    cached_by_size = {}
    for size in (128, 256):
        ts = time.perf_counter()
        pre_imgs = [preprocess_geometry(rgb, size=size, mode=best_resize) for rgb in raw_imgs]
        f1_list, f2_list, f3_list = [], [], []
        n1 = n2 = n3 = None
        for img in pre_imgs:
            v1, n1 = extract_f1_color(img)
            v2, n2 = extract_f2_atmosphere(img)
            v3, n3 = extract_f3_texture(img)
            f1_list.append(v1)
            f2_list.append(v2)
            f3_list.append(v3)
        elapsed_ms = (time.perf_counter() - ts) * 1000.0 / n_imgs
        X1 = np.nan_to_num(np.vstack(f1_list))
        X2 = np.nan_to_num(np.vstack(f2_list))
        X3 = np.nan_to_num(np.vstack(f3_list))
        X123 = np.hstack([X1, X2, X3])
        cached_by_size[size] = (pre_imgs, X1, X2, X3, n1, n2, n3, elapsed_ms)

        rows = evaluate_5fold(X123, y, folds, "TN3.2_Resolution", f"{size}x{size}", elapsed_ms)
        all_rows.extend(rows)
        res_scores[size] = avg_probe_f1(rows)
        print(f"  {size}x{size}     | Avg Macro-F1={res_scores[size]:.4f} | LogReg={rows[0]['macro_f1_mean']:.4f} | LGBM={rows[1]['macro_f1_mean']:.4f} | {elapsed_ms:.2f} ms/img")

    best_size = max(res_scores, key=res_scores.get)
    print(f"  => Winner TN 3.2: {best_size}x{best_size} (Avg Macro-F1={res_scores[best_size]:.4f})")

    pre_imgs, X1, X2, X3, n1, n2, n3, base_ms = cached_by_size[best_size]

    # Extract ORB descriptors once for BoVW ablation (fit strictly inside each fold!)
    ts_orb = time.perf_counter()
    orb_descs = [extract_orb_descriptors(img, n_features=120) for img in pre_imgs]
    orb_ms = (time.perf_counter() - ts_orb) * 1000.0 / n_imgs

    # =========================================================================
    # TN 3.3: Feature Group Ablation (F1, F2, F3, BoVW, and Combinations)
    # =========================================================================
    print(f"\n--- Running TN 3.3: Feature Group Ablation ({best_resize}, {best_size}x{best_size}) ---")
    combos = [
        ("F1_Color", X1, None, base_ms * 0.25),
        ("F2_Atmosphere", X2, None, base_ms * 0.25),
        ("F3_Texture", X3, None, base_ms * 0.50),
        ("F4b_BoVW_ORB64", np.empty((n_imgs, 0), dtype=np.float32), orb_descs, orb_ms),
        ("F1+F2", np.hstack([X1, X2]), None, base_ms * 0.50),
        ("F1+F2+F3", np.hstack([X1, X2, X3]), None, base_ms),
        ("F1+F2+F3+BoVW", np.hstack([X1, X2, X3]), orb_descs, base_ms + orb_ms),
    ]
    combo_scores = {}
    for cname, Xc, orb_c, ms_c in combos:
        rows = evaluate_5fold(Xc, y, folds, "TN3.3_FeatureGroups", cname, ms_c, orb_descs=orb_c)
        all_rows.extend(rows)
        combo_scores[cname] = avg_probe_f1(rows)
        print(f"  {cname:16s} | dim={rows[0]['n_dims']:3d} | Avg Macro-F1={combo_scores[cname]:.4f} | LogReg={rows[0]['macro_f1_mean']:.4f} | LGBM={rows[1]['macro_f1_mean']:.4f}")

    best_combo = max(combo_scores, key=combo_scores.get)
    use_bovw = "BoVW" in best_combo
    print(f"  => Winner TN 3.3: {best_combo} (Avg Macro-F1={combo_scores[best_combo]:.4f})")

    # Build base matrix from TN 3.3 winner
    base_X = np.hstack([X1, X2, X3])
    base_names = n1 + n2 + n3
    base_orb = orb_descs if use_bovw else None
    base_time = base_ms + (orb_ms if use_bovw else 0.0)
    if best_combo == "F1+F2":
        base_X = np.hstack([X1, X2])
        base_names = n1 + n2
        base_time = base_ms * 0.5

    # =========================================================================
    # TN 3.4: Spatial Layout Ablation (Global vs Sky/Ground vs 2x2 Grid vs Both)
    # =========================================================================
    print("\n--- Running TN 3.4: Spatial Layout Ablation ---")
    ts_sg = time.perf_counter()
    sg_list = []
    n_sg = None
    for img in pre_imgs:
        v, n_sg = extract_f4_spatial(img, layout="sky_ground")
        sg_list.append(v)
    sg_ms = (time.perf_counter() - ts_sg) * 1000.0 / n_imgs
    X_sg = np.nan_to_num(np.vstack(sg_list))

    ts_g2 = time.perf_counter()
    g2_list = []
    n_g2 = None
    for img in pre_imgs:
        v, n_g2 = extract_f4_spatial(img, layout="grid_2x2")
        g2_list.append(v)
    g2_ms = (time.perf_counter() - ts_g2) * 1000.0 / n_imgs
    X_g2 = np.nan_to_num(np.vstack(g2_list))

    spatial_variants = [
        ("Global_only", base_X, base_names, base_time),
        ("Global+SkyGround", np.hstack([base_X, X_sg]), base_names + n_sg, base_time + sg_ms),
        ("Global+Grid2x2", np.hstack([base_X, X_g2]), base_names + n_g2, base_time + g2_ms),
        ("Global+SkyGround+Grid2x2", np.hstack([base_X, X_sg, X_g2]), base_names + n_sg + n_g2, base_time + sg_ms + g2_ms),
    ]
    spatial_scores = {}
    spatial_map = {}
    for sname, Xs, ns, ms_s in spatial_variants:
        rows = evaluate_5fold(Xs, y, folds, "TN3.4_SpatialLayout", sname, ms_s, orb_descs=base_orb)
        all_rows.extend(rows)
        spatial_scores[sname] = avg_probe_f1(rows)
        spatial_map[sname] = (Xs, ns, ms_s)
        print(f"  {sname:26s} | dim={rows[0]['n_dims']:3d} | Avg Macro-F1={spatial_scores[sname]:.4f} | LogReg={rows[0]['macro_f1_mean']:.4f} | LGBM={rows[1]['macro_f1_mean']:.4f} | {ms_s:.2f} ms/img")

    best_spatial = max(spatial_scores, key=spatial_scores.get)
    print(f"  => Winner TN 3.4: {best_spatial} (Avg Macro-F1={spatial_scores[best_spatial]:.4f})")

    # Save full metrics table
    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(EXP_DIR / "03_preprocessing_features_metrics.csv", index=False)

    # Save winning config & cached Dev feature blocks for Stages 4-6
    win_X, win_names, win_ms = spatial_map[best_spatial]
    winning_cfg = {
        "resize_mode": best_resize,
        "image_size": int(best_size),
        "feature_combo": best_combo,
        "use_bovw": bool(use_bovw),
        "spatial_layout": best_spatial,
        "total_non_bovw_dims": int(win_X.shape[1]),
        "extract_ms_per_img": round(win_ms, 2),
        "winner_avg_probe_macro_f1": round(spatial_scores[best_spatial], 4),
    }
    with open(EXP_DIR / "03_winning_config.json", "w", encoding="utf-8") as f:
        json.dump(winning_cfg, f, indent=2, ensure_ascii=False)

    # Cache individual feature blocks on Dev for Multi-View Stacking in Stage 6!
    np.savez_compressed(
        EXP_DIR / "cache_dev_features.npz",
        X_full=win_X.astype(np.float32),
        X_f1=X1.astype(np.float32),
        X_f2=X2.astype(np.float32),
        X_f3=X3.astype(np.float32),
        X_sg=X_sg.astype(np.float32),
        X_g2=X_g2.astype(np.float32),
        y=y.astype(np.int32),
        folds=folds.astype(np.int32),
        feature_names=np.array(win_names, dtype=object),
    )
    print("\nSaved experiments/03_preprocessing_features_metrics.csv, 03_winning_config.json, and cache_dev_features.npz.")


if __name__ == "__main__":
    main()
