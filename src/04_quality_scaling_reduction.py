"""
Stage 4: Anti-Shortcut Quality Standardization, Feature Scaling,
Dimensionality Reduction / Feature Selection & Class Balancing Ablations.

All transformations are fit STRICTLY inside each Train fold (zero leakage).
Evaluates both Standard 5-Fold CV AND Anti-Shortcut Stress-Test 5-Fold CV
(where high-res resolution/JPEG cues are erased on Validation images).
"""

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

from features import (
    extract_f1_color,
    extract_f2_atmosphere,
    extract_f3_texture,
    extract_f4_spatial,
    extract_orb_descriptors,
    load_rgb_image,
    preprocess_geometry,
    simulate_stress_degradation,
    standardize_quality,
)

warnings.filterwarnings("ignore")

SPLIT_DIR = Path("data_splits")
EXP_DIR = Path("experiments")
CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
RANDOM_SEED = 42


def extract_all_blocks(raw_imgs: List[np.ndarray], quality_mode: str, is_stress: bool = False):
    f1s, f2s, f3s, sgs, orbs = [], [], [], [], []
    n1 = n2 = n3 = n_sg = None
    t0 = time.perf_counter()
    for rgb in raw_imgs:
        if is_stress:
            rgb = simulate_stress_degradation(rgb, max_side=256, jpeg_q=70)
        img = preprocess_geometry(rgb, size=128, mode="center_crop")
        img = standardize_quality(img, quality_mode=quality_mode)
        v1, n1 = extract_f1_color(img)
        v2, n2 = extract_f2_atmosphere(img)
        v3, n3 = extract_f3_texture(img)
        vsg, n_sg = extract_f4_spatial(img, layout="sky_ground")
        orb = extract_orb_descriptors(img, n_features=120)
        f1s.append(v1)
        f2s.append(v2)
        f3s.append(v3)
        sgs.append(vsg)
        orbs.append(orb)
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / len(raw_imgs)
    X1 = np.nan_to_num(np.vstack(f1s))
    X2 = np.nan_to_num(np.vstack(f2s))
    X3 = np.nan_to_num(np.vstack(f3s))
    Xsg = np.nan_to_num(np.vstack(sgs))
    X_full = np.hstack([X1, X2, X3, Xsg])
    names = n1 + n2 + n3 + n_sg
    return X_full, X1, X2, X3, Xsg, orbs, names, ms_per_img


def build_fold_bovw(
    orbs_normal: List[np.ndarray],
    orbs_stress: List[np.ndarray],
    folds: np.ndarray,
    k: int = 64,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Leakage-free BoVW fit ONLY on train fold, transform train, val-normal, val-stress."""
    out = {}
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        tr_stack = [orbs_normal[i] for i in tr_idx if len(orbs_normal[i]) > 0]
        all_tr = np.vstack(tr_stack)
        rng = np.random.default_rng(RANDOM_SEED + f)
        if len(all_tr) > 40000:
            all_tr = all_tr[rng.choice(len(all_tr), size=40000, replace=False)]
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_SEED + f, batch_size=2048, n_init=3)
        km.fit(all_tr)

        def enc(desc_list, indices):
            mat = np.zeros((len(indices), k), dtype=np.float32)
            for r, idx in enumerate(indices):
                d = desc_list[idx]
                if len(d) > 0:
                    w = km.predict(d)
                    h = np.bincount(w, minlength=k).astype(np.float32)
                    mat[r] = h / (np.linalg.norm(h) + 1e-8)
            return mat

        out[f] = (enc(orbs_normal, tr_idx), enc(orbs_normal, va_idx), enc(orbs_stress, va_idx))
    return out


def make_scaler(name: str):
    if name == "none":
        return None
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "yeo_johnson":
        return PowerTransformer(method="yeo-johnson", standardize=True)
    raise ValueError(name)


def make_reducer(name: str):
    if name == "none":
        return None
    if name == "pca_90":
        return PCA(n_components=0.90, random_state=RANDOM_SEED)
    if name == "pca_95":
        return PCA(n_components=0.95, random_state=RANDOM_SEED)
    if name == "kbest_f_150":
        return SelectKBest(score_func=f_classif, k=150)
    if name == "kbest_f_300":
        return SelectKBest(score_func=f_classif, k=300)
    if name == "kbest_mi_200":
        return SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=RANDOM_SEED), k=200)
    if name == "lda_4":
        return LinearDiscriminantAnalysis(n_components=4)
    raise ValueError(name)


def make_probe_model(model_name: str, class_weight=None):
    if model_name == "LogReg":
        return LogisticRegression(C=0.3, max_iter=1000, class_weight=class_weight, random_state=RANDOM_SEED)
    if model_name == "SVM_RBF":
        return SVC(C=3.0, kernel="rbf", probability=True, class_weight=class_weight, random_state=RANDOM_SEED)
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            class_weight=class_weight,
            random_state=RANDOM_SEED,
            verbosity=-1,
            n_jobs=-1,
        )
    raise ValueError(model_name)


def run_cv_experiment(
    X_norm: np.ndarray,
    X_stress: np.ndarray,
    bovw_folds: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    folds: np.ndarray,
    exp_id: str,
    variant: str,
    models: Tuple[str, ...] = ("LogReg", "SVM_RBF", "LightGBM"),
    scaler_name: str = "standard",
    reducer_name: str = "none",
    balance_mode: str = "none",
) -> List[dict]:
    rows = []
    for mname in models:
        tr_f1s, va_f1s, st_f1s, accs, lls, dims_list = [], [], [], [], [], []
        for f in range(5):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]

            b_tr, b_va, b_st = bovw_folds[f]
            X_tr = np.hstack([X_norm[tr_idx], b_tr])
            X_va = np.hstack([X_norm[va_idx], b_va])
            X_st = np.hstack([X_stress[va_idx], b_st])
            y_tr, y_va = y[tr_idx], y[va_idx]

            # Fit scaler strictly on train fold
            sc = make_scaler(scaler_name)
            if sc is not None:
                X_tr = sc.fit_transform(X_tr)
                X_va = sc.transform(X_va)
                X_st = sc.transform(X_st)
                X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
                X_va = np.nan_to_num(X_va, nan=0.0, posinf=0.0, neginf=0.0)
                X_st = np.nan_to_num(X_st, nan=0.0, posinf=0.0, neginf=0.0)

            # Fit reducer/selector strictly on train fold
            red = make_reducer(reducer_name)
            if red is not None:
                X_tr = red.fit_transform(X_tr, y_tr)
                X_va = red.transform(X_va)
                X_st = red.transform(X_st)

            dims_list.append(X_tr.shape[1])

            # Class balancing strictly on train fold
            cw = "balanced" if balance_mode == "class_weight" else None
            if balance_mode == "smote":
                sm = SMOTE(random_state=RANDOM_SEED + f)
                X_tr_fit, y_tr_fit = sm.fit_resample(X_tr, y_tr)
            else:
                X_tr_fit, y_tr_fit = X_tr, y_tr

            clf = make_probe_model(mname, class_weight=cw)
            clf.fit(X_tr_fit, y_tr_fit)

            tr_pred = clf.predict(X_tr)
            va_prob = clf.predict_proba(X_va)
            va_pred = np.argmax(va_prob, axis=1)
            st_pred = clf.predict(X_st)

            tr_f1s.append(f1_score(y_tr, tr_pred, average="macro"))
            va_f1s.append(f1_score(y_va, va_pred, average="macro"))
            st_f1s.append(f1_score(y_va, st_pred, average="macro"))
            accs.append(accuracy_score(y_va, va_pred))
            lls.append(log_loss(y_va, va_prob, labels=list(range(len(CLASS_NAMES)))))

        tr_m = float(np.mean(tr_f1s))
        va_m = float(np.mean(va_f1s))
        st_m = float(np.mean(st_f1s))
        rows.append(
            {
                "exp_id": exp_id,
                "variant": variant,
                "model": mname,
                "avg_dims": int(round(np.mean(dims_list))),
                "train_f1": round(tr_m, 4),
                "val_f1_mean": round(va_m, 4),
                "val_f1_std": round(float(np.std(va_f1s)), 4),
                "train_val_gap": round(tr_m - va_m, 4),
                "stress_f1_mean": round(st_m, 4),
                "shortcut_drop": round(va_m - st_m, 4),
                "acc_mean": round(float(np.mean(accs)), 4),
                "log_loss_mean": round(float(np.mean(lls)), 4),
            }
        )
    return rows


def main():
    dev_df = pd.read_csv(SPLIT_DIR / "dev_folds.csv")
    y = dev_df["label_id"].values
    folds = dev_df["fold"].values
    paths = dev_df["path"].tolist()

    print(f"Loading {len(paths)} Dev images...")
    raw_imgs = [load_rgb_image(p) for p in paths]
    all_rows: List[dict] = []

    # =========================================================================
    # TN 4.0: Domain Quality Standardization (Anti-Shortcut Benchmark)
    # =========================================================================
    print("\n=== TN 4.0: Quality Standardization & Anti-Shortcut Stress Test ===")
    quality_cache = {}
    q_scores = {}
    for qmode in ("none", "gaussian_s1", "jpeg75_blur"):
        X_n, X1, X2, X3, Xsg, orbs_n, names, ms_img = extract_all_blocks(raw_imgs, quality_mode=qmode, is_stress=False)
        X_s, _, _, _, _, orbs_s, _, _ = extract_all_blocks(raw_imgs, quality_mode=qmode, is_stress=True)
        bovw_f = build_fold_bovw(orbs_n, orbs_s, folds, k=64)
        quality_cache[qmode] = (X_n, X_s, X1, X2, X3, Xsg, bovw_f, names, ms_img)

        rows = run_cv_experiment(X_n, X_s, bovw_f, y, folds, "TN4.0_QualityStd", qmode, scaler_name="standard")
        all_rows.extend(rows)
        avg_val = float(np.mean([r["val_f1_mean"] for r in rows]))
        avg_stress = float(np.mean([r["stress_f1_mean"] for r in rows]))
        avg_drop = float(np.mean([r["shortcut_drop"] for r in rows]))
        # Combined honest score: prioritize Stress-Test generalization + Normal CV
        q_scores[qmode] = (avg_stress, avg_val, avg_drop)
        print(f"  {qmode:13s} | Normal F1={avg_val:.4f} | Stress F1={avg_stress:.4f} | Drop={avg_drop:+.4f} | {ms_img:.1f} ms/img")
        for r in rows:
            print(f"     - {r['model']:8s}: Val={r['val_f1_mean']:.4f} | Stress={r['stress_f1_mean']:.4f} | Drop={r['shortcut_drop']:+.4f} | Gap={r['train_val_gap']:.4f}")

    # Pick winner by highest Stress-Test F1 (anti-shortcut honesty!)
    best_qmode = max(q_scores, key=lambda k: q_scores[k][0])
    print(f"  => Winner TN 4.0 (Anti-Shortcut): {best_qmode} (Stress F1={q_scores[best_qmode][0]:.4f}, Normal F1={q_scores[best_qmode][1]:.4f})")

    X_n, X_s, X1, X2, X3, Xsg, bovw_f, names, ms_img = quality_cache[best_qmode]

    # =========================================================================
    # TN 4.1: Feature Scaling Ablation (Fair per model family)
    # =========================================================================
    print(f"\n=== TN 4.1: Feature Scaling (quality={best_qmode}) ===")
    scaler_scores_linear_svm = {}
    for sc_name in ("none", "standard", "robust", "minmax", "yeo_johnson"):
        rows = run_cv_experiment(X_n, X_s, bovw_f, y, folds, "TN4.1_Scaling", sc_name, scaler_name=sc_name)
        all_rows.extend(rows)
        lr_f1 = rows[0]["val_f1_mean"]
        svm_f1 = rows[1]["val_f1_mean"]
        lgb_f1 = rows[2]["val_f1_mean"]
        scaler_scores_linear_svm[sc_name] = 0.5 * (lr_f1 + svm_f1)
        print(f"  {sc_name:12s} | LogReg={lr_f1:.4f} | SVM={svm_f1:.4f} | LGBM={lgb_f1:.4f} | StressAvg={np.mean([r['stress_f1_mean'] for r in rows]):.4f}")

    best_scaler = max(scaler_scores_linear_svm, key=scaler_scores_linear_svm.get)
    print(f"  => Winner TN 4.1 (for scale-sensitive models): {best_scaler}")

    # =========================================================================
    # TN 4.2: Dimensionality Reduction & Feature Selection (692 dims -> compact)
    # =========================================================================
    print(f"\n=== TN 4.2: Dimensionality Reduction & Feature Selection (scaler={best_scaler}) ===")
    red_scores = {}
    for red_name in ("none", "pca_90", "pca_95", "kbest_f_150", "kbest_f_300", "kbest_mi_200", "lda_4"):
        rows = run_cv_experiment(
            X_n, X_s, bovw_f, y, folds, "TN4.2_DimReduction", red_name, scaler_name=best_scaler, reducer_name=red_name
        )
        all_rows.extend(rows)
        avg_val = float(np.mean([r["val_f1_mean"] for r in rows]))
        avg_st = float(np.mean([r["stress_f1_mean"] for r in rows]))
        avg_gap = float(np.mean([r["train_val_gap"] for r in rows]))
        red_scores[red_name] = (avg_val, avg_st, avg_gap)
        print(
            f"  {red_name:13s} | dim={rows[0]['avg_dims']:3d} | AvgVal={avg_val:.4f} | AvgStress={avg_st:.4f} | AvgGap={avg_gap:.4f} "
            f"| LR={rows[0]['val_f1_mean']:.4f} SVM={rows[1]['val_f1_mean']:.4f} LGBM={rows[2]['val_f1_mean']:.4f}"
        )

    best_reducer = max(red_scores, key=lambda k: red_scores[k][0])
    print(f"  => Winner TN 4.2: {best_reducer} (AvgVal={red_scores[best_reducer][0]:.4f}, AvgStress={red_scores[best_reducer][1]:.4f})")

    # =========================================================================
    # TN 4.3: Class Imbalance Handling
    # =========================================================================
    print(f"\n=== TN 4.3: Class Imbalance Handling (reducer={best_reducer}) ===")
    bal_scores = {}
    for bal in ("none", "class_weight", "smote"):
        rows = run_cv_experiment(
            X_n, X_s, bovw_f, y, folds, "TN4.3_ClassBalance", bal,
            scaler_name=best_scaler, reducer_name=best_reducer, balance_mode=bal
        )
        all_rows.extend(rows)
        avg_val = float(np.mean([r["val_f1_mean"] for r in rows]))
        bal_scores[bal] = avg_val
        print(
            f"  {bal:13s} | AvgVal={avg_val:.4f} | LR={rows[0]['val_f1_mean']:.4f} SVM={rows[1]['val_f1_mean']:.4f} LGBM={rows[2]['val_f1_mean']:.4f}"
        )

    best_balance = max(bal_scores, key=bal_scores.get)
    print(f"  => Winner TN 4.3: {best_balance} (AvgVal={bal_scores[best_balance]:.4f})")

    # Save full metrics & winning config
    pd.DataFrame(all_rows).to_csv(EXP_DIR / "04_quality_scaling_reduction_metrics.csv", index=False)
    win4 = {
        "quality_mode": best_qmode,
        "best_scaler": best_scaler,
        "best_reducer": best_reducer,
        "best_balance": best_balance,
        "extract_ms_per_img": round(ms_img, 2),
        "tn4_0_summary": {k: {"stress_f1": round(v[0], 4), "normal_f1": round(v[1], 4), "drop": round(v[2], 4)} for k, v in q_scores.items()},
    }
    with open(EXP_DIR / "04_winning_config.json", "w", encoding="utf-8") as f:
        json.dump(win4, f, indent=2, ensure_ascii=False)

    # Save clean standardized Dev features + per-fold BoVW for Stages 5 & 6
    bovw_save = {}
    for f in range(5):
        bovw_save[f"bovw_tr_f{f}"] = bovw_f[f][0]
        bovw_save[f"bovw_va_f{f}"] = bovw_f[f][1]
        bovw_save[f"bovw_st_f{f}"] = bovw_f[f][2]

    np.savez_compressed(
        EXP_DIR / "cache_dev_stage4_clean.npz",
        X_norm=X_n.astype(np.float32),
        X_stress=X_s.astype(np.float32),
        X_f1=X1.astype(np.float32),
        X_f2=X2.astype(np.float32),
        X_f3=X3.astype(np.float32),
        X_sg=Xsg.astype(np.float32),
        y=y.astype(np.int32),
        folds=folds.astype(np.int32),
        feature_names=np.array(names, dtype=object),
        **bovw_save,
    )
    print("\nSaved experiments/04_quality_scaling_reduction_metrics.csv, 04_winning_config.json, and cache_dev_stage4_clean.npz.")


if __name__ == "__main__":
    main()
