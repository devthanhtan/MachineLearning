"""
Stage 7: Final Evaluation on Hold-Out Internal Test (280) & Sealed External alien_test (30),
Statistical Significance Tests, Pure-ML Explainability, Error Analysis & Production Packaging.
"""

import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

from features import (
    extract_f1_color,
    extract_f2_atmosphere,
    extract_f3_texture,
    extract_f4_spatial,
    extract_orb_descriptors,
    load_rgb_image,
    preprocess_geometry,
    standardize_quality,
)

warnings.filterwarnings("ignore")

SPLIT_DIR = Path("data_splits")
EXP_DIR = Path("experiments")
FIG_DIR = EXP_DIR / "figures"
ART_DIR = Path("artifacts")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
CLASS_NAMES_VI = {
    "cloudy": "Trời nhiều mây",
    "foggy": "Có sương mù",
    "rainy": "Trời mưa",
    "shine": "Trời nắng đẹp",
    "sunrise": "Bình minh",
}
RANDOM_SEED = 42


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(5, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def extract_dataset_raw(paths: list[str]):
    vecs, orbs = [], []
    names = None
    t0 = time.perf_counter()
    for p in paths:
        rgb = load_rgb_image(p)
        img = preprocess_geometry(rgb, size=128, mode="center_crop")
        img = standardize_quality(img, quality_mode="gaussian_s1")
        v1, n1 = extract_f1_color(img)
        v2, n2 = extract_f2_atmosphere(img)
        v3, n3 = extract_f3_texture(img)
        vsg, nsg = extract_f4_spatial(img, layout="sky_ground")
        orb = extract_orb_descriptors(img, n_features=120)
        vecs.append(np.concatenate([v1, v2, v3, vsg]))
        orbs.append(orb)
        names = n1 + n2 + n3 + nsg
    ms_img = (time.perf_counter() - t0) * 1000.0 / len(paths)
    X = np.nan_to_num(np.vstack(vecs), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return X, orbs, names, ms_img


def encode_bovw(orbs: list[np.ndarray], km: MiniBatchKMeans, k: int = 64) -> np.ndarray:
    mat = np.zeros((len(orbs), k), dtype=np.float32)
    for i, d in enumerate(orbs):
        if len(d) > 0:
            w = km.predict(d)
            h = np.bincount(w, minlength=k).astype(np.float32)
            mat[i] = h / (np.linalg.norm(h) + 1e-8)
    return mat


def make_tuned_model(name: str, best_params: dict):
    p = best_params[name]
    if name == "LogReg":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=1500, random_state=RANDOM_SEED)
    if name == "SVM_RBF":
        return SVC(C=p["C"], gamma=p["gamma"], kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_SEED)
    if name == "LightGBM":
        return LGBMClassifier(**p, class_weight="balanced", random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)
    if name == "XGBoost":
        return XGBClassifier(**p, objective="multi:softprob", num_class=5, eval_metric="mlogloss", random_state=RANDOM_SEED, n_jobs=-1)
    raise ValueError(name)


def fit_model(clf, name: str, X_tr: np.ndarray, y_tr: np.ndarray):
    if name == "XGBoost":
        cnt = np.bincount(y_tr, minlength=5)
        w = len(y_tr) / (5.0 * cnt)
        clf.fit(X_tr, y_tr, sample_weight=w[y_tr])
    else:
        clf.fit(X_tr, y_tr)
    return clf


def eval_split(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    per_c = f1_score(y_true, preds, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "acc": round(float(accuracy_score(y_true, preds)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3, 4])), 4),
        "brier": round(multiclass_brier(y_true, probs), 4),
        "f1_cloudy": round(float(per_c[0]), 4),
        "f1_foggy": round(float(per_c[1]), 4),
        "f1_rainy": round(float(per_c[2]), 4),
        "f1_shine": round(float(per_c[3]), 4),
        "f1_sunrise": round(float(per_c[4]), 4),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b_only = int(np.sum((~corr_a) & corr_b))
    a_only = int(np.sum(corr_a & (~corr_b)))
    n_disc = a_only + b_only
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(a_only, b_only), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": round(pval, 4)}


def main():
    dev_df = pd.read_csv(SPLIT_DIR / "dev_folds.csv")
    int_df = pd.read_csv(SPLIT_DIR / "internal_test.csv")
    alien_df = pd.read_csv(SPLIT_DIR / "alien_test.csv")

    with open(EXP_DIR / "05_best_hyperparams.json", "r", encoding="utf-8") as f:
        best_params = json.load(f)
    with open(EXP_DIR / "06_winning_ensemble.json", "r", encoding="utf-8") as f:
        ens6 = json.load(f)
    oof5 = np.load(EXP_DIR / "05_oof_predictions.npz")
    oof6 = np.load(EXP_DIR / "06_oof_ensembles.npz")

    print("Extracting standardized features (center_crop 128 + gaussian_s1) for Dev, Internal Test, and Alien Test...")
    X_dev_base, orb_dev, base_names, ms_dev = extract_dataset_raw(dev_df["path"].tolist())
    X_int_base, orb_int, _, ms_int = extract_dataset_raw(int_df["path"].tolist())
    X_ali_base, orb_ali, _, ms_ali = extract_dataset_raw(alien_df["path"].tolist())

    y_dev = dev_df["label_id"].values
    y_int = int_df["label_id"].values
    y_ali = alien_df["label_id"].values

    # Fit BoVW MiniBatchKMeans STRICTLY on Dev (1,119 images)
    all_dev_orb = np.vstack([d for d in orb_dev if len(d) > 0])
    rng = np.random.default_rng(RANDOM_SEED)
    if len(all_dev_orb) > 50000:
        all_dev_orb = all_dev_orb[rng.choice(len(all_dev_orb), size=50000, replace=False)]
    bovw_km = MiniBatchKMeans(n_clusters=64, random_state=RANDOM_SEED, batch_size=2048, n_init=3)
    bovw_km.fit(all_dev_orb)

    X_dev_raw = np.hstack([X_dev_base, encode_bovw(orb_dev, bovw_km, 64)])
    X_int_raw = np.hstack([X_int_base, encode_bovw(orb_int, bovw_km, 64)])
    X_ali_raw = np.hstack([X_ali_base, encode_bovw(orb_ali, bovw_km, 64)])
    feature_names = base_names + [f"g_f4_bovw_{i}" for i in range(64)]

    # Fit Yeo-Johnson PowerTransformer STRICTLY on Dev
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    X_dev_yj = np.nan_to_num(pt.fit_transform(X_dev_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_int_yj = np.nan_to_num(pt.transform(X_int_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_ali_yj = np.nan_to_num(pt.transform(X_ali_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Train Final Top-4 Single Models on 100% Dev
    top4 = ["LogReg", "SVM_RBF", "XGBoost", "LightGBM"]
    trained_models = {}
    int_probs = {}
    ali_probs = {}

    for m in top4:
        clf = make_tuned_model(m, best_params)
        Xtr = X_dev_yj if m in ("LogReg", "SVM_RBF") else X_dev_raw
        Xte = X_int_yj if m in ("LogReg", "SVM_RBF") else X_int_raw
        Xal = X_ali_yj if m in ("LogReg", "SVM_RBF") else X_ali_raw
        fit_model(clf, m, Xtr, y_dev)
        trained_models[m] = clf
        int_probs[m] = clf.predict_proba(Xte)
        ali_probs[m] = clf.predict_proba(Xal)

    # Ensemble 1: SoftVoting_Top4
    int_probs["SoftVoting_Top4"] = sum(int_probs[m] for m in top4) / 4.0
    ali_probs["SoftVoting_Top4"] = sum(ali_probs[m] for m in top4) / 4.0

    # Ensemble 2: WeightedVoting_Top4 (using Stage 6 CV-learned weights)
    w_map = ens6["avg_weighted_voting_weights"]
    int_probs["WeightedVoting_Top4"] = sum(w_map[m] * int_probs[m] for m in top4)
    ali_probs["WeightedVoting_Top4"] = sum(w_map[m] * ali_probs[m] for m in top4)

    # Ensemble 3: 2-Layer Stacking_Diverse4 (Meta-Learner fit strictly on Stage 5 Dev OOF!)
    Z_dev_oof = np.hstack([oof5[f"oof_{m}"] for m in top4])
    meta_stack = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
    meta_stack.fit(Z_dev_oof, y_dev)
    int_probs["Stacking_2Layer_Diverse4"] = meta_stack.predict_proba(np.hstack([int_probs[m] for m in top4]))
    ali_probs["Stacking_2Layer_Diverse4"] = meta_stack.predict_proba(np.hstack([ali_probs[m] for m in top4]))

    # Ensemble 4: 2-Layer Cascade Refiner (foggy=1 vs rainy=2) on top of WeightedVoting
    c_a, c_b = 1, 2
    mask_ab = np.isin(y_dev, [c_a, c_b])
    y_ab = (y_dev[mask_ab] == c_b).astype(int)
    cascade_spec = SVC(C=2.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_SEED)
    cascade_spec.fit(X_dev_yj[mask_ab], y_ab)

    def apply_cascade(base_p: np.ndarray, X_yj: np.ndarray) -> np.ndarray:
        out = base_p.copy()
        sp = cascade_spec.predict_proba(X_yj)
        for i in range(len(out)):
            top2 = np.argsort(out[i])[::-1][:2]
            if set(top2.tolist()) == {c_a, c_b}:
                if (out[i, top2[0]] - out[i, top2[1]]) < 0.35:
                    mass = out[i, c_a] + out[i, c_b]
                    out[i, c_a] = 0.5 * out[i, c_a] + 0.5 * mass * sp[i, 0]
                    out[i, c_b] = 0.5 * out[i, c_b] + 0.5 * mass * sp[i, 1]
        return out

    int_probs["Cascade_2Layer_foggy_rainy"] = apply_cascade(int_probs["WeightedVoting_Top4"], X_int_yj)
    ali_probs["Cascade_2Layer_foggy_rainy"] = apply_cascade(ali_probs["WeightedVoting_Top4"], X_ali_yj)

    # Compact 200-feature SelectKBest (ANOVA) version of WeightedVoting_Top4 (strictly fit on Dev!)
    selector_200 = SelectKBest(f_classif, k=200)
    selector_200.fit(X_dev_yj, y_dev)
    sel_idx = selector_200.get_support(indices=True)
    sel_names = [feature_names[i] for i in sel_idx]

    models_c200 = {}
    int_p_c200 = {}
    ali_p_c200 = {}
    for m in ("LogReg", "SVM_RBF", "LightGBM"):
        clf_c = make_tuned_model(m, best_params)
        Xtr_c = X_dev_yj[:, sel_idx] if m in ("LogReg", "SVM_RBF") else X_dev_raw[:, sel_idx]
        Xte_c = X_int_yj[:, sel_idx] if m in ("LogReg", "SVM_RBF") else X_int_raw[:, sel_idx]
        Xal_c = X_ali_yj[:, sel_idx] if m in ("LogReg", "SVM_RBF") else X_ali_raw[:, sel_idx]
        fit_model(clf_c, m, Xtr_c, y_dev)
        models_c200[m] = clf_c
        int_p_c200[m] = clf_c.predict_proba(Xte_c)
        ali_p_c200[m] = clf_c.predict_proba(Xal_c)

    int_probs["WeightedVoting_Compact200"] = (
        w_map["LightGBM"] * int_p_c200["LightGBM"]
        + w_map["SVM_RBF"] * int_p_c200["SVM_RBF"]
        + w_map["LogReg"] * int_p_c200["LogReg"]
    )
    ali_probs["WeightedVoting_Compact200"] = (
        w_map["LightGBM"] * ali_p_c200["LightGBM"]
        + w_map["SVM_RBF"] * ali_p_c200["SVM_RBF"]
        + w_map["LogReg"] * ali_p_c200["LogReg"]
    )

    # Collect Final Comparison Table
    eval_order = [
        ("WeightedVoting_Compact200", "Ensemble (200 đặc trưng)"),
        ("WeightedVoting_Top4", "Ensemble (692 đặc trưng)"),
        ("SoftVoting_Top4", "Ensemble (Equal 692)"),
        ("Cascade_2Layer_foggy_rainy", "2-Layer Cascade (692)"),
        ("Stacking_2Layer_Diverse4", "2-Layer Stacking (692)"),
        ("LightGBM", "Single (#4 CV)"),
        ("SVM_RBF", "Single (#2 CV)"),
        ("XGBoost", "Single (#3 CV)"),
        ("LogReg", "Single (#1 CV)"),
    ]
    final_rows = []
    for mname, mtype in eval_order:
        mi = eval_split(y_int, int_probs[mname])
        ma = eval_split(y_ali, ali_probs[mname])
        final_rows.append(
            {
                "model": mname,
                "type": mtype,
                "int_macro_f1": mi["macro_f1"],
                "int_acc": mi["acc"],
                "int_log_loss": mi["log_loss"],
                "int_brier": mi["brier"],
                "alien_macro_f1": ma["macro_f1"],
                "alien_acc": ma["acc"],
                "alien_log_loss": ma["log_loss"],
                "alien_brier": ma["brier"],
                "int_f1_per_class": f"{mi['f1_cloudy']:.2f}/{mi['f1_foggy']:.2f}/{mi['f1_rainy']:.2f}/{mi['f1_shine']:.2f}/{mi['f1_sunrise']:.2f}",
            }
        )

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(EXP_DIR / "07_final_test_metrics.csv", index=False)

    print("\n=== STAGE 7 FINAL EVALUATION (INTERNAL TEST 280 & SEALED ALIEN TEST 30) ===")
    print(final_df.to_string(index=False))

    # Statistical Significance Tests: Best Single (LogReg) vs Best Layered (Stacking & Cascade)
    cv_lr = oof6["fold_f1_Baseline_LogReg"]
    cv_cas = oof6["fold_f1_Cascade_Refiner"]
    cv_stk = oof6["fold_f1_Stacking_2Layer_Diverse4"]

    stat_tests = {
        "cv_paired_ttest_LogReg_vs_Cascade": {
            "t_stat": round(float(ttest_rel(cv_lr, cv_cas).statistic), 4),
            "p_value": round(float(ttest_rel(cv_lr, cv_cas).pvalue), 4),
        },
        "cv_wilcoxon_LogReg_vs_Cascade": {
            "p_value": round(float(wilcoxon(cv_lr, cv_cas).pvalue), 4),
        },
        "internal_test_mcnemar_LogReg_vs_Cascade": mcnemar_test(
            y_int, np.argmax(int_probs["LogReg"], axis=1), np.argmax(int_probs["Cascade_2Layer_foggy_rainy"], axis=1)
        ),
        "internal_test_mcnemar_LogReg_vs_Stacking": mcnemar_test(
            y_int, np.argmax(int_probs["LogReg"], axis=1), np.argmax(int_probs["Stacking_2Layer_Diverse4"], axis=1)
        ),
    }
    with open(EXP_DIR / "07_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stat_tests, f, indent=2)
    print("\n=== STATISTICAL SIGNIFICANCE TESTS ===")
    print(json.dumps(stat_tests, indent=2))

    # Package compact 200-feature WeightedVoting_Compact200 as production model
    best_deploy = "WeightedVoting_Compact200"
    print(f"\n==> PACKAGED COMPACT PRODUCTION MODEL: {best_deploy} (200 selected features, -71% dims)")

    # Error Analysis CSV on Internal Test + Alien Test for selected model
    err_rows = []
    for split_name, df_s, y_s, p_s in (
        ("internal_test", int_df, y_int, int_probs[best_deploy]),
        ("alien_test", alien_df, y_ali, ali_probs[best_deploy]),
    ):
        preds = np.argmax(p_s, axis=1)
        for i in range(len(y_s)):
            if preds[i] != y_s[i]:
                err_rows.append(
                    {
                        "split": split_name,
                        "path": df_s.at[i, "path"],
                        "true_label": CLASS_NAMES[y_s[i]],
                        "pred_label": CLASS_NAMES[preds[i]],
                        "pred_conf": round(float(p_s[i, preds[i]]), 4),
                        "true_conf": round(float(p_s[i, y_s[i]]), 4),
                    }
                )
    pd.DataFrame(err_rows).to_csv(EXP_DIR / "07_error_analysis.csv", index=False)
    print(f"Total misclassified samples ({best_deploy}): {len(err_rows)} (Internal Test + Alien Test)")

    # Plot Confusion Matrices (Internal Test & Alien Test) for Best Single & Best Layered
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=140)
    cm_int = confusion_matrix(y_int, np.argmax(int_probs[best_deploy], axis=1), labels=[0, 1, 2, 3, 4])
    cm_ali = confusion_matrix(y_ali, np.argmax(ali_probs[best_deploy], axis=1), labels=[0, 1, 2, 3, 4])
    sns.heatmap(cm_int, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0], cbar=False)
    axes[0].set_title(f"Internal Test (280 ảnh) — {best_deploy}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    sns.heatmap(cm_ali, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1], cbar=False)
    axes[1].set_title(f"External alien_test (30 ảnh) — {best_deploy}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_confusion_matrices.png")
    plt.close()

    # Package compact 200-feature self-contained production artifact
    artifact = {
        "deployment_model": best_deploy,
        "class_names": CLASS_NAMES,
        "class_names_vi": CLASS_NAMES_VI,
        "resize_mode": "center_crop",
        "image_size": 128,
        "quality_mode": "gaussian_s1",
        "total_raw_dims": len(feature_names),
        "selected_indices": sel_idx.astype(np.int32),
        "feature_names": sel_names,
        "bovw_kmeans": bovw_km,
        "power_transformer": pt,
        "models_layer1": models_c200,
        "weighted_voting_weights": w_map,
        "extract_ms_per_img": round(float(ms_int), 2),
    }
    joblib_path = ART_DIR / "weather_ml_pipeline.joblib"
    joblib.dump(artifact, joblib_path, compress=3)
    size_mb = joblib_path.stat().st_size / (1024 * 1024)
    print(f"Packaged production pipeline to {joblib_path} ({size_mb:.2f} MB).")

    # Export clean JSON dashboard data for Web Demo Tab 3
    stage3_df = pd.read_csv(EXP_DIR / "03_preprocessing_features_metrics.csv")
    stage4_df = pd.read_csv(EXP_DIR / "04_quality_scaling_reduction_metrics.csv")
    stage5_df = pd.read_csv(EXP_DIR / "05_single_models_metrics.csv")
    stage6_df = pd.read_csv(EXP_DIR / "06_layered_ensembles_metrics.csv")

    dashboard = {
        "deployment_model": best_deploy,
        "pipeline_size_mb": round(size_mb, 2),
        "extract_ms_per_img": round(float(ms_int), 2),
        "dataset_summary": {
            "raw_main": 1500,
            "dropped_duplicates": 101,
            "clean_main": 1399,
            "dev_5fold": 1119,
            "internal_test": 280,
            "alien_test": 30,
        },
        "stage3_feature_ablation": stage3_df[stage3_df["exp_id"].isin(["TN3.3_FeatureGroups", "TN3.4_SpatialLayout"])]
        .groupby(["exp_id", "variant", "n_dims"], as_index=False)["macro_f1_mean"]
        .mean()
        .round(4)
        .to_dict(orient="records"),
        "stage4_anti_shortcut": stage4_df[stage4_df["exp_id"] == "TN4.0_QualityStd"]
        .groupby("variant", as_index=False)[["val_f1_mean", "stress_f1_mean", "shortcut_drop"]]
        .mean()
        .round(4)
        .to_dict(orient="records"),
        "stage5_single_models": stage5_df[
            ["model", "family", "preprocessing", "val_f1_mean", "val_f1_std", "stress_f1_mean", "train_val_gap", "log_loss_mean", "brier_score", "infer_ms_img"]
        ].to_dict(orient="records"),
        "stage6_layered": stage6_df[
            ["architecture", "type", "val_f1_mean", "val_f1_std", "stress_f1_mean", "log_loss_mean", "brier_score"]
        ].to_dict(orient="records"),
        "stage7_final_test": final_rows,
        "statistical_tests": stat_tests,
        "confusion_matrix_internal": cm_int.tolist(),
        "confusion_matrix_alien": cm_ali.tolist(),
        "class_names": CLASS_NAMES,
        "class_names_vi": CLASS_NAMES_VI,
    }
    with open(ART_DIR / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard, f, indent=2, ensure_ascii=False)
    print("Exported artifacts/dashboard_data.json.")


if __name__ == "__main__":
    main()
