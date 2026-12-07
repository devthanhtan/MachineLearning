"""
Stage 6: Probability Calibration & Multi-Layer / Ensemble Model Comparison
Pure Classical ML — Strictly Leakage-Free Nested Out-of-Fold (OOF) Protocol.

Compares:
  - Baseline: Best Single Model from Stage 5 (LogReg)
  - Calibration Check: Uncalibrated vs Sigmoid (Platt) vs Isotonic on Top 4 models
  - Architecture 1: Soft Voting & OOF-Weighted Voting (Top 4 diverse families)
  - Architecture 2: 2-Layer Algorithm-Diverse Stacking (LogReg + SVM + XGB + LGBM -> Meta LogReg)
  - Architecture 3: 2-Layer Multi-View Feature Stacking (3 Physical Domain Experts -> Meta LogReg)
  - Architecture 4: 2-Layer Cascade Specialist Refiner (Data-driven top confused pair refiner)
"""

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

EXP_DIR = Path("experiments")
CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
RANDOM_SEED = 42


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(5, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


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


def summarize_oof(name: str, arch_type: str, y: np.ndarray, folds: np.ndarray, oof_p: np.ndarray, st_p: np.ndarray) -> Tuple[dict, np.ndarray]:
    f1s, st_f1s, accs, lls = [], [], [], []
    for f in range(5):
        va = folds == f
        vp = np.argmax(oof_p[va], axis=1)
        sp = np.argmax(st_p[va], axis=1)
        f1s.append(f1_score(y[va], vp, average="macro"))
        st_f1s.append(f1_score(y[va], sp, average="macro"))
        accs.append(accuracy_score(y[va], vp))
        lls.append(log_loss(y[va], np.clip(oof_p[va], 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3, 4]))
    per_cls = f1_score(y, np.argmax(oof_p, axis=1), average=None, labels=[0, 1, 2, 3, 4])
    row = {
        "architecture": name,
        "type": arch_type,
        "val_f1_mean": round(float(np.mean(f1s)), 4),
        "val_f1_std": round(float(np.std(f1s)), 4),
        "stress_f1_mean": round(float(np.mean(st_f1s)), 4),
        "shortcut_drop": round(float(np.mean(f1s) - np.mean(st_f1s)), 4),
        "acc_mean": round(float(np.mean(accs)), 4),
        "log_loss_mean": round(float(np.mean(lls)), 4),
        "brier_score": round(multiclass_brier(y, oof_p), 4),
        "f1_cloudy": round(float(per_cls[0]), 4),
        "f1_foggy": round(float(per_cls[1]), 4),
        "f1_rainy": round(float(per_cls[2]), 4),
        "f1_shine": round(float(per_cls[3]), 4),
        "f1_sunrise": round(float(per_cls[4]), 4),
    }
    return row, np.array(f1s, dtype=np.float32)


def main():
    cache = np.load(EXP_DIR / "cache_dev_stage4_clean.npz", allow_pickle=True)
    yj_cache = np.load(EXP_DIR / "cache_dev_yj_folds.npz")
    oof5 = np.load(EXP_DIR / "05_oof_predictions.npz")
    with open(EXP_DIR / "05_best_hyperparams.json", "r", encoding="utf-8") as f:
        best_params = json.load(f)

    y = cache["y"]
    folds = cache["folds"]
    X_norm = cache["X_norm"]
    X_stress = cache["X_stress"]
    n = len(y)

    raw_folds, yj_folds = {}, {}
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        raw_folds[f] = (
            np.hstack([X_norm[tr_idx], cache[f"bovw_tr_f{f}"]]),
            np.hstack([X_norm[va_idx], cache[f"bovw_va_f{f}"]]),
            np.hstack([X_stress[va_idx], cache[f"bovw_st_f{f}"]]),
        )
        yj_folds[f] = (yj_cache[f"tr_f{f}"], yj_cache[f"va_f{f}"], yj_cache[f"st_f{f}"])

    top4 = ["LogReg", "SVM_RBF", "XGBoost", "LightGBM"]
    data_for = {"LogReg": yj_folds, "SVM_RBF": yj_folds, "XGBoost": raw_folds, "LightGBM": raw_folds}

    # =========================================================================
    # STEP 6.1: Probability Calibration Comparison (Uncalibrated vs Sigmoid vs Isotonic)
    # =========================================================================
    print("=== STEP 6.1: Probability Calibration Check (Top 4 Models) ===")
    cal_rows = []
    cal_oof = {}
    cal_st = {}
    for mname in top4:
        p_raw = oof5[f"oof_{mname}"]
        ll_raw = log_loss(y, np.clip(p_raw, 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3, 4])
        br_raw = multiclass_brier(y, p_raw)
        f1_raw = f1_score(y, np.argmax(p_raw, axis=1), average="macro")
        cal_rows.append({"model": mname, "method": "uncalibrated", "macro_f1": round(f1_raw, 4), "log_loss": round(ll_raw, 4), "brier": round(br_raw, 4)})

        for method in ("sigmoid", "isotonic"):
            oof_c = np.zeros((n, 5), dtype=np.float64)
            st_c = np.zeros((n, 5), dtype=np.float64)
            for f in range(5):
                tr_idx = np.where(folds != f)[0]
                va_idx = np.where(folds == f)[0]
                X_tr, X_va, X_st = data_for[mname][f]
                base = make_tuned_model(mname, best_params)
                cal = CalibratedClassifierCV(base, method=method, cv=3)
                cal.fit(X_tr, y[tr_idx])
                oof_c[va_idx] = cal.predict_proba(X_va)
                st_c[va_idx] = cal.predict_proba(X_st)
            ll_c = log_loss(y, np.clip(oof_c, 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3, 4])
            br_c = multiclass_brier(y, oof_c)
            f1_c = f1_score(y, np.argmax(oof_c, axis=1), average="macro")
            cal_rows.append({"model": mname, "method": method, "macro_f1": round(f1_c, 4), "log_loss": round(ll_c, 4), "brier": round(br_c, 4)})
            if method == "sigmoid":
                cal_oof[mname] = oof_c
                cal_st[mname] = st_c

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(EXP_DIR / "06_calibration_metrics.csv", index=False)
    print(cal_df.to_string(index=False))

    # =========================================================================
    # STEP 6.2: Nested OOF Layered / Ensemble Architectures
    # =========================================================================
    print("\n=== STEP 6.2: Layered / Ensemble Architectures (Strictly Leakage-Free Nested CV) ===")
    ens_rows = []
    ens_save = {"y": y, "folds": folds}

    # Baseline: #1 Single Model (LogReg)
    row_base, f1_base = summarize_oof("Baseline_LogReg_Single", "Single (#1 GĐ5)", y, folds, oof5["oof_LogReg"], oof5["stress_LogReg"])
    ens_rows.append(row_base)
    ens_save["oof_Baseline_LogReg"] = oof5["oof_LogReg"]
    ens_save["fold_f1_Baseline_LogReg"] = f1_base

    # Architecture 1A: Equal Soft Voting (Top 4 Diverse Families)
    oof_sv = sum(oof5[f"oof_{m}"] for m in top4) / len(top4)
    st_sv = sum(oof5[f"stress_{m}"] for m in top4) / len(top4)
    row_sv, f1_sv = summarize_oof("SoftVoting_Top4", "Voting (Equal)", y, folds, oof_sv, st_sv)
    ens_rows.append(row_sv)
    ens_save["oof_SoftVoting_Top4"] = oof_sv
    ens_save["fold_f1_SoftVoting_Top4"] = f1_sv

    # Build STRICT nested inner-OOF Layer-1 predictions inside each outer Train fold
    # so Layer-2 (Weighted Voting & Stacking Meta-Learner) NEVER leaks outer Val fold!
    print("  Computing strictly nested 4-fold inner OOF for Layer-2 meta-learners...")
    oof_wv = np.zeros((n, 5), dtype=np.float64)
    st_wv = np.zeros((n, 5), dtype=np.float64)
    oof_stack = np.zeros((n, 5), dtype=np.float64)
    st_stack = np.zeros((n, 5), dtype=np.float64)
    learned_weights_folds = []

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        y_tr = y[tr_idx]

        # Inner 4-fold CV strictly inside tr_idx
        skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED + f)
        inner_oof = {m: np.zeros((len(tr_idx), 5), dtype=np.float64) for m in top4}
        outer_va = {}
        outer_st = {}

        for m in top4:
            X_tr_m, X_va_m, X_st_m = data_for[m][f]
            for itr, iva in skf_in.split(X_tr_m, y_tr):
                clf_in = make_tuned_model(m, best_params)
                fit_model(clf_in, m, X_tr_m[itr], y_tr[itr])
                inner_oof[m][iva] = clf_in.predict_proba(X_tr_m[iva])

            clf_full = make_tuned_model(m, best_params)
            fit_model(clf_full, m, X_tr_m, y_tr)
            outer_va[m] = clf_full.predict_proba(X_va_m)
            outer_st[m] = clf_full.predict_proba(X_st_m)

        # Architecture 1B: Weighted Voting (optimize weights on inner_oof log-loss!)
        def loss_fn(w):
            w = np.maximum(w, 0)
            w = w / (w.sum() + 1e-8)
            blend = sum(w[i] * inner_oof[m] for i, m in enumerate(top4))
            return log_loss(y_tr, np.clip(blend, 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3, 4])

        res_w = minimize(loss_fn, x0=np.ones(4) / 4.0, bounds=[(0, 1)] * 4, method="SLSQP")
        w_opt = res_w.x / (res_w.x.sum() + 1e-8)
        learned_weights_folds.append(w_opt.tolist())

        oof_wv[va_idx] = sum(w_opt[i] * outer_va[m] for i, m in enumerate(top4))
        st_wv[va_idx] = sum(w_opt[i] * outer_st[m] for i, m in enumerate(top4))

        # Architecture 2: 2-Layer Algorithm-Diverse Stacking (Meta-Learner = L2 LogReg)
        Z_tr = np.hstack([inner_oof[m] for m in top4])  # 20 meta-features
        Z_va = np.hstack([outer_va[m] for m in top4])
        Z_st = np.hstack([outer_st[m] for m in top4])

        meta_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
        meta_clf.fit(Z_tr, y_tr)
        oof_stack[va_idx] = meta_clf.predict_proba(Z_va)
        st_stack[va_idx] = meta_clf.predict_proba(Z_st)

    row_wv, f1_wv = summarize_oof("WeightedVoting_Top4", "Voting (OOF-Weighted)", y, folds, oof_wv, st_wv)
    ens_rows.append(row_wv)
    ens_save["oof_WeightedVoting_Top4"] = oof_wv
    ens_save["fold_f1_WeightedVoting_Top4"] = f1_wv

    row_st, f1_st = summarize_oof("Stacking_2Layer_Diverse4", "2-Layer Stacking (Algo)", y, folds, oof_stack, st_stack)
    ens_rows.append(row_st)
    ens_save["oof_Stacking_2Layer_Diverse4"] = oof_stack
    ens_save["fold_f1_Stacking_2Layer_Diverse4"] = f1_st

    # =========================================================================
    # Architecture 3: 2-Layer Multi-View Feature Stacking (3 Physical Domain Experts)
    #   View A: Color + Sky-Ground (F1 + SG = 210 dims) -> LogReg + SVM_RBF
    #   View B: Atmosphere / Haze / FFT (F2 = 38 dims)  -> SVM_RBF + LightGBM
    #   View C: Texture + BoVW (F3 + BoVW = 444 dims)   -> LogReg + LightGBM
    # =========================================================================
    print("  Running Architecture 3: 2-Layer Multi-View Feature Stacking...")
    # Slice indices in X_norm = [X_f1 (105), X_f2 (38), X_f3 (380), X_sg (105)] + BoVW (64)
    d1 = cache["X_f1"].shape[1]
    d2 = cache["X_f2"].shape[1]
    d3 = cache["X_f3"].shape[1]
    dsg = cache["X_sg"].shape[1]
    idx_viewA = list(range(0, d1)) + list(range(d1 + d2 + d3, d1 + d2 + d3 + dsg))
    idx_viewB = list(range(d1, d1 + d2))
    idx_viewC = list(range(d1 + d2, d1 + d2 + d3)) + list(range(d1 + d2 + d3 + dsg, d1 + d2 + d3 + dsg + 64))

    oof_mv = np.zeros((n, 5), dtype=np.float64)
    st_mv = np.zeros((n, 5), dtype=np.float64)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        y_tr = y[tr_idx]
        Xtr_yj, Xva_yj, Xst_yj = yj_folds[f]
        Xtr_raw, Xva_raw, Xst_raw = raw_folds[f]

        view_specs = [
            ("vA_LR", idx_viewA, Xtr_yj, Xva_yj, Xst_yj, lambda: LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
            ("vA_SVM", idx_viewA, Xtr_yj, Xva_yj, Xst_yj, lambda: SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_SEED)),
            ("vB_SVM", idx_viewB, Xtr_yj, Xva_yj, Xst_yj, lambda: SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_SEED)),
            ("vB_LGB", idx_viewB, Xtr_raw, Xva_raw, Xst_raw, lambda: LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=15, class_weight="balanced", random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)),
            ("vC_LR", idx_viewC, Xtr_yj, Xva_yj, Xst_yj, lambda: LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
            ("vC_LGB", idx_viewC, Xtr_raw, Xva_raw, Xst_raw, lambda: LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, colsample_bytree=0.7, class_weight="balanced", random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)),
        ]

        skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED + f)
        in_list, va_list, st_list = [], [], []
        for _, cols, Xtr_src, Xva_src, Xst_src, mk in view_specs:
            in_p = np.zeros((len(tr_idx), 5), dtype=np.float64)
            for itr, iva in skf_in.split(Xtr_src, y_tr):
                m_in = mk()
                m_in.fit(Xtr_src[itr][:, cols], y_tr[itr])
                in_p[iva] = m_in.predict_proba(Xtr_src[iva][:, cols])
            m_full = mk()
            m_full.fit(Xtr_src[:, cols], y_tr)
            in_list.append(in_p)
            va_list.append(m_full.predict_proba(Xva_src[:, cols]))
            st_list.append(m_full.predict_proba(Xst_src[:, cols]))

        meta_mv = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
        meta_mv.fit(np.hstack(in_list), y_tr)
        oof_mv[va_idx] = meta_mv.predict_proba(np.hstack(va_list))
        st_mv[va_idx] = meta_mv.predict_proba(np.hstack(st_list))

    row_mv, f1_mv = summarize_oof("MultiView_2Layer_Stacking", "2-Layer Multi-View", y, folds, oof_mv, st_mv)
    ens_rows.append(row_mv)
    ens_save["oof_MultiView_2Layer_Stacking"] = oof_mv
    ens_save["fold_f1_MultiView_2Layer_Stacking"] = f1_mv

    # =========================================================================
    # Architecture 4: 2-Layer Cascade Specialist Refiner (Data-Driven Confused Pair)
    # =========================================================================
    # Detect top confused pair from Stage 5 LogReg OOF confusion matrix
    cm_base = confusion_matrix(y, np.argmax(oof5["oof_LogReg"], axis=1), labels=[0, 1, 2, 3, 4])
    pair_errors = {}
    for i in range(5):
        for j in range(i + 1, 5):
            pair_errors[(i, j)] = int(cm_base[i, j] + cm_base[j, i])
    top_pair = max(pair_errors, key=pair_errors.get)
    c_a, c_b = top_pair
    print(f"  Running Architecture 4: 2-Layer Cascade Refiner on top confused pair ({CLASS_NAMES[c_a]} vs {CLASS_NAMES[c_b]}, {pair_errors[top_pair]} OOF errors)...")

    oof_cas = oof_wv.copy()
    st_cas = st_wv.copy()
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        Xtr_yj, Xva_yj, Xst_yj = yj_folds[f]
        y_tr = y[tr_idx]

        # Train binary specialist ONLY on (c_a, c_b) samples in train fold
        mask_ab = np.isin(y_tr, [c_a, c_b])
        y_ab = (y_tr[mask_ab] == c_b).astype(int)
        spec_clf = SVC(C=2.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_SEED)
        spec_clf.fit(Xtr_yj[mask_ab], y_ab)

        # Refine uncertain predictions whose top-2 predicted classes are {c_a, c_b}
        for prob_arr, X_eval in ((oof_cas, Xva_yj), (st_cas, Xst_yj)):
            p_sub = prob_arr[va_idx]
            spec_p = spec_clf.predict_proba(X_eval)  # [:, 0]=P(c_a), [:, 1]=P(c_b)
            for k_row, global_i in enumerate(va_idx):
                top2 = np.argsort(p_sub[k_row])[::-1][:2]
                if set(top2.tolist()) == {c_a, c_b}:
                    margin = p_sub[k_row, top2[0]] - p_sub[k_row, top2[1]]
                    if margin < 0.35:
                        mass = p_sub[k_row, c_a] + p_sub[k_row, c_b]
                        # Blend Layer-1 mass with Layer-2 specialist (50/50 conservative blend)
                        p_a_new = 0.5 * p_sub[k_row, c_a] + 0.5 * mass * spec_p[k_row, 0]
                        p_b_new = 0.5 * p_sub[k_row, c_b] + 0.5 * mass * spec_p[k_row, 1]
                        prob_arr[global_i, c_a] = p_a_new
                        prob_arr[global_i, c_b] = p_b_new

    row_cas, f1_cas = summarize_oof(f"Cascade_Refiner_{CLASS_NAMES[c_a]}_{CLASS_NAMES[c_b]}", "2-Layer Cascade", y, folds, oof_cas, st_cas)
    ens_rows.append(row_cas)
    ens_save["oof_Cascade_Refiner"] = oof_cas
    ens_save["fold_f1_Cascade_Refiner"] = f1_cas

    # Save results
    ens_df = pd.DataFrame(ens_rows).sort_values("val_f1_mean", ascending=False).reset_index(drop=True)
    ens_df.to_csv(EXP_DIR / "06_layered_ensembles_metrics.csv", index=False)
    np.savez_compressed(EXP_DIR / "06_oof_ensembles.npz", **ens_save)

    avg_w = np.mean(learned_weights_folds, axis=0)
    summary6 = {
        "top4_models": top4,
        "avg_weighted_voting_weights": {m: round(float(avg_w[i]), 4) for i, m in enumerate(top4)},
        "top_confused_pair": [CLASS_NAMES[c_a], CLASS_NAMES[c_b]],
        "top_confused_pair_errors": pair_errors[top_pair],
        "winner_architecture": ens_df.iloc[0]["architecture"],
        "winner_val_f1": float(ens_df.iloc[0]["val_f1_mean"]),
        "winner_log_loss": float(ens_df.iloc[0]["log_loss_mean"]),
    }
    with open(EXP_DIR / "06_winning_ensemble.json", "w", encoding="utf-8") as f:
        json.dump(summary6, f, indent=2, ensure_ascii=False)

    print("\n=== STAGE 6 LEADERBOARD (SINGLE vs LAYERED/ENSEMBLE — 5-FOLD NESTED CV) ===")
    cols = ["architecture", "type", "val_f1_mean", "val_f1_std", "stress_f1_mean", "log_loss_mean", "brier_score"]
    print(ens_df[cols].to_string(index=False))
    print("\nLearned Weighted Voting avg weights:", summary6["avg_weighted_voting_weights"])


if __name__ == "__main__":
    main()
