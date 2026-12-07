"""
Stage 5: Fair Benchmark of 8 Pure Classical ML Algorithms Across 6 Distinct Families
- Same fixed 5-Fold StratifiedGroupKFold (dev_folds.csv, 1,119 clean images)
- Same anti-shortcut quality-standardized features (gaussian_s1, 692 dims incl. leakage-free BoVW)
- Fair per-family preprocessing:
    * Scale-sensitive (LogReg, SVM_RBF, kNN, GaussianNB): Yeo-Johnson PowerTransformer fit strictly per train fold
    * Tree-based (RandomForest, ExtraTrees, LightGBM, XGBoost): Raw features (their natural strength)
- Identical tuning budget: 15 Optuna TPE trials per model optimizing 5-Fold Macro-F1
"""

import json
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

EXP_DIR = Path("experiments")
CLASS_NAMES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]
RANDOM_SEED = 42
N_TRIALS = 15


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 5) -> float:
    oh = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def prepare_fold_matrices(cache: np.lib.npyio.NpzFile) -> Tuple[dict, dict]:
    """
    Build per-fold raw and Yeo-Johnson scaled matrices ONCE (strictly fit on Train fold).
    Guarantees 0% data leakage and fast Optuna tuning.
    """
    X_norm = cache["X_norm"]
    X_stress = cache["X_stress"]
    folds = cache["folds"]

    raw_folds = {}
    yj_folds = {}

    yj_cache_path = EXP_DIR / "cache_dev_yj_folds.npz"
    if yj_cache_path.exists():
        print("Loading cached per-fold Yeo-Johnson matrices...")
        yc = np.load(yj_cache_path)
        for f in range(5):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            raw_folds[f] = (
                np.hstack([X_norm[tr_idx], cache[f"bovw_tr_f{f}"]]),
                np.hstack([X_norm[va_idx], cache[f"bovw_va_f{f}"]]),
                np.hstack([X_stress[va_idx], cache[f"bovw_st_f{f}"]]),
            )
            yj_folds[f] = (yc[f"tr_f{f}"], yc[f"va_f{f}"], yc[f"st_f{f}"])
        return raw_folds, yj_folds

    print("Fitting per-fold Yeo-Johnson PowerTransformer (strictly on train folds)...")
    t0 = time.perf_counter()
    save_dict = {}
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        X_tr = np.hstack([X_norm[tr_idx], cache[f"bovw_tr_f{f}"]])
        X_va = np.hstack([X_norm[va_idx], cache[f"bovw_va_f{f}"]])
        X_st = np.hstack([X_stress[va_idx], cache[f"bovw_st_f{f}"]])
        raw_folds[f] = (X_tr, X_va, X_st)

        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        X_tr_s = np.nan_to_num(pt.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_va_s = np.nan_to_num(pt.transform(X_va), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_st_s = np.nan_to_num(pt.transform(X_st), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        yj_folds[f] = (X_tr_s, X_va_s, X_st_s)
        save_dict[f"tr_f{f}"] = X_tr_s
        save_dict[f"va_f{f}"] = X_va_s
        save_dict[f"st_f{f}"] = X_st_s
    np.savez_compressed(yj_cache_path, **save_dict)
    print(f"Cached per-fold Yeo-Johnson matrices in {time.perf_counter() - t0:.1f}s.")
    return raw_folds, yj_folds


def build_model(model_name: str, params: dict):
    if model_name == "LogReg":
        return LogisticRegression(
            C=params["C"],
            class_weight="balanced",
            max_iter=1500,
            random_state=RANDOM_SEED,
        )
    elif model_name == "SVM_RBF":
        return SVC(
            C=params["C"],
            gamma=params["gamma"],
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_SEED,
        )
    elif model_name == "kNN":
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            metric=params["metric"],
            weights=params["weights"],
            n_jobs=-1,
        )
    elif model_name == "GaussianNB":
        return GaussianNB(var_smoothing=params["var_smoothing"])
    elif model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    elif model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    elif model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbosity=-1,
            n_jobs=-1,
        )
    elif model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            objective="multi:softprob",
            num_class=5,
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    raise ValueError(model_name)


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    if model_name == "LogReg":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    elif model_name == "SVM_RBF":
        return {
            "C": trial.suggest_float("C", 0.2, 30.0, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto", 1e-4, 5e-4, 1e-3, 3e-3, 1e-2]),
        }
    elif model_name == "kNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25, step=2),
            "metric": trial.suggest_categorical("metric", ["euclidean", "cosine", "manhattan"]),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    elif model_name == "GaussianNB":
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-9, 1.0, log=True)}
    elif model_name in ("RandomForest", "ExtraTrees"):
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [200, 350, 500]),
            "max_depth": trial.suggest_categorical("max_depth", [8, 12, 18, None]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.15, 0.3]),
        }
    elif model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 120, 350, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    elif model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 120, 320, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    raise ValueError(model_name)


def eval_5fold_full(model_name: str, params: dict, fold_data: dict, y: np.ndarray, folds: np.ndarray):
    n = len(y)
    oof_probs = np.zeros((n, 5), dtype=np.float64)
    st_probs = np.zeros((n, 5), dtype=np.float64)
    tr_f1s, va_f1s, st_f1s, accs, lls = [], [], [], [], []
    infer_ms_list = []

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        X_tr, X_va, X_st = fold_data[f]
        y_tr, y_va = y[tr_idx], y[va_idx]

        clf = build_model(model_name, params)
        # XGBoost sample weights for balanced class training
        if model_name == "XGBoost":
            cls_counts = np.bincount(y_tr, minlength=5)
            w_map = len(y_tr) / (5.0 * cls_counts)
            clf.fit(X_tr, y_tr, sample_weight=w_map[y_tr])
        else:
            clf.fit(X_tr, y_tr)

        tr_pred = clf.predict(X_tr)

        t0 = time.perf_counter()
        va_p = clf.predict_proba(X_va)
        infer_ms_list.append((time.perf_counter() - t0) * 1000.0 / len(va_idx))
        st_p = clf.predict_proba(X_st)

        va_pred = np.argmax(va_p, axis=1)
        st_pred = np.argmax(st_p, axis=1)

        oof_probs[va_idx] = va_p
        st_probs[va_idx] = st_p

        tr_f1s.append(f1_score(y_tr, tr_pred, average="macro"))
        va_f1s.append(f1_score(y_va, va_pred, average="macro"))
        st_f1s.append(f1_score(y_va, st_pred, average="macro"))
        accs.append(accuracy_score(y_va, va_pred))
        lls.append(log_loss(y_va, va_p, labels=[0, 1, 2, 3, 4]))

    oof_preds = np.argmax(oof_probs, axis=1)
    per_cls = f1_score(y, oof_preds, average=None, labels=[0, 1, 2, 3, 4])
    brier = multiclass_brier(y, oof_probs)
    metrics = {
        "train_f1": round(float(np.mean(tr_f1s)), 4),
        "val_f1_mean": round(float(np.mean(va_f1s)), 4),
        "val_f1_std": round(float(np.std(va_f1s)), 4),
        "train_val_gap": round(float(np.mean(tr_f1s) - np.mean(va_f1s)), 4),
        "stress_f1_mean": round(float(np.mean(st_f1s)), 4),
        "shortcut_drop": round(float(np.mean(va_f1s) - np.mean(st_f1s)), 4),
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs)), 4),
        "log_loss_mean": round(float(np.mean(lls)), 4),
        "brier_score": round(brier, 4),
        "infer_ms_img": round(float(np.mean(infer_ms_list)), 3),
        "f1_cloudy": round(float(per_cls[0]), 4),
        "f1_foggy": round(float(per_cls[1]), 4),
        "f1_rainy": round(float(per_cls[2]), 4),
        "f1_shine": round(float(per_cls[3]), 4),
        "f1_sunrise": round(float(per_cls[4]), 4),
        "fold_f1s": [round(float(x), 4) for x in va_f1s],
    }
    return metrics, oof_probs, st_probs


def main():
    cache = np.load(EXP_DIR / "cache_dev_stage4_clean.npz", allow_pickle=True)
    y = cache["y"]
    folds = cache["folds"]

    raw_folds, yj_folds = prepare_fold_matrices(cache)

    model_specs = [
        ("LogReg", "Linear", yj_folds, "Yeo-Johnson"),
        ("SVM_RBF", "Kernel", yj_folds, "Yeo-Johnson"),
        ("kNN", "Distance", yj_folds, "Yeo-Johnson"),
        ("GaussianNB", "Probabilistic", yj_folds, "Yeo-Johnson"),
        ("RandomForest", "Bagging", raw_folds, "Raw (Tree-native)"),
        ("ExtraTrees", "Bagging", raw_folds, "Raw (Tree-native)"),
        ("LightGBM", "Boosting", raw_folds, "Raw (Tree-native)"),
        ("XGBoost", "Boosting", raw_folds, "Raw (Tree-native)"),
    ]

    all_rows = []
    best_params_all = {}
    oof_save = {"y": y, "folds": folds}

    for mname, family, fdata, prep_label in model_specs:
        print(f"\n=== Tuning {mname} ({family} | {prep_label}) — {N_TRIALS} Optuna trials ===")
        t0 = time.perf_counter()
        sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def objective(trial):
            params = suggest_params(trial, mname)
            f1s = []
            for f in range(5):
                tr_idx = np.where(folds != f)[0]
                va_idx = np.where(folds == f)[0]
                X_tr, X_va, _ = fdata[f]
                y_tr, y_va = y[tr_idx], y[va_idx]
                clf = build_model(mname, params)
                if mname == "XGBoost":
                    cls_counts = np.bincount(y_tr, minlength=5)
                    w_map = len(y_tr) / (5.0 * cls_counts)
                    clf.fit(X_tr, y_tr, sample_weight=w_map[y_tr])
                else:
                    clf.fit(X_tr, y_tr)
                f1s.append(f1_score(y_va, clf.predict(X_va), average="macro"))
            return float(np.mean(f1s))

        study.optimize(objective, n_trials=N_TRIALS)
        best_p = study.best_params
        best_params_all[mname] = best_p

        metrics, oof_p, st_p = eval_5fold_full(mname, best_p, fdata, y, folds)
        elapsed = time.perf_counter() - t0
        row = {
            "model": mname,
            "family": family,
            "preprocessing": prep_label,
            **{k: v for k, v in metrics.items() if k != "fold_f1s"},
            "tune_sec": round(elapsed, 1),
            "best_params": json.dumps(best_p),
        }
        all_rows.append(row)
        oof_save[f"oof_{mname}"] = oof_p
        oof_save[f"stress_{mname}"] = st_p
        oof_save[f"fold_f1_{mname}"] = np.array(metrics["fold_f1s"], dtype=np.float32)

        print(
            f"  BEST {mname:12s} | Val F1={metrics['val_f1_mean']:.4f}±{metrics['val_f1_std']:.4f} "
            f"| Stress={metrics['stress_f1_mean']:.4f} | Gap={metrics['train_val_gap']:.4f} "
            f"| LL={metrics['log_loss_mean']:.4f} | Brier={metrics['brier_score']:.4f} "
            f"| {metrics['infer_ms_img']:.3f} ms/img | ({elapsed:.1f}s)"
        )
        print(f"    Per-class F1 (C/F/R/Sh/Su): {metrics['f1_cloudy']:.3f} / {metrics['f1_foggy']:.3f} / {metrics['f1_rainy']:.3f} / {metrics['f1_shine']:.3f} / {metrics['f1_sunrise']:.3f}")

    res_df = pd.DataFrame(all_rows).sort_values("val_f1_mean", ascending=False).reset_index(drop=True)
    res_df.to_csv(EXP_DIR / "05_single_models_metrics.csv", index=False)
    with open(EXP_DIR / "05_best_hyperparams.json", "w", encoding="utf-8") as f:
        json.dump(best_params_all, f, indent=2)
    np.savez_compressed(EXP_DIR / "05_oof_predictions.npz", **oof_save)

    print("\n=== STAGE 5 LEADERBOARD (SORTED BY 5-FOLD MACRO-F1) ===")
    cols = ["model", "family", "val_f1_mean", "val_f1_std", "stress_f1_mean", "train_val_gap", "log_loss_mean", "brier_score", "infer_ms_img"]
    print(res_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
