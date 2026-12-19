"""ClinicalRisk ML: Repeated-CV Calibrated Cardiac Risk Screening, Operating Modes & Subgroup Audit."""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

CLINICAL_LABELS = {
    "cp": "Chest Pain Type (cp)",
    "ca": "Major Vessels Colored by Fluoroscopy (ca)",
    "thal": "Thalassemia Stress Defect (thal)",
    "oldpeak": "ST Depression Induced by Exercise (oldpeak)",
    "thalach": "Max Heart Rate Achieved (thalach)",
    "exang": "Exercise-Induced Angina (exang)",
    "slope": "Peak Exercise ST Slope (slope)",
    "sex": "Patient Sex (sex)",
    "age": "Patient Age (years)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "restecg": "Resting ECG Result (restecg)",
    "fbs": "Fasting Blood Sugar > 120 mg/dl (fbs)",
}


def compute_clinical_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    flagged_pct = (tp + fp) / len(y_true) * 100.0
    return {
        "threshold": threshold,
        "sensitivity_pct": round(sens * 100.0, 1),
        "specificity_pct": round(spec * 100.0, 1),
        "ppv_pct": round(ppv * 100.0, 1),
        "npv_pct": round(npv * 100.0, 1),
        "flagged_pct": round(flagged_pct, 1),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "heart.csv")
    out_path = os.path.join(base_dir, "outputs", "clinical_web_data.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    df = pd.read_csv(csv_path)
    y = df["target"].astype(int).to_numpy()
    X = df[NUM_COLS + CAT_COLS].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str)

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )

    def make_models():
        return {
            "Logistic Regression (L2)": Pipeline(
                [
                    ("pre", pre),
                    ("clf", LogisticRegression(max_iter=1000, C=0.35, random_state=SEED)),
                ]
            ),
            "Random Forest (Calibrated)": CalibratedClassifierCV(
                estimator=Pipeline(
                    [
                        ("pre", pre),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=220,
                                max_depth=6,
                                min_samples_leaf=4,
                                random_state=SEED,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
                method="sigmoid",
                cv=3,
            ),
            "HistGradientBoosting (Calibrated)": CalibratedClassifierCV(
                estimator=Pipeline(
                    [
                        ("pre", pre),
                        (
                            "clf",
                            HistGradientBoostingClassifier(
                                max_iter=120,
                                max_depth=4,
                                learning_rate=0.04,
                                min_samples_leaf=12,
                                l2_regularization=2.5,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
                method="sigmoid",
                cv=3,
            ),
        }

    # Repeated 5x5 Stratified CV (25 folds) — rigorous protocol for small clinical cohorts (n=303)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    model_names = list(make_models().keys())
    fold_metrics = {m: {"roc": [], "pr": [], "brier": []} for m in model_names}

    for train_idx, val_idx in rskf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        for name, model in make_models().items():
            model.fit(X_tr, y_tr)
            probs = model.predict_proba(X_va)[:, 1]
            fold_metrics[name]["roc"].append(float(roc_auc_score(y_va, probs)))
            fold_metrics[name]["pr"].append(float(average_precision_score(y_va, probs)))
            fold_metrics[name]["brier"].append(float(brier_score_loss(y_va, probs)))

    benchmarks = []
    best_name = ""
    best_roc = -1.0
    for name in model_names:
        roc_mean = float(np.mean(fold_metrics[name]["roc"]))
        roc_std = float(np.std(fold_metrics[name]["roc"]))
        pr_mean = float(np.mean(fold_metrics[name]["pr"]))
        brier_mean = float(np.mean(fold_metrics[name]["brier"]))
        benchmarks.append(
            {
                "model": name,
                "roc_auc_mean": round(roc_mean, 3),
                "roc_auc_std": round(roc_std, 3),
                "pr_auc_mean": round(pr_mean, 3),
                "brier_score_mean": round(brier_mean, 4),
            }
        )
        if roc_mean > best_roc:
            best_roc = roc_mean
            best_name = name

    # Out-of-fold calibrated predictions (5-fold stratified) for clean operating-mode & subgroup audit
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(y), dtype=float)
    perm_accum = np.zeros(len(X.columns), dtype=float)

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        model = make_models()[best_name]
        model.fit(X_tr, y_tr)
        oof_probs[val_idx] = model.predict_proba(X_va)[:, 1]
        perm = permutation_importance(
            model, X_va, y_va, n_repeats=10, scoring="roc_auc", random_state=SEED
        )
        perm_accum += np.maximum(0.0, perm.importances_mean)

    # 3 Clinical Operating Modes
    operating_modes = [
        {
            "id": "screening",
            "name": "High-Sensitivity Screening",
            "goal": "Minimize missed positive cases during initial preventive triage",
            **compute_clinical_metrics(y, oof_probs, 0.25),
        },
        {
            "id": "balanced",
            "name": "Balanced Clinical Triage",
            "goal": "Balance false negatives and follow-up workload evenly",
            **compute_clinical_metrics(y, oof_probs, 0.50),
        },
        {
            "id": "confirmation",
            "name": "High-Specificity Confirmation",
            "goal": "Minimize unnecessary invasive follow-up tests by raising PPV",
            **compute_clinical_metrics(y, oof_probs, 0.72),
        },
    ]

    # Calibration curve (5 quantile bins on out-of-fold probabilities)
    bins = np.linspace(0.0, 1.0, 6)
    calibration_bins = []
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        mask = (oof_probs >= low) & (oof_probs <= high if i == len(bins) - 2 else oof_probs < high)
        if mask.sum() > 0:
            calibration_bins.append(
                {
                    "bin": f"{int(low*100)}–{int(high*100)}%",
                    "count": int(mask.sum()),
                    "mean_predicted_pct": round(float(oof_probs[mask].mean()) * 100.0, 1),
                    "observed_positive_pct": round(float(y[mask].mean()) * 100.0, 1),
                }
            )

    # Subgroup Fairness & Performance Audit at Balanced Triage (threshold = 0.50)
    def audit_group(label: str, group_type: str, mask: np.ndarray) -> dict:
        yt = y[mask]
        pr = oof_probs[mask]
        m = compute_clinical_metrics(yt, pr, 0.50)
        auc = float(roc_auc_score(yt, pr)) if len(np.unique(yt)) > 1 else 0.0
        return {
            "group_type": group_type,
            "subgroup": label,
            "n": int(mask.sum()),
            "prevalence_pct": round(float(yt.mean()) * 100.0, 1),
            "roc_auc": round(auc, 3),
            "sensitivity_pct": m["sensitivity_pct"],
            "specificity_pct": m["specificity_pct"],
        }

    ages = df["age"].to_numpy()
    sexes = df["sex"].to_numpy()
    subgroup_audit = [
        audit_group("Female (sex=0)", "Sex", sexes == 0),
        audit_group("Male (sex=1)", "Sex", sexes == 1),
        audit_group("Age < 50", "Age Band", ages < 50),
        audit_group("Age 50–59", "Age Band", (ages >= 50) & (ages < 60)),
        audit_group("Age 60+", "Age Band", ages >= 60),
    ]

    # Normalized feature importance across CV folds
    norm_imp = perm_accum / (perm_accum.sum() if perm_accum.sum() > 0 else 1.0)
    feature_importance = []
    for col, val in sorted(zip(X.columns, norm_imp), key=lambda x: x[1], reverse=True)[:8]:
        feature_importance.append(
            {
                "feature": col,
                "label": CLINICAL_LABELS.get(col, col),
                "importance_pct": round(float(val) * 100.0, 1),
            }
        )

    payload = {
        "meta": {
            "dataset": "Cleveland Heart Disease Clinical Benchmark",
            "patients": int(len(df)),
            "features": int(X.shape[1]),
            "positive_prevalence_pct": round(float(y.mean()) * 100.0, 1),
            "cv_protocol": "5×5 Repeated Stratified CV (25 folds)",
            "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 3),
            "oof_pr_auc": round(float(average_precision_score(y, oof_probs)), 3),
            "oof_brier": round(float(brier_score_loss(y, oof_probs)), 4),
        },
        "best_model": best_name,
        "benchmarks": benchmarks,
        "operating_modes": operating_modes,
        "calibration_bins": calibration_bins,
        "subgroup_audit": subgroup_audit,
        "feature_importance": feature_importance,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== ClinicalRisk ML Real Results ===")
    print(f"Patients: {len(df)} | Prevalence: {payload['meta']['positive_prevalence_pct']}% | Best: {best_name}")
    print(f"Benchmarks: {benchmarks}")
    print(f"OOF ROC-AUC: {payload['meta']['oof_roc_auc']} | PR-AUC: {payload['meta']['oof_pr_auc']} | Brier: {payload['meta']['oof_brier']}")
    print("Operating Modes:", [(m['id'], m['sensitivity_pct'], m['specificity_pct'], m['fn']) for m in operating_modes])
    print("Subgroup Audit:", [(s['subgroup'], s['n'], s['roc_auc'], s['sensitivity_pct']) for s in subgroup_audit])


if __name__ == "__main__":
    main()
