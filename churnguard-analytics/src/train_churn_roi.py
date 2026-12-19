"""ChurnGuard Analytics: Calibrated Telco Churn ML + Expected-Value Retention ROI Simulator."""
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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

FEATURE_LABELS = {
    "Contract": "Contract Term (Month-to-Month vs Annual)",
    "tenure": "Customer Tenure (Months)",
    "InternetService": "Internet Service Tier (Fiber vs DSL)",
    "MonthlyCharges": "Monthly Billing (US$)",
    "TotalCharges": "Cumulative Spend (US$)",
    "OnlineSecurity": "Online Security Add-on",
    "TechSupport": "Tech Support Add-on",
    "PaymentMethod": "Payment Method (Electronic Check)",
    "PaperlessBilling": "Paperless Billing",
    "SeniorCitizen": "Senior Citizen Flag",
    "MultipleLines": "Multiple Lines",
    "StreamingMovies": "Streaming Movies",
    "StreamingTV": "Streaming TV",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "Partner": "Partner Status",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "gender": "Gender",
}


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "Telco-Customer-Churn.csv")
    out_path = os.path.join(base_dir, "outputs", "churnguard_web_data.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    raw_models = {
        "Logistic Regression": Pipeline(
            [
                ("pre", pre),
                ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=SEED)),
            ]
        ),
        "Random Forest (Calibrated)": CalibratedClassifierCV(
            estimator=Pipeline(
                [
                    ("pre", pre),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=260,
                            max_depth=10,
                            min_samples_leaf=6,
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        ),
        "HistGradientBoosting (Calibrated)": CalibratedClassifierCV(
            estimator=Pipeline(
                [
                    ("pre", pre),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=180,
                            max_depth=5,
                            learning_rate=0.04,
                            l2_regularization=2.0,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        ),
    }

    benchmarks = []
    best_name = ""
    best_score = -1.0
    best_model = None
    best_probs = None

    for name, model in raw_models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        roc = float(roc_auc_score(y_test, probs))
        pr = float(average_precision_score(y_test, probs))
        brier = float(brier_score_loss(y_test, probs))
        preds_05 = (probs >= 0.50).astype(int)

        benchmarks.append(
            {
                "model": name,
                "roc_auc": round(roc, 3),
                "pr_auc": round(pr, 3),
                "brier_score": round(brier, 4),
                "recall_at_50": round(float(recall_score(y_test, preds_05)), 3),
                "precision_at_50": round(float(precision_score(y_test, preds_05)), 3),
                "f1_at_50": round(float(f1_score(y_test, preds_05)), 3),
            }
        )
        if pr > best_score:
            best_score = pr
            best_name = name
            best_model = model
            best_probs = probs

    # Holdout Permutation Importance (PR-AUC drop)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=10,
        scoring="average_precision",
        random_state=SEED,
        n_jobs=-1,
    )
    raw_imp = np.maximum(0.0, perm.importances_mean)
    norm_imp = raw_imp / (raw_imp.sum() if raw_imp.sum() > 0 else 1.0)
    feature_importance = []
    for col, val in sorted(zip(X_test.columns, norm_imp), key=lambda x: x[1], reverse=True)[:8]:
        feature_importance.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance_pct": round(float(val) * 100.0, 1),
            }
        )

    # Real Business-Value / ROI Threshold Curve on actual holdout MonthlyCharges
    # Assumptions (clearly disclosed in UI & README):
    # - Retention offer + outreach cost per targeted account: US$ 35
    # - Save success rate on true at-risk customers contacted: 35%
    # - Retained gross margin window: 6 months x 70% gross margin of customer's actual MonthlyCharges
    offer_cost = 35.0
    save_rate = 0.35
    margin_months = 6.0 * 0.70

    monthly_charges_test = X_test["MonthlyCharges"].to_numpy(dtype=float)
    y_test_arr = y_test.to_numpy(dtype=int)
    holdout_scale_to_full = float(len(df) / len(X_test))  # Extrapolate to full 7,043 customer base

    roi_curve = []
    best_roi_row = None
    for thr in np.round(np.linspace(0.10, 0.85, 16), 2):
        flagged = best_probs >= thr
        n_flagged = int(flagged.sum())
        tp_mask = flagged & (y_test_arr == 1)
        n_tp = int(tp_mask.sum())

        prec = float(n_tp / n_flagged) if n_flagged > 0 else 0.0
        rec = float(n_tp / y_test_arr.sum()) if y_test_arr.sum() > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Scale holdout economics to full base (7,043 accounts)
        campaign_cost = n_flagged * offer_cost * holdout_scale_to_full
        saved_margin = float((monthly_charges_test[tp_mask] * margin_months * save_rate).sum()) * holdout_scale_to_full
        net_benefit = saved_margin - campaign_cost
        roi_pct = ((net_benefit / campaign_cost) * 100.0) if campaign_cost > 0 else 0.0

        row = {
            "threshold": float(thr),
            "flagged_pct": round(n_flagged / len(X_test) * 100.0, 1),
            "flagged_accounts_base": int(round(n_flagged * holdout_scale_to_full)),
            "true_churners_caught_base": int(round(n_tp * holdout_scale_to_full)),
            "precision_pct": round(prec * 100.0, 1),
            "recall_pct": round(rec * 100.0, 1),
            "f1": round(f1, 3),
            "campaign_cost_usd": int(round(campaign_cost)),
            "protected_margin_usd": int(round(saved_margin)),
            "net_roi_usd": int(round(net_benefit)),
            "roi_pct": round(roi_pct, 1),
        }
        roi_curve.append(row)
        if best_roi_row is None or row["net_roi_usd"] > best_roi_row["net_roi_usd"]:
            best_roi_row = row

    # Real contract segment breakdown
    contract_segments = []
    for contract_type, grp in df.groupby("Contract"):
        c_rate = float((grp["Churn"] == "Yes").mean()) * 100.0
        avg_mrr = float(grp["MonthlyCharges"].mean())
        contract_segments.append(
            {
                "segment": str(contract_type),
                "customers": int(len(grp)),
                "churn_rate_pct": round(c_rate, 1),
                "avg_monthly_usd": round(avg_mrr, 2),
                "monthly_revenue_at_risk_usd": int(round(grp.loc[grp["Churn"] == "Yes", "MonthlyCharges"].sum())),
            }
        )
    contract_segments.sort(key=lambda x: x["churn_rate_pct"], reverse=True)

    payload = {
        "meta": {
            "dataset": "IBM Telco Customer Churn",
            "total_customers": int(len(df)),
            "train_customers": int(len(X_train)),
            "test_customers": int(len(X_test)),
            "churn_rate_pct": round(float(y.mean()) * 100.0, 2),
            "avg_monthly_charge_usd": round(float(df["MonthlyCharges"].mean()), 2),
            "monthly_mrr_at_risk_usd": int(round(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum())),
        },
        "economics_assumptions": {
            "offer_cost_usd": offer_cost,
            "save_rate_pct": int(save_rate * 100),
            "retained_months": 6,
            "gross_margin_pct": 70,
        },
        "best_model": best_name,
        "benchmarks": benchmarks,
        "optimal_roi_threshold": best_roi_row,
        "roi_curve": roi_curve,
        "feature_importance": feature_importance,
        "contract_segments": contract_segments,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== ChurnGuard Analytics Real Results ===")
    print(f"Customers: {len(df):,} | Churn rate: {payload['meta']['churn_rate_pct']}% | MRR at risk: US$ {payload['meta']['monthly_mrr_at_risk_usd']:,}/mo")
    print(f"Best model: {best_name} | Benchmarks: {benchmarks}")
    print(f"Optimal ROI threshold: {best_roi_row}")
    print(f"Top 4 drivers: {[(f['feature'], f['importance_pct']) for f in feature_importance[:4]]}")


if __name__ == "__main__":
    main()
