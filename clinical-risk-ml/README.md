# ClinicalRisk ML — Calibrated Cardiac Risk Screening & Subgroup Audit

Rigorous small-cohort clinical risk modeling on the **Cleveland Heart Disease** benchmark (`n = 303` patients, `13` clinical features, `54.5%` positive prevalence). Upgrades a legacy single-split Logistic Regression notebook into a **5×5 Repeated Stratified Cross-Validation (25 folds)** protocol with probability calibration, **3 clinical operating modes** (screening vs triage vs confirmation), and a **sex/age subgroup performance audit**.

---

## Clinical Modeling Design

Medical screening differs fundamentally from standard classification:

1. **Small-cohort discipline:** On `n = 303`, a single 80/20 split has high variance (`~60` test rows). Repeated `5×5` Stratified CV provides stable mean ± std estimates, and regularized linear models are benchmarked fairly against tree ensembles.
2. **Asymmetric error costs:** Missing a positive patient (False Negative) during preventive screening is far costlier than ordering a confirmatory test. Thresholds should match the clinical workflow rather than defaulting to `0.50`.
3. **Calibration & subgroup equity:** Clinicians rely on well-calibrated probabilities (low Brier score) and must verify performance consistency across demographic subgroups.

---

## Measured Results (5×5 Repeated Stratified CV — 25 Folds)

| Model | ROC-AUC (Mean ± Std) | PR-AUC (Mean) | Brier Score (Mean) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (L2 — Selected)** | **0.919 ± 0.034** | **0.926** | **0.1112** |
| Random Forest (Calibrated) | 0.916 ± 0.031 | 0.928 | 0.1176 |
| HistGradientBoosting (Calibrated) | 0.904 ± 0.032 | 0.917 | 0.1265 |

> **Key takeaway:** Regularized **Logistic Regression** outperforms more complex tree ensembles in both ROC-AUC and calibration (`Brier 0.1112`) on this `n = 303` cohort while retaining full clinical interpretability.

### Out-of-Fold Clinical Operating Modes (`OOF ROC-AUC = 0.916`, `PR-AUC = 0.914`)

| Clinical Mode | Threshold | Sensitivity (Recall) | Specificity | PPV | NPV | Missed Positives (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **High-Sensitivity Screening** | `0.25` | **95.8%** | 62.3% | 75.2% | 92.5% | **7** |
| **Balanced Clinical Triage** | `0.50` | **89.7%** | **81.2%** | 85.1% | 86.8% | 17 |
| **High-Specificity Confirmation** | `0.72` | 70.3% | **90.6%** | **89.9%** | 71.8% | 49 |

### Out-of-Fold Subgroup Audit (Threshold = `0.50`)

| Subgroup | Cohort `n` | Prevalence | ROC-AUC | Sensitivity | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Female (`sex=0`) | 96 | 75.0% | 0.929 | 98.6% | 70.8% |
| Male (`sex=1`) | 207 | 44.9% | 0.896 | 82.8% | 83.3% |
| Age `< 50` | 88 | 70.5% | 0.926 | 96.8% | 69.2% |
| Age `50–59` | 125 | 52.0% | 0.919 | 86.2% | 83.3% |
| Age `60+` | 90 | 42.2% | 0.888 | 84.2% | 84.6% |

---

## Honest Clinical Limitations

- **Research portfolio benchmark only — NOT a medical device or diagnostic tool.**
- Historical Cleveland cohort (`n = 303`) has high referral prevalence (`54.5%`) and imbalanced subgroup sizes (`n = 96` female vs `n = 207` male), which widens confidence intervals on subgroup specificity. External multi-center validation is required before any clinical use.

## Run Locally

```bash
pip install -r ../requirements.txt
python src/train_clinical_risk.py
```

Live interactive operating-mode & subgroup explorer embedded at **[santiagoajimenez.vercel.app](https://santiagoajimenez.vercel.app/)**.
