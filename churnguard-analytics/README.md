# ChurnGuard Analytics — Calibrated Customer Churn ML & Retention ROI

End-to-end customer retention modeling on the **IBM Telco Customer Churn** dataset (`7,032` accounts, `26.58%` churn rate, `US$ 139,131/mo` MRR at risk). Upgrades a legacy single-notebook decision-tree analysis into a leak-free, probability-calibrated Scikit-Learn pipeline with **expected-value ROI threshold optimization** and holdout permutation importance.

---

## Business Problem

In subscription and SaaS businesses, optimizing a churn classifier solely for accuracy or a default `0.50` threshold leaves substantial revenue on the table. Retention teams need:

1. **Calibrated churn probabilities** (measured by Brier score and PR-AUC) rather than uncalibrated tree scores.
2. **Expected-value threshold optimization** balancing outreach/offer cost against each customer's actual monthly billing margin.
3. **Interpretable retention drivers** linking contract structure, tenure, and service add-ons to concrete commercial playbooks.

---

## Measured Holdout Results (75% Train / 25% Stratified Holdout)

| Model | ROC-AUC | PR-AUC | Brier Score | Recall @ 0.50 | Precision @ 0.50 | F1 @ 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.840 | 0.624 | 0.1381 | 0.574 | 0.652 | 0.610 |
| Random Forest (Calibrated) | 0.840 | 0.644 | 0.1376 | 0.505 | 0.657 | 0.571 |
| **HistGradientBoosting (Calibrated)** | **0.842** | **0.657** | **0.1365** | **0.514** | **0.663** | **0.579** |

### Expected-Value Retention ROI Optimization

Using conservative, transparent assumptions (`US$ 35` offer/outreach cost per flagged account, `35%` save rate on contacted true churners, `6 months × 70%` retained gross margin on actual customer `MonthlyCharges`):

- **Optimal Operating Threshold:** **`0.35`** (outperforms default `0.50` by capturing `+20.1 pp` additional churn recall while maintaining strong precision).
- **Accounts Targeted:** `33.4%` of base (`2,348` accounts) | **Precision:** `56.9%` | **Recall:** `71.5%` | **F1:** `0.634`
- **Campaign Cost:** `US$ 82,180` → **Protected 6-Month Margin:** `US$ 151,795` → **Net Expected ROI:** **`+US$ 69,615` (`+84.7%`)**

### Top Holdout Churn Drivers (Permutation Importance on PR-AUC)

1. **Customer Tenure (`tenure`):** `32.5%`
2. **Contract Term (`Contract`):** `32.2%`
3. **Cumulative Spend (`TotalCharges`):** `8.2%`
4. **Internet Service Tier (`InternetService`):** `6.2%`

---

## Honest Limitations

- Historical single-snapshot churn labels lack longitudinal contact history and causal uplift labels (A/B test treatment vs control); simulated save rate (`35%`) must be validated with a randomized holdout campaign in production.
- No customer-level acquisition cost or contract renewal lock-in window is present in the public dataset.

## Run Locally

```bash
pip install -r ../requirements.txt
python src/train_churn_roi.py
```

Live interactive ROI threshold simulator embedded at **[santiagoajimenez.vercel.app](https://santiagoajimenez.vercel.app/)**.
