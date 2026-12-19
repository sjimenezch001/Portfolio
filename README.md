# Santiago A. Jiménez — Data Science, BI & Industrial Analytics Portfolio

Live Portfolio & Interactive Demos: **[santiagoajimenez.vercel.app](https://santiagoajimenez.vercel.app/)**

Curated portfolio of 4 production-oriented **Data Science, Business Intelligence, and Industrial Engineering** projects. Legacy introductory notebooks were retired in favor of reproducible Python/SQL pipelines, calibrated Machine Learning benchmarks, and explicit business/clinical trade-off evaluations.

---

## Curated Projects Index

| Project | Domain | Core Stack & Highlights | Repository / Live Demo |
| :--- | :--- | :--- | :--- |
| **PlantOps AI** | Industry 4.0 / Plastics Manufacturing | SQL OEE/Scrap/Pareto engine + chronological `HistGradientBoosting` (`ROC-AUC 0.928`, `PR-AUC 0.864`, est. `US$ 107.5k/yr` savings) | [Repo](https://github.com/sjimenezch001/plantops-ai) · [Notebook](https://github.com/sjimenezch001/plantops-ai/blob/main/notebooks/plantops_analysis.ipynb) |
| **RetailPulse AI** | Retail Demand & BI | Bronze/Silver/Gold (DuckDB + LightGBM `74.83%` WMAPE), 3 Power BI reports, `440` tests (`88.15%`), bounded AI assistant (`36/36`), live AWS Glue 5.0 + Athena | [sjimenezch001/retailpulse-ai](https://github.com/sjimenezch001/retailpulse-ai) |
| **ChurnGuard Analytics** | Subscription Retention & Revenue Ops | Calibrated `HistGradientBoosting` (`ROC-AUC 0.842`, `PR-AUC 0.657`, `Brier 0.1365`) + Expected-Value ROI threshold optimization (`+US$ 69,615` / `+84.7%` ROI) | [`churnguard-analytics/`](./churnguard-analytics) · [Notebook](./churnguard-analytics/notebooks/churnguard_analysis.ipynb) |
| **ClinicalRisk ML** | Preventive Healthcare Screening | `5×5` Repeated Stratified CV (`n=303`), calibrated `Logistic Regression` (`ROC-AUC 0.919 ± 0.034`, `Brier 0.1112`), 3 clinical operating modes & sex/age subgroup audit | [`clinical-risk-ml/`](./clinical-risk-ml) · [Notebook](./clinical-risk-ml/notebooks/clinical_risk_analysis.ipynb) |

---

## Quick Start (for projects in this repository)

```bash
git clone https://github.com/sjimenezch001/Portfolio.git
cd Portfolio
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python churnguard-analytics/src/train_churn_roi.py
python clinical-risk-ml/src/train_clinical_risk.py
```

---

**Author:** Santiago A. Jiménez — Industrial Engineer (*Engenharia de Produção*) & Data / BI Analyst • Joinville, Santa Catarina, Brazil  
**LinkedIn:** [linkedin.com/in/santiago-a-jimenez-a9b199227](https://www.linkedin.com/in/santiago-a-jimenez-a9b199227)
