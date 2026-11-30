# CredSight AI — Credit Scoring & Risk Analysis Dashboard

An end-to-end Machine Learning credit risk intelligence platform trained on the **UCI Default of Credit Card Clients Dataset (ID: 350, 30,000 observations)**. CredSight AI features leak-free scikit-learn preprocessing, financial feature engineering, balanced multi-classifier benchmarking, interactive real-time applicant underwriting simulation, batch scoring, and automated PDF/Markdown reporting.

---

## 1. Project Overview & Problem Statement

Financial institutions and credit card issuers require reliable, interpretable default probability assessments to balance risk exposure against lending approval volumes.

**Challenge**:
In credit default data, defaults typically represent a minority of accounts (~22.1% in the UCI dataset). Evaluating models purely by raw accuracy produces misleading conclusions (a naive model predicting 0 default achieves 77.9% accuracy but fails completely at risk mitigation).

**Solution**:
CredSight AI incorporates stratified zero-leakage pipelines, balanced class weighting, and evaluation centered on **ROC-AUC**, **PR-AUC**, and **F1-Score**, alongside financial feature engineering and Responsible AI demographic audits.

---

## 2. Dataset Source & Citation

- **Dataset**: Default of Credit Card Clients
- **Source**: [UCI Machine Learning Repository (Dataset ID: 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Observations**: 30,000 accounts
- **Features**: 23 explanatory features + 1 binary target (`default payment next month`)
  - **Credit Limit & Demographics**: `limit_bal`, `sex`, `education`, `marriage`, `age`
  - **Repayment Status History (Apr–Sep)**: `pay_1` (September) through `pay_6` (April)
  - **Billed Statement Amounts (Apr–Sep)**: `bill_amt1` through `bill_amt6`
  - **Previous Payments Made (Apr–Sep)**: `pay_amt1` through `pay_amt6`
- **Class Distribution**: 23,364 Non-Defaults (77.88%) vs. 6,636 Defaults (22.12%)

---

## 3. Financial Feature Engineering

Features derived directly from the observation history without inventing unrecorded attributes:
1. `avg_bill_amt`: 6-month mean statement balance.
2. `max_bill_amt`: Peak statement balance incurred over the observation window.
3. `avg_pay_amt`: 6-month mean payment volume.
4. `total_pay_amt`: Cumulative previous payments made across 6 months.
5. `total_bill_amt`: Cumulative billed charges across 6 months.
6. `pay_to_bill_ratio`: Ratio of total payments to billed charges (liquidity/repayment factor).
7. `months_delayed`: Count of months with delinquency (`status > 0`).
8. `max_delay`: Worst delinquency tier over 6 months.
9. `avg_delay`: Average repayment delay status across the 6-month timeline.
10. `credit_util_proxy`: Latest bill amount (`bill_amt1`) relative to the assigned credit limit (`limit_bal`).

---

## 4. Machine Learning Model Comparison

All models trained on an 80/20 stratified split (24,000 train / 6,000 test) with 3-fold Stratified Cross-Validation:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **0.819** | **0.672** | **0.369** | **0.477** | **0.784** | **0.551** | **Champion** |
| **Random Forest** | 0.771 | 0.485 | 0.604 | 0.538 | 0.779 | 0.536 | Evaluated |
| **Decision Tree** | 0.749 | 0.453 | 0.645 | 0.532 | 0.773 | 0.499 | Evaluated |
| **Logistic Regression** | 0.690 | 0.389 | 0.732 | 0.509 | 0.746 | 0.475 | Baseline |

---

## 5. Project Architecture

```text
CodeAlpha_CreditScoringModel/
│
├── dataset/
│   ├── raw/                            # Raw archives
│   ├── processed/                      # Cleaned UCI dataset CSV
│   └── dataset_metadata.json           # Cached summary statistics
│
├── models/
│   ├── best_credit_risk_model.pkl      # Serialized Champion Pipeline
│   ├── gradient_boosting.pkl           # Saved Gradient Boosting artifact
│   ├── random_forest.pkl               # Saved Random Forest artifact
│   ├── decision_tree.pkl               # Saved Decision Tree artifact
│   ├── logistic_regression.pkl         # Saved Logistic Regression artifact
│   └── model_metrics.json              # Evaluation curves, matrices & CIs
│
├── src/
│   ├── data_loader.py                  # ucimlrepo & HTTP fallback acquisition
│   ├── feature_engineering.py          # Domain financial ratios transformer
│   ├── preprocessing.py                # Zero-leakage ColumnTransformer pipeline
│   ├── train.py                        # Training & cross-validation engine
│   ├── predict.py                      # Probability-to-score & underwriting inference
│   ├── report_generator.py             # PDF (ReportLab) & Markdown generator
│   ├── icons.py                        # Centralized Lucide SVG icon system
│   ├── styles.py                       # Modern fintech dark theme CSS
│   ├── charts.py                       # Plotly visualization components
│   │
│   └── views/
│       ├── overview.py                 # Real dataset portfolio snapshot & KPIs
│       ├── dataset_explorer.py         # Filtering, profiling & data dictionary
│       ├── prediction.py               # Underwriting simulator & batch scoring
│       ├── model_performance.py        # ROC/PR curves, confusion matrices & AUC
│       ├── model_management.py         # Training controls & fairness toggle
│       ├── reports.py                  # Formal PDF, Markdown & CSV exports
│       └── settings.py                 # Architecture, UCI ID 144 notes & Responsible AI
│
├── tests/
│   └── test_pipeline.py                # Unit & integration test suite
│
├── app.py                              # Main Streamlit dashboard entrypoint
├── train_model.py                      # Standalone CLI training script
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation
```

---

## 6. Installation & Execution (Windows)

### 1. Activate Environment
```powershell
cd C:\Users\HRITHIK\.gemini\antigravity\scratch\CodeAlpha_CreditScoringModel
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run Standalone Training
```powershell
python train_model.py
```

### 4. Launch Streamlit Application
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 5. Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 7. Responsible AI & Governance

- **Fairness Option**: The Model Management view provides a toggle to exclude demographic variables (`sex`, `education`, `marriage`, `age`) to evaluate performance trade-offs without demographic reliance.
- **Underwriting Disclaimer**:
  > *This application is an educational and analytical machine learning project. Predictions are empirical estimates based on historical statistical patterns in the UCI dataset and should not be used as the sole basis for real financial, lending, or credit decisions.*
