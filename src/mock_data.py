"""Mock and illustrative data module for the frontend dashboard UI.

IMPORTANT:
This module intentionally contains ONLY in-memory mock/illustrative data and
heuristic placeholder logic for frontend demonstration purposes.
It does NOT load a real dataset and does NOT invoke any trained ML model.
Future ML integration will replace these calls with dataset loaders and
serialized model artifacts from `models/`.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

IS_MOCK_MODE: bool = True

CREDIT_HISTORY_OPTIONS: list[str] = [
    "Excellent (7+ yrs, clean)",
    "Good (4-7 yrs, minor inquiries)",
    "Fair (2-4 yrs, occasional delays)",
    "Poor (<2 yrs or past delinquencies)",
]

EMPLOYMENT_STATUS_OPTIONS: list[str] = [
    "Employed (Full-Time)",
    "Self-Employed",
    "Employed (Part-Time)",
    "Contract / Freelance",
    "Unemployed",
]

MODEL_NAMES: list[str] = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
]


def _score_to_risk_tier(score: int) -> str:
    if score >= 700:
        return "Low Risk"
    if score >= 580:
        return "Medium Risk"
    return "High Risk"


def get_sample_customers() -> pd.DataFrame:
    """Return a deterministic in-memory sample customer portfolio for UI preview."""
    rng = np.random.default_rng(42)
    count = 120

    ages = rng.integers(22, 68, size=count)
    annual_incomes = rng.integers(26000, 185000, size=count)
    dti_factors = rng.uniform(0.08, 0.52, size=count)
    monthly_debts = np.round((annual_incomes / 12.0) * dti_factors, 2)
    loan_amounts = rng.integers(3000, 65000, size=count)
    existing_loans = rng.integers(0, 6, size=count)
    late_payments = rng.choice([0, 0, 0, 1, 2, 3, 4, 5], size=count)
    credit_histories = rng.choice(
        CREDIT_HISTORY_OPTIONS, size=count, p=[0.34, 0.34, 0.20, 0.12]
    )
    employment_statuses = rng.choice(
        EMPLOYMENT_STATUS_OPTIONS, size=count, p=[0.52, 0.18, 0.12, 0.10, 0.08]
    )

    history_bonus = {
        "Excellent (7+ yrs, clean)": 95,
        "Good (4-7 yrs, minor inquiries)": 45,
        "Fair (2-4 yrs, occasional delays)": -25,
        "Poor (<2 yrs or past delinquencies)": -95,
    }
    employment_bonus = {
        "Employed (Full-Time)": 35,
        "Self-Employed": 15,
        "Employed (Part-Time)": 0,
        "Contract / Freelance": -10,
        "Unemployed": -65,
    }

    records: list[dict[str, Any]] = []
    base_day = date(2026, 11, 29)

    for idx in range(count):
        dti = (monthly_debts[idx] * 12.0) / max(annual_incomes[idx], 1)
        raw_score = (
            650
            + history_bonus[str(credit_histories[idx])]
            + employment_bonus[str(employment_statuses[idx])]
            - int(late_payments[idx]) * 28
            - int(existing_loans[idx]) * 12
            - int(max(0.0, dti - 0.25) * 180)
            + int(rng.integers(-20, 21))
        )
        credit_score = int(np.clip(raw_score, 320, 845))
        risk_tier = _score_to_risk_tier(credit_score)

        records.append(
            {
                "Customer ID": f"CUS-{1001 + idx}",
                "Age": int(ages[idx]),
                "Annual Income ($)": int(annual_incomes[idx]),
                "Monthly Debt ($)": float(monthly_debts[idx]),
                "DTI Ratio (%)": round(dti * 100, 1),
                "Loan Amount ($)": int(loan_amounts[idx]),
                "Existing Loans": int(existing_loans[idx]),
                "Late Payments": int(late_payments[idx]),
                "Credit History": str(credit_histories[idx]),
                "Employment Status": str(employment_statuses[idx]),
                "Credit Score": credit_score,
                "Risk Category": risk_tier,
                "Assessment Date": (base_day - timedelta(days=int(idx % 30))).isoformat(),
            }
        )

    return pd.DataFrame(records)


def get_overview_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute portfolio KPI summary from the illustrative sample dataframe."""
    total_customers = int(len(df))
    low_risk_count = int((df["Risk Category"] == "Low Risk").sum())
    medium_risk_count = int((df["Risk Category"] == "Medium Risk").sum())
    high_risk_count = int((df["Risk Category"] == "High Risk").sum())
    avg_credit_score = int(round(float(df["Credit Score"].mean()))) if total_customers else 0

    return {
        "total_customers": total_customers,
        "low_risk_customers": low_risk_count,
        "medium_risk_customers": medium_risk_count,
        "high_risk_customers": high_risk_count,
        "low_risk_pct": round((low_risk_count / total_customers) * 100, 1) if total_customers else 0.0,
        "high_risk_pct": round((high_risk_count / total_customers) * 100, 1) if total_customers else 0.0,
        "avg_credit_score": avg_credit_score,
    }


def predict_mock_credit_risk(
    annual_income: float,
    monthly_debt: float,
    loan_amount: float,
    age: int,
    late_payments: int,
    credit_history: str,
    existing_loans: int,
    employment_status: str,
) -> dict[str, Any]:
    """Generate an illustrative mock credit risk assessment from form inputs.

    This uses deterministic rule-based heuristics strictly for UI preview.
    It is NOT an actual Machine Learning prediction.
    """
    annual_income_safe = max(annual_income, 1.0)
    dti_ratio = (monthly_debt * 12.0) / annual_income_safe
    lti_ratio = loan_amount / annual_income_safe

    history_weights = {
        "Excellent (7+ yrs, clean)": 95,
        "Good (4-7 yrs, minor inquiries)": 45,
        "Fair (2-4 yrs, occasional delays)": -30,
        "Poor (<2 yrs or past delinquencies)": -105,
    }
    employment_weights = {
        "Employed (Full-Time)": 35,
        "Self-Employed": 15,
        "Employed (Part-Time)": -5,
        "Contract / Freelance": -12,
        "Unemployed": -70,
    }

    score = 640
    score += history_weights.get(credit_history, 0)
    score += employment_weights.get(employment_status, 0)
    score -= late_payments * 32
    score -= existing_loans * 12
    score -= int(max(0.0, dti_ratio - 0.25) * 200)
    score -= int(max(0.0, lti_ratio - 0.50) * 90)
    if age >= 30:
        score += 12
    elif age < 23:
        score -= 10

    mock_score = int(np.clip(score, 300, 850))
    risk_category = _score_to_risk_tier(mock_score)

    # Map score inversely to an illustrative risk probability (0-100%)
    mock_risk_prob = round(float(np.clip((850 - mock_score) / 550.0 * 92.0 + 4.0, 3.0, 96.0)), 1)

    factors: list[str] = []
    if dti_ratio <= 0.28:
        factors.append(f"Healthy estimated Debt-to-Income ratio ({dti_ratio * 100:.1f}%).")
    else:
        factors.append(f"Elevated estimated Debt-to-Income ratio ({dti_ratio * 100:.1f}%).")

    if late_payments == 0:
        factors.append("Zero late payments reported.")
    else:
        factors.append(f"{late_payments} late payment(s) negatively impact the mock score.")

    factors.append(f"Credit history tier: {credit_history}.")
    factors.append(f"Employment status: {employment_status}.")
    if lti_ratio > 0.75:
        factors.append(f"Requested loan is {lti_ratio:.2f}x annual income.")

    return {
        "is_mock": True,
        "disclaimer": (
            "MOCK DATA PREVIEW: Computed via placeholder heuristic rules only. "
            "No trained Machine Learning model was used."
        ),
        "mock_credit_score": mock_score,
        "risk_category": risk_category,
        "mock_default_probability": mock_risk_prob,
        "dti_pct": round(dti_ratio * 100, 1),
        "lti_ratio": round(lti_ratio, 2),
        "factors": factors,
    }


def get_illustrative_model_metrics() -> pd.DataFrame:
    """Return illustrative placeholder evaluation metrics for three classifiers.

    These numbers are sample placeholders for UI layout demonstration ONLY
    and do NOT represent trained model results.
    """
    return pd.DataFrame(
        [
            {
                "Model": "Logistic Regression",
                "Accuracy": 0.81,
                "Precision": 0.79,
                "Recall": 0.76,
                "F1-Score": 0.77,
                "ROC-AUC": 0.85,
            },
            {
                "Model": "Decision Tree",
                "Accuracy": 0.78,
                "Precision": 0.75,
                "Recall": 0.74,
                "F1-Score": 0.74,
                "ROC-AUC": 0.79,
            },
            {
                "Model": "Random Forest",
                "Accuracy": 0.86,
                "Precision": 0.85,
                "Recall": 0.82,
                "F1-Score": 0.83,
                "ROC-AUC": 0.91,
            },
        ]
    )


def get_illustrative_confusion_matrix(model_name: str) -> list[list[int]]:
    """Return illustrative 2x2 confusion matrix [[TN, FP], [FN, TP]] per model."""
    matrices: dict[str, list[list[int]]] = {
        "Logistic Regression": [[138, 22], [29, 91]],
        "Decision Tree": [[131, 29], [33, 87]],
        "Random Forest": [[146, 14], [25, 95]],
    }
    return matrices.get(model_name, matrices["Random Forest"])


def get_illustrative_roc_curves() -> dict[str, tuple[list[float], list[float], float]]:
    """Return illustrative (FPR, TPR, AUC) tuples for UI chart preview."""
    return {
        "Logistic Regression": (
            [0.0, 0.08, 0.18, 0.32, 0.52, 0.75, 1.0],
            [0.0, 0.45, 0.68, 0.81, 0.90, 0.96, 1.0],
            0.85,
        ),
        "Decision Tree": (
            [0.0, 0.12, 0.25, 0.40, 0.60, 0.80, 1.0],
            [0.0, 0.42, 0.63, 0.75, 0.85, 0.93, 1.0],
            0.79,
        ),
        "Random Forest": (
            [0.0, 0.05, 0.12, 0.22, 0.38, 0.65, 1.0],
            [0.0, 0.54, 0.77, 0.88, 0.94, 0.98, 1.0],
            0.91,
        ),
    }
