"""Live ML inference, portfolio scoring, and artifact loader for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.dataset_generator import DEFAULT_DATASET_PATH
from src.features import (
    CREDIT_HISTORY_OPTIONS,
    RAW_INPUT_COLUMNS,
    probability_to_credit_score,
    probability_to_risk_tier,
)
from train_model import ARTIFACTS_PATH, MODEL_REGISTRY, MODELS_DIR


def is_ml_ready() -> bool:
    """Return True when trained artifacts, champion model, and dataset all exist."""
    return (
        ARTIFACTS_PATH.exists()
        and (MODELS_DIR / "best_model.joblib").exists()
        and DEFAULT_DATASET_PATH.exists()
    )


def load_training_artifacts() -> dict[str, Any] | None:
    """Load persisted training metrics, curves, and metadata from JSON."""
    if not ARTIFACTS_PATH.exists():
        return None
    with ARTIFACTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_available_model_names() -> list[str]:
    """Return trained model names present in `models/`."""
    available = [
        name for name, fname in MODEL_REGISTRY.items() if (MODELS_DIR / fname).exists()
    ]
    return available if available else list(MODEL_REGISTRY.keys())


def load_model_pipeline(model_name: str | None = None) -> tuple[str, Any]:
    """Load the requested trained pipeline or fall back to the champion model."""
    artifacts = load_training_artifacts() or {}
    champion = artifacts.get("champion_model", "Random Forest")
    chosen_name = model_name or champion

    model_file = MODELS_DIR / MODEL_REGISTRY.get(chosen_name, "best_model.joblib")
    if not model_file.exists():
        model_file = MODELS_DIR / "best_model.joblib"
        chosen_name = champion

    return chosen_name, joblib.load(model_file)


def load_portfolio_dataframe(model_name: str | None = None) -> pd.DataFrame:
    """Load the credit dataset and score every record with the active trained model."""
    raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
    chosen_name, pipeline = load_model_pipeline(model_name)

    probs = pipeline.predict_proba(raw_df[RAW_INPUT_COLUMNS])[:, 1]
    income_safe = pd.to_numeric(raw_df["annual_income"], errors="coerce").clip(lower=1.0)
    debt_filled = pd.to_numeric(raw_df["monthly_debt"], errors="coerce").fillna(0.0)
    dti_pct = np.round((debt_filled * 12.0 / income_safe) * 100.0, 1)

    display_df = pd.DataFrame(
        {
            "Customer ID": raw_df["customer_id"],
            "Age": raw_df["age"],
            "Annual Income ($)": raw_df["annual_income"],
            "Monthly Debt ($)": raw_df["monthly_debt"],
            "DTI Ratio (%)": dti_pct,
            "Loan Amount ($)": raw_df["loan_amount"],
            "Loan Term (Mo)": raw_df["loan_term_months"],
            "Existing Loans": raw_df["existing_loans"],
            "Late Payments": raw_df["late_payments"],
            "Credit Utilization (%)": raw_df["credit_utilization_pct"],
            "Savings ($)": raw_df["savings_balance"],
            "Credit History": raw_df["credit_history"],
            "Employment Status": raw_df["employment_status"].fillna("Unknown"),
            "Home Ownership": raw_df["home_ownership"],
            "Loan Purpose": raw_df["loan_purpose"],
            "Credit Score": [probability_to_credit_score(float(p)) for p in probs],
            "Default Prob (%)": np.round(probs * 100.0, 1),
            "Risk Category": [probability_to_risk_tier(float(p)) for p in probs],
            "Actual Outcome": np.where(raw_df["credit_risk"] == 1, "Defaulted", "Paid / Good"),
            "Assessment Date": raw_df["assessment_date"],
            "Scored By": chosen_name,
        }
    )
    return display_df


def _compute_local_attributions(
    pipeline: Any, base_row: pd.DataFrame, base_prob: float
) -> tuple[list[dict[str, Any]], list[str]]:
    """Estimate per-feature risk drivers via counterfactual sensitivity deltas.

    Perturbs key features toward a low-risk reference profile and measures the
    change in predicted default probability (`base_prob - ref_prob`).
    """
    annual_income = float(base_row.iloc[0]["annual_income"])
    loan_amount = float(base_row.iloc[0]["loan_amount"])

    benchmarks: list[tuple[str, str, Any, str]] = [
        ("Credit History", "credit_history", CREDIT_HISTORY_OPTIONS[0], "Upgrade credit history to Excellent"),
        ("Late Payments", "late_payments", 0, "Maintain 0 late payments over next cycles"),
        ("Credit Utilization", "credit_utilization_pct", 20.0, "Pay revolving balances below 20% utilization"),
        ("Monthly Debt (DTI)", "monthly_debt", round((annual_income / 12.0) * 0.15, 2), "Reduce monthly debt closer to 15% DTI"),
        ("Savings Buffer", "savings_balance", round(max(loan_amount * 0.5, 15000.0), 2), "Build liquid savings reserve (>= 50% of loan)"),
        ("Existing Loans", "existing_loans", 1, "Consolidate or pay down existing loan accounts"),
        ("Employment Status", "employment_status", "Employed (Full-Time)", "Stable full-time employment lowers risk"),
    ]

    attributions: list[dict[str, Any]] = []
    recommendations: list[str] = []

    for label, col, target_val, action_tip in benchmarks:
        if base_row.iloc[0][col] == target_val:
            attributions.append({"Feature": label, "Risk Impact (pp)": 0.0})
            continue

        cf = base_row.copy()
        cf.at[cf.index[0], col] = target_val
        cf_prob = float(pipeline.predict_proba(cf[RAW_INPUT_COLUMNS])[0, 1])
        delta_pp = round((base_prob - cf_prob) * 100.0, 2)
        attributions.append({"Feature": label, "Risk Impact (pp)": delta_pp})
        if delta_pp >= 2.0:
            recommendations.append(
                f"{action_tip} (estimated -{delta_pp:.1f} pp default risk)."
            )

    attributions.sort(key=lambda r: abs(r["Risk Impact (pp)"]), reverse=True)
    if not recommendations:
        recommendations.append(
            "Applicant already aligns closely with low-risk underwriting benchmarks."
        )
    return attributions, recommendations


def predict_applicant_risk(
    applicant: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run live ML risk scoring and counterfactual factor attribution for one applicant."""
    chosen_name, pipeline = load_model_pipeline(model_name)

    row = {col: applicant.get(col, np.nan) for col in RAW_INPUT_COLUMNS}
    input_df = pd.DataFrame([row])

    default_prob = float(pipeline.predict_proba(input_df[RAW_INPUT_COLUMNS])[0, 1])
    credit_score = probability_to_credit_score(default_prob)
    risk_category = probability_to_risk_tier(default_prob)

    annual_income_safe = max(float(applicant.get("annual_income", 1.0)), 1.0)
    monthly_debt = float(applicant.get("monthly_debt", 0.0))
    loan_amount = float(applicant.get("loan_amount", 0.0))
    loan_term = max(float(applicant.get("loan_term_months", 36)), 1.0)

    dti_ratio = (monthly_debt * 12.0) / annual_income_safe
    lti_ratio = loan_amount / annual_income_safe
    est_installment = loan_amount / loan_term
    payment_burden = (monthly_debt + est_installment) / (annual_income_safe / 12.0)

    attributions, recommendations = _compute_local_attributions(
        pipeline, input_df, default_prob
    )

    return {
        "is_mock": False,
        "model_name": chosen_name,
        "credit_score": credit_score,
        "risk_category": risk_category,
        "default_probability_pct": round(default_prob * 100.0, 1),
        "dti_pct": round(dti_ratio * 100.0, 1),
        "lti_ratio": round(lti_ratio, 2),
        "est_installment": round(est_installment, 2),
        "payment_burden_pct": round(payment_burden * 100.0, 1),
        "attributions": attributions,
        "recommendations": recommendations,
    }


def score_batch_dataframe(
    upload_df: pd.DataFrame, model_name: str | None = None
) -> pd.DataFrame:
    """Validate and score an uploaded CSV dataframe using the active trained pipeline."""
    chosen_name, pipeline = load_model_pipeline(model_name)

    aligned = pd.DataFrame(index=upload_df.index)
    for col in RAW_INPUT_COLUMNS:
        if col in upload_df.columns:
            aligned[col] = upload_df[col]
        else:
            aligned[col] = np.nan

    probs = pipeline.predict_proba(aligned[RAW_INPUT_COLUMNS])[:, 1]
    scored = upload_df.copy()
    scored["Model_Used"] = chosen_name
    scored["Default_Probability_Pct"] = np.round(probs * 100.0, 2)
    scored["Predicted_Credit_Score"] = [probability_to_credit_score(float(p)) for p in probs]
    scored["Predicted_Risk_Tier"] = [probability_to_risk_tier(float(p)) for p in probs]
    scored["Predicted_Default_Flag"] = (probs >= 0.50).astype(int)
    return scored
