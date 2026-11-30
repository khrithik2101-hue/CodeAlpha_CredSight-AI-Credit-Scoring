"""Shared feature schema and scikit-learn-compatible feature engineering."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Ordered from highest risk (0) to lowest risk (3) for OrdinalEncoder.
CREDIT_HISTORY_ORDER: Final[list[str]] = [
    "Poor (<2 yrs or past delinquencies)",
    "Fair (2-4 yrs, occasional delays)",
    "Good (4-7 yrs, minor inquiries)",
    "Excellent (7+ yrs, clean)",
]

# UI display order (best-to-worst).
CREDIT_HISTORY_OPTIONS: Final[list[str]] = list(reversed(CREDIT_HISTORY_ORDER))

EMPLOYMENT_STATUS_OPTIONS: Final[list[str]] = [
    "Employed (Full-Time)",
    "Self-Employed",
    "Employed (Part-Time)",
    "Contract / Freelance",
    "Unemployed",
]

HOME_OWNERSHIP_OPTIONS: Final[list[str]] = [
    "Mortgage",
    "Own",
    "Rent",
    "Other",
]

LOAN_PURPOSE_OPTIONS: Final[list[str]] = [
    "Debt Consolidation",
    "Home Improvement",
    "Business",
    "Education",
    "Auto",
    "Medical",
    "Personal",
]

RAW_NUMERIC_FEATURES: Final[list[str]] = [
    "age",
    "annual_income",
    "monthly_debt",
    "loan_amount",
    "loan_term_months",
    "existing_loans",
    "late_payments",
    "credit_utilization_pct",
    "savings_balance",
]

ENGINEERED_NUMERIC_FEATURES: Final[list[str]] = [
    "dti_ratio",
    "loan_to_income_ratio",
    "estimated_monthly_installment",
    "payment_burden_ratio",
    "savings_to_loan_ratio",
    "delinquency_per_loan",
]

NUMERIC_FEATURES: Final[list[str]] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ORDINAL_FEATURES: Final[list[str]] = ["credit_history"]
NOMINAL_FEATURES: Final[list[str]] = [
    "employment_status",
    "home_ownership",
    "loan_purpose",
]

RAW_INPUT_COLUMNS: Final[list[str]] = (
    RAW_NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
)

TARGET_COLUMN: Final[str] = "credit_risk"


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific financial ratios while preserving NaN for imputation.

    Keeping missing values intact ensures the downstream pipeline's imputer
    (fit strictly on training splits) handles missingness without leakage.
    """
    out = df.copy()

    annual_income = pd.to_numeric(out["annual_income"], errors="coerce").clip(lower=1.0)
    monthly_debt = pd.to_numeric(out["monthly_debt"], errors="coerce").clip(lower=0.0)
    loan_amount = pd.to_numeric(out["loan_amount"], errors="coerce").clip(lower=1.0)
    loan_term = pd.to_numeric(out["loan_term_months"], errors="coerce").clip(lower=1.0)
    existing_loans = pd.to_numeric(out["existing_loans"], errors="coerce").clip(lower=0.0)
    late_payments = pd.to_numeric(out["late_payments"], errors="coerce").clip(lower=0.0)
    savings_balance = pd.to_numeric(out["savings_balance"], errors="coerce").clip(lower=0.0)

    monthly_income = annual_income / 12.0
    est_installment = loan_amount / loan_term

    out["dti_ratio"] = (monthly_debt * 12.0) / annual_income
    out["loan_to_income_ratio"] = loan_amount / annual_income
    out["estimated_monthly_installment"] = est_installment
    out["payment_burden_ratio"] = (monthly_debt + est_installment) / monthly_income
    out["savings_to_loan_ratio"] = savings_balance / loan_amount
    out["delinquency_per_loan"] = late_payments / np.maximum(existing_loans, 1.0)

    return out[NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying `engineer_credit_features` cleanly."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CreditFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_credit_features(X)


def probability_to_credit_score(default_prob: float) -> int:
    """Map predicted default probability in [0, 1] to a 300–850 credit score."""
    prob = float(np.clip(default_prob, 0.0, 1.0))
    return int(round(850.0 - prob * 550.0))


def probability_to_risk_tier(default_prob: float) -> str:
    """Map predicted default probability to a three-tier underwriting bucket."""
    if default_prob < 0.30:
        return "Low Risk"
    if default_prob < 0.60:
        return "Medium Risk"
    return "High Risk"
