"""Reproducible synthetic credit scoring dataset generator.

Generates a domain-grounded credit underwriting dataset in `dataset/credit_scoring_dataset.csv`
with realistic non-linear risk interactions, moderate class imbalance (~28% default rate),
and realistic missingness patterns for missing-value imputation demonstrations.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import (
    CREDIT_HISTORY_ORDER,
    EMPLOYMENT_STATUS_OPTIONS,
    HOME_OWNERSHIP_OPTIONS,
    LOAN_PURPOSE_OPTIONS,
)

DEFAULT_DATASET_PATH = Path("dataset") / "credit_scoring_dataset.csv"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_credit_dataset(
    n_samples: int = 2500,
    seed: int = 42,
    output_path: Path | str | None = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Generate a reproducible credit scoring dataset and optionally save to CSV."""
    rng = np.random.default_rng(seed)

    ages = rng.integers(21, 70, size=n_samples)
    employment = rng.choice(
        EMPLOYMENT_STATUS_OPTIONS,
        size=n_samples,
        p=[0.54, 0.17, 0.12, 0.10, 0.07],
    )
    home_ownership = rng.choice(
        HOME_OWNERSHIP_OPTIONS,
        size=n_samples,
        p=[0.42, 0.22, 0.31, 0.05],
    )
    loan_purpose = rng.choice(
        LOAN_PURPOSE_OPTIONS,
        size=n_samples,
        p=[0.30, 0.16, 0.12, 0.11, 0.13, 0.08, 0.10],
    )
    credit_history = rng.choice(
        CREDIT_HISTORY_ORDER,
        size=n_samples,
        p=[0.14, 0.22, 0.34, 0.30],
    )

    # Income correlates gently with age and employment stability
    emp_income_mult = np.where(
        employment == "Employed (Full-Time)",
        1.12,
        np.where(
            employment == "Self-Employed",
            1.08,
            np.where(employment == "Unemployed", 0.45, 0.85),
        ),
    )
    base_income = rng.lognormal(mean=10.95, sigma=0.48, size=n_samples)
    annual_income = np.round(np.clip(base_income * emp_income_mult, 18000, 320000), 0)

    # Monthly debt and loan amounts
    dti_latent = rng.beta(a=2.1, b=4.6, size=n_samples) * 0.65 + 0.05
    monthly_debt = np.round((annual_income / 12.0) * dti_latent, 2)

    loan_term_months = rng.choice([12, 24, 36, 48, 60], size=n_samples, p=[0.10, 0.20, 0.35, 0.20, 0.15])
    loan_amount = np.round(
        np.clip(annual_income * rng.uniform(0.10, 0.72, size=n_samples), 2000, 120000),
        -2,
    )

    existing_loans = rng.poisson(lam=1.8, size=n_samples).clip(0, 8)
    late_rate = np.where(
        credit_history == CREDIT_HISTORY_ORDER[0],
        2.3,
        np.where(
            credit_history == CREDIT_HISTORY_ORDER[1],
            1.1,
            np.where(credit_history == CREDIT_HISTORY_ORDER[2], 0.45, 0.15),
        ),
    )
    late_payments = rng.poisson(lam=late_rate).clip(0, 10)

    util_base = np.where(
        credit_history == CREDIT_HISTORY_ORDER[0],
        68.0,
        np.where(credit_history == CREDIT_HISTORY_ORDER[1], 48.0, 29.0),
    )
    credit_utilization = np.round(
        np.clip(util_base + rng.normal(0.0, 18.0, size=n_samples), 2.0, 99.0), 1
    )

    savings_balance = np.round(
        np.clip(
            rng.lognormal(mean=8.6, sigma=1.15, size=n_samples)
            * np.where(credit_history == CREDIT_HISTORY_ORDER[3], 1.6, 0.85),
            0.0,
            250000.0,
        ),
        2,
    )

    # Latent log-odds of default (credit_risk == 1)
    dti = (monthly_debt * 12.0) / np.maximum(annual_income, 1.0)
    lti = loan_amount / np.maximum(annual_income, 1.0)
    payment_burden = (monthly_debt + loan_amount / loan_term_months) / np.maximum(
        annual_income / 12.0, 1.0
    )
    savings_ratio = savings_balance / np.maximum(loan_amount, 1.0)

    history_risk = np.select(
        [
            credit_history == CREDIT_HISTORY_ORDER[0],
            credit_history == CREDIT_HISTORY_ORDER[1],
            credit_history == CREDIT_HISTORY_ORDER[2],
            credit_history == CREDIT_HISTORY_ORDER[3],
        ],
        [1.45, 0.45, -0.55, -1.35],
        default=0.0,
    )
    emp_risk = np.select(
        [
            employment == "Employed (Full-Time)",
            employment == "Self-Employed",
            employment == "Employed (Part-Time)",
            employment == "Contract / Freelance",
            employment == "Unemployed",
        ],
        [-0.45, -0.10, 0.20, 0.35, 1.35],
        default=0.0,
    )
    home_risk = np.select(
        [
            home_ownership == "Own",
            home_ownership == "Mortgage",
            home_ownership == "Rent",
            home_ownership == "Other",
        ],
        [-0.35, -0.15, 0.25, 0.35],
        default=0.0,
    )
    purpose_risk = np.select(
        [
            loan_purpose == "Business",
            loan_purpose == "Personal",
            loan_purpose == "Medical",
            loan_purpose == "Debt Consolidation",
        ],
        [0.35, 0.20, 0.15, 0.10],
        default=-0.10,
    )

    logit = (
        -2.05
        + history_risk
        + emp_risk
        + home_risk
        + purpose_risk
        + 2.45 * np.maximum(dti - 0.22, 0.0)
        + 1.35 * np.maximum(lti - 0.35, 0.0)
        + 1.40 * np.maximum(payment_burden - 0.40, 0.0)
        + 0.42 * late_payments
        + 0.14 * existing_loans
        + 0.019 * (credit_utilization - 35.0)
        - 0.45 * np.log1p(savings_ratio)
        - 0.015 * np.maximum(ages - 25, 0)
        + 0.55 * ((dti > 0.38) & (late_payments >= 2)).astype(float)
        + rng.normal(0.0, 0.45, size=n_samples)
    )

    default_prob = _sigmoid(logit)
    credit_risk = rng.binomial(1, default_prob)

    base_day = date(2026, 11, 29)
    assessment_dates = [
        (base_day - timedelta(days=int(i % 90))).isoformat() for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "customer_id": [f"CUS-{10001 + i}" for i in range(n_samples)],
            "age": ages.astype(int),
            "annual_income": annual_income.astype(int),
            "monthly_debt": monthly_debt.astype(float),
            "loan_amount": loan_amount.astype(int),
            "loan_term_months": loan_term_months.astype(int),
            "existing_loans": existing_loans.astype(int),
            "late_payments": late_payments.astype(int),
            "credit_utilization_pct": credit_utilization.astype(float),
            "savings_balance": savings_balance.astype(float),
            "credit_history": credit_history.astype(str),
            "employment_status": employment.astype(str),
            "home_ownership": home_ownership.astype(str),
            "loan_purpose": loan_purpose.astype(str),
            "assessment_date": assessment_dates,
            "credit_risk": credit_risk.astype(int),
        }
    )

    # Inject realistic missing values (~2-3% on selected columns) to exercise imputation
    missing_debt_mask = rng.random(n_samples) < 0.025
    missing_savings_mask = rng.random(n_samples) < 0.030
    missing_emp_mask = rng.random(n_samples) < 0.018
    df.loc[missing_debt_mask, "monthly_debt"] = np.nan
    df.loc[missing_savings_mask, "savings_balance"] = np.nan
    df.loc[missing_emp_mask, "employment_status"] = np.nan

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_credit_dataset()
    default_rate = generated["credit_risk"].mean() * 100
    print(
        f"Generated {len(generated)} rows at {DEFAULT_DATASET_PATH} "
        f"(default rate: {default_rate:.1f}%)."
    )
