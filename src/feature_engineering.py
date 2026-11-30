"""Domain-grounded feature engineering and scikit-learn transformers for the UCI Credit Card dataset.

Features engineered strictly from actual dataset variables (Bill Amounts 1-6, Payments 1-6, Repayment Status 1-6, Limit Bal):
1. `avg_bill_amt`: Mean of bill amounts across 6 months.
2. `max_bill_amt`: Peak bill amount across 6 months.
3. `avg_pay_amt`: Mean previous payments across 6 months.
4. `total_pay_amt`: Sum of previous payments across 6 months.
5. `total_bill_amt`: Sum of bill amounts across 6 months.
6. `pay_to_bill_ratio`: Ratio of total payments to total bills (liquidity / payoff capacity).
7. `months_delayed`: Count of months with payment delay (status > 0).
8. `max_delay`: Worst repayment delay across the 6-month observation window.
9. `avg_delay`: Average repayment delay status across the 6-month observation window.
10. `credit_util_proxy`: Ratio of latest bill amount (bill_amt1) to credit limit (limit_bal).

All transformations are encapsulated in a Scikit-Learn Transformer to eliminate data leakage.
"""

from __future__ import annotations

from typing import Final, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Raw 23 explanatory features from UCI ID 350
RAW_FEATURES: Final[list[str]] = [
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
    "pay_1",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]

BILL_COLS = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]
PAY_COLS = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]
STATUS_COLS = ["pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

ENGINEERED_FEATURE_NAMES: Final[list[str]] = [
    "avg_bill_amt",
    "max_bill_amt",
    "avg_pay_amt",
    "total_pay_amt",
    "total_bill_amt",
    "pay_to_bill_ratio",
    "months_delayed",
    "max_delay",
    "avg_delay",
    "credit_util_proxy",
]

# Sensitive demographic columns supporting fairness audit toggle
DEMOGRAPHIC_FEATURES: Final[list[str]] = ["sex", "education", "marriage", "age"]


def engineer_credit_card_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive financial metrics while ensuring numerical stability."""
    out = df.copy()

    # Ensure required raw columns exist
    for c in RAW_FEATURES:
        if c not in out.columns:
            out[c] = 0.0

    bills = out[BILL_COLS].to_numpy(dtype=float)
    pays = out[PAY_COLS].to_numpy(dtype=float)
    statuses = out[STATUS_COLS].to_numpy(dtype=float)
    limit = np.maximum(out["limit_bal"].to_numpy(dtype=float), 1.0)

    # 1. Bill metrics
    avg_bill = np.mean(bills, axis=1)
    max_bill = np.max(bills, axis=1)
    total_bill = np.sum(bills, axis=1)

    # 2. Payment metrics
    avg_pay = np.mean(pays, axis=1)
    total_pay = np.sum(pays, axis=1)

    # 3. Pay to bill ratio
    # If total_bill <= 0 and total_pay > 0, ratio is 1.0 (paid full/zero balance).
    # Otherwise total_pay / max(total_bill, 1.0)
    denom_bill = np.maximum(total_bill, 1.0)
    pay_to_bill = np.where(total_bill <= 0, 1.0, np.clip(total_pay / denom_bill, 0.0, 5.0))

    # 4. Repayment delay statistics (values > 0 indicate delayed payment by months)
    delayed_months_mask = statuses > 0
    months_delayed = np.sum(delayed_months_mask, axis=1)
    max_delay = np.max(statuses, axis=1)
    avg_delay = np.mean(statuses, axis=1)

    # 5. Credit utilization proxy based on latest bill
    latest_bill = bills[:, 0]  # bill_amt1
    credit_util = np.clip(latest_bill / limit, -1.0, 3.0)

    # Attach engineered features
    out["avg_bill_amt"] = avg_bill
    out["max_bill_amt"] = max_bill
    out["avg_pay_amt"] = avg_pay
    out["total_pay_amt"] = total_pay
    out["total_bill_amt"] = total_bill
    out["pay_to_bill_ratio"] = pay_to_bill
    out["months_delayed"] = months_delayed
    out["max_delay"] = max_delay
    out["avg_delay"] = avg_delay
    out["credit_util_proxy"] = credit_util

    return out


class CreditCardFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-Learn compatible Feature Engineering Transformer."""

    def __init__(self, exclude_demographics: bool = False):
        self.exclude_demographics = exclude_demographics
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CreditCardFeatureEngineer":
        transformed = engineer_credit_card_features(X)
        cols = list(transformed.columns)
        if self.exclude_demographics:
            cols = [c for c in cols if c not in DEMOGRAPHIC_FEATURES]
        self.feature_names_out_ = cols
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = engineer_credit_card_features(X)
        if self.exclude_demographics:
            transformed = transformed.drop(
                columns=[c for c in DEMOGRAPHIC_FEATURES if c in transformed.columns]
            )
        return transformed[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        return np.array(self.feature_names_out_)
