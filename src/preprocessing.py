"""Preprocessing pipelines for CredSight AI.

Ensures strict zero data leakage by creating unified Scikit-Learn ColumnTransformers:
- Median imputation for numerical features
- StandardScaler for distance-sensitive linear & neural models
- Preserves raw or engineered features for tree-based models
"""

from __future__ import annotations

from typing import Final, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import (
    DEMOGRAPHIC_FEATURES,
    ENGINEERED_FEATURE_NAMES,
    RAW_FEATURES,
    CreditCardFeatureEngineer,
)


def get_feature_categories(exclude_demographics: bool = False) -> tuple[list[str], list[str]]:
    """Return categorized lists of numerical vs categorical feature names.

    Categorical: sex, education, marriage
    Numerical: limit_bal, age, repayment statuses (pay_1..6), bills (bill_amt1..6),
               payments (pay_amt1..6), and all engineered metrics.
    """
    categorical = ["sex", "education", "marriage"]
    if exclude_demographics:
        categorical = []

    # All other features are numerical/ordinal
    all_raw_plus_eng = [c for c in RAW_FEATURES] + ENGINEERED_FEATURE_NAMES
    numerical = [c for c in all_raw_plus_eng if c not in ["sex", "education", "marriage"]]

    if exclude_demographics and "age" in numerical:
        numerical.remove("age")

    return numerical, categorical


def build_preprocessor(exclude_demographics: bool = False) -> ColumnTransformer:
    """Build a ColumnTransformer fitting exclusively on training data."""
    num_cols, cat_cols = get_feature_categories(exclude_demographics=exclude_demographics)

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [("num", num_transformer, num_cols)]

    if cat_cols:
        cat_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_transformer, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_full_pipeline(
    estimator,
    exclude_demographics: bool = False,
) -> Pipeline:
    """Construct an end-to-end Pipeline: FeatureEngineer -> Preprocessor -> Classifier."""
    return Pipeline(
        steps=[
            ("engineer", CreditCardFeatureEngineer(exclude_demographics=exclude_demographics)),
            ("preprocess", build_preprocessor(exclude_demographics=exclude_demographics)),
            ("classifier", estimator),
        ]
    )
