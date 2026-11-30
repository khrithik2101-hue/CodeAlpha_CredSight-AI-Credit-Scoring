"""Dataset loader and validator for CredSight AI.

Primary Dataset:
UCI Machine Learning Repository: Default of Credit Card Clients (ID: 350)
Official URL: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
Records: 30,000, 23 explanatory features + binary target ('default payment next month').

Handles:
1. `ucimlrepo` library (fetch_ucirepo(id=350)) with mapping from X1-X23 and Y
2. Direct HTTP fallback to UCI repository zip archive
3. Caching to `dataset/raw/` and `dataset/processed/` with `dataset/dataset_metadata.json`
4. Automated data quality auditing (missingness, duplicates, distributions, column types)
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd

# Directory constants
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
METADATA_FILE = DATASET_DIR / "dataset_metadata.json"

DEFAULT_CSV_PATH = PROCESSED_DIR / "credit_card_clients.csv"
LEGACY_DATASET_PATH = DATASET_DIR / "credit_scoring_dataset.csv"

UCI_DATASET_ID = 350
UCI_FALLBACK_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)

# Standard naming mapping for ucimlrepo X1-X23 / Y and raw column variations
UCI_VAR_MAPPING: dict[str, str] = {
    "X1": "limit_bal",
    "X2": "sex",
    "X3": "education",
    "X4": "marriage",
    "X5": "age",
    "X6": "pay_1",
    "X7": "pay_2",
    "X8": "pay_3",
    "X9": "pay_4",
    "X10": "pay_5",
    "X11": "pay_6",
    "X12": "bill_amt1",
    "X13": "bill_amt2",
    "X14": "bill_amt3",
    "X15": "bill_amt4",
    "X16": "bill_amt5",
    "X17": "bill_amt6",
    "X18": "pay_amt1",
    "X19": "pay_amt2",
    "X20": "pay_amt3",
    "X21": "pay_amt4",
    "X22": "pay_amt5",
    "X23": "pay_amt6",
    "Y": "default",
    # Original header variations
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_1",
    "PAY_1": "pay_1",
    "PAY_2": "pay_2",
    "PAY_3": "pay_3",
    "PAY_4": "pay_4",
    "PAY_5": "pay_5",
    "PAY_6": "pay_6",
    "BILL_AMT1": "bill_amt1",
    "BILL_AMT2": "bill_amt2",
    "BILL_AMT3": "bill_amt3",
    "BILL_AMT4": "bill_amt4",
    "BILL_AMT5": "bill_amt5",
    "BILL_AMT6": "bill_amt6",
    "PAY_AMT1": "pay_amt1",
    "PAY_AMT2": "pay_amt2",
    "PAY_AMT3": "pay_amt3",
    "PAY_AMT4": "pay_amt4",
    "PAY_AMT5": "pay_amt5",
    "PAY_AMT6": "pay_amt6",
    "default payment next month": "default",
    "default": "default",
}

# 23 primary input features in original logical order
FEATURE_COLUMNS: list[str] = [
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

TARGET_COLUMN = "default"

DATA_DICTIONARY: dict[str, dict[str, str]] = {
    "limit_bal": {
        "label": "Credit Limit (NT$)",
        "description": "Amount of given credit (includes individual and supplementary credit).",
        "type": "Numerical",
    },
    "sex": {
        "label": "Gender",
        "description": "1 = Male, 2 = Female. (Demographic feature; fairness audit enabled)",
        "type": "Categorical",
    },
    "education": {
        "label": "Education Level",
        "description": "1 = Graduate school, 2 = University, 3 = High school, 4 = Others/Unknown.",
        "type": "Categorical",
    },
    "marriage": {
        "label": "Marital Status",
        "description": "1 = Married, 2 = Single, 3 = Others/Divorced.",
        "type": "Categorical",
    },
    "age": {
        "label": "Age",
        "description": "Age in years.",
        "type": "Numerical",
    },
    "pay_1": {
        "label": "Repayment Status Sep",
        "description": "Repayment status in September (-2=No consumption, -1=Paid in full, 0=Revolving credit, 1=1 mo delay, 2=2 mo delay...)",
        "type": "Ordinal / Status",
    },
    "pay_2": {
        "label": "Repayment Status Aug",
        "description": "Repayment status in August.",
        "type": "Ordinal / Status",
    },
    "pay_3": {
        "label": "Repayment Status Jul",
        "description": "Repayment status in July.",
        "type": "Ordinal / Status",
    },
    "pay_4": {
        "label": "Repayment Status Jun",
        "description": "Repayment status in June.",
        "type": "Ordinal / Status",
    },
    "pay_5": {
        "label": "Repayment Status May",
        "description": "Repayment status in May.",
        "type": "Ordinal / Status",
    },
    "pay_6": {
        "label": "Repayment Status Apr",
        "description": "Repayment status in April.",
        "type": "Ordinal / Status",
    },
    "bill_amt1": {
        "label": "Bill Statement Sep (NT$)",
        "description": "Amount of bill statement in September.",
        "type": "Numerical",
    },
    "bill_amt2": {
        "label": "Bill Statement Aug (NT$)",
        "description": "Amount of bill statement in August.",
        "type": "Numerical",
    },
    "bill_amt3": {
        "label": "Bill Statement Jul (NT$)",
        "description": "Amount of bill statement in July.",
        "type": "Numerical",
    },
    "bill_amt4": {
        "label": "Bill Statement Jun (NT$)",
        "description": "Amount of bill statement in June.",
        "type": "Numerical",
    },
    "bill_amt5": {
        "label": "Bill Statement May (NT$)",
        "description": "Amount of bill statement in May.",
        "type": "Numerical",
    },
    "bill_amt6": {
        "label": "Bill Statement Apr (NT$)",
        "description": "Amount of bill statement in April.",
        "type": "Numerical",
    },
    "pay_amt1": {
        "label": "Previous Payment Sep (NT$)",
        "description": "Amount of previous payment in September.",
        "type": "Numerical",
    },
    "pay_amt2": {
        "label": "Previous Payment Aug (NT$)",
        "description": "Amount of previous payment in August.",
        "type": "Numerical",
    },
    "pay_amt3": {
        "label": "Previous Payment Jul (NT$)",
        "description": "Amount of previous payment in July.",
        "type": "Numerical",
    },
    "pay_amt4": {
        "label": "Previous Payment Jun (NT$)",
        "description": "Amount of previous payment in June.",
        "type": "Numerical",
    },
    "pay_amt5": {
        "label": "Previous Payment May (NT$)",
        "description": "Amount of previous payment in May.",
        "type": "Numerical",
    },
    "pay_amt6": {
        "label": "Previous Payment Apr (NT$)",
        "description": "Amount of previous payment in April.",
        "type": "Numerical",
    },
    "default": {
        "label": "Default Payment Next Month",
        "description": "Binary target variable (1 = Default, 0 = Non-default).",
        "type": "Binary Target",
    },
}


def ensure_directories() -> None:
    """Ensure raw and processed dataset folders exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case and drop the non-predictive ID column."""
    cleaned = df.copy()

    # Drop ID if present
    for id_col in ["ID", "id", "Id"]:
        if id_col in cleaned.columns:
            cleaned.drop(columns=[id_col], inplace=True)

    # Rename according to mapping
    rename_dict = {}
    for col in cleaned.columns:
        norm = str(col).strip()
        if norm in UCI_VAR_MAPPING:
            rename_dict[col] = UCI_VAR_MAPPING[norm]
        elif norm.upper() in UCI_VAR_MAPPING:
            rename_dict[col] = UCI_VAR_MAPPING[norm.upper()]
        elif "default" in norm.lower():
            rename_dict[col] = "default"

    cleaned.rename(columns=rename_dict, inplace=True)
    return cleaned


def fetch_from_ucimlrepo() -> pd.DataFrame:
    """Fetch using the official `ucimlrepo` library."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    X = dataset.data.features
    y = dataset.data.targets

    if isinstance(y, pd.DataFrame):
        target_series = y.iloc[:, 0].rename("default")
    else:
        target_series = pd.Series(y, name="default")

    combined = pd.concat([X, target_series], axis=1)
    return combined


def fetch_from_uci_direct_fallback() -> pd.DataFrame:
    """Fallback: direct download from the official UCI zip archive if ucimlrepo fails."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    req = urllib.request.Request(UCI_FALLBACK_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as response:
        zip_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        file_list = z.namelist()
        excel_files = [f for f in file_list if f.endswith(".xls") or f.endswith(".xlsx")]
        csv_files = [f for f in file_list if f.endswith(".csv")]

        if excel_files:
            target_file = excel_files[0]
            with z.open(target_file) as f:
                df = pd.read_excel(f, header=1)
        elif csv_files:
            target_file = csv_files[0]
            with z.open(target_file) as f:
                df = pd.read_csv(f)
        else:
            raise FileNotFoundError("Could not find data file inside UCI archive.")

    return df


def load_or_fetch_dataset(force_refresh: bool = False) -> Tuple[pd.DataFrame, dict[str, Any]]:
    """Acquire the UCI Credit Card Default dataset with caching and validation.

    Returns:
        (DataFrame, metadata_dict)
    """
    ensure_directories()

    # 1. Check if already cached locally
    if DEFAULT_CSV_PATH.exists() and not force_refresh:
        df = pd.read_csv(DEFAULT_CSV_PATH)
        df = standardize_columns(df)
        metadata = get_dataset_metadata(df, source="Local Cache (dataset/processed/)")
        return df, metadata

    errors = []
    df = None
    source_used = ""

    # 2. Attempt fetching via ucimlrepo
    try:
        raw_df = fetch_from_ucimlrepo()
        df = standardize_columns(raw_df)
        source_used = "UCI Repository API (ucimlrepo)"
    except Exception as e:
        errors.append(f"ucimlrepo fetch failed: {str(e)}")
        # 3. Fallback to direct HTTP download
        try:
            raw_df = fetch_from_uci_direct_fallback()
            df = standardize_columns(raw_df)
            source_used = "UCI Archive Direct Fallback (archive.ics.uci.edu)"
        except Exception as e2:
            errors.append(f"Direct download fallback failed: {str(e2)}")

    # 4. If network failed, check for legacy file or cached raw
    if df is None:
        if LEGACY_DATASET_PATH.exists():
            df = pd.read_csv(LEGACY_DATASET_PATH)
            df = standardize_columns(df)
            source_used = "Local Fallback Cache"
        else:
            raise RuntimeError(
                f"Failed to acquire dataset from UCI repository. Errors: {' | '.join(errors)}"
            )

    # Validate target presence
    if "default" not in df.columns:
        raise ValueError(
            f"Target variable 'default' could not be found. Columns available: {list(df.columns)}"
        )

    # Cast to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Save to processed directory and legacy file
    df.to_csv(DEFAULT_CSV_PATH, index=False)
    df.to_csv(LEGACY_DATASET_PATH, index=False)

    metadata = get_dataset_metadata(df, source=source_used)
    save_metadata(metadata)

    return df, metadata


def get_dataset_metadata(df: pd.DataFrame, source: str = "UCI ML Repository") -> dict[str, Any]:
    """Calculate summary statistics and data quality metrics for the dataset."""
    target_counts = df["default"].value_counts().to_dict() if "default" in df.columns else {}
    total_records = len(df)
    default_count = int(target_counts.get(1, 0))
    non_default_count = int(target_counts.get(0, 0))
    default_rate = round((default_count / total_records * 100), 2) if total_records > 0 else 0.0

    missing_dict = df.isna().sum().to_dict()
    missing_total = int(sum(missing_dict.values()))
    duplicates_count = int(df.duplicated().sum())

    metadata = {
        "dataset_name": "UCI Default of Credit Card Clients Dataset",
        "dataset_id": UCI_DATASET_ID,
        "source": source,
        "url": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "total_records": total_records,
        "total_features": len(df.columns) - (1 if "default" in df.columns else 0),
        "target_variable": "default",
        "default_count": default_count,
        "non_default_count": non_default_count,
        "default_rate_pct": default_rate,
        "missing_values_total": missing_total,
        "duplicate_rows": duplicates_count,
        "last_loaded": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "columns": list(df.columns),
    }
    return metadata


def save_metadata(metadata: dict[str, Any]) -> None:
    """Save dataset metadata to json."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_saved_metadata() -> dict[str, Any] | None:
    """Load cached dataset metadata if available."""
    if METADATA_FILE.exists():
        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None
