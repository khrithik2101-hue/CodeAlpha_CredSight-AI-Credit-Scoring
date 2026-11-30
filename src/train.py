"""Model training, validation, and serialization pipeline for CredSight AI.

Models trained and benchmarked:
1. Logistic Regression (with class_weight="balanced")
2. Decision Tree Classifier (balanced, regularized)
3. Random Forest Classifier (balanced_subsample, ensemble)
4. Gradient Boosting Classifier (tuned learning rate and subsample)

Features:
- Stratified 80/20 train/test split (leakage-free)
- Handles ~22.1% default class imbalance through balanced weighting and threshold analysis
- Computes comprehensive test metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
- Extracts confusion matrices, ROC curves, PR curves, and feature/permutation importances
- Saves `models/best_credit_risk_model.pkl` and `models/model_metrics.json`
- Supports demographic exclusion for Responsible AI fairness comparison
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import DEFAULT_CSV_PATH, FEATURE_COLUMNS, TARGET_COLUMN, load_or_fetch_dataset
from src.preprocessing import build_full_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_credit_risk_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return dictionary of classifier estimators configured for credit risk imbalance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=0.1,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            random_state=random_state,
        ),
    }


def downsample_curve(
    x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 50
) -> tuple[list[float], list[float]]:
    """Downsample large curve arrays for compact JSON serialization."""
    if len(x_vals) <= max_points:
        return [round(float(x), 4) for x in x_vals], [round(float(y), 4) for y in y_vals]
    indices = np.linspace(0, len(x_vals) - 1, max_points, dtype=int)
    return (
        [round(float(x_vals[i]), 4) for i in indices],
        [round(float(y_vals[i]), 4) for i in indices],
    )


def train_and_evaluate_all(
    force_dataset_refresh: bool = False,
    exclude_demographics: bool = False,
    progress_callback: Callable[[float, str], None] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train all candidate models on the UCI Credit Card Default dataset.

    Returns the artifacts dictionary and persists them to `models/`.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.05, "Loading and validating UCI Credit Card dataset...")

    df, metadata = load_or_fetch_dataset(force_refresh=force_dataset_refresh)

    # Clean missing target rows if any
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    if progress_callback:
        progress_callback(0.15, "Splitting into stratified Train (80%) and Test (20%) sets...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    models_dict = get_candidate_models(random_state=random_state)
    total_models = len(models_dict)

    comparison_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, list[list[int]]] = {}
    roc_curves: dict[str, dict[str, Any]] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}
    trained_pipelines: dict[str, Any] = {}

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    for i, (name, estimator) in enumerate(models_dict.items()):
        prog = 0.20 + (i / total_models) * 0.65
        if progress_callback:
            progress_callback(prog, f"Training and evaluating {name}...")

        # Construct full pipeline
        pipe = build_full_pipeline(estimator, exclude_demographics=exclude_demographics)

        # 3-Fold Cross-Validation on training data for ROC-AUC
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        # Train on full train set
        t_start = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        # Predict on test set
        t_inf = time.perf_counter()
        y_prob = pipe.predict_proba(X_test)[:, 1]
        inference_time_ms = round(((time.perf_counter() - t_inf) * 1000.0) / len(X_test), 3)

        # Default classification threshold at 0.50
        y_pred = (y_prob >= 0.50).astype(int)

        # Calculate metrics
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        # Save individual model pipeline artifact
        model_filename = f"{name.lower().replace(' ', '_')}.pkl"
        model_path = MODELS_DIR / model_filename
        joblib.dump(pipe, model_path)
        trained_pipelines[name] = pipe

        comparison_rows.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4),
                "CV ROC-AUC Mean": round(cv_mean, 4),
                "CV ROC-AUC Std": round(cv_std, 4),
                "Train Time (ms)": train_time_ms,
                "Inference (ms/row)": inference_time_ms,
                "Artifact": model_filename,
            }
        )

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        confusion_matrices[name] = cm.tolist()

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fpr_ds, tpr_ds = downsample_curve(fpr, tpr)
        roc_curves[name] = {"fpr": fpr_ds, "tpr": tpr_ds, "auc": round(roc_auc, 4)}

        # PR Curve
        pr_p, pr_r, _ = precision_recall_curve(y_test, y_prob)
        r_ds, p_ds = downsample_curve(pr_r[::-1], pr_p[::-1])
        pr_curves[name] = {"recall": r_ds, "precision": p_ds, "ap": round(pr_auc, 4)}

        # Permutation Feature Importance on subset of test data for speed and consistency
        test_sample = X_test.sample(n=min(len(X_test), 500), random_state=42)
        test_sample_y = y_test.loc[test_sample.index]
        p_imp = permutation_importance(
            pipe, test_sample, test_sample_y, scoring="roc_auc", n_repeats=3, random_state=42
        )

        importance_list = []
        for feat_idx, feat_col in enumerate(X.columns):
            importance_list.append(
                {
                    "feature": feat_col,
                    "importance_mean": round(float(p_imp.importances_mean[feat_idx]), 5),
                    "importance_std": round(float(p_imp.importances_std[feat_idx]), 5),
                }
            )
        importance_list.sort(key=lambda x: x["importance_mean"], reverse=True)
        feature_importances[name] = importance_list

    # Determine best model based primarily on ROC-AUC, then F1-score
    best_row = max(comparison_rows, key=lambda x: (x["ROC-AUC"], x["F1-Score"]))
    champion_name = best_row["Model"]
    champion_pipeline = trained_pipelines[champion_name]

    # Save champion to models/best_credit_risk_model.pkl
    joblib.dump(champion_pipeline, BEST_MODEL_PATH)

    # Package all training metadata
    artifacts = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": metadata["dataset_name"],
        "dataset_source": metadata["source"],
        "records_total": metadata["total_records"],
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "default_rate_pct": metadata["default_rate_pct"],
        "champion_model": champion_name,
        "default_threshold": 0.50,
        "features": FEATURE_COLUMNS,
        "demographics_excluded": exclude_demographics,
        "comparison_table": comparison_rows,
        "confusion_matrices": confusion_matrices,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "feature_importances": feature_importances,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    if progress_callback:
        progress_callback(1.0, f"Training complete! Champion model: {champion_name}")

    return artifacts


def load_model_metrics() -> dict[str, Any] | None:
    """Load serialized model comparison and evaluation metrics."""
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def load_champion_model():
    """Load the best saved pipeline from disk."""
    if BEST_MODEL_PATH.exists():
        return joblib.load(BEST_MODEL_PATH)
    return None
