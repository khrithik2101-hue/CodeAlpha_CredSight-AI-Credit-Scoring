"""Inference, batch scoring, and probability-to-score service for CredSight AI.

Translates real UCI credit card default probabilities into:
- Credit Risk Category: Low Risk (< threshold) vs High Risk (>= threshold)
- FICO-style Credit Score proxy (300-850)
- Factor contribution breakdowns and actionable insights
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, load_or_fetch_dataset
from src.explainability import get_feature_contributions
from src.prediction_history import log_prediction
from src.train import BEST_MODEL_PATH, MODELS_DIR, load_champion_model, load_model_metrics


def is_model_trained() -> bool:
    """Check if the champion model pipeline is saved and ready."""
    return BEST_MODEL_PATH.exists()


def probability_to_credit_score(prob: float) -> int:
    """Map predicted default probability (0.0 to 1.0) into a standard 300 to 850 score."""
    p = float(np.clip(prob, 0.0, 1.0))
    # Higher default probability -> Lower credit score
    return int(round(850.0 - p * 550.0))


def probability_to_risk_tier(prob: float, threshold: float = 0.50) -> tuple[str, str]:
    """Return Risk Category and CSS badge class based on probability and decision threshold."""
    p = float(np.clip(prob, 0.0, 1.0))
    if p < (threshold * 0.70):
        return "Low Risk", "low"
    elif p < threshold:
        return "Moderate Risk", "medium"
    else:
        return "High Risk", "high"


def predict_single_applicant(
    applicant_data: dict[str, Any],
    threshold: float = 0.50,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run real model inference on a single applicant record with explanations.

    Input features must match the 23 explanatory variables of the UCI dataset.
    """
    if not is_model_trained():
        raise RuntimeError("No trained model found. Please train models first in Model Management.")

    # Select pipeline
    if model_name:
        filename = f"{model_name.lower().replace(' ', '_')}.pkl"
        path = MODELS_DIR / filename
        pipe = joblib.load(path) if path.exists() else load_champion_model()
    else:
        pipe = load_champion_model()

    input_df = pd.DataFrame([{col: applicant_data.get(col, 0.0) for col in FEATURE_COLUMNS}])

    prob = float(pipe.predict_proba(input_df)[0, 1])
    score = probability_to_credit_score(prob)
    tier, badge_class = probability_to_risk_tier(prob, threshold=threshold)
    is_default = bool(prob >= threshold)

    # Compute local feature contributions (Explainable AI)
    contributions = get_feature_contributions(input_df, pipeline=pipe)

    # Log to SQLite prediction history
    customer_id = applicant_data.get("customer_id", "CUS-APPLICANT")
    log_id = log_prediction(
        customer_id=customer_id,
        model_name=model_name or "Champion Model",
        probability=round(prob * 100.0, 2),
        credit_score=score,
        risk_tier=tier,
        threshold=threshold,
    )

    # Generate explanations based on actual financial ratios and repayment history
    pay_1 = int(applicant_data.get("pay_1", 0))
    limit_bal = float(applicant_data.get("limit_bal", 1.0))
    bill_1 = float(applicant_data.get("bill_amt1", 0.0))
    util = round((bill_1 / max(limit_bal, 1.0)) * 100, 1)

    insights = []
    if pay_1 > 0:
        insights.append(f"Recent payment delay in September of {pay_1} month(s) significantly elevates risk.")
    elif pay_1 == -1:
        insights.append("Account paid in full in the most recent billing cycle.")
    else:
        insights.append("Revolving balance or zero delay in the latest cycle.")

    if util > 80.0:
        insights.append(f"High credit utilization ({util}%) increases vulnerability to default.")
    elif util < 30.0:
        insights.append(f"Healthy credit utilization ({util}%) positively supports repayment capacity.")

    # Calculate payment to bill
    total_bill = sum(float(applicant_data.get(f"bill_amt{i}", 0.0)) for i in range(1, 7))
    total_pay = sum(float(applicant_data.get(f"pay_amt{i}", 0.0)) for i in range(1, 7))
    if total_bill > 0:
        ratio = round((total_pay / total_bill) * 100, 1)
        insights.append(f"6-Month Cumulative Repayment Ratio: {ratio}% of total billed balance.")

    return {
        "prediction_id": log_id,
        "model_used": model_name or "Champion Model",
        "default_probability": round(prob * 100.0, 2),
        "predicted_label": 1 if is_default else 0,
        "risk_tier": tier,
        "badge_class": badge_class,
        "credit_score": score,
        "threshold_used": threshold,
        "insights": insights,
        "utilization_pct": util,
        "contributions": contributions,
    }


def predict_batch_dataframe(
    df: pd.DataFrame,
    threshold: float = 0.50,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Score an entire DataFrame of applicants."""
    if not is_model_trained():
        raise RuntimeError("Model is not trained yet.")

    pipe = load_champion_model()
    # Align features
    aligned = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        aligned[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else 0.0

    probs = pipe.predict_proba(aligned)[:, 1]
    result = df.copy()
    result["default_probability_pct"] = np.round(probs * 100.0, 2)
    result["predicted_credit_score"] = [probability_to_credit_score(p) for p in probs]
    result["risk_classification"] = [
        probability_to_risk_tier(p, threshold)[0] for p in probs
    ]
    result["predicted_default"] = (probs >= threshold).astype(int)
    return result
