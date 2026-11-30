"""Standalone model training script for CredSight AI.

Loads the UCI Default of Credit Card Clients dataset (ID: 350), applies
zero-leakage preprocessing and feature engineering, trains Logistic Regression,
Decision Tree, Random Forest, and Gradient Boosting, and saves the champion model.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.train import train_and_evaluate_all


def main() -> None:
    print("=" * 70)
    print(" CredSight AI — Model Training Pipeline (UCI Credit Card Default)")
    print("=" * 70)

    def progress(pct: float, msg: str):
        print(f"[{int(pct * 100):3d}%] {msg}")

    artifacts = train_and_evaluate_all(progress_callback=progress)

    print("\n" + "=" * 70)
    print(f" TRAINING COMPLETE | Champion Model: {artifacts['champion_model']}")
    print("=" * 70)
    print(f"{'Model':<24} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<6} | {'F1-Score':<8} | {'ROC-AUC':<8}")
    print("-" * 74)
    for row in artifacts["comparison_table"]:
        print(
            f"{row['Model']:<24} | {row['Accuracy']:<8.3f} | {row['Precision']:<9.3f} | "
            f"{row['Recall']:<6.3f} | {row['F1-Score']:<8.3f} | {row['ROC-AUC']:<8.3f}"
        )
    print("-" * 74)
    print("Champion model pipeline saved to: models/best_credit_risk_model.pkl")
    print("Detailed metrics and curve data saved to: models/model_metrics.json\n")


if __name__ == "__main__":
    main()
