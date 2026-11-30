"""Unit and integration tests for CredSight AI (UCI Credit Card Default pipeline)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_or_fetch_dataset
from src.feature_engineering import engineer_credit_card_features
from src.predict import is_model_trained, predict_batch_dataframe, predict_single_applicant
from src.report_generator import generate_markdown_report, generate_pdf_report_bytes
from src.train import BEST_MODEL_PATH, load_champion_model, load_model_metrics


class CredSightPipelineTests(unittest.TestCase):
    def test_01_uci_dataset_loaded_and_structured(self) -> None:
        """Verify UCI Credit Card Clients dataset is present and has 30,000 rows."""
        df, meta = load_or_fetch_dataset()
        self.assertEqual(len(df), 30000)
        self.assertIn("default", df.columns)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertIn("limit_bal", df.columns)
        self.assertEqual(df["default"].nunique(), 2)

    def test_02_feature_engineering_derives_correct_metrics(self) -> None:
        """Test feature engineering calculates ratios properly without NaN leaks."""
        sample = pd.DataFrame(
            [
                {
                    "limit_bal": 100000.0,
                    "sex": 1,
                    "education": 2,
                    "marriage": 1,
                    "age": 30,
                    "pay_1": 1,
                    "pay_2": 0,
                    "pay_3": 0,
                    "pay_4": 0,
                    "pay_5": 0,
                    "pay_6": 0,
                    "bill_amt1": 50000.0,
                    "bill_amt2": 40000.0,
                    "bill_amt3": 30000.0,
                    "bill_amt4": 20000.0,
                    "bill_amt5": 10000.0,
                    "bill_amt6": 5000.0,
                    "pay_amt1": 5000.0,
                    "pay_amt2": 4000.0,
                    "pay_amt3": 3000.0,
                    "pay_amt4": 2000.0,
                    "pay_amt5": 1000.0,
                    "pay_amt6": 500.0,
                }
            ]
        )
        engineered = engineer_credit_card_features(sample)
        self.assertIn("credit_util_proxy", engineered.columns)
        self.assertIn("avg_bill_amt", engineered.columns)
        self.assertIn("pay_to_bill_ratio", engineered.columns)
        self.assertAlmostEqual(engineered.loc[0, "credit_util_proxy"], 0.50, places=2)
        self.assertEqual(engineered.loc[0, "months_delayed"], 1)

    def test_03_champion_model_and_artifacts_exist(self) -> None:
        """Ensure best model file and training metrics exist and are non-empty."""
        self.assertTrue(BEST_MODEL_PATH.exists())
        self.assertTrue(is_model_trained())
        artifacts = load_model_metrics()
        self.assertIsNotNone(artifacts)
        self.assertIn("champion_model", artifacts)
        self.assertEqual(len(artifacts["comparison_table"]), 4)

    def test_04_single_applicant_prediction(self) -> None:
        """Test single applicant prediction returns credit score and probability."""
        sample_applicant = {
            "limit_bal": 200000.0,
            "sex": 2,
            "education": 1,
            "marriage": 2,
            "age": 28,
            "pay_1": 0,
            "pay_2": 0,
            "pay_3": 0,
            "pay_4": 0,
            "pay_5": 0,
            "pay_6": 0,
            "bill_amt1": 15000.0,
            "bill_amt2": 14000.0,
            "bill_amt3": 12000.0,
            "bill_amt4": 10000.0,
            "bill_amt5": 8000.0,
            "bill_amt6": 6000.0,
            "pay_amt1": 3000.0,
            "pay_amt2": 2500.0,
            "pay_amt3": 2000.0,
            "pay_amt4": 1500.0,
            "pay_amt5": 1000.0,
            "pay_amt6": 1000.0,
        }
        pred = predict_single_applicant(sample_applicant)
        self.assertIn("default_probability", pred)
        self.assertIn("credit_score", pred)
        self.assertIn("risk_tier", pred)
        self.assertTrue(300 <= pred["credit_score"] <= 850)

    def test_05_report_generators(self) -> None:
        """Verify report generation produces valid Markdown and PDF byte streams."""
        md_text = generate_markdown_report()
        self.assertIn("CredSight AI", md_text)
        self.assertIn("UCI Default of Credit Card Clients", md_text)

        pdf_bytes = generate_pdf_report_bytes()
        self.assertGreater(len(pdf_bytes), 1000)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
