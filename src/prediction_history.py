"""Local SQLite database for storing, searching, filtering, and exporting prediction history.

Stores only non-sensitive audit metadata:
- Prediction ID (UUID)
- Timestamp
- Model Name
- Predicted Risk Category
- Default Probability (%)
- FICO Score Proxy
- Anonymized Customer Identifier (e.g., CUS-xxxx)
- Decision Threshold
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "models" / "prediction_history.db"


def init_db() -> None:
    """Initialize the SQLite audit log database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                probability REAL NOT NULL,
                credit_score INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                threshold REAL NOT NULL,
                decision TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(
    customer_id: str,
    model_name: str,
    probability: float,
    credit_score: int,
    risk_tier: str,
    threshold: float = 0.50,
) -> str:
    """Append a prediction audit record to the local SQLite database."""
    init_db()
    pred_id = f"PRED-{uuid.uuid4().hex[:8].upper()}"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    decision = "Reject (High Risk)" if probability >= (threshold * 100.0) else "Approve (Low/Moderate Risk)"

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO prediction_history 
            (prediction_id, timestamp, customer_id, model_name, probability, credit_score, risk_tier, threshold, decision)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (pred_id, ts, customer_id, model_name, probability, credit_score, risk_tier, threshold, decision),
        )
        conn.commit()
    return pred_id


def get_prediction_history(
    search_term: str = "",
    risk_filter: str = "All",
    limit: int = 100,
) -> pd.DataFrame:
    """Retrieve history records with optional search and filtering."""
    init_db()
    query = "SELECT * FROM prediction_history WHERE 1=1"
    params: list[Any] = []

    if search_term:
        query += " AND (customer_id LIKE ? OR prediction_id LIKE ? OR model_name LIKE ?)"
        term = f"%{search_term}%"
        params.extend([term, term, term])

    if risk_filter != "All":
        query += " AND risk_tier = ?"
        params.append(risk_filter)

    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def clear_prediction_history() -> None:
    """Truncate the history table."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()


def delete_prediction(prediction_id: str) -> None:
    """Delete a single prediction record."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM prediction_history WHERE prediction_id = ?", (prediction_id,))
        conn.commit()
