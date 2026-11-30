"""Model Management page: train, retrain, inspect saved pipelines, and audit fairness."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data_loader import DEFAULT_CSV_PATH, load_saved_metadata
from src.styles import render_info_banner
from src.train import (
    BEST_MODEL_PATH,
    MODELS_DIR,
    load_champion_model,
    load_model_metrics,
    train_and_evaluate_all,
)


def render_model_management_page() -> None:
    """Render controls to train, retrain, inspect artifacts, and audit fairness."""
    meta = load_saved_metadata() or {}
    artifacts = load_model_metrics()

    render_info_banner(
        "Machine Learning Model Management",
        "Train candidate classifiers, evaluate fairness options (demographic exclusion), and inspect persisted artifacts.",
        icon_name="Cpu",
    )

    col_train, col_status = st.columns([1.1, 1.3])

    with col_train:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                    Training Execution Controls
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                    Trains Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting on the UCI dataset.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Responsible AI Toggle: exclude demographics (Sex, Education, Marriage, Age)
            exclude_demo = st.checkbox(
                "Exclude Demographic Features (Fairness Audit)",
                value=False,
                help="Excludes sex, education, marriage, and age from training to evaluate accuracy vs. demographic fairness.",
            )

            refresh_data = st.checkbox(
                "Force Fresh Dataset Download",
                value=False,
                help="Re-fetches the dataset from the UCI Machine Learning Repository.",
            )

            train_btn = st.button("Train All Models", type="primary", width='stretch')

            if train_btn:
                progress_bar = st.progress(0.0)
                status_box = st.empty()

                def update_progress(prog: float, text: str):
                    progress_bar.progress(prog)
                    status_box.info(text)

                try:
                    new_artifacts = train_and_evaluate_all(
                        force_dataset_refresh=refresh_data,
                        exclude_demographics=exclude_demo,
                        progress_callback=update_progress,
                    )
                    st.success(f"Models successfully trained! Best model: {new_artifacts['champion_model']}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")

    with col_status:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                    Persisted Model Status
                </div>
                """,
                unsafe_allow_html=True,
            )

            if artifacts:
                champ = artifacts["champion_model"]
                st.markdown(
                    f"""
                    <div style="font-size: 0.85rem; line-height: 1.6; color: #94A3B8;">
                        • <strong>Champion Model:</strong> <span style="color: #6366F1; font-weight: 600;">{champ}</span><br/>
                        • <strong>Model Artifact:</strong> <code>models/best_credit_risk_model.pkl</code><br/>
                        • <strong>Last Trained:</strong> {artifacts.get('timestamp', 'Recent')}<br/>
                        • <strong>Dataset Source:</strong> {artifacts.get('dataset_source', 'UCI Repository')}<br/>
                        • <strong>Demographics Excluded:</strong> {'Yes (Fairness Mode)' if artifacts.get('demographics_excluded') else 'No (Full Features)'}<br/>
                        • <strong>Train / Test Split:</strong> {artifacts['train_records']:,} / {artifacts['test_records']:,} records
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

                # Download best model
                if BEST_MODEL_PATH.exists():
                    with open(BEST_MODEL_PATH, "rb") as f:
                        st.download_button(
                            label=f"Download {champ} Pipeline (.pkl)",
                            data=f.read(),
                            file_name="best_credit_risk_model.pkl",
                            mime="application/octet-stream",
                            width='stretch',
                        )
            else:
                st.info("No trained models found on disk. Click 'Train All Models' on the left.")

    # Saved artifacts list
    with st.container(border=True):
        st.markdown(
            """
            <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                Trained Pipeline Registry (models/)
            </div>
            """,
            unsafe_allow_html=True,
        )
        saved_files = list(MODELS_DIR.glob("*.pkl")) + list(MODELS_DIR.glob("*.joblib"))
        if saved_files:
            file_data = [
                {
                    "File Name": f.name,
                    "Size (KB)": round(f.stat().st_size / 1024, 1),
                    "Last Modified": pd.to_datetime(f.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M:%S"),
                }
                for f in saved_files
            ]
            st.dataframe(pd.DataFrame(file_data), width='stretch', hide_index=True)
        else:
            st.write("No serialized pipelines present in models/ yet.")
