"""Local, zero-API-cost AI Data Analyst assistant for CredSight AI.

Answers user questions about the real dataset and model artifacts deterministically:
- What is the default rate?
- Which features are most important?
- Compare all trained models.
- Summarize the dataset.
- What are the limitations of this model?
- What changes when the threshold is modified?
- What is the recommended model?
"""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_or_fetch_dataset, load_saved_metadata
from src.styles import render_info_banner
from src.train import load_model_metrics


def answer_query(query: str, meta: dict, artifacts: dict) -> str:
    """Deterministic, context-aware rule-based response generator."""
    q = query.lower().strip()

    # Default rate queries
    if "default rate" in q or "class balance" in q or "imbalance" in q or "target" in q:
        rate = meta.get("default_rate_pct", 22.12)
        return (
            f"**Observed Default Rate**: The UCI dataset has an observed default rate of **{rate}%** "
            f"({meta.get('default_count', 6636):,} defaults vs. {meta.get('non_default_count', 23364):,} non-defaults).\n\n"
            f"**Analytical Context**: Because approximately 77.9% of clients do not default, raw accuracy is an inadequate metric. "
            f"A naive classifier guessing 'No Default' would achieve 77.9% accuracy but catch 0% of credit defaults."
        )

    # Feature importance
    if "feature" in q or "important" in q or "importance" in q or "driver" in q or "shap" in q:
        champ = artifacts.get("champion_model", "Gradient Boosting")
        feat_list = artifacts.get("feature_importances", {}).get(champ, [])[:5]
        resp = f"**Top Predictive Features for Champion Model ({champ})**:\n"
        for i, f in enumerate(feat_list, 1):
            resp += f"{i}. **{f['feature']}**: {f['importance_mean']:.4f} ROC-AUC drop on permutation\n"
        resp += (
            "\n*Key Finding*: Recent repayment delay status (`pay_1` in September and `pay_2` in August) and credit utilization "
            "are the strongest predictors of default risk in the UCI dataset."
        )
        return resp

    # Model comparison
    if "compare" in q or "model" in q or "champion" in q or "best model" in q or "leaderboard" in q:
        champ = artifacts.get("champion_model", "Gradient Boosting")
        rows = artifacts.get("comparison_table", [])
        resp = f"**Trained Classifier Comparison (Champion: {champ})**:\n\n"
        resp += "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |\n| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        for r in rows:
            resp += f"| {r['Model']} | {r['Accuracy']:.3f} | {r['Precision']:.3f} | {r['Recall']:.3f} | {r['F1-Score']:.3f} | {r['ROC-AUC']:.3f} |\n"
        resp += f"\n**Selection Rationale**: {champ} achieves the highest discriminative power (ROC-AUC {rows[0]['ROC-AUC']:.3f}) and balanced error distribution on the 6,000 held-out test accounts."
        return resp

    # Dataset summary
    if "dataset" in q or "summary" in q or "overview" in q or "size" in q or "uci" in q:
        return (
            f"**UCI Default of Credit Card Clients Dataset Summary**:\n"
            f"- **Total Accounts**: {meta.get('total_records', 30000):,}\n"
            f"- **Features**: 23 explanatory variables + 1 target (`default`)\n"
            f"- **Demographics**: Gender, Education, Marital Status, Age\n"
            f"- **Financials**: 6 months of statement balances (`bill_amt1..6`) and payments (`pay_amt1..6`)\n"
            f"- **Repayment Delay**: 6 months of categorical repayment status (`pay_1..6`)\n"
            f"- **Missing Values**: Zero recorded missing cells in standard UCI ID 350."
        )

    # Threshold queries
    if "threshold" in q or "cutoff" in q or "policy" in q:
        return (
            "**Classification Threshold Impact**:\n"
            "- **Lowering Threshold (e.g. 0.30)**: Flags more applicants as High Risk. Improves Recall (catches more defaults) "
            "but increases False Positives (rejects good applicants).\n"
            "- **Raising Threshold (e.g. 0.70)**: Approves more applicants. Improves Precision but increases False Negatives (loans granted to clients who subsequently default).\n"
            "- The Credit Policy Simulator page allows interactive calibration of this trade-off."
        )

    # Limitations
    if "limitation" in q or "bias" in q or "fairness" in q:
        return (
            "**Model Limitations & Governance Guidelines**:\n"
            "1. **Temporal Horizon**: The dataset represents historical credit performance over a 6-month window in Taiwan (2005) and does not account for macroeconomic shifts.\n"
            "2. **Demographic Attributes**: Features like Gender (`sex`) and Marital Status (`marriage`) exhibit disparate error distributions. The Model Management page supports excluding demographics.\n"
            "3. **Correlation vs. Causation**: Feature importance reflects predictive association within the model, not necessarily real-world causal drivers."
        )

    # Default fallback guide
    return (
        "I can answer questions based on the real dataset and model artifacts! Try asking:\n"
        "- *What is the default rate?*\n"
        "- *Which features are most important?*\n"
        "- *Compare all trained models*\n"
        "- *Summarize the dataset*\n"
        "- *What are the limitations of this model?*\n"
        "- *What happens when the decision threshold is changed?*"
    )


def render_ai_analyst_page() -> None:
    """Render the conversational data analyst assistant."""
    render_info_banner(
        "CredSight AI Data Analyst (Local Data-Aware Assistant)",
        "Query the platform about dataset characteristics, model benchmarks, feature contributions, and governance metrics with zero external API dependencies.",
        icon_name="UsersRound",
    )

    meta = load_saved_metadata() or {}
    artifacts = load_model_metrics() or {}

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your CredSight AI Analyst. I have full context on the 30,000 UCI Credit Card records, "
                    "our trained classifiers, and feature importance rankings. How can I assist your analysis today?"
                ),
            }
        ]

    # Sample query prompts
    col_q1, col_q2, col_q3 = st.columns(3)
    with col_q1:
        if st.button("What is the default rate?", width='stretch'):
            st.session_state["chat_history"].append({"role": "user", "content": "What is the default rate?"})
            ans = answer_query("What is the default rate?", meta, artifacts)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans})
            st.rerun()
    with col_q2:
        if st.button("Which features are most important?", width='stretch'):
            st.session_state["chat_history"].append({"role": "user", "content": "Which features are most important?"})
            ans = answer_query("Which features are most important?", meta, artifacts)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans})
            st.rerun()
    with col_q3:
        if st.button("Compare all trained models", width='stretch'):
            st.session_state["chat_history"].append({"role": "user", "content": "Compare all trained models"})
            ans = answer_query("Compare all trained models", meta, artifacts)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans})
            st.rerun()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Chat messages display
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input box
    if user_prompt := st.chat_input("Ask a question about the dataset, models, or credit risk metrics..."):
        st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
        response = answer_query(user_prompt, meta, artifacts)
        st.session_state["chat_history"].append({"role": "assistant", "content": response})
        st.rerun()
