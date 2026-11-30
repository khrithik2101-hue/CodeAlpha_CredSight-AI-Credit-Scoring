"""Plotly chart builders matching the dark graphite and emerald analytics palette.

Color specification:
- Background: transparent
- Text primary: #F3F4F6
- Text secondary: #9CA3AF
- Muted text: #6B7280
- Gridlines: rgba(48, 51, 59, 0.5)
- Accents: #10B981 (Primary Emerald), #34D399 (Secondary Emerald)
- Status: #10B981 (Low Risk), #F59E0B (Medium Risk), #EF4444 (High Risk)
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RISK_COLORS: dict[str, str] = {
    "Low Risk": "#10B981",
    "Medium Risk": "#F59E0B",
    "High Risk": "#EF4444",
}

MODEL_COLORS: dict[str, str] = {
    "Logistic Regression": "#34D399",
    "Decision Tree": "#9CA3AF",
    "Random Forest": "#10B981",
    "Gradient Boosting": "#059669",
}

RISK_ORDER: list[str] = ["Low Risk", "Medium Risk", "High Risk"]


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply consistent fintech dark theme styling to any Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#F3F4F6", family="Inter, sans-serif"),
            x=0.01,
            y=0.96,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9CA3AF", size=11, family="Inter, sans-serif"),
        margin=dict(l=16, r=16, t=48, b=16),
        height=height,
        hoverlabel=dict(
            bgcolor="#1B1D23",
            font_size=12,
            font_family="Inter, sans-serif",
            bordercolor="#30333B",
        ),
    )
    return fig


def build_risk_distribution_chart(
    df: pd.DataFrame, is_live: bool = False
) -> go.Figure:
    """Build a donut chart showing customer risk tier proportions."""
    counts = (
        df["Risk Category"]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Risk Category", "Customers"]

    fig = px.pie(
        counts,
        names="Risk Category",
        values="Customers",
        hole=0.64,
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent+label",
        marker=dict(line=dict(color="#1B1D23", width=2)),
        hovertemplate="<b>%{label}</b><br>%{value} customers (%{percent})<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    title = "Portfolio Risk Distribution" if is_live else "Risk Distribution (Illustrative Sample)"
    return _apply_clean_layout(fig, title)


def build_customer_risk_distribution_chart(
    df: pd.DataFrame, is_live: bool = False
) -> go.Figure:
    """Build a credit score distribution histogram segmented by risk tier."""
    fig = px.histogram(
        df,
        x="Credit Score",
        color="Risk Category",
        nbins=22,
        category_orders={"Risk Category": RISK_ORDER},
        color_discrete_map=RISK_COLORS,
        barmode="stack",
    )
    fig.update_traces(marker=dict(line=dict(color="#1B1D23", width=1)))
    fig.update_xaxes(
        title="Credit Score",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(
        title="Number of Customers",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    title = (
        "Customer Credit Score Distribution by Risk Tier"
        if is_live
        else "Customer Risk Distribution by Score Band (Illustrative)"
    )
    return _apply_clean_layout(fig, title)


def build_dti_income_scatter_chart(df: pd.DataFrame) -> go.Figure:
    """Build an interactive scatter plot of DTI Ratio vs Annual Income by risk tier."""
    sample = df.sample(n=min(len(df), 600), random_state=42) if len(df) > 600 else df
    fig = px.scatter(
        sample,
        x="Annual Income ($)",
        y="DTI Ratio (%)",
        color="Risk Category",
        category_orders={"Risk Category": RISK_ORDER},
        color_discrete_map=RISK_COLORS,
        opacity=0.75,
        hover_data=["Customer ID", "Credit Score", "Late Payments"],
    )
    fig.update_traces(marker=dict(size=6, line=dict(width=0.5, color="#1B1D23")))
    fig.update_xaxes(
        title="Annual Income ($)",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(
        title="Debt-to-Income Ratio (%)",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Debt-to-Income vs. Annual Income Risk Profile", height=360)


def build_risk_gauge_chart(
    score: int, risk_category: str, is_live: bool = False
) -> go.Figure:
    """Build a gauge chart visualizing the credit score (300-850)."""
    bar_color = RISK_COLORS.get(risk_category, "#10B981")
    label = "ML Credit Score (300–850)" if is_live else "Credit Score (300–850)"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"size": 42, "color": "#F3F4F6", "family": "Inter, sans-serif"}},
            title={"text": label, "font": {"size": 13, "color": "#9CA3AF"}},
            gauge={
                "axis": {"range": [300, 850], "tickwidth": 1, "tickcolor": "#6B7280"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#22252C",
                "borderwidth": 1,
                "bordercolor": "#30333B",
                "steps": [
                    {"range": [300, 580], "color": "rgba(239, 68, 68, 0.18)"},
                    {"range": [580, 700], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [700, 850], "color": "rgba(16, 185, 129, 0.18)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=24, r=24, t=46, b=12),
        height=260,
    )
    return fig


def build_local_attribution_chart(attributions: list[dict[str, Any]]) -> go.Figure:
    """Plot counterfactual risk driver impact in percentage points for an applicant."""
    attr_df = pd.DataFrame(attributions).sort_values("Risk Impact (pp)", ascending=True)
    colors = [
        "#EF4444" if v > 0.5 else ("#10B981" if v < -0.5 else "#6B7280")
        for v in attr_df["Risk Impact (pp)"]
    ]
    fig = go.Figure(
        go.Bar(
            x=attr_df["Risk Impact (pp)"],
            y=attr_df["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f} pp" for v in attr_df["Risk Impact (pp)"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(
        title="Risk Impact vs. Low-Risk Benchmark (pp)",
        zeroline=True,
        zerolinecolor="rgba(48, 51, 59, 0.6)",
        gridcolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(title="", gridcolor="rgba(48, 51, 59, 0.4)")
    return _apply_clean_layout(fig, "Applicant Risk Driver Attribution", height=300)


def build_confusion_matrix_chart(
    matrix: list[list[int]], model_name: str, is_live: bool = False
) -> go.Figure:
    """Build an annotated 2x2 confusion matrix heatmap."""
    labels = ["Good Credit (0)", "Default Risk (1)"]
    text_labels = [
        [f"TN: {matrix[0][0]}", f"FP: {matrix[0][1]}"],
        [f"FN: {matrix[1][0]}", f"TP: {matrix[1][1]}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "#F3F4F6", "family": "Inter, sans-serif"},
            colorscale=[[0, "#22252C"], [1, "#10B981"]],
            showscale=False,
        )
    )
    fig.update_xaxes(title="Predicted Label", side="bottom")
    fig.update_yaxes(title="Actual Label", autorange="reversed")
    prefix = "Test Confusion Matrix" if is_live else "Confusion Matrix"
    return _apply_clean_layout(fig, f"{prefix} — {model_name}", height=340)


def build_model_comparison_chart(
    metrics_df: pd.DataFrame, is_live: bool = False
) -> go.Figure:
    """Build a grouped bar chart comparing classifier metrics."""
    metric_cols = [
        c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        if c in metrics_df.columns
    ]
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        text_auto=".2f",
    )
    fig.update_traces(marker=dict(line=dict(color="#1B1D23", width=1)))
    fig.update_yaxes(
        range=[0, 1.15],
        title="Score",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_xaxes(title="", gridcolor="rgba(48, 51, 59, 0.4)")
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    title = (
        "Held-Out Benchmark Across Classifiers"
        if is_live
        else "Model Comparison Across Key Metrics"
    )
    return _apply_clean_layout(fig, title, height=390)


def build_roc_curve_chart(
    roc_data: dict[str, tuple[list[float], list[float], float]],
    is_live: bool = False,
) -> go.Figure:
    """Build an ROC curve comparison chart."""
    fig = go.Figure()
    for model_name, (fpr, tpr, auc_val) in roc_data.items():
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model_name} ({auc_val:.2f})",
                line=dict(width=2.5, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Baseline (0.50)",
            line=dict(dash="dash", color="#6B7280", width=1.5),
        )
    )
    fig.update_xaxes(
        title="False Positive Rate",
        range=[0, 1],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(
        title="True Positive Rate",
        range=[0, 1.03],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.26,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    title = "ROC-AUC Curves"
    return _apply_clean_layout(fig, title, height=380)


def build_pr_curve_chart(pr_data: dict[str, dict[str, Any]]) -> go.Figure:
    """Build a Precision-Recall curve comparison chart."""
    fig = go.Figure()
    for model_name, vals in pr_data.items():
        fig.add_trace(
            go.Scatter(
                x=vals["recall"],
                y=vals["precision"],
                mode="lines",
                name=f"{model_name} (AP={vals['ap']:.2f})",
                line=dict(width=2.5, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.update_xaxes(
        title="Recall",
        range=[0, 1],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(
        title="Precision",
        range=[0, 1.03],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.26,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Precision-Recall Curves", height=370)


def build_calibration_chart(cal_data: dict[str, dict[str, list[float]]]) -> go.Figure:
    """Build a probability calibration (reliability) diagram."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#6B7280", width=1.5),
        )
    )
    for model_name, vals in cal_data.items():
        fig.add_trace(
            go.Scatter(
                x=vals["mean_predicted"],
                y=vals["fraction_positive"],
                mode="lines+markers",
                name=model_name,
                line=dict(width=2, color=MODEL_COLORS.get(model_name, "#10B981")),
            )
        )
    fig.update_xaxes(
        title="Mean Predicted Probability",
        range=[0, 1],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(
        title="Observed Default Fraction",
        range=[0, 1.03],
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            y=-0.26,
            x=0,
            font=dict(color="#9CA3AF"),
            title=dict(text=""),
        )
    )
    return _apply_clean_layout(fig, "Probability Calibration Curves", height=370)


def build_feature_importance_chart(
    importance_rows: list[dict[str, Any]], model_name: str
) -> go.Figure:
    """Build horizontal bar chart of permutation feature importances."""
    imp_df = pd.DataFrame(importance_rows).head(10).sort_values("importance_mean", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=imp_df["importance_mean"],
            y=imp_df["feature"],
            error_x=dict(type="data", array=imp_df["importance_std"], visible=True, color="#9CA3AF"),
            orientation="h",
            marker_color="#10B981",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(
        title="Mean ROC-AUC Decrease on Permutation",
        gridcolor="rgba(48, 51, 59, 0.4)",
        zerolinecolor="rgba(48, 51, 59, 0.4)",
    )
    fig.update_yaxes(title="", gridcolor="rgba(48, 51, 59, 0.4)")
    return _apply_clean_layout(fig, f"Top Feature Importances — {model_name}", height=370)
