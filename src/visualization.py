from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

_mpl_cache_dir = Path(tempfile.gettempdir()) / "loan_ml_project_mpl_cache"
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .decision_support import BEHAVIORAL_REPAYMENT_COLUMNS
from .status_utils import BUSINESS_STATUS_DISPLAY_ORDER, normalize_business_status

try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:  # pragma: no cover - optional dependency in some environments
    px = None
    go = None


DARK_THEME = {
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e5e7eb",
    "axes.titlecolor": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "text.color": "#e5e7eb",
    "savefig.facecolor": "#0f172a",
    "savefig.edgecolor": "#0f172a",
}

RISK_COLOR_MAP = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#ef4444",
    "Unknown": "#94a3b8",
}
STATUS_COLOR_MAP = {
    "Approved": "#22c55e",
    "Rejected": "#f59e0b",
    "Claimed": "#ef4444",
    "Unknown": "#64748b",
}
MATCH_COLOR_MAP = {
    "Match": "#22c55e",
    "Mismatch": "#ef4444",
    "Unknown": "#94a3b8",
}
PLOTLY_TEMPLATE = "plotly_dark"
STATUS_ORDER = BUSINESS_STATUS_DISPLAY_ORDER
RISK_ORDER = ["Low", "Medium", "High", "Unknown"]
MATCH_ORDER = ["Match", "Mismatch", "Unknown"]

EDA_EXPLANATIONS = {
    "status_distribution": (
        "This chart shows how loan outcomes are distributed across the dataset. "
        "It is important because class imbalance can make a model appear stronger than it really is if one outcome dominates. "
        "Understanding this distribution helps guide feature engineering and evaluation strategy before modeling."
    ),
    "risk_level_distribution": (
        "This chart summarizes how the bank's internal system classifies loans into risk buckets such as Low, Medium, and High. "
        "It matters because an imbalanced risk profile can influence both model learning and business interpretation. "
        "It also provides a baseline view of how the bank currently sees portfolio risk."
    ),
    "loan_amount_distribution": (
        "This histogram shows the spread of loan sizes and helps identify concentration, skewness, and extreme values. "
        "It is useful because very large loans can distort averages and may need special treatment in both analysis and policy. "
        "A heavily right-skewed distribution often suggests a few high-exposure cases dominate the portfolio."
    ),
    "risk_vs_status": (
        "This grouped chart compares bank-assigned risk levels with actual loan outcomes. "
        "It helps reveal whether higher-risk loans are actually associated with more adverse outcomes such as claims or expiry. "
        "This relationship is useful for validating the bank's current segmentation and spotting weak business rules."
    ),
    "borrower_type_vs_status": (
        "This chart compares borrower categories against actual loan outcomes. "
        "It helps identify whether certain borrower groups are linked to stronger or weaker portfolio performance. "
        "These patterns can support future feature engineering and targeted risk policy adjustments."
    ),
    "correlation_heatmap": (
        "This heatmap shows correlations among numeric features in the prepared dataset. "
        "It is useful for detecting redundant variables, multicollinearity, and clusters of related financial indicators. "
        "These relationships can help simplify the model and improve feature selection decisions."
    ),
    "missing_value_analysis": (
        "This chart highlights the columns with the highest missing-value rates. "
        "Missingness matters because it can weaken model quality, distort summaries, or require imputation and indicator features. "
        "Reviewing this pattern early helps prevent hidden data-quality problems during training."
    ),
    "outlier_boxplots": (
        "These boxplots help identify unusually large or extreme values in important numeric fields. "
        "Outliers are important because they can affect model stability, threshold selection, and business interpretation. "
        "This view helps decide whether to cap, transform, or investigate extreme loan records."
    ),
}

DASHBOARD_EXPLANATIONS = {
    "predicted_status_distribution": (
        "Shows the current loan status mix for the selected portfolio."
    ),
    "claim_risk_distribution": (
        "Shows how many loans are in each risk level."
    ),
    "financial_exposure_by_risk": (
        "Shows how much loan value is exposed in each risk level."
    ),
    "recommendation_summary": (
        "Shows how many loans fall into each recommended action."
    ),
    "top_priority_exposure": (
        "Shows the largest high-risk loans that should be reviewed first."
    ),
    "sector_risk": (
        "Helps managers see which industries require closer monitoring."
    ),
    "loan_amount_vs_risk": (
        "Shows whether larger loans also carry higher review risk."
    ),
    "risk_view_alignment": (
        "This comparison highlights where the existing risk view matches or differs from estimated review-risk levels. "
        "It helps identify cases that may deserve manual review or policy discussion."
    ),
    "review_alignment_count": (
        "This chart summarizes how often existing risk levels align with estimated review-risk levels. "
        "Non-aligned cases are often useful review items because they may signal policy or data issues."
    ),
    "review_model_signal_distribution": (
        "This histogram shows the distribution of model-assisted review signals. "
        "It helps business users see whether scores are concentrated or spread across the portfolio."
    ),
    "top_high_risk_loans": (
        "These loans should be reviewed first by loan officers."
    ),
}


def load_visualization_data(data: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    path = Path(data)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported file type for visualization: {suffix}")


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {str(column).strip().lower(): str(column) for column in df.columns}
    for candidate in candidates:
        matched = lookup.get(candidate.lower())
        if matched:
            return matched
    return None


def _normalize_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip().replace("_", " ").replace("-", " ")
    return " ".join(word.capitalize() for word in text.split()) or "Unknown"


def _normalize_risk_bucket(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    if "high" in text:
        return "High"
    if "medium" in text or "moderate" in text:
        return "Medium"
    if "low" in text:
        return "Low"
    return _normalize_label(value)


def _normalize_status_bucket(value: Any) -> str:
    mapped = normalize_business_status(value, default=None)
    if mapped:
        return mapped
    return _normalize_label(value)


def _risk_level_from_score(score: float | int | None) -> str:
    if pd.isna(score):
        return "Unknown"
    score_float = float(score)
    score_float = score_float / 100.0 if score_float > 1.0 else score_float
    if score_float >= 0.70:
        return "High"
    if score_float >= 0.40:
        return "Medium"
    return "Low"


def _coalesce_column_frame(values: pd.Series | pd.DataFrame, index: pd.Index) -> pd.Series:
    if isinstance(values, pd.Series):
        return values
    if isinstance(values, pd.DataFrame):
        if values.empty:
            return pd.Series(np.nan, index=index)
        return values.bfill(axis=1).iloc[:, 0]
    return pd.Series(values, index=index)


def _get_column_series(df: pd.DataFrame, column: str, default: Any = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index)
    return _coalesce_column_frame(df.loc[:, column], df.index)


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not df.columns.duplicated().any():
        return df

    result = pd.DataFrame(index=df.index)
    for column in dict.fromkeys(df.columns.tolist()):
        result[column] = _get_column_series(df, column)
    return result


def prepare_visualization_data(data: str | Path | pd.DataFrame) -> pd.DataFrame:
    df = load_visualization_data(data)
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]

    column_aliases = {
        "loan_id": ["loan_id", "lgNo", "appNo", "guaranteeAppId", "_id.$oid", "Application ID", "Guarantee Number"],
        "status": ["status", "final_status", "current_status"],
        "predicted_status": ["predicted_status", "predicted_main_label", "Loan Status / Review Status"],
        "review_model_signal": [
            "review_risk_score",
            "diagnostic_claimed_probability",
            "claimed_probability",
            "predicted_risk_probability",
            "risk_score_probability",
            "model_review_probability",
        ],
        "claim_risk_label": ["review_risk_level", "diagnostic_risk_level", "claim_risk_label", "predicted_risk_label", "risk_label", "Risk Level"],
        "risk_score": ["review_risk_score", "diagnostic_risk_score", "risk_score", "ai_risk_score", "Review Risk Score (0-100)"],
        "riskLevel": ["riskLevel", "risk_level", "bank_risk_level", "Bank Risk Level", "Partner Bank Risk Level"],
        "loanAmount": [
            "guarantee_amount",
            "guaranteeAmount",
            "total_guarantee_amount",
            "guaranteeRequestInformation.totalGuaranteeAmount",
            "loanAmount",
            "loan_amount",
            "total_loan_amount",
            "approved_amount",
            "approved_loan_amount",
            "Guarantee Amount",
        ],
        "borrowerType": ["borrowerType", "borrower_type", "borrower_type_code", "borrowerTypeCode", "Borrower Type"],
        "business_sector": ["business_sector", "business.businessSector", "sector", "Sector"],
        "recommendation": ["guarantee_recommendation", "recommendation", "workflow_recommendation", "Recommended Action"],
        "risk_factors": ["risk_factors", "key_risk_factors", "Main Risk Reasons"],
        "claim_probability": ["claim_probability", "diagnostic_claimed_probability", "claimed_probability", "model_review_probability"],
        "expected_claim_exposure": ["expected_claim_exposure", "exposure_score", "Expected Claim Exposure", "Portfolio Exposure"],
    }

    rename_map: dict[str, str] = {}
    for canonical, candidates in column_aliases.items():
        if canonical in df.columns:
            continue
        matched = _find_column(df, candidates)
        if matched and matched != canonical:
            rename_map[matched] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)
    df = _deduplicate_columns(df)

    for required_text_column in ["status", "predicted_status", "claim_risk_label", "riskLevel", "borrowerType"]:
        if required_text_column not in df.columns:
            df[required_text_column] = "Unknown"
    for optional_text_column in ["loan_id", "recommendation", "risk_factors"]:
        if optional_text_column not in df.columns:
            df[optional_text_column] = "N/A"
    if "business_sector" not in df.columns:
        df["business_sector"] = "Not available"

    for column in ["status", "predicted_status"]:
        df[column] = _get_column_series(df, column).map(_normalize_status_bucket).fillna("Unknown")
    df["borrowerType"] = _get_column_series(df, "borrowerType").map(_normalize_label).fillna("Unknown")
    for column in ["claim_risk_label", "riskLevel"]:
        df[column] = _get_column_series(df, column).map(_normalize_risk_bucket).fillna("Unknown")
    df["business_sector"] = _get_column_series(df, "business_sector", default="Not available").map(_normalize_label)

    if "review_model_signal" in df.columns:
        df["review_model_signal"] = pd.to_numeric(_get_column_series(df, "review_model_signal"), errors="coerce").clip(0, 1)
    else:
        df["review_model_signal"] = np.nan
    df["claimed_probability"] = df["review_model_signal"]
    if "claim_probability" in df.columns:
        df["claim_probability"] = pd.to_numeric(_get_column_series(df, "claim_probability"), errors="coerce").clip(0, 1)
    else:
        df["claim_probability"] = df["claimed_probability"]

    if "loanAmount" in df.columns:
        df["loanAmount"] = pd.to_numeric(_get_column_series(df, "loanAmount"), errors="coerce")
    else:
        df["loanAmount"] = np.nan
    if "expected_claim_exposure" in df.columns:
        df["expected_claim_exposure"] = pd.to_numeric(_get_column_series(df, "expected_claim_exposure"), errors="coerce")
    else:
        df["expected_claim_exposure"] = pd.to_numeric(df["claim_probability"], errors="coerce") * pd.to_numeric(df["loanAmount"], errors="coerce")
    df["exposure_score"] = df["expected_claim_exposure"]

    for column in df.columns:
        if column not in {"status", "predicted_status", "claim_risk_label", "riskLevel", "borrowerType"}:
            if df[column].dtype == "object":
                sample = df[column].dropna().astype(str).head(25)
                if not sample.empty and sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.9:
                    df[column] = pd.to_numeric(df[column], errors="coerce")

    if "risk_score" in df.columns:
        risk_score = pd.to_numeric(_get_column_series(df, "risk_score"), errors="coerce")
        df["risk_score"] = np.where(risk_score.le(1.0), risk_score * 100, risk_score)
    else:
        df["risk_score"] = pd.to_numeric(df["review_model_signal"], errors="coerce").fillna(0) * 100
    df["claim_risk_label"] = df["claim_risk_label"].where(
        df["claim_risk_label"].ne("Unknown"),
        pd.Series(df["risk_score"], index=df.index).map(_risk_level_from_score),
    )
    df["risk_view_alignment"] = np.where(df["riskLevel"] == df["claim_risk_label"], "Match", "Mismatch")
    df.loc[df["riskLevel"].eq("Unknown") | df["claim_risk_label"].eq("Unknown"), "risk_view_alignment"] = "Unknown"
    df["bank_ai_match"] = df["risk_view_alignment"]
    df["recommendation_category"] = _get_column_series(df, "recommendation", default="Needs review").map(_simplify_recommendation)
    df["risk_factors"] = _get_column_series(df, "risk_factors", default="No elevated rule-based factors identified").fillna(
        "No elevated rule-based factors identified"
    )

    return df


def normalize_dashboard_columns(df: pd.DataFrame) -> pd.DataFrame:
    return prepare_visualization_data(df)


def _simplify_recommendation(value: Any) -> str:
    text = str(value or "").strip().lower()
    if "approve guarantee" in text:
        return "Approve Guarantee"
    if "reject guarantee" in text:
        return "Reject Guarantee"
    if "reduce guarantee coverage" in text:
        return "Reduce Guarantee Coverage"
    if "require collateral" in text:
        return "Require Collateral"
    if "manual review" in text:
        return "Manual Review"
    if "manual review required" in text or "additional collateral" in text or "rejection" in text:
        return "Manual review required"
    if "review carefully" in text or "verify borrower" in text:
        return "Review carefully"
    if "generally acceptable" in text or "normal approval" in text:
        return "Generally acceptable"
    return "Needs review"


def _apply_dark_theme() -> None:
    plt.style.use("dark_background")
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(DARK_THEME)


def _annotate_bars(ax: plt.Axes, total: int | None = None, percent: bool = False) -> None:
    for patch in ax.patches:
        width = patch.get_width()
        height = patch.get_height()
        value = height if height and not np.isnan(height) else width
        if np.isnan(value):
            continue
        if total and percent:
            label = f"{int(round(value)):,}\n{(value / total) * 100:.1f}%"
        else:
            label = f"{int(round(value)):,}"
        if height and not np.isnan(height):
            x = patch.get_x() + patch.get_width() / 2
            y = height
            ax.text(x, y, label, ha="center", va="bottom", fontsize=10, color="#f8fafc")
        else:
            x = width
            y = patch.get_y() + patch.get_height() / 2
            ax.text(x, y, label, ha="left", va="center", fontsize=10, color="#f8fafc")


def _format_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str, rotate_x: int = 20) -> None:
    ax.set_title(title, fontsize=15, pad=14, weight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=rotate_x)


def _finalize_matplotlib_chart(
    fig: plt.Figure,
    chart_key: str,
    explanation: str,
    *,
    show: bool,
    save_dir: str | Path | None,
) -> dict[str, Any]:
    plt.tight_layout()
    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"{chart_key}.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"\n{chart_key.replace('_', ' ').title()}")
    print(explanation)
    return {"figure": fig, "explanation": explanation}


def _status_distribution_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    counts = df["status"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=counts.index, y=counts.values, palette=STATUS_PALETTE[: len(counts)], ax=ax)
    _format_axis(ax, "Status Distribution", "Status", "Loan Count")
    _annotate_bars(ax, total=int(counts.sum()), percent=True)
    return fig, EDA_EXPLANATIONS["status_distribution"]


def _risk_level_distribution_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    counts = df["riskLevel"].value_counts()
    colors = [RISK_COLOR_MAP.get(label, RISK_COLOR_MAP["Unknown"]) for label in counts.index]
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=counts.index, y=counts.values, palette=colors, ax=ax)
    _format_axis(ax, "Risk Level Distribution", "Risk Level", "Loan Count")
    _annotate_bars(ax, total=int(counts.sum()), percent=True)
    return fig, EDA_EXPLANATIONS["risk_level_distribution"]


def _loan_amount_distribution_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["loanAmount"].dropna(), bins=30, kde=True, color="#38bdf8", ax=ax)
    _format_axis(ax, "Loan Amount Distribution", "Loan Amount", "Frequency", rotate_x=0)
    return fig, EDA_EXPLANATIONS["loan_amount_distribution"]


def _risk_vs_status_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    cross = pd.crosstab(df["riskLevel"], df["status"])
    fig, ax = plt.subplots(figsize=(11, 6))
    cross.plot(kind="bar", ax=ax, color=STATUS_PALETTE[: len(cross.columns)])
    _format_axis(ax, "Risk Level vs Status", "Risk Level", "Loan Count")
    return fig, EDA_EXPLANATIONS["risk_vs_status"]


def _borrower_type_vs_status_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    cross = pd.crosstab(df["borrowerType"], df["status"])
    if len(cross) > 8:
        cross = cross.sort_values(by=list(cross.columns), ascending=False).head(8)
    fig, ax = plt.subplots(figsize=(12, 6))
    cross.plot(kind="bar", ax=ax, color=STATUS_PALETTE[: len(cross.columns)])
    _format_axis(ax, "Borrower Type vs Status", "Borrower Type", "Loan Count")
    return fig, EDA_EXPLANATIONS["borrower_type_vs_status"]


def _correlation_heatmap_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        numeric_df = pd.DataFrame({"NoNumericData": [0.0]})
    corr = numeric_df.corr(numeric_only=True)
    if corr.empty:
        corr = pd.DataFrame([[1.0]], columns=["NoNumericData"], index=["NoNumericData"])
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, cmap="magma", center=0, ax=ax)
    _format_axis(ax, "Correlation Heatmap", "Features", "Features", rotate_x=45)
    ax.tick_params(axis="y", rotation=0)
    return fig, EDA_EXPLANATIONS["correlation_heatmap"]


def _missing_value_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0].head(15)
    if missing_pct.empty:
        missing_pct = pd.Series({"No Missing Values": 0.0})
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=missing_pct.values, y=missing_pct.index, color="#a78bfa", ax=ax)
    _format_axis(ax, "Missing Value Analysis", "Missing Percentage", "Column", rotate_x=0)
    _annotate_bars(ax)
    return fig, EDA_EXPLANATIONS["missing_value_analysis"]


def _outlier_boxplot_chart(df: pd.DataFrame) -> tuple[plt.Figure, str]:
    numeric_candidates = [column for column in ["loanAmount", "risk_score", "review_model_signal"] if column in df.columns]
    extra_numeric = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column not in numeric_candidates and df[column].notna().sum() > 0
    ]
    selected = (numeric_candidates + extra_numeric)[:4]
    if not selected:
        plot_df = pd.DataFrame({"NoNumericData": [0.0]})
    else:
        plot_df = df[selected].copy()
    melted = plot_df.melt(var_name="feature", value_name="value").dropna()
    if melted.empty:
        melted = pd.DataFrame({"feature": ["NoNumericData"], "value": [0.0]})
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.boxplot(data=melted, x="feature", y="value", color="#38bdf8", ax=ax)
    _format_axis(ax, "Outlier Detection Boxplots", "Numeric Feature", "Value")
    return fig, EDA_EXPLANATIONS["outlier_boxplots"]


def plot_eda(
    data: str | Path | pd.DataFrame,
    *,
    show: bool = True,
    save_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    _apply_dark_theme()
    df = prepare_visualization_data(data)
    charts = {
        "status_distribution": _status_distribution_chart(df),
        "risk_level_distribution": _risk_level_distribution_chart(df),
        "loan_amount_distribution": _loan_amount_distribution_chart(df),
        "risk_level_vs_status": _risk_vs_status_chart(df),
        "borrower_type_vs_status": _borrower_type_vs_status_chart(df),
        "correlation_heatmap": _correlation_heatmap_chart(df),
        "missing_value_analysis": _missing_value_chart(df),
        "outlier_boxplots": _outlier_boxplot_chart(df),
    }
    results: dict[str, dict[str, Any]] = {}
    for chart_key, (fig, explanation) in charts.items():
        results[chart_key] = _finalize_matplotlib_chart(
            fig,
            chart_key,
            explanation,
            show=show,
            save_dir=save_dir,
        )
    return results


def _count_frame(series: pd.Series, name: str) -> pd.DataFrame:
    counts = series.fillna("Unknown").value_counts().rename_axis(name).reset_index(name="count")
    counts["percent"] = np.where(counts["count"].sum() > 0, counts["count"] / counts["count"].sum() * 100, 0.0)
    return counts


def _ordered_count_frame(series: pd.Series, name: str, order: list[str]) -> pd.DataFrame:
    counts = _count_frame(series, name)
    extras = [value for value in counts[name].astype(str).tolist() if value not in order]
    counts[name] = pd.Categorical(counts[name], categories=order + extras, ordered=True)
    counts = counts.sort_values(name).reset_index(drop=True)
    counts[name] = counts[name].astype(str)
    return counts


def _apply_plotly_layout(fig, title: str):
    fig.update_layout(
        title_text=title,
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="#121821",
        plot_bgcolor="#121821",
        font=dict(color="#e5e7eb", family="IBM Plex Sans, Segoe UI, sans-serif"),
        title=dict(x=0.03, xanchor="left", font=dict(size=18, color="#f8fafc")),
        margin=dict(l=24, r=24, t=72, b=24),
        bargap=0.28,
        hoverlabel=dict(bgcolor="#0f1720", font_color="#f8fafc"),
    )
    try:
        fig.update_layout(barcornerradius=10)
    except Exception:
        pass
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148, 163, 184, 0.16)",
        tickfont=dict(size=12, color="#d5dfeb"),
        title_font=dict(size=12, color="#aebdcb"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
        tickfont=dict(size=12, color="#d5dfeb"),
        title_font=dict(size=12, color="#aebdcb"),
    )
    return fig


def _plotly_predicted_status_distribution(df: pd.DataFrame):
    counts = _ordered_count_frame(df["predicted_status"], "predicted_status", STATUS_ORDER)
    counts["label_text"] = counts.apply(
        lambda row: f"{int(row['count']):,}<br>{float(row['percent']):.1f}%",
        axis=1,
    )
    fig = px.bar(
        counts,
        x="predicted_status",
        y="count",
        text="label_text",
        color="predicted_status",
        color_discrete_map=STATUS_COLOR_MAP,
    )
    fig.update_traces(
        textposition="outside",
        showlegend=False,
        cliponaxis=False,
        marker_line_color="rgba(229, 231, 235, 0.10)",
        marker_line_width=1,
        customdata=np.column_stack([counts["percent"].to_numpy()]),
        hovertemplate="Predicted Status: %{x}<br>Loans: %{y:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>",
    )
    fig.update_xaxes(title="Predicted Status")
    fig.update_yaxes(title="Loan Count")
    return _apply_plotly_layout(fig, "Predicted Status Distribution")


def _plotly_claim_risk_distribution(df: pd.DataFrame):
    counts = _ordered_count_frame(df["claim_risk_label"], "claim_risk_label", RISK_ORDER)
    counts["label_text"] = counts.apply(
        lambda row: f"{int(row['count']):,}<br>{float(row['percent']):.1f}%",
        axis=1,
    )
    fig = px.bar(
        counts,
        x="claim_risk_label",
        y="count",
        text="label_text",
        color="claim_risk_label",
        color_discrete_map=RISK_COLOR_MAP,
    )
    fig.update_traces(
        textposition="outside",
        showlegend=False,
        cliponaxis=False,
        marker_line_color="rgba(229, 231, 235, 0.10)",
        marker_line_width=1,
        customdata=np.column_stack([counts["percent"].to_numpy()]),
        hovertemplate="Review Risk: %{x}<br>Loans: %{y:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>",
    )
    fig.update_xaxes(title="Review Risk Label")
    fig.update_yaxes(title="Loan Count")
    return _apply_plotly_layout(fig, "Review Risk Distribution")


def _plotly_financial_exposure_by_risk(df: pd.DataFrame):
    exposure = (
        df.assign(loanAmount=pd.to_numeric(df["loanAmount"], errors="coerce").fillna(0))
        .groupby("claim_risk_label", dropna=False)["loanAmount"]
        .sum()
        .reindex(RISK_ORDER, fill_value=0)
        .rename_axis("claim_risk_label")
        .reset_index(name="loan_amount")
    )
    fig = px.bar(
        exposure,
        x="claim_risk_label",
        y="loan_amount",
        text=exposure["loan_amount"].map(lambda value: f"${value:,.0f}"),
        color="claim_risk_label",
        color_discrete_map=RISK_COLOR_MAP,
    )
    fig.update_traces(
        textposition="outside",
        showlegend=False,
        cliponaxis=False,
        hovertemplate="Risk Level: %{x}<br>Loan Amount: $%{y:,.0f}<extra></extra>",
    )
    fig.update_xaxes(title="Risk Level")
    fig.update_yaxes(title="Loan Amount")
    return _apply_plotly_layout(fig, "Financial Exposure by Risk Level")


def _plotly_recommendation_summary(df: pd.DataFrame):
    order = ["Generally acceptable", "Review carefully", "Manual review required", "Needs review"]
    counts = _ordered_count_frame(df["recommendation_category"], "recommendation", order)
    counts["label_text"] = counts.apply(
        lambda row: f"{int(row['count']):,}<br>{float(row['percent']):.1f}%",
        axis=1,
    )
    fig = px.bar(
        counts,
        x="recommendation",
        y="count",
        text="label_text",
        color="recommendation",
        color_discrete_map={
            "Generally acceptable": "#22c55e",
            "Review carefully": "#f59e0b",
            "Manual review required": "#ef4444",
            "Needs review": "#64748b",
        },
    )
    fig.update_traces(
        textposition="outside",
        showlegend=False,
        cliponaxis=False,
        customdata=np.column_stack([counts["percent"].to_numpy()]),
        hovertemplate="Recommendation: %{x}<br>Loans: %{y:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>",
    )
    fig.update_xaxes(title="Recommendation")
    fig.update_yaxes(title="Loan Count")
    return _apply_plotly_layout(fig, "Recommended Review Actions")


def _priority_exposure_frame(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    ranked = df.copy()
    ranked["_risk_score"] = pd.to_numeric(ranked["risk_score"], errors="coerce")
    ranked["_risk_score_unit"] = np.where(ranked["_risk_score"] > 1.0, ranked["_risk_score"] / 100.0, ranked["_risk_score"])
    ranked["_loan_amount"] = pd.to_numeric(ranked["loanAmount"], errors="coerce")
    ranked = ranked.dropna(subset=["_risk_score_unit", "_loan_amount"])
    ranked = ranked[ranked["_loan_amount"] > 0]
    if ranked.empty:
        return ranked
    ranked["priority_exposure"] = ranked["_risk_score_unit"] * ranked["_loan_amount"]
    ranked = ranked.sort_values("priority_exposure", ascending=False).head(top_n)
    return ranked


def _plotly_top_priority_exposure(df: pd.DataFrame):
    ranked = _priority_exposure_frame(df, top_n=10)
    if ranked.empty:
        return _fallback_chart("bar", pd.DataFrame(columns=["loan_id", "priority_exposure"]), x="loan_id", y="priority_exposure")
    ranked = ranked.sort_values("priority_exposure", ascending=True)
    fig = px.bar(
        ranked,
        x="priority_exposure",
        y="loan_id",
        orientation="h",
        color="claim_risk_label",
        color_discrete_map=RISK_COLOR_MAP,
        text=ranked["priority_exposure"].map(lambda value: f"${value:,.0f}"),
        custom_data=["loanAmount", "risk_score", "claim_risk_label"],
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "Loan ID: %{y}<br>"
            "Priority Exposure: $%{x:,.0f}<br>"
            "Loan Amount: $%{customdata[0]:,.0f}<br>"
            "Risk Score: %{customdata[1]:.1f}<br>"
            "Risk Level: %{customdata[2]}<extra></extra>"
        ),
    )
    fig.update_xaxes(title="Priority Exposure")
    fig.update_yaxes(title="Loan ID")
    return _apply_plotly_layout(fig, "Top 10 Loans Requiring Priority Review")


def _plotly_sector_risk(df: pd.DataFrame):
    if "business_sector" not in df.columns:
        return _fallback_chart("bar", pd.DataFrame(columns=["business_sector", "average_risk_score"]), x="business_sector", y="average_risk_score")
    sector_df = df[df["business_sector"].astype(str).str.lower().ne("unknown")].copy()
    sector_df["_risk_score"] = pd.to_numeric(sector_df["risk_score"], errors="coerce")
    sector_df["_risk_score_unit"] = np.where(sector_df["_risk_score"] > 1.0, sector_df["_risk_score"] / 100.0, sector_df["_risk_score"])
    sector_df["_loan_amount"] = pd.to_numeric(sector_df["loanAmount"], errors="coerce")
    summary = (
        sector_df.dropna(subset=["_risk_score_unit"])
        .groupby("business_sector", dropna=False)
        .agg(
            average_risk_score=("_risk_score_unit", "mean"),
            loan_count=("business_sector", "size"),
            total_loan_amount=("_loan_amount", "sum"),
        )
        .sort_values("average_risk_score", ascending=False)
        .head(10)
        .reset_index()
    )
    fig = px.bar(
        summary,
        x="business_sector",
        y="average_risk_score",
        text=summary["average_risk_score"].map(lambda value: f"{value:.1%}"),
        color_discrete_sequence=["#22c55e"],
        hover_data={"loan_count": True, "total_loan_amount": ":,.0f"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(title="Business Sector")
    fig.update_yaxes(title="Average Risk Score", tickformat=".0%")
    return _apply_plotly_layout(fig, "Risk by Business Sector")


def _plotly_loan_amount_vs_risk(df: pd.DataFrame):
    scatter = df.copy()
    scatter["_loan_amount"] = pd.to_numeric(scatter["loanAmount"], errors="coerce")
    scatter["_risk_score"] = pd.to_numeric(scatter["risk_score"], errors="coerce")
    scatter["_risk_score_unit"] = np.where(scatter["_risk_score"] > 1.0, scatter["_risk_score"] / 100.0, scatter["_risk_score"])
    scatter = scatter.dropna(subset=["_loan_amount", "_risk_score_unit"])
    scatter = scatter[scatter["_loan_amount"] > 0]
    fig = px.scatter(
        scatter,
        x="_loan_amount",
        y="_risk_score_unit",
        color="claim_risk_label",
        color_discrete_map=RISK_COLOR_MAP,
        hover_data={
            "loan_id": True,
            "loanAmount": ":,.0f",
            "risk_score": ":.1f",
            "claim_risk_label": True,
        },
    )
    fig.update_traces(marker={"size": 10, "line": {"width": 1, "color": "rgba(255,255,255,0.25)"}})
    fig.update_xaxes(title="Loan Amount")
    fig.update_yaxes(title="Risk Score", tickformat=".0%")
    return _apply_plotly_layout(fig, "Loan Size vs Risk Score")


def _plotly_risk_view_alignment_heatmap(df: pd.DataFrame):
    cross = pd.crosstab(df["riskLevel"], df["claim_risk_label"])
    cross = cross.reindex(index=RISK_ORDER, columns=RISK_ORDER, fill_value=0)
    total = float(cross.to_numpy().sum())
    share = cross / total if total > 0 else cross * 0
    text = np.array(
        [
            [f"{int(value):,}<br>{share.iloc[row_idx, col_idx] * 100:.1f}%" for col_idx, value in enumerate(row)]
            for row_idx, row in enumerate(cross.to_numpy())
        ]
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=cross.to_numpy(),
            x=cross.columns.tolist(),
            y=cross.index.tolist(),
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#f8fafc"},
            customdata=share.to_numpy(),
            colorscale=[
                [0.0, "#111a16"],
                [0.2, "#173324"],
                [0.45, "#1f6a3d"],
                [0.7, "#22c55e"],
                [1.0, "#86efac"],
            ],
            xgap=3,
            ygap=3,
            colorbar={"title": "Loans", "thickness": 12, "outlinewidth": 0},
            hovertemplate="Bank Risk: %{y}<br>Review Risk: %{x}<br>Loans: %{z:,}<br>Share: %{customdata:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Review Risk Label", side="top")
    fig.update_yaxes(title="Bank Risk Level")
    return _apply_plotly_layout(fig, "Risk View Alignment")


def _plotly_review_alignment_count(df: pd.DataFrame):
    counts = _ordered_count_frame(df["risk_view_alignment"], "risk_view_alignment", MATCH_ORDER)
    counts["label_text"] = counts.apply(
        lambda row: f"{int(row['count']):,}<br>{float(row['percent']):.1f}%",
        axis=1,
    )
    fig = px.bar(
        counts,
        x="risk_view_alignment",
        y="count",
        text="label_text",
        color="risk_view_alignment",
        color_discrete_map=MATCH_COLOR_MAP,
    )
    fig.update_traces(
        textposition="outside",
        showlegend=False,
        cliponaxis=False,
        marker_line_color="rgba(229, 231, 235, 0.10)",
        marker_line_width=1,
        customdata=np.column_stack([counts["percent"].to_numpy()]),
        hovertemplate="Alignment: %{x}<br>Loans: %{y:,}<br>Share: %{customdata[0]:.1f}%<extra></extra>",
    )
    fig.update_xaxes(title="Match Status")
    fig.update_yaxes(title="Loan Count")
    return _apply_plotly_layout(fig, "Review Alignment Count")


def _plotly_review_model_signal_distribution(df: pd.DataFrame):
    fig = px.histogram(
        df.dropna(subset=["review_model_signal"]),
        x="review_model_signal",
        nbins=30,
        color_discrete_sequence=["#22c55e"],
    )
    fig.update_traces(
        marker_line_color="rgba(229, 231, 235, 0.08)",
        marker_line_width=1,
        hovertemplate="Model Review Signal: %{x:.2f}<br>Loans: %{y:,}<extra></extra>",
    )
    fig.update_xaxes(title="Model Review Signal")
    fig.update_yaxes(title="Loan Count")
    fig.add_vline(x=0.5, line_dash="dash", line_color="#f59e0b")
    return _apply_plotly_layout(fig, "Model Review Signal Distribution")


def _fallback_chart(chart_type: str, data: pd.DataFrame, **metadata: Any) -> dict[str, Any]:
    return {
        "renderer": "fallback",
        "chart_type": chart_type,
        "data": data,
        **metadata,
    }


def _fallback_predicted_status_distribution(df: pd.DataFrame) -> dict[str, Any]:
    counts = _count_frame(df["predicted_status"], "predicted_status")
    return _fallback_chart(
        "bar",
        counts,
        x="predicted_status",
        y="count",
        x_label="Predicted Status",
        y_label="Loan Count",
    )


def _fallback_claim_risk_distribution(df: pd.DataFrame) -> dict[str, Any]:
    counts = _count_frame(df["claim_risk_label"], "claim_risk_label")
    return _fallback_chart(
        "bar",
        counts,
        x="claim_risk_label",
        y="count",
        x_label="Review Risk Label",
        y_label="Loan Count",
    )


def _fallback_financial_exposure_by_risk(df: pd.DataFrame) -> dict[str, Any]:
    exposure = (
        df.assign(loanAmount=pd.to_numeric(df["loanAmount"], errors="coerce").fillna(0))
        .groupby("claim_risk_label", dropna=False)["loanAmount"]
        .sum()
        .reindex(RISK_ORDER, fill_value=0)
        .rename_axis("claim_risk_label")
        .reset_index(name="loan_amount")
    )
    return _fallback_chart(
        "bar",
        exposure,
        x="claim_risk_label",
        y="loan_amount",
        x_label="Risk Level",
        y_label="Loan Amount",
    )


def _fallback_recommendation_summary(df: pd.DataFrame) -> dict[str, Any]:
    counts = _count_frame(df["recommendation_category"], "recommendation")
    return _fallback_chart(
        "bar",
        counts,
        x="recommendation",
        y="count",
        x_label="Recommendation",
        y_label="Loan Count",
    )


def _fallback_top_priority_exposure(df: pd.DataFrame) -> dict[str, Any]:
    ranked = _priority_exposure_frame(df, top_n=10)
    data = ranked[["loan_id", "priority_exposure"]] if not ranked.empty else pd.DataFrame(columns=["loan_id", "priority_exposure"])
    return _fallback_chart("bar", data, x="loan_id", y="priority_exposure", x_label="Loan ID", y_label="Priority Exposure")


def _fallback_sector_risk(df: pd.DataFrame) -> dict[str, Any]:
    if "business_sector" not in df.columns:
        data = pd.DataFrame(columns=["business_sector", "average_risk_score"])
    else:
        sector_df = df.copy()
        sector_df["_risk_score"] = pd.to_numeric(sector_df["risk_score"], errors="coerce")
        sector_df["_risk_score_unit"] = np.where(sector_df["_risk_score"] > 1.0, sector_df["_risk_score"] / 100.0, sector_df["_risk_score"])
        data = (
            sector_df.dropna(subset=["_risk_score_unit"])
            .groupby("business_sector", dropna=False)["_risk_score_unit"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .rename_axis("business_sector")
            .reset_index(name="average_risk_score")
        )
    return _fallback_chart("bar", data, x="business_sector", y="average_risk_score", x_label="Business Sector", y_label="Average Risk Score")


def _fallback_loan_amount_vs_risk(df: pd.DataFrame) -> dict[str, Any]:
    scatter = df.copy()
    scatter["_loan_amount"] = pd.to_numeric(scatter["loanAmount"], errors="coerce")
    scatter["_risk_score"] = pd.to_numeric(scatter["risk_score"], errors="coerce")
    scatter["_risk_score_unit"] = np.where(scatter["_risk_score"] > 1.0, scatter["_risk_score"] / 100.0, scatter["_risk_score"])
    return _fallback_chart(
        "scatter",
        scatter[["loan_id", "_loan_amount", "_risk_score_unit", "claim_risk_label"]].dropna(subset=["_loan_amount", "_risk_score_unit"]),
        x="_loan_amount",
        y="_risk_score_unit",
        x_label="Loan Amount",
        y_label="Risk Score",
    )


def _fallback_risk_view_alignment_heatmap(df: pd.DataFrame) -> dict[str, Any]:
    cross = pd.crosstab(df["riskLevel"], df["claim_risk_label"])
    return _fallback_chart(
        "heatmap_table",
        cross,
        x_label="Review Risk Label",
        y_label="Bank Risk Level",
    )


def _fallback_review_alignment_count(df: pd.DataFrame) -> dict[str, Any]:
    counts = _count_frame(df["risk_view_alignment"], "risk_view_alignment")
    return _fallback_chart(
        "bar",
        counts,
        x="risk_view_alignment",
        y="count",
        x_label="Match Status",
        y_label="Loan Count",
    )


def _fallback_review_model_signal_distribution(df: pd.DataFrame) -> dict[str, Any]:
    probability = df["review_model_signal"].dropna()
    histogram_counts, histogram_bins = np.histogram(probability.to_numpy(), bins=30, range=(0.0, 1.0))
    histogram_df = pd.DataFrame(
        {
            "bin_start": histogram_bins[:-1],
            "count": histogram_counts,
        }
    )
    histogram_df["bin_label"] = histogram_df["bin_start"].map(lambda value: f"{value:.2f}")
    return _fallback_chart(
        "histogram",
        histogram_df,
        x="bin_label",
        y="count",
        x_label="Model Review Signal",
        y_label="Loan Count",
        threshold=0.5,
    )


def _top_high_risk_loans_table(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    ranked = df[df["claim_risk_label"].eq("High")].copy()
    if ranked.empty:
        return pd.DataFrame(
            columns=[
                "loan_id",
                "review_priority_rank",
                "review_priority_exposure",
                "loanAmount",
                "risk_score",
                "claim_risk_label",
                "recommendation",
                "risk_factors",
            ]
        )

    ranked["_risk_score"] = pd.to_numeric(ranked["risk_score"], errors="coerce").fillna(-1)
    ranked["_loan_amount"] = pd.to_numeric(ranked["loanAmount"], errors="coerce").fillna(-1)
    ranked["review_priority_exposure"] = (ranked["_risk_score"].where(ranked["_risk_score"] <= 1, ranked["_risk_score"] / 100) * ranked["_loan_amount"]).round(2)
    ranked["review_priority_rank"] = ranked["review_priority_exposure"].rank(method="first", ascending=False, na_option="bottom").astype("Int64")
    ranked = ranked.sort_values(
        by=["review_priority_exposure", "_risk_score", "_loan_amount"],
        ascending=[False, False, False],
    ).head(top_n)
    ranked = ranked.drop(columns=["_risk_score", "_loan_amount"], errors="ignore")
    return ranked[
        [
            column
            for column in [
                "loan_id",
                "review_priority_rank",
                "review_priority_exposure",
                "loanAmount",
                "risk_score",
                "claim_risk_label",
                "recommendation",
                "risk_factors",
            ]
            if column in ranked.columns
        ]
    ]


def build_business_dashboard(df: pd.DataFrame, top_n: int = 15) -> dict[str, Any]:
    prepared = prepare_visualization_data(df)
    return plot_dashboard(prepared, top_n=top_n)


def plot_dashboard(
    data: str | Path | pd.DataFrame,
    *,
    top_n: int = 15,
) -> dict[str, Any]:
    df = prepare_visualization_data(data)
    key_missing_rate = float(
        np.mean(
            [
                df[column].isna().mean() if column in df.columns else 1.0
                for column in ["loanAmount", "risk_score", "claim_risk_label", "recommendation"]
            ]
        )
    )
    missing_behavioral_count = len([column for column in BEHAVIORAL_REPAYMENT_COLUMNS if column not in df.columns])
    behavioral_missing_rate = missing_behavioral_count / len(BEHAVIORAL_REPAYMENT_COLUMNS)
    duplicate_rate = float(df.duplicated().mean()) if len(df) else 0.0
    data_quality_score = float(
        np.clip(100.0 - (key_missing_rate * 40.0) - (behavioral_missing_rate * 40.0) - (duplicate_rate * 20.0), 0.0, 100.0)
    )

    kpis = {
        "total_loans": int(len(df)),
        "total_guarantees": int(len(df)),
        "high_risk_loans": int(df["claim_risk_label"].eq("High").sum()),
        "high_risk_guarantees": int(df["claim_risk_label"].eq("High").sum()),
        "high_risk_percent": float(df["claim_risk_label"].eq("High").mean() * 100) if len(df) else 0.0,
        "average_risk_score": float(df["risk_score"].mean()) if len(df) else 0.0,
        "total_loan_amount": float(pd.to_numeric(df["loanAmount"], errors="coerce").sum()) if len(df) else 0.0,
        "total_guaranteed_amount": float(pd.to_numeric(df["loanAmount"], errors="coerce").sum()) if len(df) else 0.0,
        "total_exposure_amount": float(pd.to_numeric(df["loanAmount"], errors="coerce").sum()) if len(df) else 0.0,
        "expected_claim_exposure": float(pd.to_numeric(df["expected_claim_exposure"], errors="coerce").sum()) if len(df) else 0.0,
        "high_risk_exposure": float(
            pd.to_numeric(df.loc[df["claim_risk_label"].eq("High"), "loanAmount"], errors="coerce").sum()
        ) if len(df) else 0.0,
        "non_aligned_rate": float(df["risk_view_alignment"].eq("Mismatch").mean() * 100) if len(df) else 0.0,
        "priority_review_count": int(
            (df["claim_risk_label"].eq("High") | df["risk_view_alignment"].eq("Mismatch")).sum()
        ) if len(df) else 0,
        "data_quality_score": data_quality_score,
        "missing_behavioral_feature_count": missing_behavioral_count,
        "duplicated_rows": int(df.duplicated().sum()),
    }

    if px is not None and go is not None:
        figures = {
            "predicted_status_distribution": _plotly_predicted_status_distribution(df),
            "claim_risk_distribution": _plotly_claim_risk_distribution(df),
            "financial_exposure_by_risk": _plotly_financial_exposure_by_risk(df),
            "recommendation_summary": _plotly_recommendation_summary(df),
            "top_priority_exposure": _plotly_top_priority_exposure(df),
            "sector_risk": _plotly_sector_risk(df),
            "loan_amount_vs_risk": _plotly_loan_amount_vs_risk(df),
            "risk_view_alignment": _plotly_risk_view_alignment_heatmap(df),
            "review_alignment_count": _plotly_review_alignment_count(df),
            "review_model_signal_distribution": _plotly_review_model_signal_distribution(df),
            "bank_vs_ai_risk_comparison": _plotly_risk_view_alignment_heatmap(df),
            "mismatch_count": _plotly_review_alignment_count(df),
            "claimed_probability_distribution": _plotly_review_model_signal_distribution(df),
        }
    else:
        figures = {
            "predicted_status_distribution": _fallback_predicted_status_distribution(df),
            "claim_risk_distribution": _fallback_claim_risk_distribution(df),
            "financial_exposure_by_risk": _fallback_financial_exposure_by_risk(df),
            "recommendation_summary": _fallback_recommendation_summary(df),
            "top_priority_exposure": _fallback_top_priority_exposure(df),
            "sector_risk": _fallback_sector_risk(df),
            "loan_amount_vs_risk": _fallback_loan_amount_vs_risk(df),
            "risk_view_alignment": _fallback_risk_view_alignment_heatmap(df),
            "review_alignment_count": _fallback_review_alignment_count(df),
            "review_model_signal_distribution": _fallback_review_model_signal_distribution(df),
            "bank_vs_ai_risk_comparison": _fallback_risk_view_alignment_heatmap(df),
            "mismatch_count": _fallback_review_alignment_count(df),
            "claimed_probability_distribution": _fallback_review_model_signal_distribution(df),
        }

    return {
        "data": df,
        "kpis": kpis,
        "figures": figures,
        "top_high_risk_loans": _top_high_risk_loans_table(df, top_n=top_n),
        "explanations": DASHBOARD_EXPLANATIONS,
        "uses_plotly": px is not None and go is not None,
    }


__all__ = [
    "EDA_EXPLANATIONS",
    "DASHBOARD_EXPLANATIONS",
    "load_visualization_data",
    "prepare_visualization_data",
    "normalize_dashboard_columns",
    "build_business_dashboard",
    "plot_eda",
    "plot_dashboard",
]
