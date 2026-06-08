from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization import (
    go as VIZ_GO,
    plot_dashboard,
    prepare_visualization_data,
    px as VIZ_PX,
)


DEFAULT_DATA_OPTIONS = [
    "data/processed/your_predictions.csv",
    "data/processed/debug_training_data.csv",
    "data/processed/debug_claim_training_data.csv",
]

DISPLAY_COLUMN_NAMES = {
    "loan_id": "Case ID",
    "lgNo": "LG No",
    "appNo": "App No",
    "loanAmount": "Guaranteed Amount",
    "review_priority_rank": "Review Priority Rank",
    "review_priority_exposure": "Priority Exposure",
    "diagnostic_risk_score": "Review Risk",
    "risk_score": "Review Risk",
    "diagnostic_claimed_probability": "AI Warning Level",
    "claimed_probability": "AI Warning Level",
    "diagnostic_risk_level": "Risk Level",
    "claim_risk_label": "Risk Level",
    "riskLevel": "Bank Risk",
    "recommendation": "Recommended Action",
    "risk_factors": "Main Reason",
    "bank_ai_match": "Review Alignment",
    "predicted_status": "Loan Status",
    "status": "Observed Status",
    "borrowerType": "Borrower Type",
}


def _available_data_options() -> list[str]:
    return [path for path in DEFAULT_DATA_OPTIONS if Path(path).exists()]


def _load_dashboard_data(uploaded_file, selected_path: str) -> pd.DataFrame:
    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(uploaded_file, low_memory=False)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(uploaded_file)
        if suffix == ".json":
            return pd.read_json(uploaded_file)
        raise ValueError(f"Unsupported uploaded file type: {suffix}")
    if not selected_path:
        raise ValueError("Please choose a dataset path or upload a file.")
    path = Path(selected_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported dataset type: {path.suffix}")


def _format_score(value: float | int | None) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}"


def _format_percent(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}%"


def _format_currency(value: float | int | None) -> str:
    if pd.isna(value):
        return "N/A"
    amount = float(value)
    if amount >= 1_000_000_000:
        return f"${amount / 1_000_000_000:.2f}B"
    if amount >= 1_000_000:
        return f"${amount / 1_000_000:.2f}M"
    if amount >= 1_000:
        return f"${amount / 1_000:.1f}K"
    return f"${amount:,.0f}"


def _tone_from_score(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 75:
        return "danger"
    if float(value) >= 45:
        return "warning"
    return "success"


def _tone_from_rate(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 20:
        return "danger"
    if float(value) >= 10:
        return "warning"
    return "success"


def _tone_from_data_quality(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 80:
        return "success"
    if float(value) >= 60:
        return "warning"
    return "danger"


def _tone_from_count_ratio(count: int | float | None, total: int | float | None) -> str:
    if count is None or total in (None, 0) or pd.isna(count) or pd.isna(total):
        return "neutral"
    return _tone_from_rate(float(count) / float(total) * 100)


def _clean_filter_value(value: object) -> str:
    if pd.isna(value):
        return "Not available"
    text = str(value).strip()
    if not text or text.lower() in {"unknown", "unavailable", "not available", "nan", "none", "null", "n/a"}:
        return "Not available"
    return text


def _filter_options(series: pd.Series, order: list[str] | None = None) -> list[str]:
    cleaned = series.map(_clean_filter_value)
    meaningful = cleaned[cleaned.ne("Not available")]
    if meaningful.empty:
        return []
    values = meaningful.drop_duplicates().astype(str).tolist()
    if order:
        known = [value for value in order if value in values]
        extras = sorted(value for value in values if value not in order)
        return known + extras
    return sorted(values)


def _risk_filter_options(series: pd.Series) -> dict[str, str]:
    values = _filter_options(series, ["Low", "Medium", "High"])
    labels = {"Low": "Low Risk", "Medium": "Medium Risk", "High": "High Risk"}
    return {labels.get(value, value): value for value in values}


def _summary_card_html(title: str, value: str, subtitle: str, tone: str = "neutral") -> str:
    return (
        f'<div class="summary-card summary-card--{tone}">'
        f'<div class="summary-card__label">{escape(title)}</div>'
        f'<div class="summary-card__value">{escape(value)}</div>'
        f'<div class="summary-card__subtitle">{escape(subtitle)}</div>'
        "</div>"
    )


def _badge_html(text: str, tone: str = "neutral") -> str:
    return f'<span class="badge badge--{tone}">{escape(text)}</span>'


def _hero_info_card_html(label: str, title: str, body: str) -> str:
    return (
        '<div class="hero-guide-card">'
        f'<div class="hero-guide-card__label">{escape(label)}</div>'
        f'<div class="hero-guide-card__title">{escape(title)}</div>'
        f'<div class="hero-guide-card__body">{escape(body)}</div>'
        "</div>"
    )


def _render_page_header(
    *,
    source_label: str,
    filtered_rows: int,
    total_rows: int,
    uses_plotly: bool,
    top_n: int,
) -> None:
    # Hero Section
    hero_pills = "".join(
        [
            _badge_html("Portfolio Dashboard", "success"),
            _badge_html("Review Risk Score", "warning"),
            _badge_html("Recommended Actions", "neutral"),
            _badge_html("Priority Queue", "neutral"),
        ]
    )
    st.markdown(
        (
            '<div class="hero-shell">'
            '<div class="hero-eyebrow">Guarantee Portfolio Review</div>'
            '<div class="hero-title">Prioritize guarantee cases that need attention first</div>'
            '<div class="hero-subtitle">'
            'Review risk, exposure, and recommended actions to focus officers on the right cases.'
            '</div>'
            f'<div class="hero-pills">{hero_pills}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, subtitle: str, kicker: str) -> None:
    st.markdown(
        (
            '<div class="panel-header">'
            f'<div class="panel-header__kicker">{escape(kicker)}</div>'
            f'<div class="panel-header__title">{escape(title)}</div>'
            f'<div class="panel-header__subtitle">{escape(subtitle)}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_summary_card(title: str, value: str, subtitle: str, tone: str = "neutral") -> None:
    st.markdown(_summary_card_html(title, value, subtitle, tone), unsafe_allow_html=True)


def _render_kpis(kpis: dict[str, float | int]) -> None:
    # Portfolio Summary
    _render_section_header(
        "Portfolio Summary",
        "A quick view of portfolio size, risk level, and financial exposure.",
        "Overview",
    )
    cards = [
        (
            "Total Guarantees",
            f"{int(kpis['total_loans']):,}",
            "Cases in current view",
            "neutral",
        ),
        (
            "Average Review Risk",
            _format_score(kpis["average_risk_score"]),
            "Average score",
            _tone_from_score(kpis["average_risk_score"]),
        ),
        (
            "Priority Review Cases",
            f"{int(kpis.get('priority_review_count', 0)):,}",
            "Need officer attention",
            _tone_from_rate(kpis.get("high_risk_percent", 0.0)),
        ),
        (
            "Total Guaranteed Amount",
            _format_currency(kpis.get("total_loan_amount", 0.0)),
            "Total exposure",
            "success",
        ),
        (
            "High-Risk Exposure",
            (
                _format_currency(kpis.get("high_risk_exposure", 0.0))
                if int(kpis.get("high_risk_loans", 0)) > 0
                else "None"
            ),
            (
                "Needs attention"
                if int(kpis.get("high_risk_loans", 0)) > 0
                else "No high-risk cases"
            ),
            "danger" if int(kpis.get("high_risk_loans", 0)) > 0 else "success",
        ),
        (
            "Data Quality Score",
            _format_score(kpis.get("data_quality_score")),
            (
                f"{int(kpis.get('missing_behavioral_feature_count', 0))} fields missing · "
                f"{int(kpis.get('duplicated_rows', 0))} duplicates"
            ),
            _tone_from_data_quality(kpis.get("data_quality_score")),
        ),
    ]
    st.markdown(
        '<div class="summary-card-grid">'
        + "".join(_summary_card_html(*card) for card in cards)
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_fallback_chart(figure: dict) -> None:
    chart_type = figure.get("chart_type")
    data = figure.get("data")

    if chart_type in {"bar", "histogram"}:
        x_column = figure["x"]
        y_column = figure["y"]
        chart_data = data[[x_column, y_column]].copy()
        chart_data.index = chart_data[x_column].astype(str)
        st.bar_chart(chart_data[y_column], use_container_width=True)
        if chart_type == "histogram" and figure.get("threshold") is not None:
            st.caption(f"High review-risk marker: {figure['threshold']:.2f}")
    elif chart_type == "heatmap_table":
        st.dataframe(data, use_container_width=True, height=320)
    else:
        st.dataframe(data, use_container_width=True)


def _render_chart(title: str, figure, explanation: str) -> None:
    st.markdown(f"#### {title}")
    if isinstance(figure, dict) and figure.get("renderer") == "fallback":
        _render_fallback_chart(figure)
    else:
        st.plotly_chart(figure, use_container_width=True)
    st.caption(explanation)


def _style_risk_value(value: object) -> str:
    tone = str(value).strip().title()
    if tone == "High":
        return "background-color: rgba(239, 68, 68, 0.14); color: #fecaca; font-weight: 700;"
    if tone == "Medium":
        return "background-color: rgba(245, 158, 11, 0.14); color: #fde68a; font-weight: 700;"
    if tone == "Low":
        return "background-color: rgba(34, 197, 94, 0.14); color: #bbf7d0; font-weight: 700;"
    return ""


def _style_status_value(value: object) -> str:
    tone = str(value).strip().title()
    if tone == "Claimed":
        return "background-color: rgba(239, 68, 68, 0.14); color: #fecaca; font-weight: 700;"
    if tone == "Rejected":
        return "background-color: rgba(245, 158, 11, 0.14); color: #fde68a; font-weight: 700;"
    if tone == "Approved":
        return "background-color: rgba(34, 197, 94, 0.14); color: #bbf7d0; font-weight: 700;"
    return ""


def _style_match_value(value: object) -> str:
    tone = str(value).strip().title()
    if tone == "Mismatch":
        return "background-color: rgba(239, 68, 68, 0.14); color: #fecaca; font-weight: 700;"
    if tone == "Match":
        return "background-color: rgba(34, 197, 94, 0.14); color: #bbf7d0; font-weight: 700;"
    return ""


def _build_top_risk_table(df: pd.DataFrame):
    display_df = df.rename(columns=DISPLAY_COLUMN_NAMES).copy()

    formatters: dict[str, object] = {}
    if "Guaranteed Amount" in display_df.columns:
        formatters["Guaranteed Amount"] = lambda value: _format_currency(value)
    if "Priority Exposure" in display_df.columns:
        formatters["Priority Exposure"] = lambda value: _format_currency(value)
    if "Review Risk" in display_df.columns:
        formatters["Review Risk"] = lambda value: _format_percent(float(value) / 100.0 if float(value) > 1 else value, digits=1) if pd.notna(value) else "N/A"
    if "AI Warning Level" in display_df.columns:
        formatters["AI Warning Level"] = lambda value: (
            "Low"
            if pd.notna(value) and (float(value) / 100.0 if float(value) > 1 else float(value)) <= 0.30
            else "Moderate"
            if pd.notna(value) and (float(value) / 100.0 if float(value) > 1 else float(value)) <= 0.60
            else "High"
            if pd.notna(value)
            else "Unavailable"
        )

    styled = display_df.style
    if formatters:
        styled = styled.format(formatters)

    for column in ["Risk Level", "Bank Risk"]:
        if column in display_df.columns:
            styled = styled.map(_style_risk_value, subset=[column])
    if "Loan Status" in display_df.columns:
        styled = styled.map(_style_status_value, subset=["Loan Status"])
    if "Review Alignment" in display_df.columns:
        styled = styled.map(_style_match_value, subset=["Review Alignment"])

    styled = styled.set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "#18212b"),
                    ("color", "#e8eef5"),
                    ("border", "1px solid rgba(112, 133, 156, 0.18)"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("border", "1px solid rgba(112, 133, 156, 0.10)"),
                    ("color", "#eef3f8"),
                ],
            },
        ]
    )
    return styled


def _render_business_note() -> None:
    st.markdown(
        """
        <div class="business-note">
            Use this dashboard to identify which guarantee cases need review first based on risk score,
            exposure, data quality, and recommended actions.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-1: #0b0f14;
            --bg-2: #0e1117;
            --bg-3: #131a22;
            --card-1: rgba(18, 24, 33, 0.97);
            --card-2: rgba(14, 19, 27, 0.98);
            --border: rgba(112, 133, 156, 0.18);
            --text-main: #edf3f8;
            --text-muted: #9caabc;
            --brand: #22c55e;
            --brand-soft: #8ce5ae;
            --brand-deep: #15803d;
            --success: #22c55e;
            --warning: #f59e0b;
            --danger: #ef4444;
            --neutral: #94a3b8;
        }
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(34, 197, 94, 0.08), transparent 24%),
                radial-gradient(circle at left top, rgba(56, 189, 248, 0.05), transparent 26%),
                linear-gradient(180deg, var(--bg-2) 0%, var(--bg-1) 100%);
            color: var(--text-main);
            font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
        }
        [data-testid="stHeader"] {
            background: rgba(0, 0, 0, 0);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(17, 22, 31, 0.98), rgba(11, 15, 20, 0.98));
            border-right: 1px solid rgba(112, 133, 156, 0.12);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }
        .hero-shell {
            background:
                radial-gradient(circle at right top, rgba(34, 197, 94, 0.08), transparent 26%),
                linear-gradient(135deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
            border: 1px solid rgba(112, 133, 156, 0.18);
            border-radius: 26px;
            padding: 1.15rem 1.25rem 1rem;
            box-shadow: 0 20px 48px rgba(2, 8, 13, 0.28);
            margin-bottom: 0.9rem;
            overflow: hidden;
        }
        .hero-eyebrow {
            color: var(--brand-soft);
            text-transform: uppercase;
            letter-spacing: 0.18em;
            font-weight: 700;
            font-size: 0.76rem;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            font-size: 1.65rem;
            line-height: 1.15;
            font-weight: 760;
            color: #f8fbfe;
            margin-bottom: 0.42rem;
        }
        .hero-subtitle {
            color: #bfd0de;
            max-width: 72rem;
            line-height: 1.45;
            font-size: 0.96rem;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.72rem;
        }
        .hero-guide-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.85rem;
            margin-top: 1.15rem;
        }
        .business-note {
            background: rgba(24, 183, 119, 0.06);
            border: 1px solid rgba(24, 183, 119, 0.16);
            border-radius: 18px;
            color: #d8f6e5;
            line-height: 1.5;
            padding: 0.72rem 0.85rem;
            margin: 0.7rem 0 1rem;
            font-size: 0.93rem;
        }
        .hero-guide-card {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(112, 133, 156, 0.14);
            border-radius: 22px;
            padding: 0.95rem 1rem;
        }
        .hero-guide-card__label {
            color: var(--brand-soft);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-guide-card__title {
            color: #f6fbf8;
            font-size: 1.05rem;
            font-weight: 720;
            line-height: 1.25;
        }
        .hero-guide-card__body {
            color: #b8cad9;
            font-size: 0.92rem;
            line-height: 1.55;
            margin-top: 0.38rem;
        }
        .panel-header {
            margin: 0.15rem 0 0.9rem;
            padding-left: 0.1rem;
        }
        .panel-header__kicker {
            color: var(--brand-soft);
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .panel-header__title {
            color: #f7fbfe;
            font-size: 1.3rem;
            font-weight: 730;
            margin-bottom: 0.25rem;
        }
        .panel-header__subtitle {
            color: #a8b8c9;
            font-size: 0.96rem;
            line-height: 1.55;
        }
        .summary-card {
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 0.95rem 1rem 1rem;
            min-height: 164px;
            box-shadow: 0 10px 24px rgba(2, 8, 13, 0.22);
            transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
        }
        .summary-card-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.78rem;
            align-items: stretch;
        }
        .summary-card:hover {
            transform: translateY(-2px);
            border-color: rgba(140, 229, 174, 0.22);
            box-shadow: 0 14px 28px rgba(2, 8, 13, 0.24);
        }
        .summary-card__label {
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .summary-card__value {
            color: #f7fbfe;
            font-size: clamp(1.42rem, 1.7vw, 1.8rem);
            font-weight: 760;
            margin-top: 0.45rem;
            line-height: 1.12;
            overflow-wrap: anywhere;
        }
        .summary-card__subtitle {
            color: #a8bac8;
            font-size: 0.93rem;
            line-height: 1.45;
            margin-top: 0.52rem;
        }
        .summary-card--success {
            box-shadow: inset 0 4px 0 0 rgba(34, 197, 94, 0.95), 0 10px 24px rgba(2, 8, 13, 0.22);
        }
        .summary-card--warning {
            box-shadow: inset 0 4px 0 0 rgba(245, 158, 11, 0.95), 0 10px 24px rgba(2, 8, 13, 0.22);
        }
        .summary-card--danger {
            box-shadow: inset 0 4px 0 0 rgba(239, 68, 68, 0.95), 0 10px 24px rgba(2, 8, 13, 0.22);
        }
        .summary-card--neutral {
            box-shadow: inset 0 4px 0 0 rgba(148, 163, 184, 0.95), 0 10px 24px rgba(2, 8, 13, 0.22);
        }
        .badge {
            display: inline-flex;
            align-items: center;
            padding: 0.38rem 0.7rem;
            border-radius: 999px;
            border: 1px solid transparent;
            font-size: 0.88rem;
            font-weight: 700;
        }
        .badge--success {
            color: #bbf7d0;
            background: rgba(34, 197, 94, 0.12);
            border-color: rgba(34, 197, 94, 0.24);
        }
        .badge--warning {
            color: #fde68a;
            background: rgba(245, 158, 11, 0.12);
            border-color: rgba(245, 158, 11, 0.24);
        }
        .badge--danger {
            color: #fecaca;
            background: rgba(239, 68, 68, 0.12);
            border-color: rgba(239, 68, 68, 0.24);
        }
        .badge--neutral {
            color: #d8e2ec;
            background: rgba(148, 163, 184, 0.12);
            border-color: rgba(148, 163, 184, 0.20);
        }
        div[data-testid="stPlotlyChart"] {
            background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
            border: 1px solid rgba(112, 133, 156, 0.18);
            border-radius: 22px;
            padding: 0.35rem 0.45rem 0.15rem;
            box-shadow: 0 10px 24px rgba(2, 8, 13, 0.18);
        }
        [data-testid="stFileUploader"] section {
            min-height: auto;
        }
        [data-testid="stSidebar"] h2 {
            margin-bottom: 0.28rem;
        }
        @media (max-width: 900px) {
            .hero-guide-grid {
                grid-template-columns: 1fr;
            }
            .summary-card-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .summary-card-grid {
                grid-template-columns: 1fr;
            }
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(112, 133, 156, 0.16);
            border-radius: 18px;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stDateInput > div > div,
        .stNumberInput > div > div {
            background: rgba(18, 24, 33, 0.96);
            border-color: rgba(112, 133, 156, 0.22);
            color: #eef8f2;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover,
        .stDateInput > div > div:hover,
        .stNumberInput > div > div:hover {
            border-color: rgba(140, 229, 174, 0.34);
        }
        [data-testid="stFileUploader"] {
            background: rgba(14, 19, 27, 0.88);
            border: 1px dashed rgba(34, 197, 94, 0.28);
            border-radius: 20px;
            padding: 0.55rem 0.75rem;
        }
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {
            background: linear-gradient(180deg, var(--brand) 0%, var(--brand-deep) 100%);
            color: #f4fff9;
            border: 1px solid rgba(140, 229, 174, 0.22);
            border-radius: 14px;
            font-weight: 700;
            box-shadow: 0 10px 24px rgba(34, 197, 94, 0.16);
        }
        [data-testid="stButton"] button:hover,
        [data-testid="stDownloadButton"] button:hover {
            border-color: rgba(140, 229, 174, 0.36);
            filter: brightness(1.03);
        }
        details[data-testid="stExpander"] {
            background: rgba(14, 19, 27, 0.82);
            border: 1px solid rgba(112, 133, 156, 0.18);
            border-radius: 18px;
            overflow: hidden;
        }
        label, .stMarkdown p, .stText, .stCaption {
            color: #d5e4db;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Loan Decision Support System",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    available_options = _available_data_options()
    select_options = [""] + available_options
    default_index = 1 if available_options else 0

    with st.sidebar:
        # Sidebar
        st.markdown("## Data Source")
        st.caption("Choose the portfolio used for review.")
        selected_path = st.selectbox(
            "Prepared dataset",
            options=select_options,
            index=default_index,
            format_func=lambda value: Path(value).stem.replace("_", " ").title() if value else "Choose a dataset",
        )
        st.markdown("## Upload Portfolio File")
        uploaded_file = st.file_uploader("Upload portfolio file", type=["csv", "xlsx", "xls", "json"])
        st.markdown("## Review Settings")
        top_n = st.slider("Number of Priority Cases to Show", min_value=5, max_value=50, value=15, step=5)
        show_preview = st.checkbox("Show data preview", value=False)

    if uploaded_file is None and not selected_path:
        _render_page_header(
            source_label="No dataset selected",
            filtered_rows=0,
            total_rows=0,
            uses_plotly=True,
            top_n=top_n,
        )
        st.info("Choose a prepared dataset or upload a portfolio file from the sidebar to begin review.")
        st.stop()

    try:
        raw_df = _load_dashboard_data(uploaded_file, selected_path)
        prepared_df = prepare_visualization_data(raw_df)
    except Exception as exc:
        st.error(f"Unable to build dashboard: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown("---")
        st.markdown("## Portfolio Filters")
        st.caption("Refine cases for officer review.")

        status_options = _filter_options(prepared_df["predicted_status"])
        risk_options = _risk_filter_options(prepared_df["claim_risk_label"])
        sector_options = _filter_options(
            prepared_df["business_sector"] if "business_sector" in prepared_df.columns else pd.Series([], dtype="object")
        )
        borrower_options = _filter_options(prepared_df["borrowerType"], ["Individual", "Company"])

        selected_statuses = st.multiselect("Guarantee Status", status_options, default=status_options) if status_options else []
        selected_ai_risk_labels = st.multiselect("Review Risk", list(risk_options.keys()), default=list(risk_options.keys())) if risk_options else []
        selected_sectors = st.multiselect("Business Sector", sector_options, default=sector_options) if sector_options else []
        selected_borrowers = st.multiselect("Borrower Type", borrower_options, default=borrower_options) if len(borrower_options) > 1 else []
        score_values = pd.to_numeric(prepared_df["risk_score"], errors="coerce").dropna()
        if score_values.empty:
            risk_score_range = (0.0, 100.0)
            st.caption("Risk Score Range is unavailable for this portfolio.")
        else:
            min_score = float(score_values.min())
            max_score = float(score_values.max())
            if min_score == max_score:
                max_score = min(100.0, min_score + 1.0)
            risk_score_range = st.slider(
                "Risk Score Range",
                min_value=0.0,
                max_value=100.0,
                value=(max(0.0, float(int(min_score))), min(100.0, float(np.ceil(max_score)))),
                step=1.0,
                help="Risk Score is shown as a percentage from 0% to 100%.",
            )

    score_mask = prepared_df["risk_score"].between(risk_score_range[0], risk_score_range[1], inclusive="both")
    filter_mask = score_mask.copy()
    if status_options and selected_statuses:
        filter_mask &= prepared_df["predicted_status"].isin(selected_statuses)
    if risk_options and selected_ai_risk_labels:
        filter_mask &= prepared_df["claim_risk_label"].isin([risk_options[label] for label in selected_ai_risk_labels])
    if sector_options and selected_sectors and "business_sector" in prepared_df.columns:
        filter_mask &= prepared_df["business_sector"].isin(selected_sectors)
    if len(borrower_options) > 1 and selected_borrowers:
        filter_mask &= prepared_df["borrowerType"].isin(selected_borrowers)
    filtered_df = prepared_df[filter_mask].copy()

    source_label = uploaded_file.name if uploaded_file is not None else selected_path
    uses_plotly = VIZ_PX is not None and VIZ_GO is not None
    _render_page_header(
        source_label=source_label,
        filtered_rows=len(filtered_df),
        total_rows=len(prepared_df),
        uses_plotly=uses_plotly,
        top_n=top_n,
    )

    if filtered_df.empty:
        st.warning("No records match the current filters. Adjust the sidebar selections to rebuild the dashboard.")
        if show_preview:
            with st.expander("Prepared data preview", expanded=False):
                st.dataframe(prepared_df.head(15), use_container_width=True, height=360)
        st.stop()

    dashboard = plot_dashboard(filtered_df, top_n=top_n)
    st.caption(f"Showing {len(filtered_df):,} of {len(prepared_df):,} guarantee cases after filtering.")

    if not dashboard.get("uses_plotly", True):
        st.info("Plotly is not installed in this environment, so the dashboard is using simplified fallback charts.")

    _render_kpis(dashboard["kpis"])
    _render_business_note()

    # Data Details
    if show_preview:
        with st.expander("Data Preview", expanded=False):
            st.dataframe(dashboard["data"].head(15), use_container_width=True, height=360)

    # Risk Distribution Charts
    _render_section_header(
        "Review Risk Distribution",
        "Shows how guarantees are distributed across low, medium, and high-risk levels.",
        "Risk",
    )
    risk_left, risk_right = st.columns(2)
    with risk_left:
        _render_chart(
            "Review Risk Distribution",
            dashboard["figures"]["claim_risk_distribution"],
            dashboard["explanations"]["claim_risk_distribution"],
        )
    with risk_right:
        _render_chart(
            "Guaranteed Amount by Risk Level",
            dashboard["figures"]["financial_exposure_by_risk"],
            dashboard["explanations"]["financial_exposure_by_risk"],
        )

    st.divider()

    _render_section_header(
        "Recommended Actions Summary",
        "Shows how many guarantees fall into each recommended action.",
        "Actions",
    )
    _render_chart(
        "Recommended Actions Summary",
        dashboard["figures"]["recommendation_summary"],
        dashboard["explanations"]["recommendation_summary"],
    )

    st.divider()

    _render_section_header(
        "Portfolio Review Insights",
        "These charts help managers identify large risky guarantees and sector-level risk concentration.",
        "Review Priority",
    )
    priority_left, priority_right = st.columns(2)
    with priority_left:
        _render_chart(
            "Top 10 Guarantees Requiring Priority Review",
            dashboard["figures"]["top_priority_exposure"],
            dashboard["explanations"]["top_priority_exposure"],
        )
    with priority_right:
        _render_chart(
            "Guarantee Amount vs Risk Score",
            dashboard["figures"]["loan_amount_vs_risk"],
            dashboard["explanations"]["loan_amount_vs_risk"],
        )
    _render_chart(
        "Risk by Business Sector",
        dashboard["figures"]["sector_risk"],
        dashboard["explanations"]["sector_risk"],
    )

    st.divider()

    _render_section_header(
        "Priority Review Queue",
        "Top cases that officers should review first.",
        "Priority Queue",
    )
    # Priority Queue
    st.dataframe(_build_top_risk_table(dashboard["top_high_risk_loans"]), use_container_width=True, height=520)
    st.caption(dashboard["explanations"]["top_high_risk_loans"])

    st.divider()

    _render_section_header(
        "Cases by Status",
        "Shows the current status mix for the selected portfolio.",
        "Status",
    )
    _render_chart(
        "Cases by Status",
        dashboard["figures"]["predicted_status_distribution"],
        dashboard["explanations"]["predicted_status_distribution"],
    )


if __name__ == "__main__":
    main()
