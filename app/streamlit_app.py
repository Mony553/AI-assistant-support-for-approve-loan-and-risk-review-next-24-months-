from __future__ import annotations

import json
import os
import sys
from html import escape
from io import BytesIO
from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except Exception:
    px = None

try:
    import plotly.graph_objects as go
except Exception:
    go = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifacts import ArtifactLoadError, artifact_health_check, get_runtime_versions, load_claim_artifacts, load_status_artifacts
from src.batch_schema import build_batch_model_input_frame, get_batch_schema_fields
from src.claim_preprocessing import transform_claim_features
from src import decision_support as decision_support_module
from src.decision_support import add_decision_support_outputs, audit_dataset
from src.preprocess import clean_columns, drop_prediction_leakage_columns
from src.status_utils import BUSINESS_STATUS_DISPLAY_ORDER, normalize_business_status_series

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DATA_RAW = ROOT / "data" / "raw" / "output.csv"
DATA_PROCESSED_PORTFOLIO = ROOT / "data" / "processed" / "portfolio_ready.parquet"
MAX_PREVIEW_ROWS = 1_000
MAX_STYLED_PREVIEW_ROWS = 500

STATUS_ORDER = BUSINESS_STATUS_DISPLAY_ORDER
RISK_ORDER = ["Low", "Medium", "High", "Unavailable"]
MATCH_ORDER = ["Match", "Mismatch", "Unknown"]
MISMATCH_SEVERITY_ORDER = [
    "Aligned",
    "Moderate Upgrade",
    "Severe Upgrade",
    "Moderate Downgrade",
    "Severe Downgrade",
    "Needs Data",
]
REVIEW_FLAG_ORDER = ["Agree", "Review Needed", "Recheck", "Needs Data"]
LOAN_HEALTH_ORDER = ["Healthy", "Monitor", "Watchlist", "Critical", "Needs Review"]
RISK_SCORES = {"Low": 1, "Medium": 2, "High": 3}

STATUS_COLORS = {
    "Approved": "#10b981",
    "Rejected": "#f59e0b",
    "Claimed": "#ef4444",
    "Unknown": "#64748b",
}
RISK_COLORS = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#ef4444",
    "Unavailable": "#64748b",
}
MATCH_COLORS = {
    "Match": "#22c55e",
    "Mismatch": "#ef4444",
    "Unknown": "#64748b",
}
REVIEW_FLAG_COLORS = {
    "Agree": "#22c55e",
    "Review Needed": "#ef4444",
    "Recheck": "#f59e0b",
    "Needs Data": "#64748b",
}
HEALTH_COLORS = {
    "Healthy": "#22c55e",
    "Monitor": "#f59e0b",
    "Watchlist": "#f97316",
    "Critical": "#ef4444",
    "Needs Review": "#64748b",
}

MISSING_VALUE_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nat", "-"}
SIMPLIFIED_BATCH_SCHEMA_FIELDS = get_batch_schema_fields()
STYLER_MAX_SAFE_CELLS = 250_000
REVIEW_RISK_DISCLAIMER = (
    "This score supports guarantee risk prioritization only. "
    "Human reviewers make final guarantee approval, coverage, collateral, and rejection decisions."
)
REVIEW_RISK_SCORE_EXPLANATION = (
    "The Overall Risk Score combines guarantee performance signals and business risk indicators to help "
    "prioritize guarantees that may require earlier review attention."
)
HOW_TO_USE_REVIEW_SCORE = (
    "Higher scores indicate higher guarantee risk and review priority."
)

DISPLAY_COLUMN_NAMES = {
    "loan_id": "Guarantee ID",
    "lgNo": "LG No",
    "appNo": "App No",
    "borrower_type_display": "Guaranteed Borrower Type",
    "product_type_display": "Guarantee Product",
    "business_sector_display": "Business Sector",
    "currency_display": "Currency",
    "predicted_status": "Guarantee Decision",
    "status_confidence": "Decision Confidence",
    "predicted_status_confidence": "Decision Confidence",
    "confidence_score": "Confidence Score",
    "review_risk_level": "Guarantee Risk Level",
    "diagnostic_risk_level": "Guarantee Risk Level",
    "claim_risk_label": "Guarantee Risk Level",
    "risk_label": "Guarantee Risk Level",
    "review_risk_score": "Overall Risk Score",
    "review_risk_score_raw": "Overall Risk Score Raw",
    "rule_based_review_risk_score": "Business Rule Risk Score",
    "claim_probability": "Risk Exposure",
    "guarantee_risk_level": "Guarantee Risk Level",
    "guarantee_recommendation": "Guarantee Recommendation",
    "exposure_score": "Portfolio Exposure",
    "guarantee_exposure_amount": "Guarantee Exposure",
    "expected_claim_exposure": "Expected Claim Exposure",
    "early_warning_indicator": "Early Warning Indicator",
    "guarantee_review_queue": "Guarantee Review Queue",
    "model_confidence_status": "Warning Analysis Status",
    "review_risk_explanation": "Guarantee Risk Explanation",
    "recommended_action": "Recommended Action",
    "estimate_review_risk": "Estimate Review Risk Flag",
    "diagnostic_risk_score": "Overall Risk Score 0-100",
    "risk_score": "Overall Risk Score 0-100",
    "ai_risk_score": "Overall Risk Score 0-100",
    "diagnostic_claimed_probability": "Risk Alert Level",
    "claimed_probability": "Risk Alert Level",
    "model_support_signal": "Risk Alert Level",
    "score_badge": "Score Badge",
    "claim_model_badge": "Data Reliability",
    "claim_model_message": "Review Score Note",
    "final_review_recommendation": "Final Guarantee Review Recommendation",
    "recommendation_reasons": "Why This Recommendation",
    "recommended_next_actions": "Recommended Next Actions",
    "data_quality_status": "Data Quality Status",
    "bank_risk_level": "Partner Bank Risk Level",
    "bank_ai_match": "Review Consistency",
    "mismatch_severity": "Risk Change",
    "review_flag": "Review Recommendation",
    "loan_health": "Guarantee Health",
    "recommendation": "Guarantee Recommendation",
    "review_priority": "Review Priority",
    "risk_factors": "Main Risk Reasons",
}

BUSINESS_BATCH_EXPORT_COLUMNS = [
    "Application ID",
    "Guarantee Number",
    "Borrower Name",
    "Borrower Type",
    "Sector",
    "Loan Amount",
    "Guarantee Amount",
    "Guarantee Coverage Ratio",
    "Loan-to-Guarantee Ratio",
    "Tenure",
    "Review Risk Score (0-100)",
    "Review Priority",
    "Risk Level",
    "review_risk_score",
    "risk_category",
    "review_priority",
    "recommended_action",
    "main_risk_factors",
    "data_quality_flag",
    "secondary_business_status",
    "secondary_status_confidence",
    "Loan Status / Review Status",
    "Main Risk Reasons",
    "Recommended Action",
    "Data Quality Status",
    "Missing Information",
    "Review Notes",
    "Created Date / Review Date",
]

BUSINESS_BATCH_COLUMN_GUIDE = {
    "Application ID": "Unique application identifier used to locate the guarantee case.",
    "Guarantee Number": "Guarantee reference number for the case.",
    "Borrower Name": "Name of the guaranteed borrower or business.",
    "Borrower Type": "Type of guaranteed borrower, such as individual or company.",
    "Sector": "Main business sector of the guaranteed borrower.",
    "Loan Amount": "Original loan amount linked to the guarantee application.",
    "Guarantee Amount": "Amount covered by the guarantee company.",
    "Guarantee Coverage Ratio": "Guarantee amount divided by loan amount.",
    "Loan-to-Guarantee Ratio": "Loan amount divided by guarantee amount, used to understand guarantee exposure.",
    "Tenure": "Guarantee or loan term, shown in months when available.",
    "Review Risk Score (0-100)": "A combined score used to prioritize guarantee review cases.",
    "Review Priority": "Shows which applications need officer attention first.",
    "Risk Level": "Claim risk level for portfolio review: Low, Medium, or High.",
    "review_risk_score": "Machine-readable 0-100 review risk score for sorting and downstream workflows.",
    "risk_category": "Machine-readable risk category: Low, Medium, or High.",
    "review_priority": "Machine-readable review priority derived from the review risk score.",
    "recommended_action": "Machine-readable recommended business action for reviewer triage.",
    "main_risk_factors": "Machine-readable semicolon-separated risk factors.",
    "data_quality_flag": "Machine-readable data quality flag.",
    "secondary_business_status": "Secondary status prediction, included only as supporting context.",
    "secondary_status_confidence": "Confidence for the secondary status signal when available.",
    "Loan Status / Review Status": "Current case status or review status available for the guarantee.",
    "Main Risk Reasons": "Key business reasons why the case needs review.",
    "Recommended Action": "Suggested next step for the guarantee officer.",
    "Data Quality Status": "Shows whether important information is complete enough for review.",
    "Missing Information": "Important missing fields that should be collected before or during officer review.",
    "Review Notes": "Space for officer notes or review comments.",
    "Created Date / Review Date": "Application created date or review date when available.",
}

UNIFIED_REVIEW_COLUMNS = [
    "predicted_status",
    "status_confidence",
    "claimed_probability",
    "claim_risk_label",
    "risk_score",
    "review_flag",
    "mismatch_severity",
    "loan_health",
    "recommendation",
    "review_priority",
]


def format_review_priority(value: object) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in MISSING_VALUE_TOKENS:
        return "Low Review Priority"
    if text in {"Low Review Priority", "Medium Review Priority", "High Review Priority"}:
        return text
    try:
        score = float(text)
    except ValueError:
        normalized = text.title()
        if normalized in {"Low", "Medium", "High"}:
            return f"{normalized} Review Priority"
        return normalized if "Review Priority" in normalized else "Low Review Priority"
    score = score if score > 1.0 else score * 100.0
    if score >= 70:
        return "High Review Priority"
    if score >= 40:
        return "Medium Review Priority"
    return "Low Review Priority"

DIAGNOSTIC_RISK_LEVEL_COLUMNS = ["review_risk_level", "diagnostic_risk_level", "claim_risk_label", "risk_label"]
DIAGNOSTIC_RISK_SCORE_COLUMNS = ["review_risk_score", "diagnostic_risk_score", "risk_score", "ai_risk_score"]
DIAGNOSTIC_PROBABILITY_COLUMNS = ["diagnostic_claimed_probability", "claimed_probability"]


def calculate_review_risk_assessment(
    diagnostic_claimed_probability: float | int | None,
    rule_based_review_risk_score: float | int | None,
    *,
    existing_review_risk_score: float | int | None = None,
) -> dict[str, object]:
    assessment_fn = getattr(decision_support_module, "calculate_review_risk_assessment", None)
    if assessment_fn is not None:
        return assessment_fn(
            diagnostic_claimed_probability,
            rule_based_review_risk_score,
            existing_review_risk_score=existing_review_risk_score,
        )
    diagnostic_score = pd.to_numeric(pd.Series([diagnostic_claimed_probability]), errors="coerce").iloc[0]
    diagnostic_available = pd.notna(diagnostic_score)
    diagnostic_score = float(diagnostic_score) if diagnostic_available else 0.0
    diagnostic_score = diagnostic_score / 100.0 if diagnostic_score > 1.0 else diagnostic_score
    diagnostic_score = float(np.clip(diagnostic_score, 0.0, 1.0))

    existing_score = pd.to_numeric(pd.Series([existing_review_risk_score]), errors="coerce").iloc[0]
    existing_score = float(existing_score) if pd.notna(existing_score) else np.nan
    if np.isfinite(existing_score) and existing_score > 1.0:
        existing_score = existing_score / 100.0

    rule_score = pd.to_numeric(pd.Series([rule_based_review_risk_score]), errors="coerce").iloc[0]
    if pd.isna(rule_score) and np.isfinite(existing_score):
        rule_score = (existing_score - (0.3 * diagnostic_score)) / 0.7
    rule_score = float(rule_score) if pd.notna(rule_score) else 0.0
    rule_score = rule_score / 100.0 if rule_score > 1.0 else rule_score
    rule_score = float(np.clip(rule_score, 0.0, 1.0))

    raw_score = existing_score if np.isfinite(existing_score) else (0.3 * diagnostic_score) + (0.7 * rule_score)
    raw_score = float(np.clip(raw_score, 0.0, 1.0))
    score_0_100 = round(raw_score * 100, 1)
    diagnostic_contribution = round(0.3 * diagnostic_score * 100, 1)
    rule_contribution = round(max(0.0, min(100.0, score_0_100 - diagnostic_contribution)), 1)
    priority = "High Review Priority" if score_0_100 >= 70 else "Medium Review Priority" if score_0_100 >= 40 else "Low Review Priority"
    badge = "Senior Review Required" if score_0_100 >= 70 else "Manual Review Required" if score_0_100 >= 40 else "Normal Review"
    confidence_interpretation = (
        "This case has strong warning signals and should be reviewed by a senior officer before approval."
        if score_0_100 >= 70
        else "This case has some warning signals and should be checked before approval."
        if score_0_100 >= 40
        else "This case has limited warning signals based on the available information. Normal review is recommended."
    )
    return {
        "diagnostic_claimed_probability": diagnostic_score,
        "rule_based_review_risk_score": rule_score,
        "raw_score": raw_score,
        "review_risk_score": score_0_100,
        "score_0_100": score_0_100,
        "diagnostic_model_contribution": diagnostic_contribution,
        "rule_based_contribution": rule_contribution,
        "model_confidence_status": "Available" if diagnostic_available else "Unavailable",
        "review_priority": priority,
        "score_badge": badge,
        "score_explanation": REVIEW_RISK_SCORE_EXPLANATION,
        "confidence_interpretation": confidence_interpretation,
        "review_risk_explanation": (
            f"Review risk score: {score_0_100:.1f} / 100. "
            "This combines business warning signals and risk indicators so reviewers can decide "
            "which guarantees need attention first."
        ),
    }


def prepare_display_table_frame(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy().reset_index(drop=True)
    selected_columns: list[str] = []
    display_labels: list[str] = []
    first_source_by_label: dict[str, str] = {}
    used_labels: set[str] = set()
    hidden_business_ui_columns = {
        "diagnostic_model_contribution",
        "diagnostic_contribution",
        "rule_based_contribution",
        "rule_contribution",
    }

    for column in prepared.columns:
        raw_column = str(column)
        if raw_column in hidden_business_ui_columns:
            continue
        base_label = DISPLAY_COLUMN_NAMES.get(raw_column, raw_column)

        if base_label in first_source_by_label:
            first_column = first_source_by_label[base_label]
            if prepared[first_column].equals(prepared[raw_column]):
                continue

            candidate_label = f"{base_label} ({raw_column})"
            duplicate_count = 2
            while candidate_label in used_labels:
                candidate_label = f"{base_label} ({raw_column} {duplicate_count})"
                duplicate_count += 1
            display_label = candidate_label
        else:
            first_source_by_label[base_label] = raw_column
            display_label = base_label

        used_labels.add(display_label)
        selected_columns.append(raw_column)
        display_labels.append(display_label)

    result = prepared.loc[:, selected_columns].copy()
    result.columns = display_labels
    return result


def ensure_unified_review_output(df: pd.DataFrame) -> pd.DataFrame:
    """Add the business-facing review result columns expected across all app pages."""
    result = df.copy()
    if "status_confidence" not in result.columns:
        result["status_confidence"] = pd.to_numeric(
            result.get("predicted_status_confidence", result.get("confidence_score", np.nan)),
            errors="coerce",
        )

    if "claimed_probability" not in result.columns:
        result["claimed_probability"] = pd.to_numeric(
            result.get("diagnostic_claimed_probability", result.get("model_review_probability", np.nan)),
            errors="coerce",
        )

    if "claim_risk_label" not in result.columns:
        result["claim_risk_label"] = get_first_available_series(
            result,
            ["review_risk_level", "diagnostic_risk_level", "risk_label"],
            default="Unavailable",
        )

    if "risk_score" not in result.columns:
        result["risk_score"] = get_diagnostic_risk_score_series(result)

    diagnostic_series = pd.to_numeric(
        get_first_available_series(
            result,
            ["diagnostic_claimed_probability", "claimed_probability", "model_support_signal"],
            default=np.nan,
        ),
        errors="coerce",
    )
    rule_series = pd.to_numeric(
        get_first_available_series(result, ["rule_based_review_risk_score"], default=np.nan),
        errors="coerce",
    )
    existing_score_series = pd.to_numeric(
        get_first_available_series(result, ["review_risk_score", "risk_score", "diagnostic_risk_score"], default=np.nan),
        errors="coerce",
    )
    assessments = [
        calculate_review_risk_assessment(
            diagnostic_series.iloc[position],
            rule_series.iloc[position],
            existing_review_risk_score=existing_score_series.iloc[position],
        )
        for position in range(len(result))
    ]
    for column, key in {
        "rule_based_review_risk_score": "rule_based_review_risk_score",
        "review_risk_score": "review_risk_score",
        "review_risk_score_raw": "raw_score",
        "diagnostic_model_contribution": "diagnostic_model_contribution",
        "rule_based_contribution": "rule_based_contribution",
        "model_confidence_status": "model_confidence_status",
        "review_priority": "review_priority",
        "score_badge": "score_badge",
        "score_explanation": "score_explanation",
        "confidence_interpretation": "confidence_interpretation",
        "review_risk_explanation": "review_risk_explanation",
    }.items():
        values = pd.Series([assessment[key] for assessment in assessments], index=result.index)
        result[column] = values if column not in result.columns else result[column].where(result[column].notna(), values)

    result["review_priority"] = result["review_priority"].map(format_review_priority)

    for column, default in [
        ("predicted_status", "Unknown"),
        ("review_flag", "Needs Data"),
        ("mismatch_severity", "Needs Data"),
        ("loan_health", "Needs Review"),
        ("recommendation", "Manual review required: use available status, risk, and policy signals to support a human decision."),
    ]:
        if column not in result.columns:
            result[column] = default

    result["predicted_status"] = normalize_status_series(get_series(result, "predicted_status", default="Unknown"))
    result["claim_risk_label"] = normalize_risk_series(get_series(result, "claim_risk_label", default="Unavailable"))
    result["review_flag"] = normalize_text_series(get_series(result, "review_flag", default="Needs Data"), casing="title")
    result["mismatch_severity"] = normalize_text_series(
        get_series(result, "mismatch_severity", default="Needs Data"),
        casing="title",
    )
    result["loan_health"] = normalize_health_series(get_series(result, "loan_health", default="Needs Review"))
    return result


def risk_label(probability: float, high_threshold: float) -> str:
    medium_threshold = high_threshold * 0.5
    if probability >= high_threshold:
        return "High"
    if probability >= medium_threshold:
        return "Medium"
    return "Low"


def style_risk_label(value: str) -> str:
    value = str(value).replace(" Review Priority", "").replace(" Priority", "")
    colors = {
        "High": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Medium": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Low": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Unavailable": "background-color: rgba(100, 116, 139, 0.18); color: #cbd5e1; font-weight: 700;",
    }
    return colors.get(value, "")


def style_status_label(value: str) -> str:
    colors = {
        "claimed": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "rejected": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "approved": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
    }
    return colors.get(str(value).lower(), "")


def style_match_flag(value: str) -> str:
    colors = {
        "Match": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Stable": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Mismatch": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Needs Attention": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Unknown": "background-color: rgba(100, 116, 139, 0.18); color: #cbd5e1; font-weight: 700;",
    }
    return colors.get(value, "")


def style_review_flag(value: str) -> str:
    colors = {
        "Agree": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Review Needed": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Needs Attention": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Recheck": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Needs Data": "background-color: rgba(100, 116, 139, 0.18); color: #cbd5e1; font-weight: 700;",
    }
    return colors.get(value, "")


def style_loan_health(value: str) -> str:
    colors = {
        "Healthy": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Stable": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Monitor": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Watchlist": "background-color: rgba(249, 115, 22, 0.18); color: #fdba74; font-weight: 700;",
        "Critical": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "High Risk": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Needs Review": "background-color: rgba(100, 116, 139, 0.18); color: #cbd5e1; font-weight: 700;",
    }
    return colors.get(value, "")


def style_mismatch_severity(value: str) -> str:
    colors = {
        "Aligned": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Moderate Upgrade": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Risk Increased": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Severe Upgrade": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Moderate Downgrade": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Severe Downgrade": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Needs Data": "background-color: rgba(100, 116, 139, 0.18); color: #cbd5e1; font-weight: 700;",
    }
    return colors.get(value, "")


def style_claim_quality_badge(value: str) -> str:
    colors = {
        "Ready": "background-color: rgba(16, 185, 129, 0.18); color: #a7f3d0; font-weight: 700;",
        "Internal Use": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Diagnostic Only": "background-color: rgba(148, 163, 184, 0.18); color: #d5e2ec; font-weight: 700;",
        "Limited Data Support": "background-color: rgba(148, 163, 184, 0.18); color: #d5e2ec; font-weight: 700;",
        "Manual Review Required": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
        "Senior Officer Review Required": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Priority Review Required": "background-color: rgba(239, 68, 68, 0.18); color: #fecaca; font-weight: 700;",
        "Data Correction Required": "background-color: rgba(245, 158, 11, 0.18); color: #fde68a; font-weight: 700;",
    }
    return colors.get(value, "")


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError:
        return {"_load_error": f"{path.name} is not valid JSON."}
    return data if isinstance(data, dict) else {"_load_error": f"{path.name} must contain a JSON object."}


def file_signature(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_data(show_spinner=False)
def get_backend_health_report(
    status_model_signature: int,
    label_signature: int,
    feature_signature: int,
    claim_model_signature: int,
    claim_feature_signature: int,
    risk_model_signature: int,
    risk_feature_signature: int,
    risk_schema_signature: int,
) -> dict:
    del status_model_signature
    del label_signature
    del feature_signature
    del claim_model_signature
    del claim_feature_signature
    del risk_model_signature
    del risk_feature_signature
    del risk_schema_signature
    return artifact_health_check(MODELS_DIR)


@st.cache_resource(show_spinner=False)
def get_status_artifacts_cached(
    status_model_signature: int,
    label_signature: int,
    feature_signature: int,
    schema_signature: int,
    preprocessing_signature: int,
) -> dict:
    del status_model_signature
    del label_signature
    del feature_signature
    del schema_signature
    del preprocessing_signature
    return load_status_artifacts(MODELS_DIR)


@st.cache_resource(show_spinner=False)
def get_claim_artifacts_cached(
    claim_model_signature: int,
    claim_feature_signature: int,
) -> dict:
    del claim_model_signature
    del claim_feature_signature
    return load_claim_artifacts(MODELS_DIR)


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


@st.cache_data(show_spinner=False)
def load_dataset_audit_cached(data_path: str, data_signature: int) -> tuple[int, int, dict]:
    del data_signature
    if Path(data_path).suffix.lower() == ".parquet":
        audit_df = pd.read_parquet(data_path)
    else:
        audit_df = pd.read_csv(data_path, low_memory=False)
    return int(len(audit_df)), int(audit_df.shape[1]), audit_dataset(audit_df)


def sort_by_order(values: list[str], preferred_order: list[str]) -> list[str]:
    preferred_rank = {value: index for index, value in enumerate(preferred_order)}
    return sorted(values, key=lambda value: (preferred_rank.get(value, len(preferred_order)), value))


def normalize_text_series(series: pd.Series, *, casing: str = "title") -> pd.Series:
    clean = (
        series.fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
    )

    if casing == "upper":
        return clean.str.upper()
    if casing == "lower":
        return clean.str.lower()
    if casing == "title":
        return clean.str.title()
    return clean


def get_series(df: pd.DataFrame, column: str, default: str = "Unknown") -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index, dtype="object")


def get_first_available_series(
    df: pd.DataFrame,
    columns: list[str],
    *,
    default: str | float = "Unknown",
) -> pd.Series:
    for column in columns:
        if column in df.columns:
            return df[column]
    return pd.Series([default] * len(df), index=df.index, dtype="object")


def get_first_numeric_series(df: pd.DataFrame, columns: list[str], default: float = np.nan) -> pd.Series:
    for column in columns:
        if column in df.columns:
            return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(default, index=df.index, dtype="float64")


def normalize_risk_series(series: pd.Series, default: str = "Unavailable") -> pd.Series:
    normalized = normalize_text_series(series.fillna(default), casing="title")
    return normalized.where(normalized.isin(RISK_SCORES), default)


def normalize_status_series(series: pd.Series, default: str = "Unknown") -> pd.Series:
    normalized = normalize_business_status_series(series, default=default)
    return normalized.where(normalized.isin(STATUS_ORDER), default)


def get_diagnostic_probability_series(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(
        get_first_available_series(df, DIAGNOSTIC_PROBABILITY_COLUMNS, default=np.nan),
        errors="coerce",
    )


def get_diagnostic_risk_score_series(df: pd.DataFrame) -> pd.Series:
    probability = get_diagnostic_probability_series(df)
    if "review_risk_score" in df.columns:
        review_score = pd.to_numeric(df["review_risk_score"], errors="coerce")
        review_score_pct = review_score.where(review_score > 1.0, review_score * 100)
        return review_score_pct.fillna(probability * 100)
    return pd.to_numeric(
        get_first_available_series(df, DIAGNOSTIC_RISK_SCORE_COLUMNS, default=np.nan),
        errors="coerce",
    ).fillna(probability * 100)


def get_diagnostic_risk_level_series(df: pd.DataFrame, default: str = "Unavailable") -> pd.Series:
    return normalize_risk_series(
        get_first_available_series(df, DIAGNOSTIC_RISK_LEVEL_COLUMNS, default=default),
        default=default,
    )


def assign_dashboard_risk_level(score: float | int | None) -> str:
    if pd.isna(score):
        return "Unavailable"
    score_float = float(score)
    if score_float > 1.0:
        score_float = score_float / 100.0
    if score_float >= 0.70:
        return "High"
    if score_float >= 0.40:
        return "Medium"
    return "Low"


def format_currency(value: float | int | None) -> str:
    if pd.isna(value):
        return "N/A"
    amount = float(value)
    sign = "-" if amount < 0 else ""
    amount = abs(amount)
    if amount >= 1_000_000_000:
        return f"{sign}${amount / 1_000_000_000:.2f}B"
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:.2f}M"
    if amount >= 1_000:
        return f"{sign}${amount / 1_000:.1f}K"
    return f"{sign}${amount:,.0f}"


def get_risk_color(level: str) -> str:
    return {
        "Low": "#22c55e",
        "Medium": "#f59e0b",
        "High": "#ef4444",
    }.get(str(level).title(), "#64748b")


def risk_badge(level: str) -> str:
    normalized = str(level).title()
    return {
        "Low": "Low",
        "Medium": "Medium",
        "High": "High",
    }.get(normalized, "Unavailable")


def simplify_recommendation(value: object) -> str:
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
    if not text or text in {"nan", "none", "unknown"}:
        return "Needs review"
    return "Needs review"


def normalize_dashboard_columns(df: pd.DataFrame) -> pd.DataFrame:
    dashboard = df.copy()

    raw_score = get_first_numeric_series(
        dashboard,
        ["review_risk_score", "risk_score", "diagnostic_risk_score", "claimed_probability", "diagnostic_claimed_probability"],
    )
    dashboard_score = raw_score.where(raw_score <= 1.0, raw_score / 100.0).clip(0.0, 1.0)
    dashboard["dashboard_risk_score"] = dashboard_score
    dashboard["dashboard_risk_score_pct"] = dashboard_score * 100.0
    dashboard["claim_probability"] = get_first_numeric_series(
        dashboard,
        ["claim_probability", "diagnostic_claimed_probability", "claimed_probability", "model_support_signal"],
    ).where(lambda series: series <= 1.0, lambda series: series / 100.0).clip(0.0, 1.0)

    level_source = get_first_available_series(
        dashboard,
        ["guarantee_risk_level", "review_risk_level", "diagnostic_risk_level", "claim_risk_label", "risk_label"],
        default="Unavailable",
    )
    normalized_level = normalize_risk_series(level_source, default="Unavailable")
    calculated_level = dashboard_score.map(assign_dashboard_risk_level)
    dashboard["dashboard_risk_level"] = normalized_level.where(normalized_level.ne("Unavailable"), calculated_level)
    if "review_priority" not in dashboard.columns:
        dashboard["review_priority"] = dashboard_score.map(lambda value: format_review_priority(value * 100 if pd.notna(value) else np.nan))
    else:
        dashboard["review_priority"] = dashboard["review_priority"].map(format_review_priority)

    dashboard["dashboard_guarantee_amount"] = get_first_numeric_series(
        dashboard,
        [
            "guarantee_amount",
            "guaranteeAmount",
            "total_guarantee_amount",
            "guaranteeRequestInformation.totalGuaranteeAmount",
            "guaranteed_amount",
            "loan_amount",
            "loanAmount",
            "total_loan_amount",
            "approved_amount",
        ],
    )
    dashboard["dashboard_loan_amount"] = dashboard["dashboard_guarantee_amount"]
    dashboard["dashboard_loan_id"] = get_first_available_series(
        dashboard,
        ["loan_id", "lgNo", "appNo", "guaranteeAppId", "_id.$oid"],
        default="N/A",
    ).astype(str)
    dashboard["dashboard_recommendation"] = get_first_available_series(
        dashboard,
        ["guarantee_recommendation", "recommendation", "workflow_recommendation"],
        default="Needs review",
    ).map(simplify_recommendation)
    dashboard["dashboard_risk_factors"] = get_first_available_series(
        dashboard,
        ["risk_factors", "key_risk_factors"],
        default="No elevated rule-based factors identified",
    ).fillna("No elevated rule-based factors identified").astype(str)
    dashboard["dashboard_priority_exposure"] = (
        pd.to_numeric(dashboard["dashboard_risk_score"], errors="coerce")
        * pd.to_numeric(dashboard["dashboard_guarantee_amount"], errors="coerce")
    )
    dashboard["expected_claim_exposure"] = (
        pd.to_numeric(dashboard["claim_probability"], errors="coerce")
        * pd.to_numeric(dashboard["dashboard_guarantee_amount"], errors="coerce")
    ).round(2)
    dashboard["exposure_score"] = dashboard["expected_claim_exposure"]
    dashboard["guarantee_review_queue"] = get_first_available_series(
        dashboard,
        ["guarantee_review_queue", "review_queue"],
        default="",
    )
    dashboard["guarantee_review_queue"] = dashboard["guarantee_review_queue"].where(
        dashboard["guarantee_review_queue"].astype(str).str.strip().ne(""),
        dashboard["dashboard_risk_score"].map(
            lambda value: "Critical Review Queue"
            if pd.notna(value) and value >= 0.70
            else "Medium Priority Queue"
            if pd.notna(value) and value >= 0.40
            else "Low Priority Queue"
        ),
    )
    dashboard["early_warning_indicator"] = get_first_available_series(
        dashboard,
        ["early_warning_indicator"],
        default="",
    )
    dashboard["early_warning_indicator"] = dashboard["early_warning_indicator"].where(
        dashboard["early_warning_indicator"].astype(str).str.strip().ne(""),
        dashboard["dashboard_risk_score"].map(
            lambda value: "Critical Warning"
            if pd.notna(value) and value >= 0.70
            else "Watchlist"
            if pd.notna(value) and value >= 0.40
            else "Normal Monitoring"
        ),
    )
    dashboard["review_priority_exposure"] = dashboard["dashboard_priority_exposure"].round(2)
    dashboard["review_priority_rank"] = (
        dashboard["dashboard_priority_exposure"]
        .rank(method="first", ascending=False, na_option="bottom")
        .astype("Int64")
    )
    return dashboard


def resolve_status_class_labels(class_labels: list[object] | np.ndarray, label_encoder) -> list[str]:
    labels = np.asarray(class_labels)
    try:
        if np.issubdtype(labels.dtype, np.number):
            return [str(value) for value in label_encoder.inverse_transform(labels.astype(int))]
    except TypeError:
        pass
    return [str(value) for value in labels]


def compute_business_status_confidence(
    probability_matrix: np.ndarray | None,
    class_labels: list[object] | np.ndarray | None,
    business_predictions: pd.Series,
) -> pd.Series:
    if probability_matrix is None or class_labels is None:
        return pd.Series(np.nan, index=business_predictions.index, dtype="float64")

    aggregated = pd.DataFrame(
        0.0,
        index=business_predictions.index,
        columns=[status for status in STATUS_ORDER if status != "Unknown"],
        dtype="float64",
    )
    for column_index, raw_label in enumerate(class_labels):
        business_label = normalize_status_series(pd.Series([raw_label])).iloc[0]
        if business_label in aggregated.columns:
            aggregated[business_label] += np.asarray(probability_matrix)[:, column_index]

    return pd.Series(
        [
            float(aggregated.at[index, prediction]) if prediction in aggregated.columns else np.nan
            for index, prediction in business_predictions.items()
        ],
        index=business_predictions.index,
        dtype="float64",
    )


def normalize_health_series(series: pd.Series, default: str = "Needs Review") -> pd.Series:
    normalized = normalize_text_series(series.fillna(default), casing="title")
    return normalized.where(normalized.isin(LOAN_HEALTH_ORDER), default)


def claim_quality_badge_from_metrics(metrics: dict | None) -> str:
    if not metrics:
        return "Diagnostic Only"

    explicit_badge = str(metrics.get("quality_badge", "")).strip()
    if explicit_badge:
        return explicit_badge

    training_status = str(metrics.get("training_status", "")).strip().lower()
    if training_status == "ready":
        return "Ready"
    if training_status in {"ready_for_internal_use", "internal_use"}:
        return "Internal Use"
    return "Diagnostic Only"


def claim_training_status_from_metrics(metrics: dict | None) -> str:
    if not metrics:
        return "diagnostic_only"
    training_status = str(metrics.get("training_status", "")).strip().lower()
    return training_status or "diagnostic_only"


def claim_quality_note(*, claim_available: bool, metrics: dict | None) -> str:
    if not claim_available:
        return (
            "Model-assisted review scoring is currently unavailable. The system will continue to show "
            "business-rule decision-support outputs."
        )

    badge = claim_quality_badge_from_metrics(metrics)
    if badge == "Ready":
        return (
            "Model-assisted review scoring is available as a supporting indicator, but it should still "
            "support human review rather than automatic approval or rejection."
        )
    if badge == "Internal Use":
        return (
            "Model-assisted review scoring supports internal review prioritization. It should inform "
            "manual decision-making, not replace business judgment."
        )
    return (
        "Review Risk Score is a relative risk indicator for review prioritization only. "
        "It should be combined with business rules, data quality checks, and reviewer expertise."
    )


def build_risk_comparison(bank_risk: pd.Series, review_risk: pd.Series) -> pd.DataFrame:
    bank_risk_clean = normalize_risk_series(bank_risk)
    review_risk_clean = normalize_risk_series(review_risk)

    bank_scores = bank_risk_clean.map(RISK_SCORES)
    review_scores = review_risk_clean.map(RISK_SCORES)
    valid_scores = bank_scores.notna() & review_scores.notna()

    risk_match = pd.Series(
        np.select(
            [~valid_scores, bank_risk_clean.eq(review_risk_clean)],
            ["Unknown", "Match"],
            default="Mismatch",
        ),
        index=bank_risk_clean.index,
        dtype="object",
    )
    review_flag = pd.Series(
        np.select(
            [~valid_scores, bank_risk_clean.eq(review_risk_clean), review_scores.gt(bank_scores), review_scores.lt(bank_scores)],
            ["Needs Data", "Agree", "Review Needed", "Recheck"],
            default="Needs Data",
        ),
        index=bank_risk_clean.index,
        dtype="object",
    )
    mismatch_delta = review_scores - bank_scores
    mismatch_severity = pd.Series(
        np.select(
            [
                ~valid_scores,
                mismatch_delta.eq(0),
                mismatch_delta.eq(1),
                mismatch_delta.ge(2),
                mismatch_delta.eq(-1),
                mismatch_delta.le(-2),
            ],
            [
                "Needs Data",
                "Aligned",
                "Moderate Upgrade",
                "Severe Upgrade",
                "Moderate Downgrade",
                "Severe Downgrade",
            ],
            default="Needs Data",
        ),
        index=bank_risk_clean.index,
        dtype="object",
    )

    return pd.DataFrame(
        {
            "bank_risk_level": bank_risk_clean,
            "review_alignment": risk_match,
            "bank_ai_match": risk_match,
            "review_flag": review_flag,
            "mismatch_severity": mismatch_severity,
        },
        index=bank_risk_clean.index,
    )


def build_decision_support(df: pd.DataFrame) -> pd.DataFrame:
    status_clean = normalize_status_series(get_series(df, "predicted_status")).str.lower()
    risk_clean = get_diagnostic_risk_level_series(df, default="Unavailable")
    review_clean = normalize_text_series(get_series(df, "review_flag", default="Needs Data"), casing="title")
    match_clean = normalize_text_series(
        get_first_available_series(df, ["review_alignment", "bank_ai_match"], default="Unknown"),
        casing="title",
    )
    mismatch_clean = normalize_text_series(get_series(df, "mismatch_severity", default="Needs Data"), casing="title")
    risk_score_series = get_diagnostic_risk_score_series(df)
    risk_score_available = risk_score_series.notna()
    status_confidence = pd.to_numeric(
        df.get("predicted_status_confidence", pd.Series(np.nan, index=df.index)),
        errors="coerce",
    )
    claim_unavailable = risk_clean.eq("Unavailable") | ~risk_score_available
    low_confidence = status_confidence.lt(0.55)
    good_status = status_clean.eq("approved")
    critical_status = status_clean.eq("claimed")
    elevated_status = status_clean.eq("rejected")
    severe_mismatch = mismatch_clean.isin(["Severe Upgrade", "Severe Downgrade"])
    moderate_mismatch = mismatch_clean.isin(["Moderate Upgrade", "Moderate Downgrade"])
    high_risk = (
        critical_status
        | review_clean.eq("Review Needed")
        | risk_clean.eq("High")
        | severe_mismatch
        | risk_score_series.ge(75)
    )
    medium_risk = (
        review_clean.eq("Recheck")
        | risk_clean.eq("Medium")
        | moderate_mismatch
        | match_clean.eq("Mismatch")
        | elevated_status
        | low_confidence
        | risk_score_series.ge(45)
    )
    low_good = risk_clean.eq("Low") & good_status & ~match_clean.eq("Mismatch") & ~low_confidence

    loan_health = pd.Series(
        np.select(
            [
                claim_unavailable | review_clean.eq("Needs Data"),
                high_risk,
                medium_risk,
                low_good,
            ],
            ["Needs Review", "Critical", "Watchlist", "Healthy"],
            default="Monitor",
        ),
        index=df.index,
        dtype="object",
    )

    recommendation = pd.Series(
        np.select(
            [
                claim_unavailable,
                high_risk | loan_health.eq("Critical"),
                medium_risk | loan_health.isin(["Watchlist", "Needs Review"]),
                low_good | loan_health.isin(["Healthy", "Monitor"]),
            ],
            [
                "Manual review required: status confidence is low or review-risk information is incomplete, so a reviewer should confirm the file before any decision.",
                "Manual review required: high review risk suggests the case needs deeper credit review before a human decision.",
                "Manual Review Required: review the file, supporting documents, and risk signals before deciding.",
                "Generally acceptable for normal approval checks based on available application data.",
            ],
            default="Manual review required: use the loan status, confidence, risk level, and review-risk signals to support a human decision.",
        ),
        index=df.index,
        dtype="object",
    )

    rejected_mask = elevated_status & ~high_risk
    recommendation.loc[rejected_mask] = (
        "Review carefully: confirm the status basis, supporting evidence, and risk signals before closing the file."
    )
    medium_approved_mask = good_status & risk_clean.eq("Medium") & ~high_risk
    recommendation.loc[medium_approved_mask] = (
        "Manual review required: medium review risk should be reviewed by a human before any action."
    )
    recommendation.loc[low_confidence] = (
        "Manual review required: status confidence is low, so a reviewer should confirm the case before relying on the signal."
    )

    return pd.DataFrame(
        {
            "loan_health": loan_health,
            "recommendation": recommendation,
        },
        index=df.index,
    )


def align_to_training_schema(
    X: pd.DataFrame,
    feature_metadata: dict[str, object],
) -> pd.DataFrame:
    expected_columns = feature_metadata.get("all_columns", [])
    categorical_columns = set(feature_metadata.get("categorical_columns", []))
    numeric_columns = set(feature_metadata.get("numeric_columns", []))

    for col in expected_columns:
        if col not in X.columns:
            if col in categorical_columns:
                X[col] = "unknown"
            elif col in numeric_columns:
                X[col] = np.nan
            else:
                X[col] = np.nan

    if expected_columns:
        X = X.reindex(columns=expected_columns)
    return X


@st.cache_data(show_spinner=False)
def load_dashboard_dataset(
    data_path: str,
    data_signature: int,
    status_model_signature: int,
    label_signature: int,
    feature_signature: int,
    schema_signature: int,
    preprocessing_signature: int,
    claim_model_signature: int,
    claim_feature_signature: int,
) -> tuple[pd.DataFrame, float | None]:
    del data_signature
    del status_model_signature
    del label_signature
    del feature_signature
    del schema_signature
    del preprocessing_signature
    del claim_model_signature
    del claim_feature_signature

    raw_df = pd.read_csv(data_path, low_memory=False)
    return predict_records(raw_df)


@st.cache_data(show_spinner="Preparing guarantee review data...")
def prepare_business_review_data(
    data_path: str,
    data_signature: int,
    status_model_signature: int,
    label_signature: int,
    feature_signature: int,
    schema_signature: int,
    preprocessing_signature: int,
    claim_model_signature: int,
    claim_feature_signature: int,
    status_ready: bool,
) -> pd.DataFrame:
    """Return the final business-ready dashboard frame for a stable input signature."""
    del data_signature
    started = perf_counter()
    if Path(data_path).suffix.lower() == ".parquet":
        source_df = pd.read_parquet(data_path)
    else:
        source_df = pd.read_csv(data_path, low_memory=False)

    if status_ready:
        dashboard_source, _ = predict_records(source_df)
    else:
        dashboard_source = add_decision_support_outputs(source_df)
    prepared = prepare_dashboard_frame(dashboard_source)
    prepared.attrs["prepare_seconds"] = round(perf_counter() - started, 4)
    return prepared


def prepare_dashboard_frame(df: pd.DataFrame) -> pd.DataFrame:
    dashboard_df = ensure_unified_review_output(df.copy())
    dashboard_df = add_safe_review_support_columns(dashboard_df)
    dashboard_df["borrower_type_display"] = normalize_text_series(
        get_first_available_series(dashboard_df, ["typeMainBorrower", "borrower_type", "borrowerType"]),
        casing="title",
    )
    dashboard_df["product_type_display"] = normalize_text_series(
        get_first_available_series(dashboard_df, ["acronym", "guarantee_product"]),
        casing="upper",
    )
    dashboard_df["business_sector_display"] = normalize_text_series(
        get_first_available_series(dashboard_df, ["business.businessSector", "business_sector", "sector"]),
        casing="title",
    )
    dashboard_df["currency_display"] = normalize_text_series(
        get_series(dashboard_df, "currency"),
        casing="upper",
    )
    dashboard_df["predicted_status_display"] = normalize_status_series(
        get_series(dashboard_df, "predicted_status")
    )
    if "bank_risk_level" in dashboard_df.columns:
        dashboard_df["bank_risk_display"] = normalize_risk_series(dashboard_df["bank_risk_level"])
    else:
        dashboard_df["bank_risk_display"] = normalize_risk_series(
            get_series(dashboard_df, "riskLevel", default="Unavailable")
        )
    dashboard_df["diagnostic_risk_level"] = get_diagnostic_risk_level_series(dashboard_df, default="Unavailable")
    dashboard_df["claim_risk_display"] = dashboard_df["diagnostic_risk_level"]
    dashboard_df["review_alignment_display"] = normalize_text_series(
        get_first_available_series(dashboard_df, ["review_alignment", "bank_ai_match"], default="Unknown"),
        casing="title",
    )
    dashboard_df["bank_ai_match_display"] = dashboard_df["review_alignment_display"]
    dashboard_df["review_flag_display"] = normalize_text_series(
        get_series(dashboard_df, "review_flag", default="Needs Data"),
        casing="title",
    )
    dashboard_df["mismatch_severity_display"] = normalize_text_series(
        get_series(dashboard_df, "mismatch_severity", default="Needs Data"),
        casing="title",
    )
    dashboard_df["loan_health_display"] = normalize_health_series(
        get_series(dashboard_df, "loan_health", default="Needs Review")
    )
    dashboard_df["diagnostic_claimed_probability"] = get_diagnostic_probability_series(dashboard_df)
    dashboard_df["diagnostic_risk_score"] = get_diagnostic_risk_score_series(dashboard_df).round(2)
    if "review_risk_score" not in dashboard_df.columns:
        dashboard_df["review_risk_score"] = dashboard_df["diagnostic_risk_score"].clip(0, 100)
    if "review_risk_level" not in dashboard_df.columns:
        dashboard_df["review_risk_level"] = dashboard_df["diagnostic_risk_level"]
    dashboard_df["model_review_probability"] = dashboard_df["diagnostic_claimed_probability"]
    dashboard_df["claimed_probability"] = dashboard_df["diagnostic_claimed_probability"]
    dashboard_df["risk_score"] = dashboard_df["diagnostic_risk_score"]
    dashboard_df["claim_risk_label"] = dashboard_df["diagnostic_risk_level"]
    dashboard_df["recommendation"] = (
        get_series(
            dashboard_df,
            "recommendation",
            default="Manual Review Required: use the loan status, confidence, risk level, and review signals to support a human decision.",
        )
        .fillna(
            "Manual Review Required: use the loan status, confidence, risk level, and review signals to support a human decision."
        )
        .astype(str)
    )
    dashboard_df["claim_model_badge"] = (
        get_series(dashboard_df, "claim_model_badge", default=claim_quality_badge_from_metrics(claim_metrics))
        .fillna(claim_quality_badge_from_metrics(claim_metrics))
        .astype(str)
    )
    dashboard_df["claim_model_message"] = (
        get_series(
            dashboard_df,
            "claim_model_message",
            default=claim_quality_note(
                claim_available=claim_backend_ready,
                metrics=claim_metrics,
            ),
        )
        .fillna(
            claim_quality_note(
                claim_available=claim_backend_ready,
                metrics=claim_metrics,
            )
        )
        .astype(str)
    )
    dashboard_df = normalize_dashboard_columns(dashboard_df)
    dashboard_df["claim_risk_display"] = dashboard_df["dashboard_risk_level"]
    dashboard_df["diagnostic_risk_level"] = dashboard_df["dashboard_risk_level"]
    dashboard_df["review_risk_level"] = dashboard_df["dashboard_risk_level"]
    dashboard_df["diagnostic_risk_score"] = dashboard_df["dashboard_risk_score_pct"].round(2)
    dashboard_df["risk_score"] = dashboard_df["dashboard_risk_score_pct"].round(2)
    dashboard_df = ensure_unified_review_output(dashboard_df)
    return dashboard_df


def predict_records(new_df: pd.DataFrame) -> tuple[pd.DataFrame, float | None]:
    new_df = clean_columns(new_df.copy())
    new_df = drop_prediction_leakage_columns(new_df)

    try:
        status_artifacts = get_status_artifacts_for_app()
    except ArtifactLoadError as exc:
        raise RuntimeError(f"Status artifacts could not be loaded: {exc}") from exc

    feature_metadata = status_artifacts["feature_metadata"]
    shared_feature_frame = build_batch_model_input_frame(new_df)
    X_status = align_to_training_schema(shared_feature_frame, feature_metadata)

    X_claim = None
    if claim_backend_ready:
        try:
            claim_feature_metadata = get_claim_artifacts_for_app()["feature_metadata"]
        except ArtifactLoadError as exc:
            raise RuntimeError(f"Diagnostic risk artifacts could not be loaded: {exc}") from exc
        X_claim = align_to_training_schema(shared_feature_frame, claim_feature_metadata)

    return _predict_from_feature_frames(new_df.copy(), X_status, X_claim)


def format_probability(value: float | int | None) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.4f}"


def format_warning_level(value: float | int | None) -> str:
    if pd.isna(value):
        return "Unavailable"
    score = float(value)
    score = score / 100.0 if score > 1.0 else score
    if score <= 0.30:
        return "Low"
    if score <= 0.60:
        return "Medium"
    return "High"


def format_score(value: float | int | None) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}"


def format_review_score(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    score = float(value)
    if score <= 1.0:
        score *= 100.0
    return f"{score:.{digits}f} / 100"


def format_score_points(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f} / 100"


def format_percent(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{digits}f}%"


def tone_from_claim_quality(badge: str) -> str:
    return {
        "Ready": "success",
        "Internal Use": "warning",
        "Diagnostic Only": "neutral",
        "Limited Data Support": "neutral",
    }.get(badge, "neutral")


def tone_from_risk(value: str) -> str:
    return {
        "Low": "success",
        "Medium": "warning",
        "High": "danger",
    }.get(value, "neutral")


def tone_from_review(value: str) -> str:
    return {
        "Agree": "success",
        "Review Needed": "danger",
        "Needs Attention": "danger",
        "Manual Review Recommended": "danger",
        "Recheck": "warning",
        "Needs Data": "neutral",
    }.get(value, "neutral")


def tone_from_health(value: str) -> str:
    return {
        "Healthy": "success",
        "Stable": "success",
        "Monitor": "warning",
        "Watchlist": "warning",
        "Critical": "danger",
        "High Risk": "danger",
        "Needs Review": "neutral",
    }.get(value, "neutral")


def tone_from_score(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 75:
        return "danger"
    if float(value) >= 45:
        return "warning"
    return "success"


def tone_from_rate(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 0.2:
        return "danger"
    if float(value) >= 0.1:
        return "warning"
    return "success"


def tone_from_data_quality(value: float | int | None) -> str:
    if pd.isna(value):
        return "neutral"
    if float(value) >= 80:
        return "success"
    if float(value) >= 60:
        return "warning"
    return "danger"


def tone_from_model_metrics(weighted_f1: float | int | None, roc_auc: float | int | None) -> str:
    if pd.isna(weighted_f1) or pd.isna(roc_auc):
        return "neutral"
    if min(float(weighted_f1), float(roc_auc)) >= 0.85:
        return "success"
    if min(float(weighted_f1), float(roc_auc)) >= 0.75:
        return "warning"
    return "danger"


def badge_html(text: str, tone: str) -> str:
    return f'<span class="badge badge--{tone}"><span class="badge__icon" aria-hidden="true"></span>{escape(text)}</span>'


BUSINESS_VALUE_LABELS = {
    "Diagnostic Only": "Limited Data Support",
    "Mismatch": "Manual Review Recommended",
    "Needs Attention": "Manual Review Recommended",
    "Moderate Upgrade": "Risk Increased",
    "Severe Upgrade": "Risk Increased",
    "Moderate Downgrade": "Risk Reduced",
    "Severe Downgrade": "Risk Reduced",
    "Critical": "High Risk",
    "Critical Warning": "High Risk",
    "Critical Review Queue": "High Risk Queue",
    "Healthy": "Stable",
    "Match": "Stable",
}


def business_label(value: object) -> str:
    text = str(value if value is not None else "Unknown").strip()
    if not text or text.lower() in MISSING_VALUE_TOKENS:
        return "Unknown"
    return BUSINESS_VALUE_LABELS.get(text, text)


def business_action_text(result_row: pd.Series) -> str:
    recommendation = final_review_recommendation(result_row)
    risk_level = str(result_row.get("review_risk_level", result_row.get("diagnostic_risk_level", "Unavailable"))).title()
    quality = data_quality_status(result_row)
    review_flag = str(result_row.get("review_flag", "")).title()

    if risk_level == "Low" and quality == "Good":
        return "Standard Review"
    if quality in {"Poor", "Partial", "Limited Data"}:
        return "Data Check Required"
    if recommendation == "Senior Officer Review Required" or risk_level == "High":
        return "Senior Review Required"
    if recommendation == "Manual Review Required" or review_flag in {"Review Needed", "Recheck"} or risk_level == "Medium":
        return "Manual Review Required"
    return "Standard Review"


def business_action_subtitle(action: str) -> str:
    return {
        "Senior Review Required": "Escalate this case for senior review before lower-priority cases.",
        "Manual Review Required": "Check guarantee exposure and supporting documents before approval or follow-up.",
        "Data Check Required": "Complete missing or unclear information before relying on the result.",
        "Standard Review": "Continue normal monitoring and standard approval checks.",
    }.get(action, "Review this case using normal business controls.")


def confidence_level_label(result_row: pd.Series) -> str:
    confidence = result_row.get("predicted_status_confidence")
    if pd.isna(confidence):
        return score_confidence_label(result_row)
    return confidence_value_label(confidence)


def confidence_value_label(confidence: object) -> str:
    if pd.isna(confidence):
        return "Unavailable"
    confidence_float = float(confidence)
    if confidence_float >= 0.75:
        return "High"
    if confidence_float >= 0.55:
        return "Medium"
    return "Low"


def _first_text_value(row: pd.Series, aliases: list[str], default: str = "Not recorded") -> str:
    for alias in aliases:
        if alias not in row.index:
            continue
        value = row.get(alias)
        if _is_missing_like(value):
            continue
        return str(value).strip()
    return default


def format_business_date(value: object) -> str:
    parsed = pd.to_datetime(value, errors="coerce", utc=True, format="mixed")
    if pd.isna(parsed):
        return "Awaiting reviewer update"
    return parsed.strftime("%d %b %Y, %H:%M UTC")


def risk_gauge_html(risk_level: str) -> str:
    normalized = str(risk_level).title()
    active_levels = {
        "Low": {"Low"},
        "Medium": {"Low", "Medium"},
        "High": {"Low", "Medium", "High"},
    }.get(normalized, set())
    segments = []
    for level in ["Low", "Medium", "High"]:
        active_class = " risk-gauge__segment--active" if level in active_levels else ""
        segments.append(
            f'<div class="risk-gauge__segment risk-gauge__segment--{level.lower()}{active_class}">'
            f"{escape(level)} Risk"
            "</div>"
        )
    return (
        '<div class="risk-gauge">'
        f'<div class="risk-gauge__track">{"".join(segments)}</div>'
        f'<div class="risk-gauge__caption">Current assessment: <strong>{escape(business_label(normalized))}</strong></div>'
        "</div>"
    )


def top_risk_drivers_html(result_row: pd.Series) -> str:
    reasons = [business_label(reason) for reason in build_main_reason_list(result_row)]
    items = "".join(f"<li>{escape(reason)}</li>" for reason in reasons[:4])
    return f'<ul class="risk-driver-list">{items}</ul>'


def review_status_label(result_row: pd.Series) -> str:
    status = _first_text_value(
        result_row,
        ["review_status", "workflow_status", "case_status"],
        default="",
    ).title()
    if status:
        return business_label(status)

    recommendation = final_review_recommendation(result_row)
    review_flag = business_label(str(result_row.get("review_flag", "")).title())
    if recommendation == "Senior Officer Review Required":
        return "Escalated"
    if review_flag in {"Review Needed", "Manual Review Recommended", "Recheck"}:
        return "Under Review"
    if recommendation == "Standard Review":
        return "Pending Review"
    return "Pending Review"


def tone_from_workflow_status(value: str) -> str:
    return {
        "Pending Review": "neutral",
        "Under Review": "warning",
        "Escalated": "danger",
        "Completed": "success",
    }.get(value, "neutral")


def operational_tile_html(label: str, value_html: str) -> str:
    return (
        '<div class="operation-tile">'
        f"<span>{escape(label)}</span>"
        f"<strong>{value_html}</strong>"
        "</div>"
    )


def operational_details_html(result_row: pd.Series) -> str:
    last_updated = format_business_date(
        _first_text_value(
            result_row,
            ["updatedAt.$date", "updated_at", "last_updated", "createdAt.$date", "created_at"],
            default="",
        )
    )
    reviewer = _first_text_value(
        result_row,
        ["reviewer", "reviewer_name", "approver_name", "approver", "approved_by", "created_by"],
        default="Pending Assignment",
    )
    review_status = review_status_label(result_row)
    activity_records = _first_text_value(
        result_row,
        ["audit_history", "audit_trail", "status_history"],
        default="",
    )
    data_completeness = data_quality_status(result_row)
    tiles = [
        operational_tile_html("Last Updated", escape(last_updated)),
        operational_tile_html("Assigned Reviewer", escape(reviewer)),
        operational_tile_html("Review Status", badge_html(review_status, tone_from_workflow_status(review_status))),
        operational_tile_html("Data Completeness", escape(data_completeness)),
    ]
    optional_activity_html = ""
    if activity_records:
        optional_activity_html = (
            '<div class="activity-records">'
            '<div class="activity-records__label">Activity Records</div>'
            f'<div class="activity-records__value">{escape(activity_records)}</div>'
            "</div>"
        )
    return f'<div class="operations-grid">{"".join(tiles)}</div>{optional_activity_html}'


def hero_guide_card_html(label: str, title: str, body: str) -> str:
    return (
        '<div class="hero-guide-card">'
        f'<div class="hero-guide-card__label">{escape(label)}</div>'
        f'<div class="hero-guide-card__title">{escape(title)}</div>'
        f'<div class="hero-guide-card__body">{escape(body)}</div>'
        '</div>'
    )


def landing_kpi_card_html(title: str, value: str, subtitle: str, tone: str = "neutral") -> str:
    return (
        f'<div class="landing-kpi landing-kpi--{tone}">'
        f'<span>{escape(title)}</span>'
        f'<strong>{escape(value)}</strong>'
        f'<small>{escape(subtitle)}</small>'
        "</div>"
    )


def render_page_header() -> None:
    hero_pills = "".join(
        [
            '<span class="hero-pill" title="View total cases, exposure, and risk summary">Portfolio Overview</span>',
            '<span class="hero-pill" title="Understand which cases need more attention">Review Risk Score</span>',
            '<span class="hero-pill" title="See suggested next steps">Officer Actions</span>',
            '<span class="hero-pill" title="Focus on cases that should be reviewed first">Priority Cases</span>',
        ]
    )
    guide_cards = "".join(
        [
            hero_guide_card_html(
                "01",
                "Identify priority cases",
                "Find guarantees that need officer review based on risk and exposure.",
            ),
            hero_guide_card_html(
                "02",
                "Understand review reasons",
                "See why a case is flagged, such as high exposure, missing data, or weak borrower information.",
            ),
            hero_guide_card_html(
                "03",
                "Take recommended action",
                "Guide officers with next steps such as monitor, verify data, or senior review.",
            ),
        ]
    )
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-layout">
                <div class="hero-main">
                    <div class="hero-eyebrow">Guarantee Portfolio Review</div>
                    <div class="hero-title">Review and prioritize guarantee cases before they become high-risk</div>
                    <div class="hero-subtitle">
                        Use portfolio risk, guarantee exposure, data quality, and recommended actions to help officers decide which cases need review first.
                    </div>
                    <div class="hero-pills">{hero_pills}</div>
                    <div class="hero-note">
                        This dashboard is a decision-support tool. It helps officers prioritize review work, but final approval decisions should still follow company policy.
                    </div>
                </div>
                <div class="hero-side">
                    <div class="hero-side__title">What this page helps you do</div>
                    <div class="hero-guide-grid">{guide_cards}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_card(title: str, value: str, subtitle: str, tone: str = "neutral") -> None:
    st.markdown(
        f"""
        <div class="summary-card summary-card--{tone}">
            <div class="summary-card__label">{escape(title)}</div>
            <div class="summary-card__value">{escape(value)}</div>
            <div class="summary-card__subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_panel_header(title: str, subtitle: str, kicker: str = "Workspace") -> None:
    st.markdown(
        f"""
        <div class="panel-header">
            <div class="panel-header__kicker">{escape(kicker)}</div>
            <div class="panel-header__title">{escape(title)}</div>
            <div class="panel-header__subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_helper(description: str) -> None:
    st.markdown(
        f'<div class="tab-helper">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body_html: str, tone: str = "neutral") -> None:
    st.markdown(
        f"""
        <div class="info-card info-card--{tone}">
            <div class="info-card__title">{escape(title)}</div>
            <div class="info-card__body">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def report_kpi_card_html(label: str, value: str, subtitle: str, icon: str, tone: str) -> str:
    return (
        f'<div class="report-kpi report-kpi--{tone}">'
        f'<div class="report-kpi__top"><span>{escape(icon)}</span><em>{escape(label)}</em></div>'
        f'<strong>{escape(value)}</strong>'
        f'<small>{escape(subtitle)}</small>'
        "</div>"
    )


def report_alert_card_html(title: str, message: str, icon: str = "⚠") -> str:
    return (
        '<div class="report-alert">'
        f'<span>{escape(icon)}</span>'
        f'<div><strong>{escape(title)}</strong><p>{escape(message)}</p></div>'
        "</div>"
    )


def report_chip_group_html(label: str, values: list[str], empty_text: str) -> str:
    chips = "".join(f"<span>{escape(value)}</span>" for value in values)
    content = chips or f"<em>{escape(empty_text)}</em>"
    return (
        '<div class="report-chip-group">'
        f"<strong>{escape(label)}</strong>"
        f"<div>{content}</div>"
        "</div>"
    )


def overview_kpi_card_html(label: str, value: str, context: str, icon: str, tone: str) -> str:
    return (
        f'<div class="overview-kpi overview-kpi--{tone}">'
        f'<div class="overview-kpi__top"><span>{escape(icon)}</span><em>{escape(label)}</em></div>'
        f'<strong>{escape(value)}</strong>'
        f'<small>{escape(context)}</small>'
        "</div>"
    )


def render_dashboard_header_card(
    df: pd.DataFrame,
    source_path: Path | None = None,
    *,
    top_queue_limit: int | None = None,
) -> None:
    source_path = source_path or DATA_RAW
    source_name = source_path.name if source_path.exists() else "No prepared source loaded"
    top_queue_label = f"Top Queue: {top_queue_limit}" if top_queue_limit is not None else "Top Queue"
    st.markdown(
        f"""
        <div class="dashboard-header-card">
            <div class="dashboard-header-card__main">
                <div class="dashboard-header-card__eyebrow">Portfolio Dashboard</div>
                <div class="dashboard-header-card__title">Guarantee Portfolio Review</div>
                <div class="dashboard-header-card__subtitle">
                    Monitor guarantee exposure, identify higher-risk cases, and prioritize officer review.
                </div>
                <div class="dashboard-header-card__pills">
                    <span class="is-active">Portfolio Dashboard</span>
                    <span>Risk Scoring</span>
                    <span>Recommended Actions</span>
                    <span class="is-neutral">{escape(top_queue_label)}</span>
                </div>
            </div>
            <div class="dashboard-header-card__meta">
                <div><span>Data Source</span><strong>{escape(source_name)}</strong></div>
                <div><span>Chart Engine</span><strong>Plotly</strong></div>
                <div><span>Business Use</span><strong>Monitor &amp; Prioritize</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_loading_card(
    title: str = "Preparing guarantee review data",
    subtitle: str = "Loading portfolio records, review scores, and dashboard summaries. This may take a few seconds for large files.",
) -> None:
    st.markdown(
        f"""
        <div class="loading-card">
            <div class="loading-card__spinner"></div>
            <div>
                <div class="loading-card__title">{escape(title)}</div>
                <div class="loading-card__subtitle">{escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_card(
    title: str = "Start Guarantee Review",
    subtitle: str = "Choose a prepared dataset or upload a CSV file to begin portfolio review.",
) -> None:
    st.markdown(
        f"""
        <div class="welcome-card">
            <div class="welcome-card__eyebrow">Portfolio workspace</div>
            <div class="welcome-card__title">{escape(title)}</div>
            <div class="welcome-card__subtitle">{escape(subtitle)}</div>
            <div class="welcome-card__actions">
                <span>Select prepared dataset</span>
                <span>Upload CSV</span>
                <span>View sample template</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def portfolio_risk_level_label(average_score: float | int | None) -> str:
    if pd.isna(average_score):
        return "Unavailable"
    score = float(average_score)
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def render_batch_review_kpis(summary_values: pd.Series) -> None:
    total_cases = int(summary_values["Total Applications"])
    urgent_cases = int(summary_values["High Priority Cases"])
    standard_cases = int(summary_values["Medium Priority Cases"])
    routine_cases = int(summary_values["Low Priority Cases"])
    average_score = summary_values["Average Review Risk Score"]
    portfolio_risk = portfolio_risk_level_label(average_score)
    portfolio_risk_tone = {
        "Low": "success",
        "Medium": "warning",
        "High": "danger",
    }.get(portfolio_risk, "neutral")

    cards = [
        (
            "Total Cases Uploaded",
            f"{total_cases:,}",
            "Applications included in this batch",
            "⇧",
            "neutral",
        ),
        (
            "Urgent Review Cases",
            f"{urgent_cases:,}",
            "High-risk cases needing senior review",
            "!",
            "danger" if urgent_cases > 0 else "success",
        ),
        (
            "Standard Review Cases",
            f"{standard_cases:,}",
            "Medium-risk cases needing normal review",
            "◷",
            "warning",
        ),
        (
            "Routine Review Cases",
            f"{routine_cases:,}",
            "Low-risk cases with no major concern",
            "✓",
            "success",
        ),
        (
            "Portfolio Risk Level",
            portfolio_risk,
            f"Average risk score: {format_review_score(average_score, digits=1)}",
            "◔",
            portfolio_risk_tone,
        ),
        (
            "Guaranteed Amount at Risk",
            format_currency(summary_values["Total Guarantee Exposure"]),
            "Total guarantee exposure in this batch",
            "$",
            "neutral",
        ),
    ]
    st.markdown(
        '<div class="overview-kpi-grid batch-review-kpi-grid">'
        + "".join(overview_kpi_card_html(*card) for card in cards)
        + "</div>",
        unsafe_allow_html=True,
    )


def overview_guidance_card_html(badge: str, title: str, items: list[str], tone: str = "neutral") -> str:
    list_html = "".join(f"<li>{item}</li>" for item in items)
    return (
        f'<div class="overview-guidance overview-guidance--{tone}">'
        f'<div class="overview-guidance__badge">{escape(badge)}</div>'
        f'<div class="overview-guidance__title">{escape(title)}</div>'
        f'<ul>{list_html}</ul>'
        "</div>"
    )


def data_tile_html(label: str, value: str) -> str:
    return (
        '<div class="data-tile">'
        f"<span>{escape(label)}</span>"
        f"<strong>{escape(value)}</strong>"
        "</div>"
    )


def result_grid_html(tiles: list[str]) -> str:
    return f'<div class="result-grid">{"".join(tiles)}</div>'


def result_section_html(kicker: str, title: str, body: str, content_html: str, *, featured: bool = False) -> str:
    section_class = "result-section result-section--featured" if featured else "result-section"
    return (
        f'<div class="{section_class}">'
        f'<div class="result-section__kicker">{escape(kicker)}</div>'
        f'<div class="result-section__title">{escape(title)}</div>'
        f'<div class="result-section__body">{escape(body)}</div>'
        f"{content_html}"
        "</div>"
    )


def action_note_html(label: str, value: str) -> str:
    return (
        '<div class="action-note">'
        f'<div class="action-note__label">{escape(label)}</div>'
        f'<div class="action-note__value">{escape(value)}</div>'
        "</div>"
    )


def business_review_kpi_card_html(label: str, value: str) -> str:
    return (
        '<div class="business-review__kpi-card">'
        f'<span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong>'
        "</div>"
    )


def business_review_detail_block_html(title: str, content_html: str) -> str:
    return (
        '<div class="business-review__detail-block">'
        f'<div class="business-review__title">{escape(title)}</div>'
        f"{content_html}"
        "</div>"
    )


def business_review_detail_column_html(title: str, blocks: list[str]) -> str:
    return (
        '<div class="business-review__detail-column">'
        f'<div class="business-review__column-title">{escape(title)}</div>'
        + "".join(blocks)
        + "</div>"
    )


def diagnostic_note_html(title: str, body: str) -> str:
    return (
        '<div class="diagnostic-note">'
        f'<div class="diagnostic-note__title">{escape(title)}</div>'
        f'<div class="diagnostic-note__body">{escape(body)}</div>'
        "</div>"
    )


def _row_has_value(row: pd.Series, aliases: list[str]) -> bool:
    missing_tokens = {"", "unknown", "unavailable", "not available", "nan", "none", "n/a", "na", "-"}
    for alias in aliases:
        if alias not in row.index:
            continue
        value = row.get(alias)
        if pd.isna(value):
            continue
        if str(value).strip().lower() in missing_tokens:
            continue
        return True
    return False


def _row_has_any_column(row: pd.Series, aliases: list[str]) -> bool:
    return any(alias in row.index for alias in aliases)


def _first_numeric_value(row: pd.Series, aliases: list[str]) -> float:
    for alias in aliases:
        if alias not in row.index:
            continue
        value = pd.to_numeric(pd.Series([row.get(alias)]), errors="coerce").iloc[0]
        if pd.notna(value):
            return float(value)
    return float("nan")


def split_risk_factor_text(value: object) -> list[str]:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "no elevated rule-based factors identified"}:
        return []
    return [item.strip() for item in text.split(";") if item.strip()]


def build_main_reason_list(result_row: pd.Series) -> list[str]:
    factors = split_risk_factor_text(result_row.get("risk_factors", result_row.get("dashboard_risk_factors")))
    if factors:
        return factors[:4]

    score = _first_numeric_value(result_row, ["review_risk_score", "risk_score", "diagnostic_risk_score"])
    if np.isfinite(score) and score > 1.0:
        score = score / 100.0
    if np.isfinite(score) and score >= 0.70:
        return ["High review-risk score based on available application data"]
    if np.isfinite(score) and score >= 0.40:
        return ["Medium review-risk score based on available application data"]
    return ["No elevated rule-based factors identified"]


def build_recommended_actions(result_row: pd.Series) -> list[str]:
    level = str(result_row.get("review_risk_level", result_row.get("diagnostic_risk_level", ""))).strip().title()
    factors = " ".join(build_main_reason_list(result_row)).lower()
    actions: list[str] = []

    if level == "High":
        actions.append("Senior officer review required")
    elif level == "Medium":
        actions.append("Review guaranteed borrower profile and guarantee conditions")
    else:
        actions.append("Continue normal approval checks")

    if "guarantee" in factors or "collateral" in factors:
        actions.append("Verify collateral and guarantee coverage")
    if "borrower score" in factors:
        actions.append("Confirm borrower score and supporting documents")
    if "interest rate" in factors or "tenure" in factors:
        actions.append("Review pricing, tenor, and repayment capacity")
    if not _row_has_value(result_row, ["days_past_due", "missed_payment_count", "overdue_amount", "repayment_ratio"]):
        actions.append("Request repayment history if available")

    return list(dict.fromkeys(actions))[:4]


def build_data_quality_checks(result_row: pd.Series) -> list[tuple[str, bool]]:
    check_definitions = [
        ("Missing borrower score?", ["borrower_score", "first_borrower_score", "avg_borrower_score"]),
        ("Missing repayment history?", ["days_past_due", "missed_payment_count", "overdue_amount", "repayment_ratio"]),
        ("Missing collateral or guarantee value?", ["collateral_value", "security_value", "guarantee_amount", "guaranteeRequestInformation.totalGuaranteeAmount"]),
    ]
    checks: list[tuple[str, bool]] = []
    for label, aliases in check_definitions:
        if _row_has_any_column(result_row, aliases):
            checks.append((label, not _row_has_value(result_row, aliases)))
    return checks


def score_confidence_label(result_row: pd.Series) -> str:
    checks = build_data_quality_checks(result_row)
    missing_count = sum(1 for _, is_missing in checks if is_missing)
    badge = str(result_row.get("claim_model_badge", claim_quality_badge_from_metrics(claim_metrics))).strip()
    if badge == "Diagnostic Only" or missing_count >= 2:
        return "Low"
    if missing_count == 1:
        return "Medium"
    return "High"


def data_quality_status(result_row: pd.Series) -> str:
    checks = build_data_quality_checks(result_row)
    missing_count = sum(1 for _, is_missing in checks if is_missing)
    if not checks:
        return "Limited Data"
    if missing_count >= 2:
        return "Poor"
    if missing_count == 1:
        return "Partial"
    return "Good"


def business_data_quality_status(result_row: pd.Series) -> str:
    """Translate internal quality checks into officer-friendly wording."""
    checks = build_business_missing_information(result_row)
    if not checks:
        return "Good"
    if len(checks) >= 3:
        return "Needs Review"
    return "Missing Some Data"


def build_business_missing_information(result_row: pd.Series) -> list[str]:
    missing_fields: list[tuple[str, list[str]]] = [
        ("Collateral", ["collateral_value", "security_value"]),
        ("Repayment History", ["days_past_due", "missed_payment_count", "overdue_amount", "repayment_ratio"]),
        ("Borrower Score", ["borrower_score", "first_borrower_score", "avg_borrower_score", "max_borrower_score"]),
        ("Sector", ["business_sector", "business.businessSector", "sector"]),
        ("Loan Amount", ["loan_amount", "loanAmount", "related_loan_amount"]),
        ("Guarantee Amount", ["guarantee_amount", "guaranteeRequestInformation.totalGuaranteeAmount", "guaranteeAmount"]),
    ]
    return [label for label, aliases in missing_fields if not _row_has_value(result_row, aliases)]


def final_review_recommendation(result_row: pd.Series) -> str:
    priority = format_review_priority(result_row.get("review_priority", result_row.get("review_risk_score", np.nan)))
    confidence = score_confidence_label(result_row)
    quality = data_quality_status(result_row)

    if quality == "Poor":
        return "Data Correction Required"
    if priority == "High Review Priority":
        return "Senior Officer Review Required"
    if priority == "Medium Review Priority" or confidence == "Low":
        return "Manual Review Required"
    return "Standard Review"


def score_badge_for_review(result_row: pd.Series) -> str:
    priority = format_review_priority(result_row.get("review_priority", result_row.get("review_risk_score", np.nan)))
    if priority == "High Review Priority":
        return "Senior Review Required"
    if priority == "Medium Review Priority":
        return "Manual Review Required"
    return "Normal Review"


def manual_review_required_label(result_row: pd.Series) -> str:
    recommendation = final_review_recommendation(result_row)
    priority = format_review_priority(result_row.get("review_priority", result_row.get("review_risk_score", np.nan)))
    if recommendation in {"Senior Officer Review Required", "Manual Review Required", "Data Correction Required"}:
        return "Yes"
    if priority in {"High Review Priority", "Medium Review Priority"}:
        return "Yes"
    return "No"


def build_recommendation_reasons(result_row: pd.Series) -> list[str]:
    reasons: list[str] = []
    level = str(result_row.get("review_risk_level", result_row.get("diagnostic_risk_level", "Unavailable"))).title()
    confidence = score_confidence_label(result_row)
    quality = data_quality_status(result_row)
    signal = _first_numeric_value(result_row, ["model_support_signal", "diagnostic_claimed_probability", "claimed_probability"])
    loan_amount = _first_numeric_value(result_row, ["loan_amount", "loanAmount", "dashboard_loan_amount"])
    duration_days = _first_numeric_value(result_row, ["loan_duration_days", "effective_to_maturity_days"])

    if level in {"Low", "Medium", "High"}:
        reasons.append(f"Review risk level is {level.lower()}")
    if np.isfinite(signal):
        reasons.append(f"Risk alert level is {format_warning_level(signal).lower()} and should be considered with business indicators")
    elif _row_has_any_column(result_row, ["model_support_signal", "diagnostic_claimed_probability", "claimed_probability"]):
        reasons.append("Risk alert level is unavailable")
    if confidence == "Low":
        reasons.append("Data reliability is low")
    if quality in {"Poor", "Partial", "Limited Data"}:
        reasons.append("Important data fields are missing or limited")
    if np.isfinite(loan_amount) and loan_amount >= 200_000:
        reasons.append("Guarantee exposure is high")
    if np.isfinite(duration_days) and duration_days >= 1095:
        reasons.append("Guarantee duration is long")
    for label, is_missing in build_data_quality_checks(result_row):
        if is_missing:
            reasons.append(label.replace("?", "").replace("Missing ", "Missing ").lower().capitalize())

    return list(dict.fromkeys(reasons))[:5] or ["Standard review checks apply based on available data"]


def build_next_actions(result_row: pd.Series) -> list[str]:
    recommendation = final_review_recommendation(result_row)
    actions: list[str] = []

    if recommendation == "Standard Review":
        actions.append("Normal monitoring")
    if data_quality_status(result_row) in {"Poor", "Partial", "Limited Data"}:
        actions.append("Request missing information from PFI")
    if _row_has_any_column(result_row, ["guarantee_amount", "guaranteeRequestInformation.totalGuaranteeAmount", "loan_amount", "loanAmount"]):
        actions.append("Review guarantee exposure and coverage amount")
    if _row_has_any_column(result_row, ["createdAt.$date", "maturityDate.$date", "expiryDate.$date", "loan_duration_days", "effective_to_maturity_days"]):
        actions.append("Check guarantee lifecycle dates")
    if recommendation == "Manual Review Required":
        actions.append("Check borrower and guarantee details")
        actions.append("Monitor exposure")
    if recommendation == "Senior Officer Review Required":
        actions.append("Senior officer review required")
        actions.append("Verify collateral or guarantee coverage")
        actions.append("Review repayment or performance indicators")
        actions.append("Prioritize this case before lower-risk cases")
    if recommendation == "Data Correction Required":
        actions.append("Manual review recommended before approval")

    return list(dict.fromkeys(actions))[:5]


def business_risk_reason_text(reason: object) -> str:
    text = str(reason or "").strip()
    normalized = text.lower()
    translations = [
        ("high loan-to-guarantee ratio", "Guarantee exposure is high compared with the loan amount"),
        ("low guaranteed borrower score", "Borrower strength needs closer review"),
        ("low borrower score", "Borrower strength needs closer review"),
        ("high interest rate", "Pricing may indicate higher repayment pressure"),
        ("long guarantee tenure", "Longer guarantee period increases monitoring needs"),
        ("large guarantee amount", "Guarantee exposure is large and may require approval review"),
        ("limited staff count", "Small staff size may increase business operating risk"),
        ("high-risk industry increases guarantee risk", "Industry risk may increase the chance of guarantee loss"),
        ("partner bank performance increases guarantee risk", "Partner bank performance may increase guarantee risk"),
        ("delinquency indicators suggest early claim warning", "Repayment warning signs are present"),
        ("high review-risk score", "The overall review risk score is high"),
        ("medium review-risk score", "The overall review risk score is medium"),
        ("no elevated rule-based factors identified", "No major rule-based warning factors were found"),
    ]
    for pattern, replacement in translations:
        if pattern in normalized:
            return replacement
    return text or "No major rule-based warning factors were found"


def business_recommendation_reason_text(reason: object) -> str:
    text = str(reason or "").strip()
    normalized = text.lower()
    if "review risk level is high" in normalized:
        return "This case has high risk and should be reviewed by a senior officer."
    if "review risk level is medium" in normalized:
        return "This case has medium risk and should be checked manually."
    if "review risk level is low" in normalized:
        return "This case has low risk based on the available data."
    if "risk alert level is unavailable" in normalized:
        return "No additional risk alert was available from the dataset."
    if "risk alert level" in normalized:
        return "The risk alert should be considered together with business indicators."
    if "data reliability is low" in normalized or "important data fields" in normalized:
        return "Some important information is missing, so the result needs manual checking."
    if "guarantee exposure is high" in normalized:
        return "Guarantee exposure is high, so the company may face higher loss if the case becomes claimed."
    if "guarantee duration is long" in normalized:
        return "The guarantee runs for a long period and may need closer monitoring."
    if "missing repayment history" in normalized:
        return "Repayment history is missing, so reviewer judgment is important."
    if "missing borrower score" in normalized:
        return "Borrower score is missing and should be confirmed."
    if "missing collateral" in normalized:
        return "Collateral or guarantee value is missing and should be confirmed."
    return text or "Review the file using available business data."


def business_next_action_text(action: object) -> str:
    text = str(action or "").strip()
    normalized = text.lower()
    if "normal monitoring" in normalized or "continue normal" in normalized:
        return "Continue normal monitoring"
    if "missing information" in normalized:
        return "Request missing information from PFI"
    if "guarantee exposure" in normalized or "coverage" in normalized:
        return "Review guarantee exposure and coverage amount"
    if "lifecycle" in normalized or "date" in normalized:
        return "Check guarantee lifecycle dates"
    if "borrower" in normalized or "guarantee details" in normalized:
        return "Check borrower and guarantee details"
    if "supporting document" in normalized:
        return "Confirm supporting documents"
    if "monitor exposure" in normalized:
        return "Monitor exposure"
    if "senior officer" in normalized:
        return "Escalate to senior reviewer"
    if "collateral" in normalized:
        return "Verify collateral or guarantee coverage"
    if "repayment" in normalized or "performance" in normalized:
        return "Review repayment or performance indicators"
    if "prioritize" in normalized:
        return "Prioritize this case before lower-risk cases"
    if "manual review" in normalized:
        return "Confirm supporting documents"
    return text or "Review supporting documents"


def business_data_check_label(label: object) -> str:
    text = str(label or "").strip().rstrip("?")
    return text or "Missing information"


def data_support_label(result_row: pd.Series, model_badge: str) -> str:
    quality = data_quality_status(result_row)
    if model_badge == "Ready":
        return f"Data Support: {quality}"
    if model_badge in {"Internal Use", "Internal Review Only", "Limited Data Support"}:
        return "Data Support: Internal Review Only"
    if model_badge == "Diagnostic Only":
        return "Data Support: Limited"
    return f"Data Support: {quality}"


def review_score_urgency_text(risk_level: str, score_text: str) -> str:
    normalized = str(risk_level).strip().title()
    if normalized == "High":
        return "High review risk - review this case before lower-priority cases."
    if normalized == "Medium":
        return "Medium review risk - check before low-priority cases."
    if normalized == "Low":
        return "Low review risk - continue normal monitoring."
    return f"Review risk score is {score_text}."


def score_explanation_text(risk_level: str, score_text: str) -> str:
    normalized = str(risk_level).strip().title()
    if normalized == "High":
        return f"This case has a high review risk score of {score_text}. It should be reviewed before lower-priority cases."
    if normalized == "Medium":
        return f"This case has a medium review risk score of {score_text}. It is not urgent, but it should be checked before lower-priority cases."
    if normalized == "Low":
        return f"This case has a low review risk score of {score_text}. Continue normal monitoring and standard checks."
    return f"This case has a review risk score of {score_text}. Use it to support manual review."


def add_safe_review_support_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "model_support_signal" not in result.columns:
        result["model_support_signal"] = pd.to_numeric(
            get_first_available_series(result, ["diagnostic_claimed_probability", "claimed_probability"], default=np.nan),
            errors="coerce",
        )

    rows = [row for _, row in result.iterrows()]
    result["data_quality_status"] = [data_quality_status(row) for row in rows]
    result["final_review_recommendation"] = [final_review_recommendation(row) for row in rows]
    result["score_badge"] = [score_badge_for_review(row) for row in rows]
    result["recommendation_reasons"] = ["; ".join(build_recommendation_reasons(row)) for row in rows]
    result["recommended_next_actions"] = ["; ".join(build_next_actions(row)) for row in rows]
    return result


def render_business_review_summary(result_row: pd.Series) -> None:
    risk_level = str(result_row.get("review_risk_level", result_row.get("diagnostic_risk_level", "Unavailable"))).title()
    risk_score = _first_numeric_value(result_row, ["review_risk_score", "risk_score", "diagnostic_risk_score"])
    score_text = format_review_score(risk_score)

    confidence = score_confidence_label(result_row)
    final_recommendation = business_action_text(result_row)
    action_subtitle = business_action_subtitle(final_recommendation)
    score_urgency = review_score_urgency_text(risk_level, score_text)
    priority_text = business_label(str(result_row.get("review_priority", f"{risk_level} Review Priority")))
    score_explanation = score_explanation_text(risk_level, score_text)
    reasons_html = "".join(f"<li>{escape(business_risk_reason_text(reason))}</li>" for reason in build_main_reason_list(result_row))
    recommendation_reasons_html = "".join(
        f"<li>{escape(business_recommendation_reason_text(reason))}</li>"
        for reason in build_recommendation_reasons(result_row)
    )
    actions_html = "".join(f"<li>{escape(business_next_action_text(action))}</li>" for action in build_next_actions(result_row))
    quality_html = "".join(
        f"<li><span>{escape(business_data_check_label(label))}</span><strong>{'Yes' if is_missing else 'No'}</strong></li>"
        for label, is_missing in build_data_quality_checks(result_row)
    ) or "<li><span>Available data checks</span><strong>Limited</strong></li>"
    reliability = business_label(result_row.get("claim_model_badge", claim_quality_badge_from_metrics(claim_metrics)))
    data_support = data_support_label(result_row, reliability)
    data_completeness = data_quality_status(result_row)
    kpi_cards = [
        business_review_kpi_card_html("Risk Category", business_label(risk_level)),
        business_review_kpi_card_html("Review Priority", priority_text),
        business_review_kpi_card_html("Score Reliability", confidence),
        business_review_kpi_card_html("Data Completeness", data_completeness),
    ]
    risk_factor_column = business_review_detail_column_html(
        "Risk Factors",
        [
            business_review_detail_block_html("Why this case was flagged", f"<ol>{reasons_html}</ol>"),
            business_review_detail_block_html(
                "Data Support",
                f'<div class="business-review__reliability">{escape(data_support)}</div>'
                f'<ul class="business-review__checks">{quality_html}</ul>',
            ),
        ],
    )
    review_guidance_column = business_review_detail_column_html(
        "Review Guidance",
        [
            business_review_detail_block_html("Business meaning", f"<ul>{recommendation_reasons_html}</ul>"),
            business_review_detail_block_html("Next steps for reviewer", f"<ul>{actions_html}</ul>"),
        ],
    )

    st.markdown(
        f"""
        <div class="business-review business-review--{tone_from_risk(risk_level)}">
            <div class="business-review__header">
                <div class="business-review__hero-copy">
                    <div class="business-review__eyebrow">Recommended Business Action</div>
                    <div class="business-review__priority">{escape(final_recommendation)}</div>
                    <div class="business-review__subtitle">{escape(action_subtitle)}</div>
                </div>
                <div class="business-review__score">
                    <span>Review Risk Score</span>
                    <strong>{escape(score_text)}</strong>
                    <em>{escape(score_urgency)}</em>
                </div>
            </div>
            <div class="business-review__indicator-grid">{"".join(kpi_cards)}</div>
            <div class="context-note context-note--muted">
                <strong>Score explanation</strong>
                <span>{escape(score_explanation)}</span>
            </div>
            <div class="business-review__grid">
                {risk_factor_column}
                {review_guidance_column}
            </div>
            <div class="business-review__disclaimer">
                This result is an AI-assisted review prioritization signal. It supports human review and should not be used as an automatic approval or rejection decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def context_metric_tile_html(label: str, value: str, tone: str = "neutral") -> str:
    return (
        f'<div class="context-tile context-tile--{tone}">'
        f'<span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong>'
        "</div>"
    )


def context_row_html(label: str, value: str, tone: str = "neutral") -> str:
    return (
        '<div class="context-row">'
        f'<span>{escape(label)}</span>'
        f'{badge_html(str(value), tone)}'
        "</div>"
    )


def render_single_review_context(result_row: pd.Series) -> None:
    status_text = str(result_row.get("predicted_status", "N/A")).title()
    status_confidence = format_probability(result_row.get("predicted_status_confidence"))
    risk_level = str(result_row.get("review_risk_level", result_row.get("diagnostic_risk_level", "Unavailable"))).title()
    review_flag = business_label(str(result_row.get("review_flag", "Needs Data")).title())
    review_score = (
        format_review_score(result_row.get("review_risk_score"), digits=1)
        if pd.notna(result_row.get("review_risk_score", np.nan))
        else "Unavailable"
    )
    warning_level = format_warning_level(
        result_row.get("model_support_signal", result_row.get("diagnostic_claimed_probability", result_row.get("claimed_probability")))
    )
    health = business_label(result_row.get("loan_health", "N/A"))
    alignment = business_label(result_row.get("bank_ai_match", "N/A"))
    alignment_detail = business_label(result_row.get("mismatch_severity", "Needs Data"))
    model_reliability = business_label(result_row.get("claim_model_badge", "Diagnostic Only"))
    model_confidence = business_label(result_row.get("model_confidence_status", "Unavailable"))
    model_note = str(
        result_row.get(
            "claim_model_message",
            REVIEW_RISK_DISCLAIMER,
        )
    )
    model_note = model_note.replace("AI-assisted", "Business-assisted").replace("Diagnostic Only", "Limited Data Support")
    data_completeness = data_quality_status(result_row)
    confidence_level = confidence_level_label(result_row)
    action_text = business_action_text(result_row)
    data_support = data_support_label(result_row, model_reliability)

    tiles = [
        context_metric_tile_html("Guarantee Decision", status_text, tone_from_health("Stable" if status_text == "Approved" else "Monitor")),
        context_metric_tile_html("Decision Confidence", status_confidence),
        context_metric_tile_html("Review Priority", str(result_row.get("review_priority", risk_level)), tone_from_risk(risk_level)),
        context_metric_tile_html("Review Recommendation", review_flag, tone_from_review(review_flag)),
        context_metric_tile_html("Overall Risk Score", review_score, tone_from_risk(risk_level)),
        context_metric_tile_html("Risk Alert Level", warning_level, tone_from_risk(warning_level)),
    ]
    rows = [
        context_row_html("Risk Category", business_label(risk_level), tone_from_risk(risk_level)),
        context_row_html("Risk Consistency", alignment, "danger" if alignment == "Needs Attention" else "success" if alignment == "Stable" else "neutral"),
        context_row_html("Risk Adjustment", alignment_detail, tone_from_review("Review Needed" if "Increased" in alignment_detail else "Recheck" if "Reduced" in alignment_detail else "Agree")),
        context_row_html("Data Support", data_support.replace("Data Support: ", ""), tone_from_claim_quality(model_reliability)),
        context_row_html("Score Reliability", confidence_level, tone_from_claim_quality("Ready" if confidence_level == "High" else "Internal Use" if confidence_level == "Medium" else "Limited Data Support")),
        context_row_html("Data Completeness", data_completeness, tone_from_data_quality({"Good": 90, "Partial": 65, "Limited Data": 50, "Poor": 35}.get(data_completeness, 50))),
    ]

    st.markdown(
        f"""
        <div class="single-context">
            <div class="single-context__left">
                <div class="single-context__eyebrow">Guarantee Risk Signals</div>
                <div class="single-context__decision">
                    <span>Recommended Business Action</span>
                    <strong>{escape(action_text)}</strong>
                </div>
                <div class="context-tile-grid">{''.join(tiles)}</div>
            </div>
            <div class="single-context__right">
                <div class="single-context__eyebrow">Portfolio Review Context</div>
                <div class="context-row-stack">{''.join(rows)}</div>
                <div class="context-note">
                    <strong>Review note</strong>
                    <span>{escape(model_note)}</span>
                </div>
                <div class="context-note context-note--muted">
                    <strong>Review guidance</strong>
                    <span>{escape(REVIEW_RISK_DISCLAIMER)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result_card(result_row: pd.Series, claim_threshold: float | None) -> None:
    status_text = normalize_status_series(
        pd.Series([result_row.get("predicted_status", "Unknown")])
    ).iloc[0]
    risk_text = normalize_risk_series(
        pd.Series([result_row.get("diagnostic_risk_level", result_row.get("claim_risk_label", "Unavailable"))])
    ).iloc[0]
    health_text = normalize_health_series(
        pd.Series([result_row.get("loan_health", "Needs Review")])
    ).iloc[0]
    review_text = normalize_text_series(
        pd.Series([result_row.get("review_flag", "Needs Data")]),
        casing="title",
    ).iloc[0]
    review_text = business_label(review_text)
    match_text = normalize_text_series(
        pd.Series([result_row.get("bank_ai_match", "Unknown")]),
        casing="title",
    ).iloc[0]
    match_text = business_label(match_text)
    mismatch_text = normalize_text_series(
        pd.Series([result_row.get("mismatch_severity", "Needs Data")]),
        casing="title",
    ).iloc[0]
    mismatch_text = business_label(mismatch_text)
    priority_text = business_label(str(result_row.get("review_priority", f"{risk_text} Review Priority")))
    model_signal_value = result_row.get(
        "model_support_signal",
        result_row.get("diagnostic_claimed_probability", result_row.get("claimed_probability")),
    )
    guarantee_risk_level_text = business_label(str(result_row.get("guarantee_risk_level", f"{risk_text} Risk")))
    guarantee_recommendation_text = business_action_text(result_row)
    claim_probability_text = format_percent(result_row.get("claim_probability", model_signal_value), digits=1)
    exposure_score_text = format_currency(result_row.get("exposure_score", result_row.get("expected_claim_exposure", np.nan)))
    confidence_level_text = confidence_level_label(result_row)

    badges = "".join(
        [
            badge_html(f"Risk Category: {business_label(risk_text)}", tone_from_risk(risk_text)),
            badge_html(review_text, tone_from_review(review_text)),
        ]
    )
    executive_kpis = result_grid_html(
        [
            data_tile_html("Guarantee Decision", status_text),
            data_tile_html("Risk Level", guarantee_risk_level_text),
            data_tile_html("Review Priority", priority_text),
            data_tile_html("Score Reliability", confidence_level_text),
            data_tile_html("Recommended Action", guarantee_recommendation_text),
            data_tile_html("Data Completeness", data_quality_status(result_row)),
        ]
    )
    risk_summary_html = (
        risk_gauge_html(risk_text)
        + result_grid_html(
            [
                data_tile_html("Risk Exposure", claim_probability_text),
                data_tile_html("Risk Change", mismatch_text),
                data_tile_html("Review Consistency", match_text),
                data_tile_html("Portfolio Exposure", exposure_score_text),
            ]
        )
    )
    top_drivers_html = top_risk_drivers_html(result_row)
    business_note_html = (
        action_note_html("Business meaning", business_label(str(result_row.get("recommendation_reasons", "Review the file using available data and business rules."))))
        + action_note_html("Next steps for reviewer", str(result_row.get("recommended_next_actions", "Continue standard review.")))
    )

    render_business_review_summary(result_row)

    secondary_status_html = result_grid_html(
        [
            data_tile_html("Supporting Status Prediction", status_text),
            data_tile_html("Secondary Status Confidence", confidence_level_text),
        ]
    )
    st.markdown(
        (
            '<div class="result-panel result-panel--neutral">'
            '<div class="result-panel__eyebrow">Secondary Status Signal</div>'
            '<div class="result-panel__helper">'
            'This status signal is secondary. The main system output is the 24-month review risk score and review priority.'
            '</div>'
            f'{secondary_status_html}'
            f'{result_section_html("Historical Status Signal", status_text, "This supporting view should not control the main recommendation.", operational_details_html(result_row))}'
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    if claim_threshold is not None:
        st.caption(
            "Guarantee priority guide: High scores receive earlier review attention; medium scores receive added verification. "
            + REVIEW_RISK_DISCLAIMER
        )


def apply_chart_style(fig):
    fig.update_layout(
        paper_bgcolor="#121821",
        plot_bgcolor="#121821",
        font=dict(color="#dbe7f2", family="IBM Plex Sans, Segoe UI, sans-serif"),
        title=dict(x=0.03, xanchor="left", font=dict(size=17, color="#f8fbfe")),
        legend_title_text="",
        margin=dict(l=18, r=18, t=78, b=18),
        bargap=0.30,
    )
    try:
        fig.update_layout(barcornerradius=10)
    except Exception:
        pass
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(120, 146, 170, 0.18)",
        tickfont=dict(size=12, color="#d7e3ec"),
        title_font=dict(size=12, color="#9eb0bd"),
    )
    fig.update_yaxes(
        gridcolor="rgba(120, 146, 170, 0.14)",
        zeroline=False,
        tickfont=dict(size=12, color="#d7e3ec"),
        title_font=dict(size=12, color="#9eb0bd"),
    )
    return fig


def show_plotly_fallback_notice() -> None:
    st.caption("Interactive charts are unavailable because Plotly is not installed in the current Streamlit environment.")


def render_bar_chart(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    color: str,
    color_discrete_map: dict[str, str],
    title: str,
    labels: dict[str, str],
    subtitle: str | None = None,
    show_share_labels: bool = False,
    value_digits: int = 0,
) -> None:
    if px is not None:
        plot_df = data.copy()
        plot_df[y] = pd.to_numeric(plot_df[y], errors="coerce").fillna(0)
        total_value = float(plot_df[y].sum())
        if "share" not in plot_df.columns:
            plot_df["share"] = (
                plot_df[y] / total_value
                if total_value > 0
                else pd.Series(0.0, index=plot_df.index)
            )

        def _format_value(value: float) -> str:
            if value_digits == 0:
                return f"{int(round(value)):,}"
            return f"{float(value):,.{value_digits}f}"

        plot_df["label_text"] = plot_df.apply(
            lambda row: (
                f"{_format_value(row[y])}<br>{float(row['share']) * 100:.1f}%"
                if show_share_labels
                else _format_value(row[y])
            ),
            axis=1,
        )

        fig = px.bar(
            plot_df,
            x=x,
            y=y,
            color=color,
            color_discrete_map=color_discrete_map,
            title=title if not subtitle else f"{title}<br><sup>{subtitle}</sup>",
            labels=labels,
        )
        fig.update_traces(
            text=plot_df["label_text"],
            textposition="outside",
            cliponaxis=False,
            marker_line_color="rgba(222, 232, 240, 0.10)",
            marker_line_width=1.0,
            customdata=np.column_stack([plot_df["share"].to_numpy()]),
            hovertemplate=(
                f"{labels.get(x, x)}: %{{x}}<br>"
                f"{labels.get(y, y)}: %{{y:,.{value_digits}f}}"
                + ("<br>Share: %{customdata[0]:.1%}" if show_share_labels else "")
                + "<extra></extra>"
            ),
        )
        fig.update_layout(showlegend=False, uniformtext_minsize=10, uniformtext_mode="hide")
        fig.update_xaxes(categoryorder="array", categoryarray=plot_df[x].astype(str).tolist())
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return

    st.markdown(f"##### {title}")
    fallback = data[[x, y]].copy()
    fallback.index = fallback[x].astype(str)
    st.bar_chart(fallback[y], use_container_width=True)
    show_plotly_fallback_notice()


def render_heatmap_chart(
    heatmap_source: pd.DataFrame,
    *,
    title: str,
    subtitle: str | None = None,
) -> None:
    if go is not None:
        total_loans = float(heatmap_source.to_numpy().sum())
        if total_loans > 0:
            share_matrix = heatmap_source / total_loans
            text_matrix = np.array(
                [
                    [
                        f"{int(value):,}<br>{share_matrix.iloc[row_index, column_index] * 100:.1f}%"
                        for column_index, value in enumerate(row_values)
                    ]
                    for row_index, row_values in enumerate(heatmap_source.to_numpy())
                ]
            )
        else:
            share_matrix = pd.DataFrame(
                np.zeros_like(heatmap_source.to_numpy(), dtype=float),
                index=heatmap_source.index,
                columns=heatmap_source.columns,
            )
            text_matrix = np.array(
                [[f"{int(value):,}" for value in row_values] for row_values in heatmap_source.to_numpy()]
            )

        heatmap_fig = go.Figure(
            data=go.Heatmap(
                z=heatmap_source.to_numpy(),
                x=[str(value) for value in heatmap_source.columns.tolist()],
                y=[str(value) for value in heatmap_source.index.tolist()],
                text=text_matrix,
                texttemplate="%{text}",
                textfont={"color": "#f8fbfe", "size": 13},
                customdata=share_matrix.to_numpy(),
                colorscale=[
                    [0.0, "#111a16"],
                    [0.2, "#173324"],
                    [0.45, "#1f6a3d"],
                    [0.7, "#22c55e"],
                    [1.0, "#86efac"],
                ],
                xgap=3,
                ygap=3,
                colorbar={"title": "Guarantees", "thickness": 12, "outlinewidth": 0},
                hovertemplate=(
                    "Bank Risk: %{y}<br>"
                    "Review Risk: %{x}<br>"
                    "Guarantees: %{z:,}<br>"
                    "Share: %{customdata:.1%}<extra></extra>"
                ),
            )
        )
        heatmap_fig.update_layout(
            title=title if not subtitle else f"{title}<br><sup>{subtitle}</sup>",
        )
        heatmap_fig.update_xaxes(side="top")
        st.plotly_chart(apply_chart_style(heatmap_fig), use_container_width=True)
        return

    st.markdown(f"##### {title}")
    st.dataframe(heatmap_source, use_container_width=True)
    show_plotly_fallback_notice()


def render_probability_histogram(
    probability_df: pd.DataFrame,
    *,
    probability_column: str,
    title: str,
    threshold: float | None = None,
) -> None:
    if px is not None:
        histogram_fig = px.histogram(
            probability_df,
            x=probability_column,
            nbins=24,
            title=title,
            labels={probability_column: "Risk Alert Level", "count": "Guarantees"},
        )
        histogram_fig.update_traces(marker_color="#38bdf8")
        if threshold is not None:
            histogram_fig.add_vline(
                x=threshold,
                line_dash="dash",
                line_color="#ef4444",
                annotation_text="High review attention marker",
                annotation_position="top right",
            )
        st.plotly_chart(apply_chart_style(histogram_fig), use_container_width=True)
        return

    histogram_counts, histogram_bins = np.histogram(
        probability_df[probability_column].dropna().to_numpy(),
        bins=24,
        range=(0.0, 1.0),
    )
    fallback = pd.DataFrame(
        {
            "bin_start": histogram_bins[:-1],
            "count": histogram_counts,
        }
    )
    fallback.index = fallback["bin_start"].map(lambda value: f"{value:.2f}")
    st.markdown(f"##### {title}")
    st.bar_chart(fallback["count"], use_container_width=True)
    if threshold is not None:
        st.caption("High review attention marker is shown for reviewer guidance.")
    show_plotly_fallback_notice()


def render_numeric_histogram(
    data: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    x_label: str,
    nbins: int = 24,
) -> None:
    numeric_values = pd.to_numeric(data[value_column], errors="coerce").dropna()
    if numeric_values.empty:
        st.info(f"{title} is unavailable for the selected records.")
        return

    if px is not None:
        fig = px.histogram(
            pd.DataFrame({value_column: numeric_values}),
            x=value_column,
            nbins=nbins,
            title=title,
            labels={value_column: x_label, "count": "Guarantees"},
        )
        fig.update_traces(marker_color="#38bdf8")
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return

    histogram_counts, histogram_bins = np.histogram(numeric_values.to_numpy(), bins=nbins)
    fallback = pd.DataFrame(
        {
            "bin_start": histogram_bins[:-1],
            "count": histogram_counts,
        }
    )
    fallback.index = fallback["bin_start"].map(lambda value: f"{value:.1f}")
    st.markdown(f"##### {title}")
    st.bar_chart(fallback["count"], use_container_width=True)
    show_plotly_fallback_notice()


def build_distribution_frame(series: pd.Series, column_name: str, order: list[str]) -> pd.DataFrame:
    counts = (
        series.fillna("Unknown")
        .value_counts()
        .rename_axis(column_name)
        .reset_index(name="count")
    )
    total_count = int(counts["count"].sum())
    counts["share"] = counts["count"] / total_count if total_count > 0 else 0.0
    counts[column_name] = pd.Categorical(
        counts[column_name],
        categories=sort_by_order(counts[column_name].astype(str).tolist(), order),
        ordered=True,
    )
    return counts.sort_values(column_name)


def render_chart_insight(text: str) -> None:
    st.caption(text)


def build_status_insight(status_counts: pd.DataFrame) -> str:
    if status_counts.empty:
        return "Status distribution is unavailable for the current filters."

    top_row = status_counts.sort_values("count", ascending=False).iloc[0]
    label = str(top_row["predicted_status_display"])
    share = float(top_row["share"])
    if label in {"Claimed", "Rejected"}:
        return (
            f"{label} is the dominant status at {share * 100:.1f}% of the filtered portfolio, "
            "which suggests the monitored book is concentrated in later lifecycle states."
        )
    if label == "Approved":
        return (
            f"Approved loans lead the portfolio at {share * 100:.1f}%, indicating a book that is still "
            "weighted toward ongoing approved exposure rather than adverse outcomes."
        )
    return f"{label} is the largest status segment at {share * 100:.1f}% of the current portfolio slice."


def build_claim_risk_insight(risk_counts: pd.DataFrame) -> str:
    if risk_counts.empty:
        return "Review risk distribution is unavailable for the selected records."

    high_share = float(
        risk_counts.loc[risk_counts["claim_risk_display"].astype(str) == "High", "share"].sum()
    )
    low_share = float(
        risk_counts.loc[risk_counts["claim_risk_display"].astype(str) == "Low", "share"].sum()
    )
    if high_share <= 0.05:
        return (
            f"Low review risk remains the dominant segment, while high-risk loans account for only {high_share * 100:.1f}% "
            "of the filtered portfolio."
        )
    if high_share >= 0.20:
        return (
            f"High-risk loans represent {high_share * 100:.1f}% of the filtered portfolio, which points to a meaningful "
            "concentration of loans that deserve closer review."
        )
    return (
        f"The portfolio is still weighted toward lower review risk, with low-risk loans at {low_share * 100:.1f}% "
        "and high-risk loans remaining a smaller escalation set."
    )


def build_alignment_insight(filtered_summary: dict[str, float | int | str | None]) -> str:
    mismatch_rate = filtered_summary.get("mismatch_rate")
    if pd.isna(mismatch_rate):
        return "Risk consistency is unavailable until review risk scoring is present for the filtered records."
    mismatch_rate = float(mismatch_rate)
    if mismatch_rate >= 0.20:
        return (
            f"Needs-attention cases are {mismatch_rate * 100:.1f}% of the filtered portfolio, which indicates a substantial review queue "
            "where risk views should be checked by reviewers."
        )
    if mismatch_rate >= 0.10:
        return (
            f"Needs-attention cases are {mismatch_rate * 100:.1f}%, showing a moderate number of guarantees where risk views should be checked."
        )
    return (
        f"Risk views are consistent on most filtered guarantees, with needs-attention cases limited to {mismatch_rate * 100:.1f}% of the portfolio."
    )


def build_review_insight(review_counts: pd.DataFrame) -> str:
    if review_counts.empty:
        return "Review flag distribution is unavailable for the selected records."

    review_needed_share = float(
        review_counts.loc[review_counts["review_flag_display"].astype(str) == "Review Needed", "share"].sum()
    )
    recheck_share = float(
        review_counts.loc[review_counts["review_flag_display"].astype(str) == "Recheck", "share"].sum()
    )
    if review_needed_share >= 0.15:
        return (
            f"Review Needed cases account for {review_needed_share * 100:.1f}% of the filtered portfolio, "
            "which signals a sizeable manual review workload."
        )
    if review_needed_share > 0:
        return (
            f"Manual review is concentrated in a smaller set of loans, with Review Needed at {review_needed_share * 100:.1f}% "
            f"and Recheck at {recheck_share * 100:.1f}%."
        )
    return "Most filtered loans currently fall into agree or low-friction review paths, with little immediate escalation pressure."


def clean_filter_value(value: object) -> str:
    if pd.isna(value):
        return "Not available"
    text = str(value).strip()
    if not text or text.lower() in {"unknown", "unavailable", "not available", "nan", "none", "null", "n/a"}:
        return "Not available"
    return text


def get_available_filter_values(
    df: pd.DataFrame,
    column: str,
    *,
    order: list[str] | None = None,
    display_map: dict[str, str] | None = None,
) -> list[str] | dict[str, str]:
    if column not in df.columns:
        return {} if display_map else []

    cleaned = df[column].map(clean_filter_value)
    meaningful = cleaned[cleaned.ne("Not available")]
    if meaningful.empty:
        return {} if display_map else []

    values = meaningful.drop_duplicates().astype(str).tolist()
    if order:
        values = sort_by_order(values, order)
    else:
        values = sorted(values)

    if display_map:
        return {display_map.get(value, value): value for value in values}
    return values


def apply_portfolio_filters(df: pd.DataFrame, filter_state: dict[str, object]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)

    if filter_state.get("has_status_filter") and filter_state.get("selected_statuses"):
        mask &= df["predicted_status_display"].isin(filter_state["selected_statuses"])
    if filter_state.get("has_risk_filter") and filter_state.get("selected_risks"):
        mask &= df["dashboard_risk_level"].isin(filter_state["selected_risks"])
    if filter_state.get("has_sector_filter") and filter_state.get("selected_sectors"):
        mask &= df["business_sector_display"].isin(filter_state["selected_sectors"])
    if filter_state.get("has_borrower_filter") and filter_state.get("selected_borrowers"):
        mask &= df["borrower_type_display"].isin(filter_state["selected_borrowers"])
    if filter_state.get("has_score_filter"):
        score_range = filter_state.get("risk_score_range", (0.0, 100.0))
        score = pd.to_numeric(df["dashboard_risk_score_pct"], errors="coerce")
        mask &= score.between(score_range[0], score_range[1], inclusive="both")

    return df[mask].copy()


def render_kpis(filtered_summary: dict[str, float | int | str | None]) -> None:
    st.subheader("Portfolio Summary")
    st.caption("Quick view of case volume, risk level, and guarantee exposure.")

    average_score = filtered_summary["average_risk_score"]
    portfolio_risk = portfolio_risk_level_label(average_score)
    portfolio_risk_tone = {"Low": "success", "Medium": "warning", "High": "danger"}.get(portfolio_risk, "neutral")
    high_count = int(filtered_summary["high_risk_loans"] or 0)
    total_cases = int(filtered_summary["total_loans"])
    high_pct = float(filtered_summary.get("high_risk_pct", 0) or 0)
    data_quality_score = filtered_summary.get("data_quality_score")
    data_quality_label = (
        "Good" if pd.notna(data_quality_score) and float(data_quality_score) >= 80
        else "Needs Review" if pd.notna(data_quality_score) and float(data_quality_score) >= 60
        else "Poor"
    )
    cards = [
        ("Total Cases Reviewed", f"{total_cases:,}", "Guarantees in the current filtered portfolio", "▦", "success"),
        (
            "Portfolio Risk Level",
            f"{portfolio_risk} Risk" if portfolio_risk != "Unavailable" else portfolio_risk,
            f"Overall portfolio risk based on review score · Average score: {format_review_score(average_score, digits=1)}",
            "◔",
            portfolio_risk_tone,
        ),
        (
            "Urgent Review Cases",
            f"{high_count:,} ({high_pct * 100:.1f}%)",
            "Cases requiring immediate officer review",
            "!",
            "danger" if high_count > 0 else "success",
        ),
        (
            "Total Guaranteed Amount",
            format_currency(filtered_summary.get("total_guaranteed_amount")),
            "Total guaranteed exposure in this portfolio",
            "$",
            "success",
        ),
        (
            "High-Risk Exposure",
            (
                format_currency(filtered_summary.get("high_risk_exposure"))
                if high_count > 0
                else "No high-risk cases in current filter"
            ),
            "Guaranteed amount needing attention",
            "$",
            "danger" if high_count > 0 else "neutral",
        ),
        (
            "Data Quality Score",
            format_score_points(data_quality_score, digits=0),
            f"Missing fields and duplicate record check · Score: {format_score_points(data_quality_score, digits=0)}",
            "◆",
            tone_from_data_quality(data_quality_score),
        ),
    ]
    st.markdown(
        '<div class="overview-kpi-grid batch-review-kpi-grid">'
        + "".join(overview_kpi_card_html(*card) for card in cards)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_dashboard_filters(dashboard_df: pd.DataFrame) -> dict[str, object]:
    # Sidebar
    st.markdown("#### Data Source")
    st.caption("Choose the prepared portfolio used for review.")
    st.selectbox("Prepared dataset", [dashboard_data_path.name if dashboard_data_path.exists() else "No prepared source"], disabled=True)
    st.markdown("#### Upload Portfolio File")
    st.file_uploader("Upload CSV dataset", type=["csv"], disabled=True, help="Use Batch Review to upload and score new files.")

    st.markdown("#### Review Settings")

    status_options = get_available_filter_values(
        dashboard_df,
        "predicted_status_display",
        order=STATUS_ORDER,
    )
    risk_options = get_available_filter_values(
        dashboard_df,
        "dashboard_risk_level",
        order=["Low", "Medium", "High"],
        display_map={"Low": "Low Risk", "Medium": "Medium Risk", "High": "High Risk"},
    )
    sector_options = get_available_filter_values(dashboard_df, "business_sector_display")
    borrower_options = get_available_filter_values(
        dashboard_df,
        "borrower_type_display",
        order=["Individual", "Company"],
    )

    top_high_risk_limit = st.slider(
        "Number of Priority Cases to Show",
        min_value=5,
        max_value=50,
        value=15,
        step=5,
        help="Controls how many urgent cases appear in the priority queue.",
    )
    st.markdown("#### Portfolio Filters")
    st.caption("Refine cases for officer review.")
    selected_risks_display = (
        st.multiselect("Review risk level", list(risk_options.keys()), default=list(risk_options.keys()))
        if risk_options
        else []
    )
    selected_sectors = (
        st.multiselect("Business Sector", sector_options, default=[], placeholder="All sectors")
        if sector_options
        else []
    )
    selected_borrowers = (
        st.multiselect("Guaranteed Borrower Type", borrower_options, default=[], placeholder="All borrower types")
        if len(borrower_options) > 1
        else []
    )
    selected_statuses = (
        st.multiselect("Guarantee status", status_options, default=status_options)
        if status_options
        else []
    )

    score_series = pd.to_numeric(
        dashboard_df.get("dashboard_risk_score_pct", pd.Series(np.nan, index=dashboard_df.index)),
        errors="coerce",
    ).dropna()
    if score_series.empty:
        risk_score_range = (0.0, 100.0)
        st.caption("Risk Score Range is unavailable for this portfolio.")
    else:
        min_score = float(np.floor(score_series.min()))
        max_score = float(np.ceil(score_series.max()))
        if min_score == max_score:
            max_score = min(100.0, min_score + 1.0)
        risk_score_range = st.slider(
            "Review Risk Score Range",
            min_value=0.0,
            max_value=100.0,
            value=(max(0.0, min_score), min(100.0, max_score)),
            step=1.0,
            help="Risk Score is shown as a percentage from 0% to 100%.",
        )

    st.markdown("#### Options")
    show_prepared_preview = st.checkbox("Show data preview", value=False)
    prepare_export = st.button("Export report", use_container_width=True)

    return {
        "selected_statuses": selected_statuses,
        "selected_risks": [risk_options[label] for label in selected_risks_display],
        "selected_sectors": selected_sectors,
        "selected_borrowers": selected_borrowers,
        "risk_score_range": risk_score_range,
        "has_status_filter": bool(status_options),
        "has_risk_filter": bool(risk_options),
        "has_sector_filter": bool(sector_options),
        "has_borrower_filter": len(borrower_options) > 1,
        "has_score_filter": not score_series.empty,
        "top_high_risk_limit": top_high_risk_limit,
        "show_prepared_preview": show_prepared_preview,
        "prepare_export": prepare_export,
    }


def render_active_filter_summary(filter_state: dict[str, object]) -> None:
    labels: list[str] = []
    labels.extend(str(value) for value in filter_state.get("selected_statuses", []))
    labels.extend(f"{value} Risk" for value in filter_state.get("selected_risks", []))
    labels.extend(str(value) for value in filter_state.get("selected_sectors", []))
    labels.extend(str(value) for value in filter_state.get("selected_borrowers", []))
    if filter_state.get("has_score_filter"):
        score_min, score_max = filter_state.get("risk_score_range", (0.0, 100.0))
        labels.append(f"Risk Score {score_min:.0f}–{score_max:.0f}")
    def chip_class(label: str) -> str:
        if label == "Low Risk":
            return "is-low"
        if label == "Medium Risk":
            return "is-medium"
        if label == "High Risk":
            return "is-high"
        return ""

    chips = "".join(f'<span class="{chip_class(label)}">{escape(label)}</span>' for label in labels[:12])
    overflow = f"<em>+{len(labels) - 12} more</em>" if len(labels) > 12 else ""
    st.markdown(
        '<div class="active-filter-bar">'
        '<strong>Active Filters</strong>'
        f'<div>{chips}{overflow}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def build_portfolio_risk_chart_summaries(filtered_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk_order = ["Low", "Medium", "High"]
    risk_counts = build_distribution_frame(
        filtered_df.get("dashboard_risk_level", pd.Series("Unavailable", index=filtered_df.index)),
        "dashboard_risk_level",
        risk_order,
    )
    risk_counts = risk_counts[risk_counts["dashboard_risk_level"].astype(str).isin(risk_order)]

    amount_summary = filtered_df.copy()
    amount_summary["_loan_amount"] = pd.to_numeric(
        amount_summary.get("dashboard_guarantee_amount", amount_summary.get("dashboard_loan_amount", pd.Series(np.nan, index=amount_summary.index))),
        errors="coerce",
    ).fillna(0)
    amount_by_risk = (
        amount_summary.groupby("dashboard_risk_level", dropna=False)["_loan_amount"]
        .sum()
        .reindex(risk_order, fill_value=0)
        .rename_axis("dashboard_risk_level")
        .reset_index(name="loan_amount")
    )
    total_amount = float(amount_by_risk["loan_amount"].sum())
    amount_by_risk["share"] = amount_by_risk["loan_amount"] / total_amount if total_amount > 0 else 0.0
    return risk_counts, amount_by_risk


def render_portfolio_risk_charts(filtered_df: pd.DataFrame) -> None:
    risk_counts, amount_by_risk = build_portfolio_risk_chart_summaries(filtered_df)

    # Risk Distribution Charts
    st.subheader("Review Risk Distribution")
    st.caption("Shows how guarantees are distributed across low, medium, and high-risk levels.")
    left_col, right_col = st.columns(2)
    with left_col:
        if px is not None:
            fig = px.pie(
                risk_counts,
                names="dashboard_risk_level",
                values="count",
                hole=0.58,
                color="dashboard_risk_level",
                color_discrete_map=RISK_COLORS,
                title="Review Risk Distribution",
            )
            fig.update_traces(textinfo="label+percent", hovertemplate="%{label}<br>Cases: %{value:,}<br>Share: %{percent}<extra></extra>")
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        else:
            render_bar_chart(
                risk_counts,
                x="dashboard_risk_level",
                y="count",
                color="dashboard_risk_level",
                color_discrete_map=RISK_COLORS,
                title="Review Risk Distribution",
                labels={"dashboard_risk_level": "Risk Level", "count": "Guarantees"},
                show_share_labels=True,
            )

    with right_col:
        if px is not None:
            fig = px.pie(
                amount_by_risk,
                names="dashboard_risk_level",
                values="loan_amount",
                hole=0.58,
                color="dashboard_risk_level",
                color_discrete_map=RISK_COLORS,
                title="Guaranteed Amount by Risk Level",
            )
            fig.update_traces(textinfo="label+percent", hovertemplate="%{label}<br>Guaranteed Amount: %{value:,.0f}<br>Share: %{percent}<extra></extra>")
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        else:
            render_bar_chart(
                amount_by_risk,
                x="dashboard_risk_level",
                y="loan_amount",
                color="dashboard_risk_level",
                color_discrete_map=RISK_COLORS,
                title="Guaranteed Amount by Risk Level",
                labels={"dashboard_risk_level": "Risk Level", "loan_amount": "Guaranteed Amount"},
                show_share_labels=True,
                value_digits=0,
            )


@st.cache_data(show_spinner=False)
def build_financial_exposure_summary(filtered_df: pd.DataFrame) -> pd.DataFrame:
    risk_order = ["Low", "Medium", "High"]
    exposure_df = filtered_df.copy()
    exposure_df["_guarantee_amount"] = pd.to_numeric(
        exposure_df.get("dashboard_guarantee_amount", exposure_df.get("dashboard_loan_amount", pd.Series(np.nan, index=exposure_df.index))),
        errors="coerce",
    ).fillna(0)
    exposure = (
        exposure_df.groupby("dashboard_risk_level", dropna=False)["_guarantee_amount"]
        .sum()
        .reindex(risk_order, fill_value=0)
        .rename_axis("dashboard_risk_level")
        .reset_index(name="guarantee_amount")
    )
    return exposure


def render_financial_exposure_by_risk(filtered_df: pd.DataFrame) -> None:
    exposure = build_financial_exposure_summary(filtered_df)
    st.subheader("Guaranteed Amount by Risk Level")
    st.caption("Shows how much guaranteed amount is exposed in each risk group.")
    if px is not None:
        plot_df = exposure.sort_values("guarantee_amount", ascending=True)
        fig = px.bar(
            plot_df,
            x="guarantee_amount",
            y="dashboard_risk_level",
            orientation="h",
            color="dashboard_risk_level",
            color_discrete_map=RISK_COLORS,
            title="Guaranteed Amount by Risk Level",
            labels={"guarantee_amount": "Guaranteed Amount", "dashboard_risk_level": "Risk Level"},
        )
        fig.update_traces(
            text=plot_df["guarantee_amount"].map(format_currency),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Risk Level: %{y}<br>Guaranteed Amount: %{x:,.0f}<extra></extra>",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return
    render_bar_chart(
        exposure,
        x="dashboard_risk_level",
        y="guarantee_amount",
        color="dashboard_risk_level",
        color_discrete_map=RISK_COLORS,
        title="Guaranteed Amount by Risk Level",
        labels={"dashboard_risk_level": "Risk Level", "guarantee_amount": "Guaranteed Amount"},
        show_share_labels=True,
    )


def render_optional_status_overview(filtered_df: pd.DataFrame) -> None:
    if "predicted_status_display" not in filtered_df.columns:
        return
    status_counts = build_distribution_frame(
        filtered_df["predicted_status_display"],
        "predicted_status_display",
        STATUS_ORDER,
    )
    if status_counts.empty:
        return
    st.subheader("Cases by Status")
    st.caption("Shows the current status mix for the selected portfolio.")
    render_bar_chart(
        status_counts,
        x="predicted_status_display",
        y="count",
        color="predicted_status_display",
        color_discrete_map=STATUS_COLORS,
        title="Cases by Status",
        labels={"predicted_status_display": "Status", "count": "Guarantees"},
        show_share_labels=True,
    )


def render_risk_alignment(
    filtered_df: pd.DataFrame,
    filtered_summary: dict[str, float | int | str | None],
) -> None:
    st.subheader("Review Consistency")
    st.caption("Use these charts to identify records where risk views need additional review.")

    heatmap_source = pd.crosstab(
        filtered_df["bank_risk_display"],
        filtered_df["claim_risk_display"],
    )
    heatmap_source = heatmap_source.reindex(
        index=sort_by_order(heatmap_source.index.tolist(), RISK_ORDER),
        columns=sort_by_order(heatmap_source.columns.tolist(), RISK_ORDER),
        fill_value=0,
    )
    review_counts = build_distribution_frame(
        filtered_df["review_flag_display"],
        "review_flag_display",
        REVIEW_FLAG_ORDER,
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        render_heatmap_chart(
            heatmap_source,
            title="Review Consistency",
            subtitle="Count and portfolio share across partner-bank risk levels and review risk levels",
        )
        render_chart_insight(build_alignment_insight(filtered_summary))

    with chart_col2:
        render_bar_chart(
            review_counts,
            x="review_flag_display",
            y="count",
            color="review_flag_display",
            color_discrete_map=REVIEW_FLAG_COLORS,
            title="Review Recommendation Distribution",
            subtitle="How guarantees split between stable, recheck, and manual review groups",
            labels={"review_flag_display": "Review Recommendation", "count": "Guarantees"},
            show_share_labels=True,
        )
        render_chart_insight(build_review_insight(review_counts))


def build_priority_exposure_frame(df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    if df.empty or "dashboard_risk_score" not in df.columns or "dashboard_guarantee_amount" not in df.columns:
        return pd.DataFrame()

    priority = df.copy()
    priority["_risk_score"] = pd.to_numeric(priority["dashboard_risk_score"], errors="coerce")
    priority["_loan_amount"] = pd.to_numeric(priority["dashboard_guarantee_amount"], errors="coerce")
    priority = priority.dropna(subset=["_risk_score", "_loan_amount"])
    priority = priority[priority["_loan_amount"] > 0]
    if priority.empty:
        return pd.DataFrame()

    priority["priority_exposure"] = priority["_risk_score"] * priority["_loan_amount"]
    priority["review_priority_rank"] = (
        priority["priority_exposure"]
        .rank(method="first", ascending=False, na_option="bottom")
        .astype("Int64")
    )
    priority["loan_label"] = priority.get("dashboard_loan_id", pd.Series("N/A", index=priority.index)).astype(str)
    priority["risk_level"] = priority.get("dashboard_risk_level", pd.Series("Unavailable", index=priority.index)).astype(str)
    priority = priority.sort_values("priority_exposure", ascending=False).head(limit)
    priority["risk_score_label"] = priority["_risk_score"].map(lambda value: format_percent(value, digits=1))
    priority["loan_amount_label"] = priority["_loan_amount"].map(format_currency)
    priority["priority_exposure_label"] = priority["priority_exposure"].map(format_currency)
    return priority


def build_top_priority_loans_chart(df: pd.DataFrame) -> None:
    chart_df = build_priority_exposure_frame(df)
    st.subheader("Priority Exposure Analysis")
    st.caption("Shows the largest high-risk guarantees that should be reviewed first.")
    if chart_df.empty:
        st.info("Priority exposure chart is unavailable because guarantee amount or risk score is missing.")
        return

    if px is not None:
        plot_df = chart_df.sort_values("priority_exposure", ascending=True)
        fig = px.bar(
            plot_df,
            x="priority_exposure",
            y="loan_label",
            orientation="h",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            title="Top 10 Guarantees Requiring Priority Review",
            labels={"priority_exposure": "Portfolio Exposure", "loan_label": "Guarantee ID"},
            custom_data=["loan_amount_label", "risk_score_label", "priority_exposure_label", "risk_level"],
        )
        fig.update_traces(
            text=plot_df["priority_exposure_label"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "Guarantee ID: %{y}<br>"
                "Portfolio Exposure: %{customdata[2]}<br>"
                "Guaranteed Amount: %{customdata[0]}<br>"
                "Overall Risk Score: %{customdata[1]}<br>"
                "Guarantee Risk Level: %{customdata[3]}<extra></extra>"
            ),
        )
        fig.update_layout(showlegend=True)
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return

    st.bar_chart(chart_df.set_index("loan_label")["priority_exposure"].sort_values(), use_container_width=True)
    show_plotly_fallback_notice()


def build_sector_risk_chart(df: pd.DataFrame) -> None:
    if "business_sector_display" not in df.columns or "dashboard_risk_score" not in df.columns:
        return

    sector_df = df.copy()
    sector_df["business_sector_display"] = sector_df["business_sector_display"].map(clean_filter_value)
    sector_df = sector_df[sector_df["business_sector_display"].ne("Not available")]
    sector_df["_risk_score"] = pd.to_numeric(sector_df["dashboard_risk_score"], errors="coerce")
    sector_df["_loan_amount"] = pd.to_numeric(
        sector_df.get("dashboard_guarantee_amount", sector_df.get("dashboard_loan_amount", pd.Series(np.nan, index=sector_df.index))),
        errors="coerce",
    )
    sector_df = sector_df.dropna(subset=["_risk_score"])
    if sector_df.empty:
        return

    summary = (
        sector_df.groupby("business_sector_display", dropna=False)
        .agg(
            average_risk_score=("_risk_score", "mean"),
            guarantee_count=("business_sector_display", "size"),
            total_guarantee_amount=("_loan_amount", "sum"),
        )
        .sort_values("average_risk_score", ascending=False)
        .head(10)
        .reset_index()
    )
    summary["risk_score_label"] = summary["average_risk_score"].map(lambda value: format_percent(value, digits=1))

    st.subheader("Sector-Level Guarantee Risk")
    st.caption("Helps managers see which industries require closer guarantee risk monitoring.")
    if px is not None:
        fig = px.bar(
            summary,
            x="business_sector_display",
            y="average_risk_score",
            text="risk_score_label",
            color_discrete_sequence=["#22c55e"],
            title="Sector-Level Guarantee Risk",
            labels={"business_sector_display": "Business Sector", "average_risk_score": "Average Overall Risk Score"},
            hover_data={"guarantee_count": True, "total_guarantee_amount": ":,.0f"},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return

    st.bar_chart(summary.set_index("business_sector_display")["average_risk_score"], use_container_width=True)
    show_plotly_fallback_notice()


def build_loan_amount_vs_risk_chart(df: pd.DataFrame) -> None:
    if "dashboard_guarantee_amount" not in df.columns or "dashboard_risk_score" not in df.columns:
        return

    scatter_df = df.copy()
    scatter_df["_loan_amount"] = pd.to_numeric(scatter_df["dashboard_guarantee_amount"], errors="coerce")
    scatter_df["_risk_score"] = pd.to_numeric(scatter_df["dashboard_risk_score"], errors="coerce")
    scatter_df = scatter_df.dropna(subset=["_loan_amount", "_risk_score"])
    scatter_df = scatter_df[scatter_df["_loan_amount"] > 0]
    if scatter_df.empty:
        return

    scatter_df["loan_label"] = scatter_df.get("dashboard_loan_id", pd.Series("N/A", index=scatter_df.index)).astype(str)
    scatter_df["risk_level"] = scatter_df.get("dashboard_risk_level", pd.Series("Unavailable", index=scatter_df.index)).astype(str)
    scatter_df["risk_score_label"] = scatter_df["_risk_score"].map(lambda value: format_percent(value, digits=1))
    scatter_df["loan_amount_label"] = scatter_df["_loan_amount"].map(format_currency)

    st.subheader("Exposure vs Risk Score")
    st.caption("Shows whether larger guarantees also carry higher review priority.")
    if px is not None:
        fig = px.scatter(
            scatter_df,
            x="_loan_amount",
            y="_risk_score",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            title="Guarantee Exposure vs Overall Risk Score",
            labels={"_loan_amount": "Guaranteed Amount", "_risk_score": "Overall Risk Score", "risk_level": "Guarantee Risk Level"},
            custom_data=["loan_label", "loan_amount_label", "risk_score_label", "risk_level"],
        )
        fig.update_traces(
            marker={"size": 10, "line": {"width": 1, "color": "rgba(255,255,255,0.25)"}},
            hovertemplate=(
                "Guarantee ID: %{customdata[0]}<br>"
                "Guaranteed Amount: %{customdata[1]}<br>"
                "Overall Risk Score: %{customdata[2]}<br>"
                "Guarantee Risk Level: %{customdata[3]}<extra></extra>"
            ),
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        return

    st.scatter_chart(scatter_df, x="_loan_amount", y="_risk_score", use_container_width=True)
    show_plotly_fallback_notice()


def render_business_priority_charts(filtered_df: pd.DataFrame) -> None:
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        build_top_priority_loans_chart(filtered_df)
    with chart_col2:
        build_loan_amount_vs_risk_chart(filtered_df)

    sector_col, _ = st.columns([1, 1])
    with sector_col:
        build_sector_risk_chart(filtered_df)


def render_top_risk_table(filtered_df: pd.DataFrame, limit: int = 15) -> None:
    # Priority Queue
    st.subheader("Priority Review Queue")
    st.caption("Top cases that officers should review first.")

    priority_cases = filtered_df.copy()
    if priority_cases.empty:
        st.info("No guarantee cases are available for the current filters.")
        return

    priority_cases["_sort_risk_score"] = pd.to_numeric(priority_cases["dashboard_risk_score"], errors="coerce").fillna(-1)
    priority_cases["_sort_loan_amount"] = pd.to_numeric(priority_cases["dashboard_guarantee_amount"], errors="coerce").fillna(-1)
    priority_cases["_sort_priority_exposure"] = pd.to_numeric(
        priority_cases.get("dashboard_priority_exposure", pd.Series(np.nan, index=priority_cases.index)),
        errors="coerce",
    ).fillna(-1)
    priority_cases = priority_cases.sort_values(
        by=["_sort_priority_exposure", "_sort_risk_score", "_sort_loan_amount"],
        ascending=[False, False, False],
    ).head(limit)

    business_queue = build_business_batch_review_frame(priority_cases).rename(
        columns={
            "Application ID": "Case ID",
            "Borrower Name": "Borrower / Customer",
            "Loan Status / Review Status": "Status",
            "Review Risk Score (0-100)": "Review Risk",
            "Main Risk Reasons": "Main Reason",
        }
    )
    priority_columns = [
        "Case ID",
        "Borrower / Customer",
        "Status",
        "Review Risk",
        "Guarantee Amount",
        "Main Reason",
        "Recommended Action",
        "Risk Level",
    ]
    render_table(business_queue[priority_columns], use_container_width=True, height=460)


def render_decision_support_insights(filtered_df: pd.DataFrame) -> None:
    st.subheader("Recommended Actions Summary")
    st.caption("Shows how many guarantees fall into each recommended action.")

    recommendation_counts = (
        filtered_df.get("dashboard_recommendation", pd.Series("Needs review", index=filtered_df.index))
        .fillna("Needs review")
        .value_counts()
        .rename_axis("recommendation")
        .reset_index(name="guarantees")
    )
    recommendation_order = ["Approve Guarantee", "Manual Review", "Require Collateral", "Reduce Guarantee Coverage", "Reject Guarantee", "Needs review"]
    recommendation_counts["recommendation"] = pd.Categorical(
        recommendation_counts["recommendation"],
        categories=[value for value in recommendation_order if value in recommendation_counts["recommendation"].astype(str).tolist()],
        ordered=True,
    )
    recommendation_counts = recommendation_counts.sort_values("recommendation").reset_index(drop=True)
    render_bar_chart(
        recommendation_counts,
        x="recommendation",
        y="guarantees",
        color="recommendation",
        color_discrete_map={
            "Approve Guarantee": "#22c55e",
            "Manual Review": "#f59e0b",
            "Require Collateral": "#f97316",
            "Reduce Guarantee Coverage": "#fb7185",
            "Reject Guarantee": "#ef4444",
            "Needs review": "#64748b",
        },
        title="Recommended Actions Summary",
        labels={"recommendation": "Guarantee Recommendation", "guarantees": "Guarantees"},
        show_share_labels=True,
    )


def render_guarantee_advanced_analytics(filtered_df: pd.DataFrame) -> None:
    st.subheader("Advanced Guarantee Analytics")
    st.caption("Monitor partner bank performance, geographic concentration, monthly risk trends, and guarantee concentration.")

    analytics_df = filtered_df.copy()
    if analytics_df.empty:
        st.info("Advanced guarantee analytics are unavailable for the current filters.")
        return

    analytics_df["_guarantee_amount"] = pd.to_numeric(
        analytics_df.get("dashboard_guarantee_amount", analytics_df.get("dashboard_loan_amount", pd.Series(np.nan, index=analytics_df.index))),
        errors="coerce",
    )
    analytics_df["_risk_score"] = pd.to_numeric(analytics_df.get("dashboard_risk_score", pd.Series(np.nan, index=analytics_df.index)), errors="coerce")
    analytics_df["_expected_claim_exposure"] = pd.to_numeric(
        analytics_df.get("expected_claim_exposure", analytics_df["_risk_score"] * analytics_df["_guarantee_amount"]),
        errors="coerce",
    )
    analytics_df["_partner_bank"] = get_first_available_series(
        analytics_df,
        ["partner_bank", "partnerBank", "pfi_name", "bank_name", "lender_name", "financial_institution"],
        default="Not available",
    ).map(clean_filter_value)
    analytics_df["_geography"] = get_first_available_series(
        analytics_df,
        ["province", "city", "region", "business.province", "business.address.province", "location"],
        default="Not available",
    ).map(clean_filter_value)

    partner_summary = (
        analytics_df[analytics_df["_partner_bank"].ne("Not available")]
        .groupby("_partner_bank", dropna=False)
        .agg(
            guarantee_count=("_partner_bank", "size"),
            average_claim_risk=("_risk_score", "mean"),
            total_guarantee_exposure=("_guarantee_amount", "sum"),
            expected_claim_exposure=("_expected_claim_exposure", "sum"),
        )
        .sort_values(["expected_claim_exposure", "average_claim_risk"], ascending=False)
        .head(10)
        .reset_index()
    )
    geography_summary = (
        analytics_df[analytics_df["_geography"].ne("Not available")]
        .groupby("_geography", dropna=False)
        .agg(
            guarantee_count=("_geography", "size"),
            average_claim_risk=("_risk_score", "mean"),
            expected_claim_exposure=("_expected_claim_exposure", "sum"),
        )
        .sort_values(["expected_claim_exposure", "average_claim_risk"], ascending=False)
        .head(10)
        .reset_index()
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Partner Bank Risk Ranking")
        if partner_summary.empty:
            st.info("Partner bank fields are not available in this dataset.")
        elif px is not None:
            fig = px.bar(
                partner_summary.sort_values("expected_claim_exposure", ascending=True),
                x="expected_claim_exposure",
                y="_partner_bank",
                orientation="h",
                title="Partner Bank Risk Ranking",
                labels={"expected_claim_exposure": "Expected Claim Exposure", "_partner_bank": "Partner Bank"},
                custom_data=["guarantee_count", "average_claim_risk", "total_guarantee_exposure"],
            )
            fig.update_traces(
                hovertemplate=(
                    "Partner Bank: %{y}<br>"
                    "Expected Claim Exposure: %{x:,.0f}<br>"
                    "Guarantees: %{customdata[0]:,}<br>"
                    "Average Claim Risk: %{customdata[1]:.1%}<br>"
                    "Total Guarantee Exposure: %{customdata[2]:,.0f}<extra></extra>"
                )
            )
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        else:
            st.dataframe(partner_summary, use_container_width=True, height=320)

    with col2:
        st.markdown("##### Geographic Risk View")
        if geography_summary.empty:
            st.info("Geographic fields are not available in this dataset.")
        elif px is not None:
            fig = px.bar(
                geography_summary.sort_values("expected_claim_exposure", ascending=True),
                x="expected_claim_exposure",
                y="_geography",
                orientation="h",
                title="Geographic Risk Map",
                labels={"expected_claim_exposure": "Expected Claim Exposure", "_geography": "Location"},
                custom_data=["guarantee_count", "average_claim_risk"],
            )
            fig.update_traces(
                hovertemplate=(
                    "Location: %{y}<br>"
                    "Expected Claim Exposure: %{x:,.0f}<br>"
                    "Guarantees: %{customdata[0]:,}<br>"
                    "Average Claim Risk: %{customdata[1]:.1%}<extra></extra>"
                )
            )
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)
        else:
            st.dataframe(geography_summary, use_container_width=True, height=320)


def highlight_priority_rows(row: pd.Series) -> list[str]:
    risk_value = str(
        row.get("Review Priority", row.get("Risk Level", row.get("claim_risk_label", row.get("claim_risk_display", ""))))
    ).title().replace(" Review Priority", "").replace(" Priority", "")
    review_value = str(
        row.get("Review Recommendation", row.get("Review Flag", row.get("review_flag", row.get("review_flag_display", ""))))
    ).title()
    health_value = str(
        row.get("Loan Health", row.get("loan_health", row.get("loan_health_display", "")))
    ).title()
    mismatch_value = str(
        row.get(
            "Risk Adjustment",
            row.get("Review Alignment Detail", row.get("Mismatch Severity", row.get("mismatch_severity", row.get("mismatch_severity_display", "")))),
        )
    ).title()
    status_value = str(
        row.get("Guarantee Decision", row.get("Loan Status", row.get("Predicted Status", row.get("predicted_status", row.get("predicted_status_display", "")))))
    ).lower()

    if (
        risk_value == "High"
        or review_value in {"Review Needed", "Needs Attention"}
        or health_value in {"Critical", "High Risk"}
        or mismatch_value in {"Severe Upgrade", "Severe Downgrade"}
        or status_value == "claimed"
    ):
        return ["background-color: rgba(239, 68, 68, 0.08);" for _ in row]
    if (
        risk_value == "Medium"
        or review_value == "Recheck"
        or health_value in {"Monitor", "Watchlist"}
        or mismatch_value in {"Moderate Upgrade", "Moderate Downgrade", "Risk Increased", "Risk Reduced"}
        or status_value == "rejected"
    ):
        return ["background-color: rgba(245, 158, 11, 0.08);" for _ in row]
    return ["" for _ in row]


def build_styled_table(df: pd.DataFrame):
    df = prepare_display_table_frame(df)
    df = df.replace(BUSINESS_VALUE_LABELS)
    formatters: dict[str, object] = {}
    for signal_column in ["Risk Alert Level", "AI Warning Level"]:
        if signal_column in df.columns:
            formatters[signal_column] = lambda value: format_warning_level(value)
    for score_column in ["Overall Risk Score", "Guarantee Risk Score", "Review Risk Score (0-100)"]:
        if score_column in df.columns:
            formatters[score_column] = lambda value: format_review_score(value, digits=1)
    for score_column in ["Business Rule Risk Score", "Business Rule Guarantee Risk Score"]:
        if score_column in df.columns:
            formatters[score_column] = lambda value: format_percent(value, digits=1)
    for score_column in ["Overall Risk Score 0-100", "Guarantee Risk Score 0-100"]:
        if score_column in df.columns:
            formatters[score_column] = lambda value: format_score(value)
    for currency_column in ["Exposure Score", "Portfolio Exposure", "Guarantee Exposure", "Expected Claim Exposure", "Loan Amount", "Guarantee Amount"]:
        if currency_column in df.columns:
            formatters[currency_column] = lambda value: format_currency(value)
    for probability_column in ["Claim Probability", "Risk Exposure"]:
        if probability_column in df.columns:
            formatters[probability_column] = lambda value: format_percent(value, digits=1)
    for ratio_column in ["Guarantee Coverage Ratio", "Loan-to-Guarantee Ratio"]:
        if ratio_column in df.columns:
            formatters[ratio_column] = lambda value: format_percent(value, digits=1)
    if "Decision Confidence" in df.columns:
        formatters["Decision Confidence"] = lambda value: confidence_value_label(value)
    if "Confidence Score" in df.columns:
        formatters["Confidence Score"] = lambda value: format_probability(value)

    styled = (
        df.style.apply(highlight_priority_rows, axis=1)
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#102637"),
                        ("color", "#d5e2ec"),
                        ("border", "1px solid rgba(83, 121, 149, 0.20)"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("border", "1px solid rgba(83, 121, 149, 0.10)"),
                        ("color", "#edf5fb"),
                    ],
                },
            ]
        )
    )

    if "Recommendation" in df.columns:
        styled = styled.set_properties(subset=["Recommendation"], **{"white-space": "normal"})

    if formatters:
        styled = styled.format(formatters)

    for column in ["Predicted Status", "Loan Status", "Estimated Guarantee Status", "Guarantee Decision"]:
        if column in df.columns:
            styled = styled.map(style_status_label, subset=[column])
    for column in ["Risk Level", "Bank Risk Level", "Review Risk Level", "Review Priority", "Guarantee Risk Level", "Partner Bank Risk Level"]:
        if column in df.columns:
            styled = styled.map(style_risk_label, subset=[column])
    for column in ["Review Alignment", "Risk View Alignment", "Risk Consistency", "Review Consistency"]:
        if column in df.columns:
            styled = styled.map(style_match_flag, subset=[column])
    for column in ["Review Flag", "Review Recommendation"]:
        if column in df.columns:
            styled = styled.map(style_review_flag, subset=[column])
    for column in ["Loan Health", "Guarantee Health"]:
        if column in df.columns:
            styled = styled.map(style_loan_health, subset=[column])
    for column in ["Mismatch Severity", "Review Alignment Detail", "Risk View Alignment Detail", "Risk Adjustment", "Risk Change"]:
        if column in df.columns:
            styled = styled.map(style_mismatch_severity, subset=[column])
    for column in ["Score Badge", "Model Reliability", "Data Reliability"]:
        if column in df.columns:
            styled = styled.map(style_claim_quality_badge, subset=[column])
    for column in ["Final Review Recommendation"]:
        if column in df.columns:
            styled = styled.map(style_claim_quality_badge, subset=[column])

    return styled


def build_plain_display_table(df: pd.DataFrame) -> pd.DataFrame:
    display_df = prepare_display_table_frame(df)
    display_df = display_df.replace(BUSINESS_VALUE_LABELS)

    for signal_column in ["Risk Alert Level", "AI Warning Level"]:
        if signal_column in display_df.columns:
            display_df[signal_column] = pd.to_numeric(display_df[signal_column], errors="coerce").map(
                lambda value: format_warning_level(value) if pd.notna(value) else "Unavailable"
            )
    for score_column in ["Overall Risk Score", "Guarantee Risk Score", "Review Risk Score (0-100)"]:
        if score_column in display_df.columns:
            display_df[score_column] = pd.to_numeric(
                display_df[score_column],
                errors="coerce",
            ).map(lambda value: format_review_score(value, digits=1) if pd.notna(value) else "N/A")
    for score_column in ["Business Rule Risk Score", "Business Rule Guarantee Risk Score"]:
        if score_column in display_df.columns:
            display_df[score_column] = pd.to_numeric(
                display_df[score_column],
                errors="coerce",
            ).map(lambda value: format_percent(value, digits=1) if pd.notna(value) else "N/A")
    for currency_column in ["Exposure Score", "Portfolio Exposure", "Guarantee Exposure", "Expected Claim Exposure", "Loan Amount", "Guarantee Amount"]:
        if currency_column in display_df.columns:
            display_df[currency_column] = pd.to_numeric(display_df[currency_column], errors="coerce").map(
                lambda value: format_currency(value) if pd.notna(value) else "N/A"
            )
    for probability_column in ["Claim Probability", "Risk Exposure"]:
        if probability_column in display_df.columns:
            display_df[probability_column] = pd.to_numeric(display_df[probability_column], errors="coerce").map(
                lambda value: format_percent(value, digits=1) if pd.notna(value) else "N/A"
            )
    for ratio_column in ["Guarantee Coverage Ratio", "Loan-to-Guarantee Ratio"]:
        if ratio_column in display_df.columns:
            display_df[ratio_column] = pd.to_numeric(display_df[ratio_column], errors="coerce").map(
                lambda value: format_percent(value, digits=1) if pd.notna(value) else "N/A"
            )
    if "Decision Confidence" in display_df.columns:
        display_df["Decision Confidence"] = pd.to_numeric(
            display_df["Decision Confidence"],
            errors="coerce",
        ).map(lambda value: confidence_value_label(value) if pd.notna(value) else "Unavailable")
    if "Confidence Score" in display_df.columns:
        display_df["Confidence Score"] = pd.to_numeric(
            display_df["Confidence Score"],
            errors="coerce",
        ).round(4)
    for column in ["Risk Score"]:
        if column in display_df.columns:
            display_df[column] = pd.to_numeric(
                display_df[column],
                errors="coerce",
            ).round(2)

    return display_df


def render_table(
    df: pd.DataFrame,
    *,
    height: int,
    use_container_width: bool = True,
    allow_styling: bool = True,
    fallback_note: str | None = None,
) -> None:
    original_rows = len(df)
    if original_rows > MAX_PREVIEW_ROWS:
        df = df.head(MAX_PREVIEW_ROWS).copy()
        st.caption(
            f"Showing the first {MAX_PREVIEW_ROWS:,} rows only for performance. "
            "Use the download option for the full result."
        )
    cell_count = int(df.shape[0] * max(df.shape[1], 1))

    if allow_styling and len(df) <= MAX_STYLED_PREVIEW_ROWS and cell_count <= STYLER_MAX_SAFE_CELLS:
        try:
            st.dataframe(
                build_styled_table(df),
                use_container_width=use_container_width,
                height=height,
            )
            return
        except (KeyError, ValueError):
            st.dataframe(
                build_plain_display_table(df),
                use_container_width=use_container_width,
                height=height,
            )
            st.caption("Table styling was skipped for this view so the data could still be displayed safely.")
            return

    st.dataframe(
        build_plain_display_table(df),
        use_container_width=use_container_width,
        height=height,
    )
    if allow_styling and fallback_note and cell_count > STYLER_MAX_SAFE_CELLS:
        st.caption(fallback_note)


def prioritize_export_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_unified_review_output(df)
    priority_columns = [
        "loan_id",
        "lgNo",
        "appNo",
        "predicted_status",
        "status_confidence",
        "predicted_status_confidence",
        "confidence_score",
        "claim_probability",
        "guarantee_risk_level",
        "guarantee_recommendation",
        "guarantee_exposure_amount",
        "expected_claim_exposure",
        "exposure_score",
        "early_warning_indicator",
        "guarantee_review_queue",
        "model_support_signal",
        "model_confidence_status",
        "claimed_probability",
        "diagnostic_claimed_probability",
        "claim_risk_label",
        "risk_score",
        "score_badge",
        "final_review_recommendation",
        "recommendation_reasons",
        "recommended_next_actions",
        "data_quality_status",
        "review_flag",
        "mismatch_severity",
        "loan_health",
        "recommendation",
        "recommended_action",
        "review_priority",
        "review_risk_score",
        "review_risk_score_raw",
        "review_risk_level",
        "review_risk_explanation",
        "review_priority_rank",
        "review_priority_exposure",
        "rule_based_review_risk_score",
        "estimate_review_risk",
        "diagnostic_risk_level",
        "risk_label",
        "diagnostic_risk_score",
        "ai_risk_score",
        "claim_model_badge",
        "claim_model_message",
        "bank_risk_level",
        "review_alignment",
        "bank_ai_match",
        "risk_factors",
    ]
    ordered = [column for column in priority_columns if column in df.columns]
    remaining = [column for column in df.columns if column not in ordered]
    return df[ordered + remaining]


def _first_existing_series(df: pd.DataFrame, aliases: list[str], default: object = "") -> pd.Series:
    return get_first_available_series(df, aliases, default=default)


def _ratio_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator_values = pd.to_numeric(numerator, errors="coerce")
    denominator_values = pd.to_numeric(denominator, errors="coerce")
    return numerator_values.div(denominator_values.where(denominator_values != 0))


def build_business_batch_review_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create the officer-facing batch table/export without mutating technical prediction outputs."""
    internal = add_safe_review_support_columns(ensure_unified_review_output(df))
    rows = [row for _, row in internal.iterrows()]

    loan_amount = _first_existing_series(internal, ["loan_amount", "loanAmount", "related_loan_amount", "dashboard_loan_amount"], default=np.nan)
    guarantee_amount = _first_existing_series(
        internal,
        ["guarantee_amount", "guaranteeRequestInformation.totalGuaranteeAmount", "guaranteeAmount", "guaranteed_amount", "dashboard_guarantee_amount"],
        default=np.nan,
    )
    review_score = pd.to_numeric(
        _first_existing_series(internal, ["review_risk_score", "risk_score", "diagnostic_risk_score"], default=np.nan),
        errors="coerce",
    )
    risk_level = normalize_risk_series(
        _first_existing_series(internal, ["review_risk_level", "claim_risk_label", "diagnostic_risk_level"], default="Unavailable")
    )
    review_priority = [format_review_priority(value).replace(" Review Priority", " Priority") for value in review_score]
    main_risk_factors = ["; ".join(build_main_reason_list(row)) for row in rows]
    recommended_actions = [business_action_text(row) for row in rows]
    data_quality_flags = [business_data_quality_status(row) for row in rows]
    secondary_status = _first_existing_series(
        internal,
        ["review_status", "loan_status", "predicted_status", "status"],
        default="",
    )
    secondary_status_confidence = _first_existing_series(
        internal,
        ["predicted_status_confidence", "status_confidence", "confidence_score"],
        default=np.nan,
    )

    business = pd.DataFrame(
        {
            "Application ID": _first_existing_series(internal, ["appNo", "application_id", "guarantee_app_id", "loan_id", "dashboard_loan_id"], default=""),
            "Guarantee Number": _first_existing_series(internal, ["lgNo", "guarantee_number", "loan_account_number", "loan_id", "dashboard_loan_id"], default=""),
            "Borrower Name": _first_existing_series(
                internal,
                ["borrower_name", "borrowerName", "customer_name", "business_name", "applicant_name"],
                default="",
            ),
            "Borrower Type": _first_existing_series(internal, ["borrower_type", "borrowerType", "borrower_type_display"], default=""),
            "Sector": _first_existing_series(internal, ["business_sector", "business.businessSector", "sector", "business_sector_display"], default=""),
            "Loan Amount": pd.to_numeric(loan_amount, errors="coerce"),
            "Guarantee Amount": pd.to_numeric(guarantee_amount, errors="coerce"),
            "Guarantee Coverage Ratio": _ratio_series(guarantee_amount, loan_amount),
            "Loan-to-Guarantee Ratio": _ratio_series(loan_amount, guarantee_amount),
            "Tenure": _first_existing_series(
                internal,
                ["tenure", "guarantee_tenure_months", "guaranteeRequestInformation.guaranteeTenureMonths", "related_loan_tenure_months"],
                default=np.nan,
            ),
            "Review Risk Score (0-100)": review_score,
            "Review Priority": review_priority,
            "Risk Level": risk_level,
            "review_risk_score": review_score,
            "risk_category": risk_level,
            "review_priority": review_priority,
            "recommended_action": recommended_actions,
            "main_risk_factors": main_risk_factors,
            "data_quality_flag": data_quality_flags,
            "secondary_business_status": secondary_status,
            "secondary_status_confidence": secondary_status_confidence,
            "Loan Status / Review Status": secondary_status,
            "Main Risk Reasons": main_risk_factors,
            "Recommended Action": recommended_actions,
            "Data Quality Status": data_quality_flags,
            "Missing Information": ["; ".join(build_business_missing_information(row)) or "None" for row in rows],
            "Review Notes": _first_existing_series(internal, ["review_notes", "officer_notes", "notes"], default=""),
            "Created Date / Review Date": _first_existing_series(
                internal,
                ["review_date", "createdAt.$date", "created_date", "application_date"],
                default="",
            ),
        }
    )
    return business.loc[:, BUSINESS_BATCH_EXPORT_COLUMNS]


def build_business_portfolio_summary_frame(business_df: pd.DataFrame) -> pd.DataFrame:
    priority = business_df["Review Priority"].fillna("Low Priority")
    scores = pd.to_numeric(business_df["Review Risk Score (0-100)"], errors="coerce")
    exposure = pd.to_numeric(business_df["Guarantee Amount"], errors="coerce")
    return pd.DataFrame(
        [
            {"Metric": "Total Applications", "Value": int(len(business_df))},
            {"Metric": "High Priority Cases", "Value": int((priority == "High Priority").sum())},
            {"Metric": "Medium Priority Cases", "Value": int((priority == "Medium Priority").sum())},
            {"Metric": "Low Priority Cases", "Value": int((priority == "Low Priority").sum())},
            {"Metric": "Average Review Risk Score", "Value": round(float(scores.mean()), 1) if scores.notna().any() else np.nan},
            {"Metric": "Total Guarantee Exposure", "Value": round(float(exposure.sum()), 2) if exposure.notna().any() else 0.0},
        ]
    )


def build_business_column_guide_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [{"Column": column, "Description": BUSINESS_BATCH_COLUMN_GUIDE[column]} for column in BUSINESS_BATCH_EXPORT_COLUMNS]
    )


def build_business_excel_export(business_df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        business_df.to_excel(writer, sheet_name="Business Review Results", index=False)
        build_business_portfolio_summary_frame(business_df).to_excel(writer, sheet_name="Portfolio Summary", index=False)
        build_business_column_guide_frame().to_excel(writer, sheet_name="Column Guide", index=False)
    return output.getvalue()


def normalize_column_token(value: str) -> str:
    return "".join(character.lower() for character in str(value).strip() if character.isalnum())

def summarize_columns(columns: list[str], limit: int = 10) -> str:
    if not columns:
        return "None"
    shown = [f"`{column}`" for column in columns[:limit]]
    suffix = f" and {len(columns) - limit} more" if len(columns) > limit else ""
    return ", ".join(shown) + suffix


def build_upload_alias_map(schema_fields: list[dict[str, object]]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for field in schema_fields:
        canonical = str(field["name"])
        alias_map.setdefault(normalize_column_token(canonical), canonical)
        for alias in field.get("aliases", []):
            alias_map.setdefault(normalize_column_token(str(alias)), canonical)

    return alias_map


def build_batch_upload_schema(
    status_feature_metadata: dict,
    claim_feature_metadata: dict,
) -> dict[str, object]:
    schema_fields = status_feature_metadata.get("batch_schema_fields") or SIMPLIFIED_BATCH_SCHEMA_FIELDS
    accepted_source_columns = [str(field["name"]) for field in schema_fields]
    required_source_columns = [str(field["name"]) for field in schema_fields if field.get("required", True)]
    numeric_source_columns = [str(field["name"]) for field in schema_fields if field["type"] == "numeric"]
    date_source_columns = [str(field["name"]) for field in schema_fields if field["type"] == "date"]
    boolean_source_columns = [str(field["name"]) for field in schema_fields if field["type"] == "boolean"]
    categorical_source_columns = [str(field["name"]) for field in schema_fields if field["type"] == "categorical"]

    return {
        "accepted_source_columns": accepted_source_columns,
        "required_source_columns": required_source_columns,
        "numeric_source_columns": numeric_source_columns,
        "date_source_columns": date_source_columns,
        "boolean_source_columns": boolean_source_columns,
        "categorical_source_columns": categorical_source_columns,
        "schema_fields": schema_fields,
        "status_feature_order": status_feature_metadata.get("batch_model_input_columns", status_feature_metadata.get("all_columns", [])),
        "claim_feature_order": claim_feature_metadata.get("batch_model_input_columns", claim_feature_metadata.get("all_columns", [])),
        "alias_map": build_upload_alias_map(schema_fields),
    }


def _is_missing_like(value: object) -> bool:
    if isinstance(value, str) and value.strip().lower() in MISSING_VALUE_TOKENS:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        return False
    return False


def _non_missing_entries(series: pd.Series) -> pd.Series:
    return series[~series.apply(_is_missing_like)]


def _parse_boolean_series(series: pd.Series) -> pd.Series:
    true_values = {"true", "1", "yes", "y", "performing"}
    false_values = {"false", "0", "no", "n", "non-performing", "nonperforming"}

    def _parse(value: object):
        if _is_missing_like(value):
            return pd.NA
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in true_values:
            return True
        if normalized in false_values:
            return False
        return pd.NA

    return series.apply(_parse)


def _collect_invalid_column_values(
    df: pd.DataFrame,
    columns: list[str],
    parser,
) -> dict[str, dict[str, object]]:
    invalid_columns: dict[str, dict[str, object]] = {}

    for column in columns:
        if column not in df.columns:
            continue

        values = _non_missing_entries(df[column])
        if values.empty:
            continue

        coerced = parser(values)
        invalid_values = values[pd.isna(coerced)]
        if invalid_values.empty:
            continue

        examples: list[str] = []
        for value in invalid_values.astype(str).tolist():
            cleaned = value.strip()
            if cleaned and cleaned not in examples:
                examples.append(cleaned)
            if len(examples) == 3:
                break

        invalid_columns[column] = {
            "count": int(invalid_values.shape[0]),
            "examples": examples,
        }

    return invalid_columns


def load_uploaded_batch_frame(uploaded_file) -> pd.DataFrame:
    file_suffix = Path(uploaded_file.name).suffix.lower()
    uploaded_file.seek(0)

    if file_suffix == ".csv":
        return pd.read_csv(uploaded_file, low_memory=False)
    if file_suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)

    raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")


@st.cache_data(show_spinner=False)
def load_uploaded_batch_frame_cached(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Cache uploaded file parsing by file content, so widget reruns do not reread it."""
    file_suffix = Path(file_name).suffix.lower()
    buffer = BytesIO(file_bytes)
    if file_suffix == ".csv":
        return pd.read_csv(buffer, low_memory=False)
    if file_suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")


def validate_batch_upload_frame(
    raw_df: pd.DataFrame,
    upload_schema: dict[str, object],
) -> tuple[pd.DataFrame | None, dict[str, object]]:
    report: dict[str, object] = {
        "errors": [],
        "warnings": [],
        "renamed_columns": [],
        "ignored_columns": [],
        "missing_columns": [],
        "invalid_numeric_columns": {},
        "invalid_date_columns": {},
        "invalid_boolean_columns": {},
        "empty_required_columns": [],
        "partially_empty_columns": {},
        "matched_required_columns": 0,
        "required_column_count": len(upload_schema["required_source_columns"]),
    }

    working_df = raw_df.copy()
    non_blank_columns = [
        column for column in working_df.columns if str(column).strip() and not str(column).strip().lower().startswith("unnamed")
    ]
    working_df = working_df[non_blank_columns]
    working_df = working_df.dropna(how="all")

    if working_df.shape[1] == 0:
        report["errors"].append("The uploaded file has no usable columns.")
        return None, report

    if working_df.empty:
        report["errors"].append("The uploaded file is empty. Please upload a file with at least one loan record.")
        return None, report

    alias_map = upload_schema["alias_map"]
    accepted_source_columns = upload_schema["accepted_source_columns"]
    required_source_columns = upload_schema["required_source_columns"]
    accepted_source_column_set = set(accepted_source_columns)
    required_source_column_set = set(required_source_columns)
    renamed_columns: dict[object, str] = {}
    seen_columns: dict[str, str] = {}
    duplicate_columns: list[str] = []

    for original_column in working_df.columns:
        cleaned_column = str(original_column).strip()
        canonical_column = (
            cleaned_column
            if cleaned_column in required_source_column_set
            else alias_map.get(normalize_column_token(cleaned_column), cleaned_column)
        )
        renamed_columns[original_column] = canonical_column
        if canonical_column != cleaned_column:
            report["renamed_columns"].append((cleaned_column, canonical_column))

        if canonical_column in seen_columns:
            duplicate_columns.append(canonical_column)
        else:
            seen_columns[canonical_column] = cleaned_column

    if duplicate_columns:
        duplicate_list = ", ".join(f"`{column}`" for column in sorted(set(duplicate_columns)))
        report["errors"].append(
            f"Duplicate columns were found after normalization: {duplicate_list}. "
            "Please keep only one column for each required field."
        )
        return None, report

    working_df = working_df.rename(columns=renamed_columns)

    missing_columns = [column for column in required_source_columns if column not in working_df.columns]
    report["missing_columns"] = missing_columns
    report["matched_required_columns"] = len(required_source_columns) - len(missing_columns)

    if missing_columns:
        report["errors"].append(f"Missing required columns: {summarize_columns(missing_columns, limit=12)}")

    ignored_columns = [column for column in working_df.columns if column not in accepted_source_column_set]
    report["ignored_columns"] = ignored_columns
    working_df = working_df.drop(columns=ignored_columns, errors="ignore")

    invalid_numeric_columns = _collect_invalid_column_values(
        working_df,
        upload_schema["numeric_source_columns"],
        lambda values: pd.to_numeric(values, errors="coerce"),
    )
    invalid_date_columns = _collect_invalid_column_values(
        working_df,
        upload_schema["date_source_columns"],
        lambda values: pd.to_datetime(values, errors="coerce", utc=True, format="mixed"),
    )
    invalid_boolean_columns = _collect_invalid_column_values(
        working_df,
        upload_schema.get("boolean_source_columns", []),
        _parse_boolean_series,
    )

    report["invalid_numeric_columns"] = invalid_numeric_columns
    report["invalid_date_columns"] = invalid_date_columns
    report["invalid_boolean_columns"] = invalid_boolean_columns

    empty_required_columns = []
    partially_empty_columns: dict[str, int] = {}
    for column in required_source_columns:
        if column not in working_df.columns:
            continue
        missing_mask = working_df[column].apply(_is_missing_like)
        missing_count = int(missing_mask.sum())
        if missing_count == len(working_df):
            empty_required_columns.append(column)
        elif missing_count > 0:
            partially_empty_columns[column] = missing_count

    report["empty_required_columns"] = empty_required_columns
    report["partially_empty_columns"] = partially_empty_columns

    if empty_required_columns:
        report["errors"].append(
            f"Required columns contain only empty values: {summarize_columns(empty_required_columns, limit=12)}"
        )

    if invalid_numeric_columns:
        numeric_details = ", ".join(
            f"`{column}` ({details['count']} invalid; examples: {', '.join(details['examples'])})"
            for column, details in invalid_numeric_columns.items()
        )
        report["errors"].append(f"Invalid numeric values detected in: {numeric_details}")

    if invalid_date_columns:
        date_details = ", ".join(
            f"`{column}` ({details['count']} invalid; examples: {', '.join(details['examples'])})"
            for column, details in invalid_date_columns.items()
        )
        report["errors"].append(f"Invalid date values detected in: {date_details}")

    if invalid_boolean_columns:
        boolean_details = ", ".join(
            f"`{column}` ({details['count']} invalid; examples: {', '.join(details['examples'])})"
            for column, details in invalid_boolean_columns.items()
        )
        report["errors"].append(f"Invalid yes/no values detected in: {boolean_details}")

    if report["errors"]:
        return None, report

    validated_df = working_df.reindex(columns=accepted_source_columns).copy()
    return validated_df, report


def _normalize_category_series(series: pd.Series, casing: str = "title") -> pd.Series:
    normalized = series.apply(lambda value: pd.NA if _is_missing_like(value) else str(value).strip())
    if casing == "upper":
        return normalized.astype("string").str.upper()
    if casing == "lower":
        return normalized.astype("string").str.lower()
    if casing == "title":
        return normalized.astype("string").str.title()
    return normalized.astype("string")


def build_batch_feature_frame(
    batch_df: pd.DataFrame,
    feature_metadata: dict[str, object],
) -> pd.DataFrame:
    feature_df = build_batch_model_input_frame(batch_df)
    return align_to_training_schema(feature_df, feature_metadata)


def _predict_from_feature_frames(
    base_df: pd.DataFrame,
    X_status: pd.DataFrame,
    X_claim: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, float | None]:
    from src.modeling import predict_model_family

    try:
        status_artifacts = get_status_artifacts_for_app()
    except ArtifactLoadError as exc:
        raise RuntimeError(f"Status artifacts are unavailable: {exc}") from exc

    model = status_artifacts["model"]
    label_encoder = status_artifacts["label_encoder"]

    status_confidence = pd.Series(np.nan, index=X_status.index, dtype="float64")
    status_probability_matrix: np.ndarray | None = None
    status_probability_labels: list[str] | None = None

    if isinstance(model, dict) and model.get("model_type") == "two_stage_status_classifier":
        stage1_pred = pd.Series(model["stage1_pipeline"].predict(X_status), index=X_status.index, dtype="object")
        predictions = stage1_pred.copy()
        closed_mask = stage1_pred == "closed"

        if hasattr(model["stage1_pipeline"], "predict_proba"):
            stage1_proba = model["stage1_pipeline"].predict_proba(X_status)
            stage1_classes = list(model["stage1_pipeline"].classes_)
            stage1_index = {label: idx for idx, label in enumerate(stage1_classes)}
            status_confidence = pd.Series(
                [stage1_proba[row_idx, stage1_index.get(prediction, 0)] for row_idx, prediction in enumerate(stage1_pred)],
                index=X_status.index,
                dtype="float64",
            )

        if closed_mask.any():
            stage2_pred = model["stage2_pipeline"].predict(X_status.loc[closed_mask])
            predictions.loc[closed_mask] = stage2_pred
            if hasattr(model["stage1_pipeline"], "predict_proba") and hasattr(model["stage2_pipeline"], "predict_proba"):
                stage2_proba = model["stage2_pipeline"].predict_proba(X_status.loc[closed_mask])
                stage2_classes = list(model["stage2_pipeline"].classes_)
                stage2_index = {label: idx for idx, label in enumerate(stage2_classes)}
                closed_confidence = []
                closed_probabilities = status_confidence.loc[closed_mask].to_numpy()
                for row_idx, prediction in enumerate(stage2_pred):
                    stage2_class_index = stage2_index.get(prediction, 0)
                    closed_confidence.append(closed_probabilities[row_idx] * stage2_proba[row_idx, stage2_class_index])
                status_confidence.loc[closed_mask] = closed_confidence

        predictions = predictions.to_numpy()
    elif isinstance(model, dict) and model.get("family") == "catboost":
        pred_encoded, probability_matrix = predict_model_family(model, X_status)
        pred_encoded = np.asarray(pred_encoded).reshape(-1).astype(int)
        predictions = label_encoder.inverse_transform(pred_encoded)
        class_labels = np.asarray(model["model"].classes_).astype(int)
        status_probability_matrix = np.asarray(probability_matrix)
        status_probability_labels = resolve_status_class_labels(class_labels, label_encoder)
        class_index = {label: idx for idx, label in enumerate(class_labels)}
        status_confidence = pd.Series(
            [probability_matrix[row_idx, class_index.get(prediction, 0)] for row_idx, prediction in enumerate(pred_encoded)],
            index=X_status.index,
            dtype="float64",
        )
    else:
        pred_encoded = np.asarray(model.predict(X_status)).reshape(-1)
        if np.issubdtype(pred_encoded.dtype, np.number):
            pred_encoded = pred_encoded.astype(int)
            predictions = label_encoder.inverse_transform(pred_encoded)
        else:
            predictions = pred_encoded.astype(str)
        if hasattr(model, "predict_proba"):
            probability_matrix = model.predict_proba(X_status)
            model_classes = (
                list(model.named_steps["model"].classes_)
                if hasattr(model, "named_steps") and "model" in model.named_steps and hasattr(model.named_steps["model"], "classes_")
                else list(model.classes_)
            )
            status_probability_matrix = np.asarray(probability_matrix)
            status_probability_labels = resolve_status_class_labels(model_classes, label_encoder)
            class_index = {label: idx for idx, label in enumerate(model_classes)}
            status_confidence = pd.Series(
                [probability_matrix[row_idx, class_index.get(prediction, 0)] for row_idx, prediction in enumerate(pred_encoded)],
                index=X_status.index,
                dtype="float64",
            )

    predicted_statuses = normalize_text_series(pd.Series(predictions, index=X_status.index), casing="title")
    business_predictions = predicted_statuses.where(predicted_statuses.isin(STATUS_ORDER[:-1]), "Unknown")
    if status_probability_matrix is not None and status_probability_labels is not None:
        status_confidence = compute_business_status_confidence(
            status_probability_matrix,
            status_probability_labels,
            business_predictions,
        )

    result = base_df.copy()
    result["predicted_status"] = business_predictions
    result["predicted_status_confidence"] = status_confidence.clip(lower=0, upper=1).round(4)
    result["claim_model_training_status"] = claim_training_status_from_metrics(claim_metrics)
    result["claim_model_badge"] = claim_quality_badge_from_metrics(claim_metrics)
    result["claim_model_message"] = claim_quality_note(
        claim_available=claim_backend_ready,
        metrics=claim_metrics,
    )

    claim_threshold = None
    if X_claim is not None:
        try:
            claim_model = get_claim_artifacts_for_app()["model_bundle"]
        except ArtifactLoadError as exc:
            raise RuntimeError(f"Diagnostic risk artifacts are unavailable: {exc}") from exc
        if "estimator" in claim_model and "preprocessing" in claim_model:
            X_claim_prepared = transform_claim_features(X_claim, claim_model["preprocessing"])
            claim_probability = claim_model["estimator"].predict_proba(X_claim_prepared)[:, 1]
        else:
            claim_probability = claim_model["pipeline"].predict_proba(X_claim)[:, 1]
        claim_threshold = float(claim_model.get("decision_threshold", 0.5))
        claim_badge = str(claim_model.get("quality_badge", claim_quality_badge_from_metrics(claim_metrics)))
        claim_training_status = str(
            claim_model.get("training_status", claim_training_status_from_metrics(claim_metrics))
        )
        result["diagnostic_claimed_probability"] = claim_probability
        result["model_review_probability"] = result["diagnostic_claimed_probability"]
        result["model_support_signal"] = result["diagnostic_claimed_probability"]
        result["predicted_claim_risk"] = (claim_probability >= claim_threshold).astype(int)
        result["claimed_probability"] = result["diagnostic_claimed_probability"]
        result["claim_model_badge"] = claim_badge
        result["claim_model_training_status"] = claim_training_status
        result["claim_model_message"] = claim_quality_note(
            claim_available=True,
            metrics={**claim_metrics, "quality_badge": claim_badge, "training_status": claim_training_status},
        )
    else:
        result["diagnostic_claimed_probability"] = np.nan
        result["model_support_signal"] = np.nan
        result["diagnostic_risk_score"] = np.nan
        result["diagnostic_risk_level"] = "Unavailable"
        result["claimed_probability"] = np.nan
        result["risk_score"] = np.nan
        result["predicted_claim_risk"] = pd.NA
        result["claim_risk_label"] = "Unavailable"

    result = add_decision_support_outputs(
        result,
        model_probability_column="diagnostic_claimed_probability",
    )
    result["diagnostic_risk_score"] = pd.to_numeric(result["review_risk_score"], errors="coerce").round(1)
    result["risk_score"] = result["diagnostic_risk_score"]
    result["ai_risk_score"] = result["diagnostic_risk_score"]
    result["diagnostic_risk_level"] = result["review_risk_level"]
    result["claim_risk_label"] = result["review_risk_level"]
    result["risk_label"] = result["review_risk_level"]
    result["estimate_review_risk"] = result["estimate_review_risk"].astype("int64")
    result = add_safe_review_support_columns(result)

    risk_comparison = build_risk_comparison(
        get_series(result, "riskLevel", default="Unavailable"),
        get_diagnostic_risk_level_series(result, default="Unavailable"),
    )
    result["bank_risk_level"] = risk_comparison["bank_risk_level"]
    result["review_alignment"] = risk_comparison["review_alignment"]
    result["bank_ai_match"] = risk_comparison["bank_ai_match"]
    result["review_flag"] = risk_comparison["review_flag"]
    result["mismatch_severity"] = risk_comparison["mismatch_severity"]

    decision_support = build_decision_support(result)
    result["loan_health"] = decision_support["loan_health"]
    result["workflow_recommendation"] = decision_support["recommendation"]
    result["ai_risk_score"] = result.get("diagnostic_risk_score", pd.Series(np.nan, index=result.index))
    result["risk_label"] = result.get("diagnostic_risk_level", pd.Series("Unavailable", index=result.index))
    result["confidence_score"] = result["predicted_status_confidence"]
    result = add_safe_review_support_columns(result)

    return ensure_unified_review_output(result), claim_threshold


def predict_batch_template_records(batch_df: pd.DataFrame) -> tuple[pd.DataFrame, float | None]:
    status_feature_metadata = load_json(feature_columns_path)
    claim_feature_metadata = load_json(claim_feature_columns_path)

    shared_feature_frame = build_batch_model_input_frame(batch_df)
    X_status = align_to_training_schema(shared_feature_frame, status_feature_metadata)
    X_claim = (
        align_to_training_schema(shared_feature_frame, claim_feature_metadata)
        if claim_backend_ready and claim_feature_metadata
        else None
    )

    base_df = batch_df.copy()
    base_df["riskLevel"] = _normalize_category_series(
        get_series(batch_df, "bank_risk_level", default="Unknown"),
        casing="lower",
    )
    return _predict_from_feature_frames(base_df, X_status, X_claim)


@st.cache_data(show_spinner=False)
def predict_batch_template_records_cached(
    batch_df: pd.DataFrame,
    status_signature: int,
    claim_signature: int,
    feature_signature: int,
    claim_feature_signature: int,
) -> tuple[pd.DataFrame, float | None]:
    del status_signature, claim_signature, feature_signature, claim_feature_signature
    return predict_batch_template_records(batch_df)


@st.cache_data(show_spinner=False)
def build_portfolio_summary(
    df: pd.DataFrame,
    status_metrics: dict,
    claim_metrics: dict,
) -> dict[str, float | int | str | None]:
    total_loans = len(df)
    claim_risk_series = get_series(df, "claim_risk_display", default="Unavailable")
    claim_available = bool(
        len(df) > 0
        and (
            claim_risk_series.ne("Unavailable").any()
            or get_diagnostic_risk_score_series(df).notna().any()
        )
    )
    high_risk_loans = int((claim_risk_series == "High").sum()) if claim_available else None
    medium_risk_loans = int((claim_risk_series == "Medium").sum()) if claim_available else None
    low_risk_loans = int((claim_risk_series == "Low").sum()) if claim_available else None
    high_risk_pct = (
        float(high_risk_loans / total_loans)
        if total_loans and high_risk_loans is not None
        else np.nan
    )
    review_series_source = (
        df["review_flag_display"]
        if "review_flag_display" in df.columns
        else get_series(df, "review_flag", default="Needs Data")
    )
    review_needed_count = (
        int((normalize_text_series(review_series_source, casing="title") == "Review Needed").sum())
        if claim_available
        else None
    )
    average_risk_score = pd.to_numeric(
        get_diagnostic_risk_score_series(df),
        errors="coerce",
    ).mean() if claim_available else np.nan
    total_guaranteed_amount = pd.to_numeric(
        df.get("dashboard_guarantee_amount", df.get("dashboard_loan_amount", pd.Series(np.nan, index=df.index))),
        errors="coerce",
    ).sum(min_count=1)
    expected_claim_exposure = pd.to_numeric(
        df.get("expected_claim_exposure", pd.Series(np.nan, index=df.index)),
        errors="coerce",
    ).sum(min_count=1)
    high_risk_exposure = pd.to_numeric(
        df.loc[
            df.get("dashboard_risk_level", pd.Series("Unavailable", index=df.index)).eq("High"),
            "dashboard_guarantee_amount" if "dashboard_guarantee_amount" in df.columns else "dashboard_loan_amount",
        ]
        if "dashboard_guarantee_amount" in df.columns or "dashboard_loan_amount" in df.columns
        else pd.Series(np.nan, index=df.index),
        errors="coerce",
    ).sum(min_count=1)
    match_series = get_first_available_series(df, ["review_alignment_display", "bank_ai_match_display"], default="Unknown")
    valid_match_count = int(match_series.isin(["Match", "Mismatch"]).sum())
    mismatch_rate = (
        float((match_series.eq("Mismatch")).sum() / valid_match_count)
        if valid_match_count and claim_available
        else np.nan
    )
    key_fields = [
        "dashboard_guarantee_amount",
        "dashboard_risk_score",
        "dashboard_risk_level",
        "dashboard_recommendation",
    ]
    key_missing_rates = []
    for column in key_fields:
        if column not in df.columns:
            key_missing_rates.append(1.0)
            continue
        values = df[column]
        missing = values.isna() | values.astype(str).str.strip().str.lower().isin(
            {"", "unknown", "unavailable", "not available", "needs review", "nan", "none", "n/a"}
        )
        key_missing_rates.append(float(missing.mean()) if len(values) else 1.0)
    key_missing_rate = float(np.mean(key_missing_rates)) if key_missing_rates else 1.0
    audit = audit_dataset(df)
    missing_behavioral_rate = (
        len(audit.get("missing_behavioral_columns", [])) / len(audit.get("missing_behavioral_columns", []) + audit.get("available_behavioral_columns", []))
        if audit.get("missing_behavioral_columns") or audit.get("available_behavioral_columns")
        else 1.0
    )
    duplicate_rate = float(audit.get("duplicated_rows", 0) / total_loans) if total_loans else 0.0
    data_quality_score = float(
        np.clip(
            100.0
            - (key_missing_rate * 40.0)
            - (missing_behavioral_rate * 40.0)
            - (duplicate_rate * 20.0),
            0.0,
            100.0,
        )
    )

    return {
        "total_loans": total_loans,
        "high_risk_loans": high_risk_loans,
        "high_risk_pct": high_risk_pct,
        "medium_risk_loans": medium_risk_loans,
        "low_risk_loans": low_risk_loans,
        "review_needed_count": review_needed_count,
        "average_risk_score": average_risk_score,
        "total_loan_amount": float(total_guaranteed_amount) if pd.notna(total_guaranteed_amount) else np.nan,
        "total_guaranteed_amount": float(total_guaranteed_amount) if pd.notna(total_guaranteed_amount) else np.nan,
        "total_exposure_amount": float(total_guaranteed_amount) if pd.notna(total_guaranteed_amount) else np.nan,
        "expected_claim_exposure": float(expected_claim_exposure) if pd.notna(expected_claim_exposure) else np.nan,
        "high_risk_exposure": float(high_risk_exposure) if pd.notna(high_risk_exposure) else np.nan,
        "mismatch_rate": mismatch_rate,
        "data_quality_score": data_quality_score,
        "key_field_missing_rate": key_missing_rate,
        "missing_behavioral_feature_count": len(audit.get("missing_behavioral_columns", [])),
        "duplicated_rows": int(audit.get("duplicated_rows", 0)),
        "claim_available": claim_available,
        "weighted_f1": status_metrics.get("weighted_f1", status_metrics.get("f1_weighted", np.nan)),
        "roc_auc": claim_metrics.get("roc_auc", np.nan),
    }


def validate_single_input(
    loan_amount: float,
    outstanding_balance: float,
    total_guarantee_amount: float,
    created_date,
    maturity_date,
    expiry_date,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if loan_amount <= 0:
        errors.append("Loan Amount must be greater than zero.")
    if total_guarantee_amount <= 0:
        errors.append("Total Guarantee Amount must be greater than zero.")
    if maturity_date < created_date:
        errors.append("Maturity Date should be on or after the Created Date.")
    if expiry_date < created_date:
        errors.append("Expiry Date should be on or after the Created Date.")
    if outstanding_balance > loan_amount:
        warnings.append("Outstanding Balance is greater than Loan Amount. Please confirm the figures.")
    if total_guarantee_amount > loan_amount:
        warnings.append("Total Guarantee Amount is greater than Loan Amount. Please confirm the guarantee setup.")

    return errors, warnings


st.set_page_config(page_title="Guarantee Risk Review Platform", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --bg-1: #0b0f14;
        --bg-2: #0e1117;
        --bg-3: #131a22;
        --card-1: rgba(18, 24, 33, 0.96);
        --card-2: rgba(14, 19, 27, 0.98);
        --border: rgba(112, 133, 156, 0.20);
        --text-main: #edf3f8;
        --text-muted: #9caabc;
        --brand: #22c55e;
        --brand-soft: #8ce5ae;
        --brand-deep: #15803d;
        --brand-glow: rgba(34, 197, 94, 0.16);
        --success: #22c55e;
        --warning: #f59e0b;
        --danger: #ef4444;
        --info: #38bdf8;
        --neutral: #94a3b8;
    }
    .stApp {
        background:
            radial-gradient(circle at top right, rgba(34, 197, 94, 0.09), transparent 24%),
            radial-gradient(circle at left top, rgba(56, 189, 248, 0.05), transparent 26%),
            linear-gradient(180deg, var(--bg-2) 0%, var(--bg-1) 100%);
        color: var(--text-main);
        font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    }
    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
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
        border: 1px solid rgba(112, 133, 156, 0.20);
        border-radius: 26px;
        padding: 1rem 1.2rem 0.95rem;
        box-shadow: 0 20px 48px rgba(2, 8, 13, 0.28);
        margin-bottom: 0.9rem;
        overflow: hidden;
    }
    .hero-layout {
        display: grid;
        grid-template-columns: minmax(0, 1.2fr) minmax(340px, 0.95fr);
        gap: 1rem;
        align-items: start;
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
        font-size: 1.55rem;
        line-height: 1.15;
        font-weight: 750;
        color: #f8fbfe;
        margin-bottom: 0.42rem;
    }
    .hero-subtitle {
        color: #bfd6c9;
        max-width: 42rem;
        line-height: 1.45;
        font-size: 0.96rem;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.72rem;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.34rem 0.64rem;
        border-radius: 999px;
        border: 1px solid rgba(135, 227, 184, 0.18);
        background: rgba(24, 183, 119, 0.10);
        color: #def8ea;
        font-size: 0.84rem;
        transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
    }
    .hero-pill:hover {
        transform: translateY(-1px);
        border-color: rgba(135, 227, 184, 0.36);
        background: rgba(24, 183, 119, 0.16);
    }
    .hero-guide-grid {
        display: grid;
        grid-template-columns: 1fr;
        gap: 0.65rem;
        margin-top: 0.55rem;
    }
    .hero-side__title {
        color: #f4f9fd;
        font-size: 0.95rem;
        font-weight: 720;
        margin-top: 0.18rem;
    }
    .hero-guide-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 18px;
        padding: 0.72rem 0.82rem;
        min-height: auto;
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .hero-guide-card:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.24);
        box-shadow: 0 10px 24px rgba(3, 12, 9, 0.18);
    }
    .hero-guide-card__label {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.24rem;
    }
    .hero-guide-card__title {
        color: #f6fbf8;
        font-size: 0.98rem;
        font-weight: 720;
        line-height: 1.25;
    }
    .hero-guide-card__body {
        color: #b8cdc1;
        font-size: 0.88rem;
        line-height: 1.42;
        margin-top: 0.26rem;
    }
    .hero-note {
        margin-top: 0.72rem;
        border: 1px solid rgba(24, 183, 119, 0.16);
        border-radius: 16px;
        background: rgba(24, 183, 119, 0.06);
        color: #d8f6e5;
        line-height: 1.45;
        font-size: 0.88rem;
        padding: 0.72rem 0.8rem;
    }
    .summary-card {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 1rem 1rem 1.1rem;
        min-height: 138px;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.22);
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .summary-card:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.22);
        box-shadow: 0 14px 30px rgba(2, 8, 13, 0.24);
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
        font-size: 1.9rem;
        font-weight: 760;
        margin-top: 0.45rem;
    }
    .summary-card__subtitle {
        color: #a7beb1;
        font-size: 0.93rem;
        line-height: 1.45;
        margin-top: 0.52rem;
    }
    .summary-card--success {
        box-shadow: inset 0 4px 0 0 rgba(16, 185, 129, 0.95), 0 12px 30px rgba(2, 8, 13, 0.24);
    }
    .summary-card--warning {
        box-shadow: inset 0 4px 0 0 rgba(245, 158, 11, 0.95), 0 12px 30px rgba(2, 8, 13, 0.24);
    }
    .summary-card--danger {
        box-shadow: inset 0 4px 0 0 rgba(239, 68, 68, 0.95), 0 12px 30px rgba(2, 8, 13, 0.24);
    }
    .summary-card--neutral {
        box-shadow: inset 0 4px 0 0 rgba(148, 163, 184, 0.95), 0 12px 30px rgba(2, 8, 13, 0.24);
    }
    .dashboard-header-card {
        display: grid;
        grid-template-columns: minmax(0, 1.6fr) minmax(300px, 0.9fr);
        gap: 1rem;
        background: linear-gradient(135deg, rgba(18, 24, 33, 0.98), rgba(13, 21, 28, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.16);
        border-radius: 24px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 1rem;
        box-shadow: 0 14px 30px rgba(2, 8, 13, 0.20);
    }
    .dashboard-header-card__eyebrow {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.72rem;
        font-weight: 760;
    }
    .dashboard-header-card__title {
        color: #f8fbfe;
        font-size: clamp(1.25rem, 2vw, 1.7rem);
        font-weight: 760;
        margin-top: 0.28rem;
    }
    .dashboard-header-card__subtitle {
        color: #c2d3de;
        line-height: 1.5;
        margin-top: 0.34rem;
    }
    .dashboard-header-card__pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.42rem;
        margin-top: 0.8rem;
    }
    .dashboard-header-card__pills span {
        color: #d7e4ec;
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 999px;
        padding: 0.32rem 0.62rem;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .dashboard-header-card__pills span.is-active {
        color: #ffffff;
        background: rgba(24, 183, 119, 0.18);
        border-color: rgba(135, 227, 184, 0.34);
    }
    .dashboard-header-card__pills span.is-neutral {
        color: #fde68a;
        border-color: rgba(245, 158, 11, 0.20);
        background: rgba(245, 158, 11, 0.08);
    }
    .dashboard-header-card__meta {
        display: grid;
        grid-template-columns: 1fr;
        gap: 0.65rem;
    }
    .dashboard-header-card__meta div {
        border: 1px solid rgba(112, 133, 156, 0.14);
        background: rgba(255, 255, 255, 0.025);
        border-radius: 16px;
        padding: 0.7rem 0.75rem;
    }
    .dashboard-header-card__meta span {
        display: block;
        color: #9fb2c0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.7rem;
        font-weight: 730;
    }
    .dashboard-header-card__meta strong {
        display: block;
        color: #f8fbfe;
        margin-top: 0.28rem;
        font-size: 0.92rem;
    }
    .landing-kpi-grid {
        display: grid;
        gap: 0.78rem;
        margin-bottom: 0.78rem;
    }
    .landing-kpi-grid--primary {
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }
    .landing-kpi-grid--secondary {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        margin-bottom: 1rem;
    }
    .landing-kpi {
        min-height: 112px;
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 20px;
        padding: 0.88rem 0.95rem;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.18);
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }
    .landing-kpi:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.22);
        box-shadow: 0 14px 28px rgba(2, 8, 13, 0.22);
    }
    .landing-kpi--success {
        box-shadow: inset 0 3px 0 rgba(16, 185, 129, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .landing-kpi--warning {
        box-shadow: inset 0 3px 0 rgba(245, 158, 11, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .landing-kpi--danger {
        box-shadow: inset 0 3px 0 rgba(239, 68, 68, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .landing-kpi--neutral {
        box-shadow: inset 0 3px 0 rgba(148, 163, 184, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .landing-kpi span {
        display: block;
        color: #9fb2c0;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        font-size: 0.74rem;
        font-weight: 740;
    }
    .landing-kpi strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.65rem;
        line-height: 1.1;
        margin-top: 0.4rem;
    }
    .landing-kpi small {
        display: block;
        color: #b8c9d6;
        font-size: 0.88rem;
        line-height: 1.35;
        margin-top: 0.34rem;
    }
    .monitoring-kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.78rem;
        margin: 0.72rem 0 1rem;
    }
    .monitoring-kpi-grid .landing-kpi {
        min-height: 118px;
    }
    .monitoring-kpi-grid .landing-kpi strong {
        white-space: nowrap;
        font-size: clamp(1.2rem, 1.55vw, 1.65rem);
    }
    .active-filter-bar {
        display: flex;
        align-items: flex-start;
        gap: 0.7rem;
        border: 1px solid rgba(24, 183, 119, 0.14);
        border-radius: 18px;
        padding: 0.68rem 0.78rem;
        background: rgba(24, 183, 119, 0.045);
        margin: 0.35rem 0 0.9rem;
    }
    .active-filter-bar strong {
        flex: 0 0 auto;
        color: var(--brand-soft);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding-top: 0.28rem;
    }
    .active-filter-bar div {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .active-filter-bar span,
    .active-filter-bar em {
        border-radius: 999px;
        border: 1px solid rgba(112, 133, 156, 0.14);
        background: rgba(255, 255, 255, 0.025);
        color: #d7e4ec;
        font-size: 0.84rem;
        font-style: normal;
        padding: 0.3rem 0.56rem;
    }
    .active-filter-bar span.is-low {
        color: #a7f3d0;
        border-color: rgba(16, 185, 129, 0.24);
        background: rgba(16, 185, 129, 0.12);
    }
    .active-filter-bar span.is-medium {
        color: #fde68a;
        border-color: rgba(245, 158, 11, 0.24);
        background: rgba(245, 158, 11, 0.12);
    }
    .active-filter-bar span.is-high {
        color: #fecaca;
        border-color: rgba(239, 68, 68, 0.24);
        background: rgba(239, 68, 68, 0.12);
    }
    .analytics-section-label {
        display: inline-flex;
        border-radius: 999px;
        color: #def8ea;
        background: rgba(24, 183, 119, 0.08);
        border: 1px solid rgba(24, 183, 119, 0.18);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.74rem;
        font-weight: 740;
        padding: 0.32rem 0.62rem;
        margin: 0.15rem 0 0.55rem;
    }
    .overview-kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 0.95rem;
    }
    .overview-kpi {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 20px;
        padding: 0.9rem 1rem;
        min-height: 118px;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.20);
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }
    .overview-kpi:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.22);
        box-shadow: 0 14px 28px rgba(2, 8, 13, 0.24);
    }
    .overview-kpi--success {
        box-shadow: inset 0 3px 0 rgba(16, 185, 129, 0.95), 0 10px 24px rgba(2, 8, 13, 0.20);
    }
    .overview-kpi--warning {
        box-shadow: inset 0 3px 0 rgba(245, 158, 11, 0.95), 0 10px 24px rgba(2, 8, 13, 0.20);
    }
    .overview-kpi--danger {
        box-shadow: inset 0 3px 0 rgba(239, 68, 68, 0.95), 0 10px 24px rgba(2, 8, 13, 0.20);
    }
    .overview-kpi--neutral {
        box-shadow: inset 0 3px 0 rgba(148, 163, 184, 0.95), 0 10px 24px rgba(2, 8, 13, 0.20);
    }
    .overview-kpi__top {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .overview-kpi__top span {
        width: 1.4rem;
        height: 1.4rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        background: rgba(24, 183, 119, 0.10);
        color: var(--brand-soft);
        font-size: 0.82rem;
        font-weight: 760;
    }
    .overview-kpi__top em {
        color: #a8bfb2;
        font-size: 0.76rem;
        font-style: normal;
        font-weight: 740;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    .overview-kpi strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.8rem;
        line-height: 1.05;
        margin-top: 0.55rem;
    }
    .overview-kpi small {
        display: block;
        color: #b8c9d6;
        font-size: 0.9rem;
        margin-top: 0.35rem;
    }
    .batch-review-kpi-grid {
        margin-top: 0.2rem;
        margin-bottom: 1.1rem;
    }
    .overview-guidance-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
    }
    .overview-guidance {
        min-height: 230px;
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.97), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 22px;
        padding: 1rem 1.05rem;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.18);
        transition: transform 0.16s ease, border-color 0.16s ease;
    }
    .overview-guidance:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.20);
    }
    .overview-guidance--warning {
        box-shadow: inset 0 3px 0 rgba(245, 158, 11, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .overview-guidance__badge {
        display: inline-flex;
        border-radius: 999px;
        background: rgba(24, 183, 119, 0.08);
        border: 1px solid rgba(24, 183, 119, 0.18);
        color: #def8ea;
        font-size: 0.74rem;
        font-weight: 740;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.3rem 0.56rem;
    }
    .overview-guidance__title {
        color: #f4f9fd;
        font-size: 1.06rem;
        font-weight: 730;
        margin-top: 0.68rem;
    }
    .overview-guidance ul {
        margin: 0.72rem 0 0 1.05rem;
        padding: 0;
        color: #c7d5e1;
        line-height: 1.5;
        font-size: 0.94rem;
    }
    .overview-guidance li {
        margin-bottom: 0.48rem;
    }
    .panel-header {
        margin: 0.2rem 0 0.9rem;
        padding-left: 0.2rem;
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
        font-size: 1.35rem;
        font-weight: 730;
        margin-bottom: 0.25rem;
    }
    .panel-header__subtitle {
        color: #a8bfb2;
        font-size: 0.96rem;
        line-height: 1.55;
    }
    .info-card {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.97), rgba(14, 19, 27, 0.98));
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 1rem 1.1rem;
        min-height: 100%;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.20);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .info-card:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.22);
    }
    .info-card__title {
        color: #f4f9fd;
        font-size: 1rem;
        font-weight: 720;
        margin-bottom: 0.5rem;
    }
    .info-card__body {
        color: #c7d5e1;
        line-height: 1.6;
        font-size: 0.95rem;
    }
    .info-card__body code {
        color: #e5fff1;
    }
    .file-type-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.48rem;
        margin-bottom: 0.75rem;
    }
    .file-type-badges span {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        border: 1px solid rgba(24, 183, 119, 0.18);
        background: rgba(24, 183, 119, 0.08);
        color: #def8ea;
        font-size: 0.84rem;
        font-weight: 700;
        padding: 0.34rem 0.62rem;
    }
    .upload-rule-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.58rem;
    }
    .upload-rule-grid div {
        position: relative;
        border: 1px solid rgba(112, 133, 156, 0.10);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.018);
        padding: 0.68rem 0.72rem 0.68rem 2.45rem;
        min-height: 72px;
    }
    .upload-rule-grid span {
        position: absolute;
        left: 0.72rem;
        top: 0.72rem;
        width: 1.32rem;
        height: 1.32rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: #def8ea;
        background: rgba(24, 183, 119, 0.14);
        font-size: 0.68rem;
        font-weight: 760;
    }
    .upload-rule-grid strong {
        display: block;
        color: #f8fbfe;
        font-size: 0.94rem;
        line-height: 1.28;
    }
    .upload-rule-grid em {
        display: block;
        color: #b8c9d6;
        font-size: 0.86rem;
        font-style: normal;
        line-height: 1.35;
        margin-top: 0.18rem;
    }
    .template-stat-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.58rem;
        margin-bottom: 0.75rem;
    }
    .template-stat-grid div {
        background: rgba(255, 255, 255, 0.018);
        border: 1px solid rgba(112, 133, 156, 0.10);
        border-radius: 16px;
        padding: 0.72rem;
        min-height: 78px;
    }
    .template-stat-grid span {
        display: block;
        color: #95adbf;
        font-size: 0.74rem;
        line-height: 1.3;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .template-stat-grid strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.25rem;
        margin-top: 0.24rem;
    }
    .template-note {
        color: #c7d5e1;
        font-size: 0.94rem;
        line-height: 1.5;
        margin: 0.62rem 0 0;
    }
    .batch-output-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.7rem;
    }
    .batch-output-note {
        color: #b8c9d6;
        font-size: 0.94rem;
        line-height: 1.5;
        margin: 0 0 0.75rem;
    }
    .batch-output-grid div {
        min-height: 92px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 0.42rem;
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 18px;
        background:
            radial-gradient(circle at top, rgba(24, 183, 119, 0.09), transparent 62%),
            rgba(255, 255, 255, 0.018);
        padding: 0.72rem;
        text-align: center;
        transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
    }
    .batch-output-grid div:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.20);
        background:
            radial-gradient(circle at top, rgba(24, 183, 119, 0.14), transparent 62%),
            rgba(34, 197, 94, 0.035);
    }
    .batch-output-grid span {
        color: var(--brand-soft);
        font-size: 1.05rem;
        line-height: 1;
    }
    .batch-output-grid strong {
        color: #edf6fd;
        font-size: 0.94rem;
        font-weight: 710;
        line-height: 1.3;
    }
    .info-card--success {
        box-shadow: inset 0 3px 0 0 rgba(16, 185, 129, 0.95), 0 12px 28px rgba(2, 8, 13, 0.22);
    }
    .info-card--warning {
        box-shadow: inset 0 3px 0 0 rgba(245, 158, 11, 0.95), 0 12px 28px rgba(2, 8, 13, 0.22);
    }
    .info-card--danger {
        box-shadow: inset 0 3px 0 0 rgba(239, 68, 68, 0.95), 0 12px 28px rgba(2, 8, 13, 0.22);
    }
    .info-card--neutral {
        box-shadow: inset 0 3px 0 0 rgba(24, 183, 119, 0.72), 0 12px 28px rgba(2, 8, 13, 0.22);
    }
    .clean-list {
        margin: 0.5rem 0 0 1.1rem;
        padding: 0;
    }
    .clean-list li {
        margin-bottom: 0.45rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.7rem;
        border-radius: 999px;
        border: 1px solid transparent;
        font-size: 0.88rem;
        font-weight: 700;
    }
    .badge__icon {
        width: 0.62rem;
        height: 0.62rem;
        border-radius: 999px;
        background: currentColor;
        box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.06);
        flex: 0 0 auto;
    }
    .badge--success {
        color: #a7f3d0;
        background: rgba(16, 185, 129, 0.12);
        border-color: rgba(16, 185, 129, 0.22);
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
        color: #d5e2ec;
        background: rgba(24, 183, 119, 0.08);
        border-color: rgba(24, 183, 119, 0.18);
    }
    .business-review {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 22px;
        padding: 1.25rem;
        margin: 0.35rem 0 1rem;
        box-shadow: 0 16px 34px rgba(2, 8, 13, 0.24);
    }
    .business-review--success {
        box-shadow: inset 0 4px 0 0 rgba(16, 185, 129, 0.95), 0 18px 38px rgba(2, 8, 13, 0.28);
    }
    .business-review--warning {
        box-shadow: inset 0 4px 0 0 rgba(245, 158, 11, 0.95), 0 18px 38px rgba(2, 8, 13, 0.28);
    }
    .business-review--danger {
        border-color: rgba(245, 158, 11, 0.28);
        box-shadow: inset 0 4px 0 0 rgba(245, 158, 11, 0.95), 0 18px 38px rgba(2, 8, 13, 0.28);
    }
    .business-review--neutral {
        box-shadow: inset 0 4px 0 0 rgba(24, 183, 119, 0.72), 0 18px 38px rgba(2, 8, 13, 0.28);
    }
    .business-review__header {
        display: grid;
        grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.55fr);
        gap: 1rem;
        align-items: stretch;
        margin-bottom: 1rem;
    }
    .business-review__hero-copy,
    .business-review__score,
    .business-review__kpi-card,
    .business-review__detail-column {
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.022);
    }
    .business-review__hero-copy {
        padding: 1rem 1.1rem;
        min-width: 0;
    }
    .business-review__eyebrow {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.72rem;
        font-weight: 760;
        margin-bottom: 0.35rem;
    }
    .business-review__priority {
        color: #f8fbfe;
        font-size: clamp(1.45rem, 2vw, 1.9rem);
        font-weight: 780;
        line-height: 1.16;
        overflow-wrap: anywhere;
    }
    .business-review__subtitle {
        color: #b8c9d6;
        font-size: 0.95rem;
        line-height: 1.45;
        margin-top: 0.5rem;
        max-width: 58rem;
    }
    .business-review__score {
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 1rem 1.05rem;
        min-height: 132px;
        border-color: rgba(245, 158, 11, 0.28);
    }
    .business-review__score span,
    .business-review__score em {
        display: block;
        color: #95adbf;
        font-size: 0.82rem;
        font-style: normal;
        line-height: 1.45;
    }
    .business-review__score strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.5rem;
        margin: 0.2rem 0;
        line-height: 1.16;
    }
    .business-review__indicator-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .business-review__kpi-card {
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        min-height: 112px;
        padding: 0.85rem 0.95rem;
        overflow: hidden;
    }
    .business-review__indicator-grid span {
        display: block;
        color: #95adbf;
        font-size: 0.76rem;
        font-weight: 740;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .business-review__indicator-grid strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.04rem;
        margin-top: 0.32rem;
        line-height: 1.28;
        overflow-wrap: anywhere;
    }
    .business-review__recommendation {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        align-items: center;
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 18px;
        padding: 0.85rem 1rem;
        background: rgba(24, 183, 119, 0.07);
        margin-bottom: 0.9rem;
    }
    .business-review__recommendation span {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.78rem;
        font-weight: 760;
    }
    .business-review__recommendation strong {
        color: #f8fbfe;
        font-size: 1.05rem;
        text-align: right;
    }
    .business-review__grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.85rem;
        margin-top: 0.85rem;
    }
    .business-review__detail-column {
        padding: 1rem;
        min-width: 0;
        min-height: 100%;
    }
    .business-review__column-title {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.78rem;
        font-weight: 780;
        margin-bottom: 0.85rem;
    }
    .business-review__detail-block {
        padding: 0.85rem 0;
        border-top: 1px solid rgba(112, 133, 156, 0.11);
    }
    .business-review__detail-block:first-of-type {
        padding-top: 0;
        border-top: 0;
    }
    .business-review__detail-block:last-child {
        padding-bottom: 0;
    }
    .business-review__title {
        color: #d8f6e5;
        font-size: 0.9rem;
        font-weight: 760;
        margin-bottom: 0.55rem;
    }
    .business-review ol,
    .business-review ul {
        margin: 0 0 0 1.1rem;
        padding: 0;
        color: #c7d5e1;
        line-height: 1.55;
        font-size: 0.94rem;
        overflow-wrap: anywhere;
    }
    .business-review li {
        margin-bottom: 0.38rem;
    }
    .business-review__reliability {
        display: inline-flex;
        color: #d8f6e5;
        border: 1px solid rgba(24, 183, 119, 0.18);
        border-radius: 999px;
        background: rgba(24, 183, 119, 0.08);
        padding: 0.28rem 0.62rem;
        margin-bottom: 0.55rem;
        font-size: 0.86rem;
        font-weight: 740;
    }
    .business-review__disclaimer {
        margin-top: 0.85rem;
        border: 1px solid rgba(245, 158, 11, 0.22);
        border-radius: 16px;
        background: rgba(245, 158, 11, 0.08);
        color: #fdecc2;
        line-height: 1.5;
        padding: 0.78rem 0.9rem;
        font-size: 0.92rem;
    }
    .business-review__checks {
        margin-left: 0 !important;
        list-style: none;
    }
    .business-review__checks li {
        display: flex;
        justify-content: space-between;
        gap: 0.75rem;
        border-bottom: 1px solid rgba(112, 133, 156, 0.10);
        padding-bottom: 0.35rem;
    }
    .business-review__checks li:last-child {
        border-bottom: 0;
        padding-bottom: 0;
    }
    .business-review__checks strong {
        color: #f8fbfe;
    }
    .single-context {
        display: grid;
        grid-template-columns: minmax(340px, 1.15fr) minmax(360px, 1fr);
        gap: 1.1rem;
        margin: 1rem 0 1.15rem;
    }
    .single-context__left,
    .single-context__right {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 22px;
        padding: 1.05rem;
        box-shadow: 0 12px 28px rgba(2, 8, 13, 0.22);
    }
    .single-context__right {
        box-shadow: inset 0 4px 0 0 rgba(24, 183, 119, 0.86), 0 14px 30px rgba(2, 8, 13, 0.24);
    }
    .single-context__eyebrow {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.11em;
        font-size: 0.74rem;
        font-weight: 780;
        margin-bottom: 0.8rem;
    }
    .single-context__decision {
        border: 1px solid rgba(24, 183, 119, 0.20);
        border-radius: 20px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.85rem;
        background: rgba(24, 183, 119, 0.08);
    }
    .single-context__decision span {
        display: block;
        color: var(--brand-soft);
        font-size: 0.78rem;
        font-weight: 760;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .single-context__decision strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.45rem;
        line-height: 1.18;
        margin-top: 0.38rem;
    }
    .context-tile-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
    }
    .context-tile {
        min-height: 92px;
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 18px;
        padding: 0.85rem;
        background: rgba(255, 255, 255, 0.02);
        overflow-wrap: anywhere;
    }
    .context-tile--success {
        border-color: rgba(16, 185, 129, 0.22);
        background: rgba(16, 185, 129, 0.06);
    }
    .context-tile--warning {
        border-color: rgba(245, 158, 11, 0.24);
        background: rgba(245, 158, 11, 0.06);
    }
    .context-tile--danger {
        border-color: rgba(239, 68, 68, 0.24);
        background: rgba(239, 68, 68, 0.06);
    }
    .context-tile span {
        display: block;
        color: #99adbd;
        font-size: 0.78rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .context-tile strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.35rem;
        line-height: 1.12;
        margin-top: 0.42rem;
    }
    .context-row-stack {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.65rem;
    }
    .context-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.65rem;
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 16px;
        padding: 0.72rem 0.8rem;
        background: rgba(255, 255, 255, 0.018);
    }
    .context-row span:first-child {
        color: #b8c9d6;
        font-weight: 680;
    }
    .context-note {
        margin-top: 0.8rem;
        border: 1px solid rgba(24, 183, 119, 0.16);
        border-radius: 16px;
        padding: 0.82rem 0.9rem;
        background: rgba(24, 183, 119, 0.06);
    }
    .context-note--muted {
        border-color: rgba(148, 163, 184, 0.14);
        background: rgba(148, 163, 184, 0.055);
    }
    .context-note strong {
        display: block;
        color: #d8f6e5;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.35rem;
    }
    .context-note span {
        color: #c7d5e1;
        line-height: 1.55;
    }
    .result-panel {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 26px;
        padding: 1.5rem;
        margin: 0.35rem 0 1rem;
        box-shadow: 0 16px 34px rgba(2, 8, 13, 0.24);
    }
    .result-panel--success {
        box-shadow: inset 0 4px 0 0 rgba(16, 185, 129, 0.95), 0 20px 45px rgba(2, 8, 13, 0.32);
    }
    .result-panel--warning {
        box-shadow: inset 0 4px 0 0 rgba(245, 158, 11, 0.95), 0 20px 45px rgba(2, 8, 13, 0.32);
    }
    .result-panel--danger {
        box-shadow: inset 0 4px 0 0 rgba(239, 68, 68, 0.95), 0 20px 45px rgba(2, 8, 13, 0.32);
    }
    .result-panel--neutral {
        box-shadow: inset 0 4px 0 0 rgba(148, 163, 184, 0.95), 0 20px 45px rgba(2, 8, 13, 0.32);
    }
    .result-panel__eyebrow {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.16em;
        text-align: center;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .result-panel__status {
        color: #f8fbfe;
        text-align: center;
        font-size: 2.55rem;
        font-weight: 780;
        line-height: 1.08;
        margin-bottom: 0.35rem;
    }
    .result-panel__action {
        color: #d8f6e5;
        text-align: center;
        font-size: 1.08rem;
        font-weight: 720;
        margin-bottom: 0.95rem;
    }
    .result-panel__badges {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-bottom: 0.65rem;
    }
    .result-panel__helper {
        color: #a8bfb2;
        text-align: center;
        font-size: 0.92rem;
        margin-bottom: 1.1rem;
    }
    .result-panel__kpis {
        margin-bottom: 1rem;
    }
    .result-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.85rem;
        margin-top: 0.6rem;
    }
    .result-sections {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 1rem;
        margin-top: 0.75rem;
    }
    .result-sections--balanced {
        grid-template-columns: repeat(3, minmax(0, 1fr));
        align-items: stretch;
    }
    .result-section {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 18px;
        padding: 1rem;
        transition: transform 0.16s ease, border-color 0.16s ease;
    }
    .result-section--featured {
        grid-column: span 2;
        background: rgba(24, 183, 119, 0.055);
        border-color: rgba(24, 183, 119, 0.18);
        padding: 1.15rem;
    }
    .result-section:hover {
        transform: translateY(-2px);
        border-color: rgba(140, 229, 174, 0.22);
    }
    .result-section__kicker {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .result-section__title {
        color: #f8fbfe;
        font-size: 1.42rem;
        font-weight: 760;
        line-height: 1.2;
    }
    .result-section__body {
        color: #b8c9d6;
        line-height: 1.6;
        font-size: 0.94rem;
        margin-top: 0.45rem;
    }
    .data-tile {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 18px;
        padding: 0.85rem 0.9rem;
        transition: border-color 0.16s ease, background 0.16s ease;
    }
    .data-tile:hover {
        border-color: rgba(140, 229, 174, 0.24);
        background: rgba(34, 197, 94, 0.05);
    }
    .data-tile span {
        display: block;
        color: #95adbf;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .data-tile strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.1rem;
        margin-top: 0.38rem;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }
    .risk-gauge {
        margin-top: 0.75rem;
    }
    .risk-gauge__track {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.45rem;
    }
    .risk-gauge__segment {
        border: 1px solid rgba(112, 133, 156, 0.12);
        border-radius: 999px;
        padding: 0.58rem 0.7rem;
        color: #90a7b8;
        text-align: center;
        font-size: 0.84rem;
        font-weight: 720;
        background: rgba(255, 255, 255, 0.018);
    }
    .risk-gauge__segment--low.risk-gauge__segment--active {
        color: #a7f3d0;
        border-color: rgba(16, 185, 129, 0.24);
        background: rgba(16, 185, 129, 0.14);
    }
    .risk-gauge__segment--medium.risk-gauge__segment--active {
        color: #fde68a;
        border-color: rgba(245, 158, 11, 0.24);
        background: rgba(245, 158, 11, 0.14);
    }
    .risk-gauge__segment--high.risk-gauge__segment--active {
        color: #fecaca;
        border-color: rgba(239, 68, 68, 0.24);
        background: rgba(239, 68, 68, 0.14);
    }
    .risk-gauge__caption {
        color: #b8c9d6;
        font-size: 0.92rem;
        margin-top: 0.7rem;
    }
    .risk-gauge__caption strong {
        color: #f8fbfe;
    }
    .risk-driver-list {
        margin: 0.8rem 0 0 1.15rem;
        padding: 0;
        color: #d7e4ec;
        line-height: 1.65;
    }
    .risk-driver-list li {
        margin-bottom: 0.35rem;
    }
    .operations-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.7rem;
        margin-top: 0.55rem;
    }
    .operation-tile {
        background: rgba(255, 255, 255, 0.018);
        border: 1px solid rgba(112, 133, 156, 0.10);
        border-radius: 16px;
        padding: 0.72rem 0.78rem;
        min-height: 76px;
        transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
    }
    .operation-tile:hover {
        transform: translateY(-1px);
        border-color: rgba(140, 229, 174, 0.18);
        background: rgba(34, 197, 94, 0.035);
    }
    .operation-tile span {
        display: block;
        color: #95adbf;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .operation-tile strong {
        display: block;
        color: #f8fbfe;
        font-size: 1rem;
        line-height: 1.35;
        margin-top: 0.32rem;
        overflow-wrap: anywhere;
    }
    .operation-tile strong .badge {
        font-size: 0.82rem;
        padding: 0.32rem 0.62rem;
    }
    .activity-records {
        margin-top: 0.72rem;
        border: 1px solid rgba(24, 183, 119, 0.14);
        border-radius: 16px;
        padding: 0.78rem 0.85rem;
        background: rgba(24, 183, 119, 0.05);
    }
    .activity-records__label {
        color: var(--brand-soft);
        font-size: 0.76rem;
        font-weight: 740;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .activity-records__value {
        color: #d7e4ec;
        line-height: 1.5;
        margin-top: 0.28rem;
    }
    .action-note {
        margin-top: 1rem;
        padding: 1rem;
        border-radius: 18px;
        background: rgba(24, 183, 119, 0.10);
        border: 1px solid rgba(24, 183, 119, 0.20);
    }
    .action-note__label {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .action-note__value {
        color: #edf6fd;
        margin-top: 0.42rem;
        line-height: 1.6;
    }
    .diagnostic-note {
        margin-top: 0.9rem;
        padding: 0.95rem 1rem;
        border-radius: 18px;
        background: rgba(24, 183, 119, 0.06);
        border: 1px solid rgba(24, 183, 119, 0.12);
    }
    .diagnostic-note__title {
        color: #d8f6e5;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .diagnostic-note__body {
        color: #c1d1dd;
        margin-top: 0.38rem;
        line-height: 1.6;
        font-size: 0.94rem;
    }
    @media (max-width: 900px) {
        .hero-layout {
            grid-template-columns: 1fr;
        }
        .business-review__header {
            grid-template-columns: 1fr;
        }
        .business-review__grid {
            grid-template-columns: 1fr;
        }
        .business-review__indicator-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .single-context,
        .context-row-stack {
            grid-template-columns: 1fr;
        }
        .result-section--featured {
            grid-column: auto;
        }
        .result-sections--balanced,
        .operations-grid,
        .dashboard-header-card,
        .overview-kpi-grid,
        .overview-guidance-grid,
        .landing-kpi-grid--primary,
        .landing-kpi-grid--secondary,
        .monitoring-kpi-grid {
            grid-template-columns: 1fr;
        }
        .dashboard-header-card__meta {
            grid-template-columns: 1fr;
        }
        .active-filter-bar {
            display: block;
        }
        .active-filter-bar div {
            margin-top: 0.42rem;
        }
        .context-tile-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .business-review__recommendation {
            display: block;
        }
        .business-review__recommendation strong {
            display: block;
            text-align: left;
            margin-top: 0.35rem;
        }
    }
    @media (max-width: 560px) {
        .context-tile-grid {
            grid-template-columns: 1fr;
        }
        .business-review__indicator-grid {
            grid-template-columns: 1fr;
        }
        .template-stat-grid,
        .upload-rule-grid,
        .batch-output-grid {
            grid-template-columns: 1fr;
        }
    }
    .small-note {
        color: #9db4a8;
        font-size: 0.93rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem 1rem 0.95rem;
        transition: transform 0.16s ease, border-color 0.16s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(135, 227, 184, 0.22);
    }
    div[data-testid="stMetricLabel"] {
        color: #9cb8a8;
    }
    div[data-testid="stMetricValue"] {
        color: #f7fbfe;
    }
    div[data-testid="stForm"] {
        background: rgba(14, 19, 27, 0.84);
        border: 1px solid var(--border);
        border-radius: 28px;
        padding: 1.15rem 1.2rem;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] > div,
    .stDateInput > div > div,
    .stNumberInput > div > div {
        background: rgba(18, 24, 33, 0.96);
        border-color: rgba(112, 133, 156, 0.22);
        color: #eef8f2;
    }
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="input"] > div:hover,
    div[data-baseweb="base-input"] > div:hover,
    .stDateInput > div > div:hover,
    .stNumberInput > div > div:hover {
        border-color: rgba(135, 227, 184, 0.38);
    }
    div[data-baseweb="select"] input,
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input,
    textarea {
        color: #eef8f2;
    }
    label, .stMarkdown p, .stText, .stCaption {
        color: #d5e4db;
    }
    [data-testid="stFileUploader"] {
        background: rgba(14, 19, 27, 0.88);
        border: 1px dashed rgba(34, 197, 94, 0.28);
        border-radius: 20px;
        padding: 0.55rem 0.75rem;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(135, 227, 184, 0.44);
    }
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button,
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(180deg, var(--brand) 0%, var(--brand-deep) 100%);
        color: #f4fff9;
        border: 1px solid rgba(135, 227, 184, 0.22);
        border-radius: 14px;
        font-weight: 700;
        box-shadow: 0 10px 24px rgba(24, 183, 119, 0.18);
        transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
    }
    [data-testid="stDownloadButton"] button {
        min-height: 2.75rem;
        margin-top: 0.45rem;
        box-shadow: 0 12px 28px rgba(24, 183, 119, 0.22);
    }
    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 28px rgba(24, 183, 119, 0.24);
        filter: brightness(1.03);
        border-color: rgba(135, 227, 184, 0.36);
    }
    [data-testid="stButton"] button:focus,
    [data-testid="stDownloadButton"] button:focus,
    [data-testid="stFormSubmitButton"] button:focus {
        box-shadow: 0 0 0 0.2rem rgba(24, 183, 119, 0.22), 0 14px 28px rgba(24, 183, 119, 0.24);
    }
    details[data-testid="stExpander"] {
        background: rgba(14, 19, 27, 0.82);
        border: 1px solid rgba(112, 133, 156, 0.18);
        border-radius: 18px;
        overflow: hidden;
    }
    details[data-testid="stExpander"] summary {
        color: #e2f1e8;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(112, 133, 156, 0.16);
        border-radius: 18px;
    }
    div[data-testid="stPlotlyChart"] {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.18);
        border-radius: 22px;
        padding: 0.35rem 0.45rem 0.15rem;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .stTabs [data-baseweb="tab-list"] {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.62rem;
        width: 100%;
        max-width: 100%;
        overflow: visible;
        padding-bottom: 0.18rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(14, 19, 27, 0.88);
        border: 1px solid rgba(112, 133, 156, 0.18);
        border-radius: 999px;
        color: #a8b8c9;
        min-height: 2.9rem;
        height: 2.9rem;
        padding: 0.58rem 1.08rem;
        font-weight: 650;
        white-space: nowrap;
        transition: transform 0.14s ease, border-color 0.14s ease, background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
    }
    .tab-helper {
        margin: 0.58rem 0 1rem;
        color: #b9c8d4;
        font-size: 0.94rem;
        line-height: 1.5;
    }
    [data-testid="stRadio"] {
        margin: 0.3rem 0 0;
    }
    [data-testid="stRadio"] div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.7rem;
        width: 100%;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label {
        min-height: 3.2rem;
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(13, 18, 26, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.22);
        border-radius: 999px;
        padding: 0.72rem 1.35rem;
        color: #a8b8c9;
        font-weight: 680;
        box-shadow: 0 8px 20px rgba(2, 8, 13, 0.16);
        transition: transform 0.14s ease, border-color 0.14s ease, background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child,
    [data-testid="stRadio"] div[role="radiogroup"] label svg {
        display: none;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label p {
        color: inherit;
        font-weight: inherit;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        transform: translateY(-1px);
        border-color: rgba(135, 227, 184, 0.34);
        background: rgba(24, 183, 119, 0.08);
        color: #e3edf5;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(180deg, rgba(34, 197, 94, 0.30), rgba(21, 128, 61, 0.20));
        border-color: rgba(135, 227, 184, 0.60);
        color: #ffffff;
        box-shadow: 0 0 0 1px rgba(34, 197, 94, 0.10), 0 12px 28px rgba(16, 185, 129, 0.22);
    }
    [data-testid="stRadio"] input {
        display: none;
    }
    .loading-card,
    .welcome-card {
        display: flex;
        align-items: center;
        gap: 1rem;
        background: linear-gradient(135deg, rgba(18, 24, 33, 0.98), rgba(13, 21, 28, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.18);
        border-radius: 24px;
        padding: 1.2rem 1.25rem;
        margin: 0.55rem 0 1rem;
        box-shadow: 0 16px 34px rgba(2, 8, 13, 0.24);
    }
    .loading-card__spinner {
        flex: 0 0 auto;
        width: 2.2rem;
        height: 2.2rem;
        border-radius: 999px;
        border: 3px solid rgba(135, 227, 184, 0.18);
        border-top-color: var(--brand);
        animation: guarantee-spin 0.9s linear infinite;
    }
    @keyframes guarantee-spin {
        to { transform: rotate(360deg); }
    }
    .loading-card__title,
    .welcome-card__title {
        color: #f8fbfe;
        font-size: 1.08rem;
        font-weight: 740;
    }
    .loading-card__subtitle,
    .welcome-card__subtitle {
        color: #b8c9d6;
        line-height: 1.5;
        margin-top: 0.22rem;
    }
    .welcome-card {
        display: block;
    }
    .welcome-card__eyebrow {
        color: var(--brand-soft);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.74rem;
        font-weight: 740;
        margin-bottom: 0.36rem;
    }
    .welcome-card__actions {
        display: flex;
        flex-wrap: wrap;
        gap: 0.48rem;
        margin-top: 0.85rem;
    }
    .welcome-card__actions span {
        color: #def8ea;
        background: rgba(24, 183, 119, 0.08);
        border: 1px solid rgba(24, 183, 119, 0.18);
        border-radius: 999px;
        padding: 0.34rem 0.64rem;
        font-size: 0.84rem;
        font-weight: 700;
    }
    .report-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.78rem;
        margin: 0.7rem 0 1rem;
    }
    .report-kpi {
        min-height: 124px;
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 20px;
        padding: 0.9rem 0.95rem;
        box-shadow: 0 10px 24px rgba(2, 8, 13, 0.18);
    }
    .report-kpi--success { box-shadow: inset 0 3px 0 rgba(16, 185, 129, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18); }
    .report-kpi--warning { box-shadow: inset 0 3px 0 rgba(245, 158, 11, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18); }
    .report-kpi--danger { box-shadow: inset 0 3px 0 rgba(239, 68, 68, 0.95), 0 10px 24px rgba(2, 8, 13, 0.18); }
    .report-kpi__top {
        display: flex;
        align-items: center;
        gap: 0.48rem;
    }
    .report-kpi__top span {
        width: 1.45rem;
        height: 1.45rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        background: rgba(24, 183, 119, 0.10);
        color: var(--brand-soft);
        font-size: 0.8rem;
    }
    .report-kpi__top em {
        color: #9fb2c0;
        font-style: normal;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.72rem;
        font-weight: 740;
    }
    .report-kpi strong {
        display: block;
        color: #f8fbfe;
        font-size: 1.65rem;
        margin-top: 0.48rem;
    }
    .report-kpi small {
        display: block;
        color: #b8c9d6;
        margin-top: 0.32rem;
    }
    .report-alert-stack {
        display: grid;
        gap: 0.7rem;
        margin: 0.65rem 0 1rem;
    }
    .report-alert {
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
        border: 1px solid rgba(245, 158, 11, 0.22);
        background: rgba(245, 158, 11, 0.07);
        border-radius: 18px;
        padding: 0.84rem 0.9rem;
    }
    .report-alert > span {
        color: #fde68a;
        font-size: 1rem;
    }
    .report-alert strong {
        display: block;
        color: #fff7dd;
        font-size: 0.96rem;
    }
    .report-alert p {
        color: #e7d9b1;
        margin: 0.18rem 0 0;
    }
    .report-chip-panel {
        background: linear-gradient(180deg, rgba(18, 24, 33, 0.98), rgba(14, 19, 27, 0.98));
        border: 1px solid rgba(112, 133, 156, 0.14);
        border-radius: 20px;
        padding: 0.9rem 1rem;
        margin-top: 0.55rem;
    }
    .report-chip-group + .report-chip-group {
        margin-top: 0.78rem;
    }
    .report-chip-group strong {
        display: block;
        color: #edf6fd;
        margin-bottom: 0.42rem;
    }
    .report-chip-group div {
        display: flex;
        flex-wrap: wrap;
        gap: 0.42rem;
    }
    .report-chip-group span,
    .report-chip-group em {
        border-radius: 999px;
        border: 1px solid rgba(112, 133, 156, 0.16);
        background: rgba(255, 255, 255, 0.025);
        color: #d7e4ec;
        padding: 0.3rem 0.56rem;
        font-size: 0.84rem;
        font-style: normal;
    }
    span[data-baseweb="tag"] {
        min-height: 1.55rem;
        background: rgba(245, 158, 11, 0.11);
        border: 1px solid rgba(245, 158, 11, 0.20);
        color: #fde7b0;
        font-size: 0.82rem;
    }
    span[data-baseweb="tag"]:hover {
        background: rgba(245, 158, 11, 0.16);
        border-color: rgba(245, 158, 11, 0.30);
    }
    .st-key-portfolio_filters {
        position: sticky;
        top: 1rem;
        background: rgba(14, 19, 27, 0.56);
        border: 1px solid rgba(112, 133, 156, 0.10);
        border-radius: 22px;
        padding: 0.82rem 0.82rem 0.45rem;
        backdrop-filter: blur(8px);
    }
    .st-key-portfolio_filters h4 {
        color: #edf7f1;
        margin-top: 0.3rem;
        margin-bottom: 0.2rem;
    }
    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-1px);
        border-color: rgba(135, 227, 184, 0.34);
        background: rgba(24, 183, 119, 0.08);
        color: #e3edf5;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(180deg, rgba(34, 197, 94, 0.24), rgba(21, 128, 61, 0.18));
        border-color: rgba(135, 227, 184, 0.52);
        color: #ffffff;
        box-shadow: 0 0 0 1px rgba(34, 197, 94, 0.08), 0 10px 24px rgba(16, 185, 129, 0.18);
    }
    @media (max-width: 700px) {
        [data-testid="stRadio"] div[role="radiogroup"] label {
            flex: 1 1 calc(50% - 0.5rem);
            justify-content: center;
        }
        .report-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 1 calc(50% - 0.5rem);
            justify-content: center;
            min-width: 0;
            padding-inline: 0.82rem;
        }
    }
    @media (max-width: 460px) {
        [data-testid="stRadio"] div[role="radiogroup"] label {
            flex-basis: 100%;
        }
        .report-kpi-grid {
            grid-template-columns: 1fr;
        }
        .stTabs [data-baseweb="tab"] {
            flex-basis: 100%;
        }
    }
    div[data-baseweb="notification"] {
        border-radius: 18px;
        border: 1px solid rgba(107, 157, 129, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

metrics_path = REPORTS_DIR / "metrics.json"
claim_metrics_path = (
    REPORTS_DIR / "review_risk_24m_metrics.json"
    if (REPORTS_DIR / "review_risk_24m_metrics.json").exists()
    else REPORTS_DIR / "claimed_metrics.json"
)
model_path = MODELS_DIR / "status_model.joblib"
label_path = MODELS_DIR / "label_encoder.joblib"
feature_columns_path = MODELS_DIR / "feature_columns.json"
schema_path = MODELS_DIR / "schema.json"
preprocessing_path = MODELS_DIR / "preprocessing_pipeline.joblib"
claim_model_path = (
    MODELS_DIR / "review_risk_24m_model.pkl"
    if (MODELS_DIR / "review_risk_24m_model.pkl").exists()
    else MODELS_DIR / "claimed_risk_model.joblib"
)
claim_feature_columns_path = (
    MODELS_DIR / "review_risk_24m_feature_columns.json"
    if (MODELS_DIR / "review_risk_24m_feature_columns.json").exists()
    else MODELS_DIR / "claimed_feature_columns.json"
)
risk_model_path = MODELS_DIR / "loan_risk_model.joblib"
risk_feature_columns_path = MODELS_DIR / "risk_feature_columns.json"
risk_schema_path = MODELS_DIR / "risk_schema.json"


def get_status_artifacts_for_app() -> dict:
    return get_status_artifacts_cached(
        file_signature(model_path),
        file_signature(label_path),
        file_signature(feature_columns_path),
        file_signature(schema_path),
        file_signature(preprocessing_path),
    )


def get_claim_artifacts_for_app() -> dict:
    return get_claim_artifacts_cached(
        file_signature(claim_model_path),
        file_signature(claim_feature_columns_path),
    )


def summarize_backend_health(report: dict) -> tuple[list[str], list[str], str]:
    raw_errors = [str(message) for message in report.get("errors", [])]
    warnings = [str(message) for message in report.get("warnings", [])]
    runtime_versions = report.get("runtime_versions", get_runtime_versions())
    runtime_summary = ", ".join(f"{key} {value}" for key, value in runtime_versions.items())

    errors: list[str] = []
    for message in raw_errors:
        if message.startswith("claim:"):
            claim_detail = report.get("artifacts", {}).get("claim", {}).get("detail", "")
            advisory = (
                "Model-assisted review-risk backend is unavailable in this environment. "
                "Business-rule decision support and dashboard monitoring remain available."
            )
            if "xgboost" in str(claim_detail).lower():
                advisory += " Install `xgboost` in this environment or retrain the review-risk model with the currently installed libraries."
            warnings.append(advisory)
        elif message.startswith("status:") and DATA_RAW.exists():
            warnings.append(
                "Status model artifacts are unavailable, so portfolio monitoring will use rule-based decision-support scoring."
            )
        else:
            errors.append(message)

    return errors, warnings, runtime_summary

status_metrics = load_json(metrics_path)
claim_metrics = load_json(claim_metrics_path)
status_feature_metadata = load_json(feature_columns_path)
claim_feature_metadata = load_json(claim_feature_columns_path)
backend_health_report = get_backend_health_report(
    file_signature(model_path),
    file_signature(label_path),
    file_signature(feature_columns_path),
    file_signature(claim_model_path),
    file_signature(claim_feature_columns_path),
    file_signature(risk_model_path),
    file_signature(risk_feature_columns_path),
    file_signature(risk_schema_path),
)
backend_errors, backend_warnings, runtime_summary = summarize_backend_health(backend_health_report)
ADMIN_DEBUG_MODE = os.getenv("GUARANTEE_DASHBOARD_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
batch_upload_schema = build_batch_upload_schema(
    status_feature_metadata,
    claim_feature_metadata,
)
batch_template_csv = pd.DataFrame(columns=batch_upload_schema["accepted_source_columns"]).to_csv(index=False).encode("utf-8")

if "single_prediction_result" not in st.session_state:
    st.session_state["single_prediction_result"] = None
    st.session_state["single_prediction_threshold"] = None

PAGE_OPTIONS = ["Overview", "Single Review", "Batch Review", "Portfolio Review", "Reports & Insights"]

render_page_header()

selected_page = st.radio(
    "Primary navigation",
    PAGE_OPTIONS,
    horizontal=True,
    label_visibility="collapsed",
    key="selected_page",
)

dashboard_ready = DATA_RAW.exists() and model_path.exists() and label_path.exists() and feature_columns_path.exists()
dashboard_df = pd.DataFrame()
dashboard_error = None

status_backend_ready = bool(backend_health_report.get("artifacts", {}).get("status", {}).get("ready"))
claim_backend_ready = bool(backend_health_report.get("artifacts", {}).get("claim", {}).get("ready"))
dashboard_data_path = DATA_PROCESSED_PORTFOLIO if DATA_PROCESSED_PORTFOLIO.exists() else DATA_RAW
dashboard_ready = dashboard_data_path.exists()

if selected_page in {"Overview", "Portfolio Review"} and dashboard_ready:
    try:
        loading_placeholder = st.empty()
        with loading_placeholder.container():
            render_loading_card(
                "Preparing portfolio review",
                "Loading guarantee records, review scores, and dashboard summaries.",
            )
        dashboard_df = prepare_business_review_data(
            str(dashboard_data_path),
            file_signature(dashboard_data_path),
            file_signature(model_path),
            file_signature(label_path),
            file_signature(feature_columns_path),
            file_signature(schema_path),
            file_signature(preprocessing_path),
            file_signature(claim_model_path),
            file_signature(claim_feature_columns_path),
            status_backend_ready,
        )
        loading_placeholder.empty()
    except Exception as exc:
        if "loading_placeholder" in locals():
            loading_placeholder.empty()
        dashboard_error = str(exc)
        dashboard_ready = False

portfolio_summary = (
    build_portfolio_summary(dashboard_df, status_metrics, claim_metrics)
    if selected_page in {"Overview", "Portfolio Review"} and dashboard_ready
    else None
)

if ADMIN_DEBUG_MODE:
    if backend_errors:
        st.error("Backend health check failed: " + " | ".join(backend_errors[:3]))
    elif backend_warnings:
        st.info("Backend health advisory: " + " | ".join(backend_warnings[:2]))
    else:
        st.caption(f"Backend health check passed. Runtime versions: {runtime_summary}")
    with st.expander("Developer Performance Debug", expanded=False):
        st.write(
            {
                "selected_page": selected_page,
                "portfolio_source": str(dashboard_data_path),
                "using_processed_portfolio": dashboard_data_path == DATA_PROCESSED_PORTFOLIO,
                "prepared_rows": int(len(dashboard_df)),
                "dashboard_prepare_seconds_cached_result": dashboard_df.attrs.get("prepare_seconds"),
            }
        )

summary_cards = (
    [
        (
            "Total Cases Uploaded",
            f"{int(portfolio_summary['total_loans']):,}",
            "Prepared portfolio rows",
            "neutral",
        ),
        (
            "Urgent Review Cases",
            (
                f"{int(portfolio_summary['high_risk_loans']):,}"
                if portfolio_summary["high_risk_loans"] is not None
                else "Unavailable"
            ),
            (
                "Require immediate priority review"
                if portfolio_summary["high_risk_loans"] is not None
                else "Priority-risk view is not available yet."
            ),
            (
                tone_from_rate(
                    portfolio_summary["high_risk_loans"] / portfolio_summary["total_loans"]
                    if portfolio_summary["total_loans"] and portfolio_summary["high_risk_loans"] is not None
                    else np.nan
                )
            ),
        ),
        (
            "Portfolio Risk Level",
            f"{portfolio_risk_level_label(portfolio_summary['average_risk_score'])} Risk",
            f"Average score: {format_review_score(portfolio_summary['average_risk_score'], digits=1)}",
            tone_from_score(portfolio_summary["average_risk_score"]),
        ),
        (
            "Guaranteed Amount at Risk",
            format_currency(portfolio_summary["high_risk_exposure"]),
            "Exposure requiring priority attention",
            "danger",
        ),
        (
            "Standard Review Cases",
            (
                f"{int(portfolio_summary['review_needed_count']):,}"
                if portfolio_summary["review_needed_count"] is not None
                else "Unavailable"
            ),
            (
                "Cases recommended for officer review"
                if portfolio_summary["review_needed_count"] is not None
                else "Manual-review totals are not available yet."
            ),
            tone_from_rate(
                portfolio_summary["review_needed_count"] / portfolio_summary["total_loans"]
                if portfolio_summary["total_loans"] and portfolio_summary["review_needed_count"] is not None
                else np.nan
            ),
        ),
        (
            "Routine Review Cases",
            (
                f"{int(portfolio_summary['low_risk_loans']):,}"
                if portfolio_summary["low_risk_loans"] is not None
                else "Unavailable"
            ),
            (
                "Lower-risk cases for routine workflow"
                if portfolio_summary["low_risk_loans"] is not None
                else "Routine-review totals are not available yet."
            ),
            "success",
        ),
    ]
    if portfolio_summary
    else [
        ("Total Cases Uploaded", "Unavailable", "Portfolio summary needs the raw dataset.", "neutral"),
        ("Urgent Review Cases", "Unavailable", "Priority-risk view is not available yet.", "neutral"),
        ("Portfolio Risk Level", "Unavailable", "Portfolio assessment appears after review scoring.", "neutral"),
        ("Guaranteed Amount at Risk", "Unavailable", "Priority exposure appears after scoring.", "neutral"),
        ("Standard Review Cases", "Unavailable", "Officer-review totals appear after scoring.", "neutral"),
        ("Routine Review Cases", "Unavailable", "Routine-review totals appear after scoring.", "neutral"),
    ]
)

if selected_page == "Overview":
    render_tab_helper("View the main portfolio summary, review activity, and system status.")
    if dashboard_ready and not dashboard_df.empty:
        render_dashboard_header_card(dashboard_df, dashboard_data_path)
    elif not dashboard_data_path.exists():
        render_welcome_card()

    primary_summary_cards = [summary_cards[index] for index in [0, 1, 4, 5]]
    secondary_summary_cards = [summary_cards[index] for index in [2, 3]]
    st.markdown(
        '<div class="landing-kpi-grid landing-kpi-grid--primary">'
        + "".join(landing_kpi_card_html(*card) for card in primary_summary_cards)
        + "</div>"
        '<div class="landing-kpi-grid landing-kpi-grid--secondary">'
        + "".join(landing_kpi_card_html(*card) for card in secondary_summary_cards)
        + "</div>",
        unsafe_allow_html=True,
    )

    if dashboard_error:
        st.error(f"Portfolio dashboard could not be loaded: {dashboard_error}")
    elif not dashboard_ready:
        if not dashboard_data_path.exists():
            st.warning("Portfolio summary cards are in placeholder mode until the portfolio dataset is available.")
        else:
            st.warning("Portfolio summary cards are in placeholder mode because backend artifacts are unavailable or incompatible.")

    render_panel_header(
        "Dashboard Overview",
        "A guarantee review workspace for portfolio monitoring, risk prioritization, recommended actions, and human decision support.",
        kicker="Overview",
    )

    if portfolio_summary and not dashboard_df.empty:
        status_counts = normalize_status_series(
            get_series(dashboard_df, "predicted_status", default="Unknown")
        ).value_counts()
        status_cards = [
            ("Approved Reviews", status_counts.get("Approved", 0), "Normal workflow", "✓", "success"),
            ("Rejected Reviews", status_counts.get("Rejected", 0), "Requires attention", "!", "warning"),
            ("High-Risk Reviews", status_counts.get("Claimed", 0), "Priority review queue", "↗", "danger"),
        ]
        st.markdown(
            '<div class="overview-kpi-grid">'
            + "".join(
                overview_kpi_card_html(label, f"{int(value):,}", context, icon, tone)
                for label, value, context, icon, tone in status_cards
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="overview-guidance-grid">'
        + overview_guidance_card_html(
            "Portfolio Overview",
            "How the Platform Helps",
            [
                "Highlights loans that need attention.",
                "Shows risk level, portfolio risk overview, recommended action, and key risk factors.",
                "Supports single-guarantee review, batch review, and portfolio monitoring.",
                "Final decisions remain with the business reviewer.",
            ],
        )
        + overview_guidance_card_html(
            "Review Guidance",
            "Recommended Business Usage",
            [
                "Use Risk Score to compare review priority.",
                "Use Risk Level to organize low, medium, and high review work.",
                "Check Recommended Action and Main Risk Reasons before deciding.",
                "Do not rely on the score as the only approval basis.",
            ],
            tone="warning",
        )
        + overview_guidance_card_html(
            "Business Recommendation",
            "Additional Data Recommendations",
            [
                "Repayment and delinquency history.",
                "Arrears movement and restructures.",
                "Collection or recovery actions.",
                "Collateral monitoring information.",
            ],
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("")
    with st.expander("Model Quality Notes", expanded=False):
        model_col1, model_col2 = st.columns(2)
        with model_col1:
            if status_metrics:
                render_info_card(
                    "Status Signal",
                    f"""
                    <p><strong>Purpose:</strong> Operational status support for manual review prioritization.</p>
                    <p>Weighted F1: <code>{status_metrics.get('weighted_f1', status_metrics.get('f1_weighted', 0)):.4f}</code></p>
                    <p>Balanced accuracy: <code>{status_metrics.get('balanced_accuracy', 0):.4f}</code></p>
                    """,
                    tone="neutral",
                )
            else:
                st.info("Status signal metrics were not found.")
        with model_col2:
            if claim_metrics:
                claim_badge = claim_quality_badge_from_metrics(claim_metrics)
                render_info_card(
                    "Review Risk Signal",
                    f"""
                    <p><strong>Badge:</strong> <code>{escape(claim_badge)}</code></p>
                    <p><strong>Purpose:</strong> Supporting input for review prioritization only.</p>
                    <p>Separation quality: <code>{claim_metrics.get('roc_auc', 0):.4f}</code></p>
                    <p>This remains decision support, not automated approval or claim/default prediction.</p>
                    """,
                    tone=tone_from_claim_quality(claim_badge),
                )
            else:
                st.info("Review risk metrics were not found.")

elif selected_page == "Single Review":
    render_tab_helper("Review one guarantee application and generate a business recommendation.")
    render_panel_header(
        "Single Guarantee Review",
        "Estimate relative review risk, explain key risk factors, and generate a human-review recommendation for one application.",
        kicker="Single Review",
    )

    st.markdown(
        '<p class="small-note">This tool supports human guarantee review. It estimates relative review risk from available application-level data and should not be used as the only basis for approval or rejection.</p>',
        unsafe_allow_html=True,
    )

    if not status_backend_ready:
        status_error = backend_health_report.get("artifacts", {}).get("status", {}).get("detail", "Train the status model artifacts first.")
        st.error(f"Single guarantee review is unavailable because required review artifacts could not be loaded: {status_error}")
    else:
        with st.form("single_prediction_form"):
            st.markdown("#### Basic Inputs")
            borrower_col, financial_col = st.columns(2)
            with borrower_col:
                st.markdown("##### Borrower Info")
                type_main_borrower = st.selectbox(
                    "Main Borrower Type",
                    ["INDIVIDUAL", "COMPANY"],
                    help="Primary borrower type shown on the loan application.",
                )
                acronym = st.selectbox(
                    "Guarantee Product",
                    ["AGRS", "BRGS", "CGS", "IGS", "SMGS", "WEGS"],
                    help="Guarantee scheme or product code attached to this facility.",
                )
                risk_level = st.selectbox(
                    "Bank Risk Level",
                    ["low", "medium", "high"],
                    help="Current risk view recorded by the bank or branch team.",
                )
                currency = st.selectbox(
                    "Currency",
                    ["USD", "KHR"],
                    help="Currency denomination used by the loan.",
                )
                business_type = st.selectbox(
                    "Borrower Business Type",
                    ["IND", "CORP"],
                    help="Operational business category used in the source system.",
                )

            with financial_col:
                st.markdown("##### Financial Info")
                loan_amount = st.number_input(
                    "Loan Amount",
                    min_value=0.0,
                    value=50000.0,
                    step=1000.0,
                    help="Original approved facility amount.",
                )
                outstanding_balance = st.number_input(
                    "Outstanding Balance",
                    min_value=0.0,
                    value=25000.0,
                    step=1000.0,
                    help="Current unpaid balance at the time of review.",
                )
                total_guarantee_amount = st.number_input(
                    "Total Guarantee Amount",
                    min_value=0.0,
                    value=30000.0,
                    step=1000.0,
                    help="Total guaranteed amount covered by the scheme.",
                )
                guarantee_ratio = st.number_input(
                    "Guarantee Ratio",
                    min_value=0.0,
                    max_value=100.0,
                    value=60.0,
                    step=1.0,
                    help="Guarantee coverage percentage applied to the facility.",
                )
                guarantee_tenure_months = st.number_input(
                    "Guarantee Tenure Months",
                    min_value=0,
                    value=24,
                    step=1,
                    help="Planned guarantee duration in months.",
                )

            with st.expander("Advanced Inputs", expanded=False):
                business_col, dates_col, ops_col = st.columns(3)

                with business_col:
                    st.markdown("##### Business Info")
                    annual_turnover = st.number_input(
                        "Annual Turnover",
                        min_value=0.0,
                        value=120000.0,
                        step=1000.0,
                        help="Latest annual revenue or turnover figure.",
                    )
                    total_asset = st.number_input(
                        "Total Asset",
                        min_value=0.0,
                        value=80000.0,
                        step=1000.0,
                        help="Reported total asset value for the borrower.",
                    )
                    fulltime_staff = st.number_input(
                        "Full-time Staff",
                        min_value=0,
                        value=12,
                        step=1,
                        help="Number of full-time staff employed by the business.",
                    )
                    business_sector = st.selectbox(
                        "Business Sector",
                        ["Agriculture", "Construction", "Industry", "Manufacturing", "Service", "Service and Trade"],
                        help="Sector used for internal portfolio segmentation.",
                    )
                    type_of_business = st.selectbox(
                        "Business Size",
                        ["Micro", "Small", "Medium", "Large Firm"],
                        help="Size classification of the borrower.",
                    )

                with dates_col:
                    st.markdown("##### Dates")
                    created_date = st.date_input(
                        "Created Date",
                        value=pd.Timestamp("2025-01-01").date(),
                        format="YYYY/MM/DD",
                        key="single_created_date",
                        help="Date the loan or guarantee record was created.",
                    )
                    maturity_date = st.date_input(
                        "Maturity Date",
                        value=pd.Timestamp("2026-01-01").date(),
                        format="YYYY/MM/DD",
                        key="single_maturity_date",
                        help="Scheduled maturity date for the loan.",
                    )
                    expiry_date = st.date_input(
                        "Expiry Date",
                        value=pd.Timestamp("2026-02-01").date(),
                        format="YYYY/MM/DD",
                        key="single_expiry_date",
                        help="Expiry date recorded for the guarantee coverage.",
                    )
                    review_end_date = expiry_date or maturity_date
                    selected_term_days = (review_end_date - created_date).days
                    st.caption(
                        f"Selected review term: {selected_term_days:,} days. "
                        "Expiry Date is used for the review term when provided; otherwise Maturity Date is used."
                    )

                with ops_col:
                    st.markdown("##### Operational Flags")
                    amended_count = st.number_input(
                        "Amended Count",
                        min_value=0,
                        value=0,
                        step=1,
                        help="How many times the file has been amended.",
                    )
                    is_active = st.selectbox(
                        "Is Active",
                        [True, False],
                        help="Whether the record is currently marked as active.",
                    )
                    signed = st.selectbox(
                        "Signed",
                        [True, False],
                        help="Whether the relevant document set is signed.",
                    )
                    esigned = st.selectbox(
                        "eSigned",
                        [True, False],
                        help="Whether the agreement was electronically signed.",
                    )

            submitted = st.form_submit_button("Run Guarantee Review", use_container_width=True)
            st.caption("After changing any date, click Run Guarantee Review again to update the result.")

        if submitted:
            errors, warnings = validate_single_input(
                loan_amount,
                outstanding_balance,
                total_guarantee_amount,
                created_date,
                maturity_date,
                expiry_date,
            )
            for warning in warnings:
                st.warning(warning)
            if errors:
                for error in errors:
                    st.error(error)
            else:
                single_df = pd.DataFrame(
                    [
                        {
                            "typeMainBorrower": type_main_borrower,
                            "acronym": acronym,
                            "riskLevel": risk_level,
                            "currency": currency,
                            "business.type": business_type,
                            "loanAmount": loan_amount,
                            "outstandingBalance": outstanding_balance,
                            "guaranteeRequestInformation.totalGuaranteeAmount": total_guarantee_amount,
                            "guaranteeRequestInformation.guaranteeRatio": guarantee_ratio,
                            "guaranteeRequestInformation.guaranteeTenureMonths": guarantee_tenure_months,
                            "business.annualTurnover": annual_turnover,
                            "business.totalAsset": total_asset,
                            "business.numberOfFulltimeStaff": fulltime_staff,
                            "amendedCount": amended_count,
                            "isActive": is_active,
                            "signed": signed,
                            "eSigned": esigned,
                            "business.businessSector": business_sector,
                            "business.typeOfBusiness": type_of_business,
                            "createdAt.$date": pd.Timestamp(created_date).isoformat(),
                            "maturityDate.$date": pd.Timestamp(maturity_date).isoformat(),
                            "expiryDate.$date": pd.Timestamp(expiry_date).isoformat(),
                        }
                    ]
                )
                with st.spinner("Building decision-support output..."):
                    single_result, single_threshold = predict_records(single_df)
                st.session_state["single_prediction_result"] = single_result
                st.session_state["single_prediction_threshold"] = single_threshold
                st.success("Single guarantee review completed successfully.")

    single_result = st.session_state.get("single_prediction_result")
    single_threshold = st.session_state.get("single_prediction_threshold")
    if single_result is not None:
        result_row = single_result.iloc[0]
        render_prediction_result_card(result_row, single_threshold)

        st.markdown("#### Detailed Output")
        st.caption("Important rows are shaded, and risk-related cells are color coded for quick review.")
        single_preview = prioritize_export_columns(single_result.copy())
        render_table(single_preview, use_container_width=True, height=180)

elif selected_page == "Batch Review":
    render_tab_helper("Upload multiple guarantee applications and prioritize them for review.")
    render_panel_header(
        "Batch Guarantee Review",
        "Upload a guarantee portfolio file to review multiple guarantee applications at once. The system will check the file format, validate required fields, calculate claim-risk review priority, and generate officer-ready results for portfolio review.",
        kicker="Batch Review",
    )

    batch_info_col1, batch_info_col2 = st.columns(2, gap="medium")
    with batch_info_col1:
        render_info_card(
            "Upload Requirements",
            f"""
            <div class="file-type-badges">
                <span>CSV</span>
                <span>XLSX</span>
                <span>XLS</span>
            </div>
            <div class="upload-rule-grid">
                <div><span>01</span><strong>Use the official template</strong><em>Helps prevent missing fields.</em></div>
                <div><span>02</span><strong>Complete required fields</strong><em>Needed before review can begin.</em></div>
                <div><span>03</span><strong>Upload and validate</strong><em>Missing values and invalid entries are shown first.</em></div>
                <div><span>04</span><strong>Review business results</strong><em>Extra columns are ignored when not needed.</em></div>
            </div>
            """,
            tone="neutral",
        )
    with batch_info_col2:
        render_info_card(
            "Guarantee Upload Template",
            f"""
            <div class="template-stat-grid">
                <div><span>Required business fields</span><strong>{len(batch_upload_schema['required_source_columns'])}</strong></div>
                <div><span>Optional supporting fields</span><strong>{len(batch_upload_schema['accepted_source_columns']) - len(batch_upload_schema['required_source_columns'])}</strong></div>
                <div><span>Financial fields checked</span><strong>{len(batch_upload_schema['numeric_source_columns'])}</strong></div>
                <div><span>Yes/No fields checked</span><strong>{len(batch_upload_schema['boolean_source_columns'])}</strong></div>
            </div>
            <p class="template-note">This template helps your operations team prepare guarantee cases for batch review.</p>
            """,
            tone="neutral",
        )
        st.download_button(
            "Download Guarantee Review Template",
            data=batch_template_csv,
            file_name="batch_prediction_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_info_card(
        "Guarantee Review Output",
        """
        <p class="batch-output-note">After upload, each loan record receives the core information your review team needs for the next action. Start with review priority, then confirm the recommended business action.</p>
        <div class="batch-output-grid">
            <div><span>✓</span><strong>Guarantee Decision</strong></div>
            <div><span>◔</span><strong>Risk Level</strong></div>
            <div><span>↗</span><strong>Review Priority</strong></div>
            <div><span>≡</span><strong>Key Risk Explanation</strong></div>
            <div><span>→</span><strong>Recommended Business Action</strong></div>
            <div><span>◆</span><strong>Data Quality Status</strong></div>
        </div>
        """,
        tone="neutral",
    )

    with st.expander("View accepted loan fields", expanded=False):
        schema_metrics1, schema_metrics2, schema_metrics3 = st.columns(3)
        with schema_metrics1:
            st.metric("Required Business Fields", f"{len(batch_upload_schema['required_source_columns']):,}")
        with schema_metrics2:
            st.metric("Financial Fields Checked", f"{len(batch_upload_schema['numeric_source_columns']):,}")
        with schema_metrics3:
            st.metric("Yes/No Fields Checked", f"{len(batch_upload_schema['boolean_source_columns']):,}")

        st.caption(
            "Common business column labels are accepted where possible, including labels such as Loan Amount and Guarantee Amount."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Business Field": field["name"],
                        "Field Type": field["type"].title(),
                        "Required": field["required"],
                        "Description": field["description"],
                    }
                    for field in batch_upload_schema["schema_fields"]
                ]
            ),
            use_container_width=True,
            height=360,
        )

    uploaded = st.file_uploader(
        "Upload guarantee file for batch review",
        type=["csv", "xlsx", "xls"],
        key="batch_upload",
        help="Upload a CSV or Excel file. The system checks required fields and file quality before review results are created.",
    )
    batch_result = None
    batch_threshold = None

    if uploaded is not None:
        if not status_backend_ready:
            blocking_errors = backend_errors or ["Required status model artifacts are not healthy."]
            st.error(
                "Batch scoring requires a healthy status model backend. "
                + " | ".join(blocking_errors[:3])
            )
        else:
            if not claim_backend_ready:
                st.warning(
                    "Model-assisted review scoring is currently unavailable. "
                    "Batch output will still include rule-based decision-support fields."
                )
            try:
                raw_batch_df = load_uploaded_batch_frame_cached(uploaded.name, uploaded.getvalue())
            except pd.errors.EmptyDataError:
                st.error("The uploaded file is empty. Please upload a file that contains guarantee case records.")
                raw_batch_df = None
            except ImportError as exc:
                st.error(f"Excel support is not available in this environment: {exc}")
                raw_batch_df = None
            except Exception as exc:
                st.error(f"Could not read the uploaded file: {exc}")
                raw_batch_df = None

            if raw_batch_df is not None:
                validated_batch_df, validation_report = validate_batch_upload_frame(raw_batch_df, batch_upload_schema)

                validation_summary1, validation_summary2, validation_summary3, validation_summary4 = st.columns(4)
                with validation_summary1:
                    st.metric("Uploaded Rows", f"{len(raw_batch_df):,}")
                with validation_summary2:
                    st.metric(
                        "Matched Required Columns",
                        f"{validation_report['matched_required_columns']:,} / {validation_report['required_column_count']:,}",
                    )
                with validation_summary3:
                    st.metric("Normalized Column Names", f"{len(validation_report['renamed_columns']):,}")
                with validation_summary4:
                    st.metric("Ignored Extra Columns", f"{len(validation_report['ignored_columns']):,}")

                if validation_report["renamed_columns"]:
                    rename_preview = ", ".join(
                        f"`{original}` -> `{canonical}`"
                        for original, canonical in validation_report["renamed_columns"][:8]
                    )
                    suffix = " ..." if len(validation_report["renamed_columns"]) > 8 else ""
                    st.info(f"Normalized columns: {rename_preview}{suffix}")

                if validation_report["ignored_columns"]:
                    st.warning(
                        "Extra columns were ignored because they are not needed for batch review: "
                        f"{summarize_columns(validation_report['ignored_columns'], limit=12)}"
                    )

                if validation_report["partially_empty_columns"]:
                    empty_preview = ", ".join(
                        f"`{column}` ({count} blank)"
                        for column, count in list(validation_report["partially_empty_columns"].items())[:10]
                    )
                    st.warning(
                        "Some validated fields still contain blanks and will rely on the saved preprocessing pipeline for imputation: "
                        f"{empty_preview}"
                    )

                if validation_report["errors"]:
                    for error_message in validation_report["errors"]:
                        st.error(error_message)
                else:
                    st.success("Upload validated successfully. The file matches the simplified production batch schema.")

                    with st.expander("Validated input preview", expanded=False):
                        st.dataframe(validated_batch_df.head(20), use_container_width=True, height=300)

                    with st.spinner("Building batch decision-support results..."):
                        batch_result, batch_threshold = predict_batch_template_records_cached(
                            validated_batch_df,
                            file_signature(model_path),
                            file_signature(claim_model_path),
                            file_signature(feature_columns_path),
                            file_signature(claim_feature_columns_path),
                        )

                    technical_batch_result = prioritize_export_columns(batch_result)
                    business_batch_result = build_business_batch_review_frame(technical_batch_result)
                    business_batch_result = business_batch_result.sort_values(
                        "Review Risk Score (0-100)",
                        ascending=False,
                        na_position="last",
                    ).reset_index(drop=True)
                    portfolio_summary = build_business_portfolio_summary_frame(business_batch_result)
                    summary_values = portfolio_summary.set_index("Metric")["Value"]
                    render_batch_review_kpis(summary_values)

                    preview_filter_col1, preview_filter_col2, preview_filter_col3 = st.columns([1.1, 1.1, 0.8])
                    with preview_filter_col1:
                        preview_risk_options = sort_by_order(
                            business_batch_result["Risk Level"].fillna("Unavailable").astype(str).unique().tolist(),
                            RISK_ORDER,
                        )
                        selected_preview_risks = st.multiselect(
                            "Filter by review risk",
                            options=preview_risk_options,
                            default=preview_risk_options,
                        )
                    with preview_filter_col2:
                        preview_status_options = sort_by_order(
                            business_batch_result["Loan Status / Review Status"].fillna("Unknown").astype(str).unique().tolist(),
                            STATUS_ORDER,
                        )
                        selected_preview_statuses = st.multiselect(
                            "Filter by secondary status signal",
                            options=preview_status_options,
                            default=preview_status_options,
                        )
                    with preview_filter_col3:
                        preview_rows = st.slider("Preview rows", min_value=10, max_value=100, value=25, step=5)

                    preview_source = business_batch_result.copy()
                    preview = preview_source[
                        preview_source["Risk Level"].isin(selected_preview_risks)
                        & preview_source["Loan Status / Review Status"].isin(selected_preview_statuses)
                    ].head(preview_rows)

                    st.caption(
                        "Tip: the table supports built-in column sorting. High-risk and review-heavy rows are highlighted for faster triage."
                    )
                    render_table(preview, use_container_width=True, height=560)

                    if ADMIN_DEBUG_MODE:
                        with st.expander("Technical Details", expanded=False):
                            st.caption(
                                "Developer/admin view only. These internal fields support scoring, diagnostics, and troubleshooting and are not included in the business export."
                            )
                            render_table(technical_batch_result.head(preview_rows), use_container_width=True, height=420)

                    export_csv = business_batch_result.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Business Review CSV",
                        data=export_csv,
                        file_name="guarantee_review_business_export.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download Business Review Excel",
                        data=build_business_excel_export(business_batch_result),
                        file_name="guarantee_review_business_export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

                    if batch_threshold is not None:
                        st.caption(
                            "Review risk guide: High >= 70%, Medium >= 40%, Low < 40%. "
                            + REVIEW_RISK_DISCLAIMER
                        )

elif selected_page == "Portfolio Review":
    # Hero Section
    render_tab_helper("Monitor portfolio risk, exposure, and review priorities.")
    if not dashboard_data_path.exists():
        render_welcome_card(
            "Start Portfolio Review",
            "Choose a prepared dataset or upload a CSV file to review guarantee exposure and priority cases.",
        )

    if dashboard_error:
        st.error(f"Dashboard analytics could not be loaded: {dashboard_error}")
    elif not dashboard_ready:
        st.warning("The Business Dashboard needs the raw dataset to be available.")
    else:
        if not status_backend_ready:
            st.info("Model artifacts are unavailable, so the dashboard is using rule-based decision-support scoring only.")
        filter_column, content_column = st.columns([0.78, 3.5], gap="large")
        with filter_column:
            with st.container(key="portfolio_filters"):
                filter_state = render_dashboard_filters(dashboard_df)

        filtered_df = apply_portfolio_filters(dashboard_df, filter_state)

        filtered_summary = build_portfolio_summary(filtered_df, status_metrics, claim_metrics)

        with content_column:
            st.caption(f"Showing {len(filtered_df):,} of {len(dashboard_df):,} guarantee cases after filtering.")
            render_active_filter_summary(filter_state)
            # Portfolio Summary
            render_kpis(filtered_summary)
            render_info_card(
                "How to use this dashboard",
                "<p>Use this dashboard to identify which guarantee cases need review first based on risk score, exposure, data quality, and recommended actions.</p>",
                tone="neutral",
            )
            if filter_state.get("prepare_export"):
                with st.spinner("Preparing business export..."):
                    filtered_business_export = build_business_batch_review_frame(filtered_df)
                st.download_button(
                    "Download filtered business export",
                    data=filtered_business_export.to_csv(index=False).encode("utf-8"),
                    file_name="guarantee_review_business_export.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            if filtered_df.empty:
                st.info("No records match the current dashboard filters.")
            else:
                render_portfolio_risk_charts(filtered_df)
                st.divider()
                render_financial_exposure_by_risk(filtered_df)
                st.divider()
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    render_optional_status_overview(filtered_df)
                with chart_col2:
                    render_decision_support_insights(filtered_df)
                st.divider()
                render_top_risk_table(filtered_df, limit=int(filter_state.get("top_high_risk_limit", 15)))

                # Data Details
                with st.expander("Data Details", expanded=False):
                    st.write(
                        {
                            "selected_dataset": dashboard_data_path.name,
                            "rows_after_filtering": int(len(filtered_df)),
                            "rows_in_portfolio": int(len(dashboard_df)),
                        }
                    )
                    if filter_state.get("show_prepared_preview"):
                        st.dataframe(filtered_df.head(30), use_container_width=True, height=340)

                if ADMIN_DEBUG_MODE:
                    with st.expander("Technical Details", expanded=False):
                        st.caption("Admin/developer review only. These additional diagnostics are hidden from the main business dashboard.")
                        render_risk_alignment(filtered_df, filtered_summary)
                        st.divider()
                        render_business_priority_charts(filtered_df)
                        st.divider()
                        render_guarantee_advanced_analytics(filtered_df)
                        st.divider()
                        render_optional_status_overview(filtered_df)

                with st.expander("Full Filtered Portfolio", expanded=False):
                    st.caption(
                        "Business-facing portfolio table for record-level review after scanning the summary above."
                    )
                    business_portfolio = build_business_batch_review_frame(filtered_df)
                    full_portfolio_columns = [
                        "Application ID",
                        "Guarantee Number",
                        "Borrower Name",
                        "Borrower Type",
                        "Sector",
                        "Loan Amount",
                        "Guarantee Amount",
                        "Guarantee Coverage Ratio",
                        "Review Risk Score (0-100)",
                        "Review Priority",
                        "Risk Level",
                        "Main Risk Reasons",
                        "Recommended Action",
                        "Data Quality Status",
                        "Missing Information",
                    ]
                    render_table(
                        business_portfolio[full_portfolio_columns],
                        use_container_width=True,
                        height=640,
                        fallback_note=(
                            "Large portfolio tables are shown without cell styling so Streamlit can render them safely."
                        ),
                    )

elif selected_page == "Reports & Insights":
    render_tab_helper("Review business insights, model notes, and exportable reports.")
    render_panel_header(
        "Reports & Data Quality Insights",
        "Review dataset quality, model limitations, missing information, and portfolio readiness before using review results.",
        kicker="Reports",
    )
    if dashboard_data_path.exists():
        st.caption(
            "Report last updated: "
            + datetime.fromtimestamp(dashboard_data_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        )
    render_info_card(
        "⚠ Review Support Notice",
        """
        <p>The current model has limited predictive strength. Results should be used as review-support signals, not as automatic approval or rejection decisions.</p>
        <p>Final decisions should be made by officers using business rules, data quality checks, and reviewer judgment.</p>
        """,
        tone="warning",
    )

    if dashboard_data_path.exists():
        raw_row_count, raw_column_count, audit_report = load_dataset_audit_cached(
            str(dashboard_data_path),
            file_signature(dashboard_data_path),
        )
        missing_critical_fields = len(audit_report["missing_behavioral_columns"])

        st.markdown("### Data Readiness Summary")
        st.markdown(
            '<div class="report-kpi-grid">'
            + report_kpi_card_html("Total Records Reviewed", f"{raw_row_count:,}", "Records included in this report", "▦", "success")
            + report_kpi_card_html("Available Data Fields", f"{raw_column_count:,}", "Columns available for review", "≡", "success")
            + report_kpi_card_html(
                "Duplicate Records Found",
                f"{audit_report['duplicated_rows']:,}",
                "Potential repeated records",
                "⧉",
                "warning" if audit_report["duplicated_rows"] else "success",
            )
            + report_kpi_card_html(
                "Missing Critical Fields",
                f"{missing_critical_fields:,}",
                "Important risk fields not available",
                "!",
                "warning" if missing_critical_fields else "success",
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Data Quality Alerts")
        report_alerts: list[str] = []
        target_counts = pd.Series(audit_report["target_distribution"], dtype="float64")
        if len(target_counts) > 1 and target_counts.sum() > 0:
            target_share_spread = float(target_counts.max() - target_counts.min()) / float(target_counts.sum())
            if target_share_spread <= 0.10:
                report_alerts.append(
                    report_alert_card_html(
                        "Target Distribution Check",
                        "Loan status classes are almost evenly distributed. Please confirm this reflects real business data and not artificially balanced sample data.",
                    )
                )
        if audit_report["missing_behavioral_columns"]:
            report_alerts.append(
                report_alert_card_html(
                    "Limited Repayment History",
                    "Repayment behavior fields are missing, so review scores are based mostly on application-level information.",
                )
            )
        if audit_report["duplicated_rows"]:
            report_alerts.append(
                report_alert_card_html(
                    "Duplicate Record Check",
                    "Potential repeated records were found. Review duplicates before using portfolio totals for decision-making.",
                )
            )
        if report_alerts:
            st.markdown('<div class="report-alert-stack">' + "".join(report_alerts) + "</div>", unsafe_allow_html=True)
        else:
            render_info_card("Data Quality Status", "<p>No major data quality alerts were identified in the current audit.</p>", tone="success")

        st.markdown("### Loan Status Distribution")
        st.caption("Shows how records are distributed across loan statuses in the dataset.")
        if audit_report["target_distribution"]:
            distribution_df = pd.DataFrame(
                audit_report["target_distribution"].items(),
                columns=["loan_status", "records"],
            )
            distribution_df["loan_status"] = distribution_df["loan_status"].astype(str).str.title()
            render_bar_chart(
                distribution_df,
                x="loan_status",
                y="records",
                color="loan_status",
                color_discrete_map=STATUS_COLORS,
                title="Loan Status Distribution",
                labels={"loan_status": "Loan Status", "records": "Records"},
                show_share_labels=True,
            )
            with st.expander("View raw distribution table", expanded=False):
                st.dataframe(distribution_df, use_container_width=True, height=220)
        else:
            st.info("No status-like field was found for distribution display.")

        st.markdown("### Missing Risk Information")
        if not audit_report["available_behavioral_columns"]:
            st.caption("No repayment behavior fields are available in this dataset.")
        st.markdown(
            '<div class="report-chip-panel">'
            + report_chip_group_html(
                "Available fields",
                audit_report["available_behavioral_columns"],
                "No repayment behavior fields available",
            )
            + report_chip_group_html(
                "Missing fields",
                audit_report["missing_behavioral_columns"],
                "No critical repayment fields missing",
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Technical Details")
        with st.expander("Top missing-value rates", expanded=False):
            missing_table = pd.DataFrame(
                audit_report["missing_value_rates_top20"].items(),
                columns=["column", "missing_rate"],
            )
            missing_table["missing_rate"] = missing_table["missing_rate"].map(lambda value: f"{value:.1%}")
            st.dataframe(missing_table, use_container_width=True, height=360)

        with st.expander("Visible columns", expanded=False):
            preview_rows = st.slider("Rows to preview in technical table", min_value=5, max_value=50, value=15, step=5)
            if dashboard_data_path.suffix.lower() == ".parquet":
                raw_preview = pd.read_parquet(dashboard_data_path).head(preview_rows)
            else:
                raw_preview = pd.read_csv(dashboard_data_path, nrows=preview_rows)
            selected_columns = st.multiselect(
                "Visible columns",
                options=raw_preview.columns.tolist(),
                default=raw_preview.columns.tolist()[: min(len(raw_preview.columns), 12)],
            )
            if selected_columns:
                st.dataframe(raw_preview[selected_columns], use_container_width=True, height=560)
            else:
                st.info("Choose at least one column to preview.")

        with st.expander("Raw audit details", expanded=False):
            st.json(audit_report)

        with st.expander("Developer notes", expanded=False):
            st.write(
                {
                    "dataset_source": str(dashboard_data_path),
                    "last_updated": datetime.fromtimestamp(dashboard_data_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "audit_warning_count": len(audit_report.get("warnings", [])),
                }
            )
    else:
        st.warning("The raw dataset file was not found.")
