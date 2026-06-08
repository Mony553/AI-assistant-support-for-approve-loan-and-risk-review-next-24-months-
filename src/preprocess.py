from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .batch_schema import (
    build_batch_model_input_frame,
    build_batch_template_frame,
    build_observation_context_frame,
    get_batch_all_columns,
    get_batch_categorical_columns,
    get_batch_model_input_columns,
    get_batch_numeric_columns,
    get_batch_reference_columns,
    get_batch_required_columns,
    get_batch_schema_fields,
)
from .status_utils import (
    BUSINESS_STATUS_TARGET_CLASSES,
    BUSINESS_STATUS_TARGET_NAME,
    RAW_STATUS_TO_BUSINESS_STATUS,
    build_business_status_series,
)
from .utils import DATA_PROCESSED, DATA_RAW, ensure_directories


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TargetCandidate:
    name: str
    positive_label: str
    negative_label: str
    description: str
    positive_statuses: tuple[str, ...]
    horizon_days: int
    business_priority: int
    uses_proxy_outcome_date: bool = True


TARGET_CANDIDATES: list[TargetCandidate] = [
    TargetCandidate(
        name="review_risk_12m_proxy_target",
        positive_label="higher_review_priority_12m",
        negative_label="standard_review_priority_12m",
        description="Review-risk proxy target: final status is claimed and contractual outcome falls within 12 months of decision date.",
        positive_statuses=("claimed",),
        horizon_days=365,
        business_priority=1,
    ),
    TargetCandidate(
        name="review_risk_proxy_target",
        positive_label="higher_review_priority_24m",
        negative_label="standard_review_priority_24m",
        description="Review-risk proxy target: final status is claimed and contractual outcome falls within 24 months of decision date.",
        positive_statuses=("claimed",),
        horizon_days=730,
        business_priority=2,
    ),
    TargetCandidate(
        name="review_risk_36m_proxy_target",
        positive_label="higher_review_priority_36m",
        negative_label="standard_review_priority_36m",
        description="Review-risk proxy target: final status is claimed and contractual outcome falls within 36 months of decision date.",
        positive_statuses=("claimed",),
        horizon_days=1095,
        business_priority=3,
    ),
    TargetCandidate(
        name="future_adverse_outcome_12m_proxy",
        positive_label="adverse_within_12m",
        negative_label="no_adverse_within_12m",
        description="Fallback review-risk proxy target: final status is claimed or expired and contractual outcome falls within 12 months of decision date.",
        positive_statuses=("claimed", "expired"),
        horizon_days=365,
        business_priority=4,
    ),
    TargetCandidate(
        name="future_adverse_outcome_24m_proxy",
        positive_label="adverse_within_24m",
        negative_label="no_adverse_within_24m",
        description="Fallback review-risk proxy target: final status is claimed or expired and contractual outcome falls within 24 months of decision date.",
        positive_statuses=("claimed", "expired"),
        horizon_days=730,
        business_priority=5,
    ),
    TargetCandidate(
        name="future_adverse_outcome_36m_proxy",
        positive_label="adverse_within_36m",
        negative_label="no_adverse_within_36m",
        description="Fallback review-risk proxy target: final status is claimed or expired and contractual outcome falls within 36 months of decision date.",
        positive_statuses=("claimed", "expired"),
        horizon_days=1095,
        business_priority=6,
    ),
]

REVIEW_RISK_24M_PROXY_TARGET = "review_risk_24m_proxy_target"

DIRECT_TARGET_COLUMNS = {
    REVIEW_RISK_24M_PROXY_TARGET,
    "review_risk_12m_proxy_target",
    "review_risk_proxy_target",
    "review_risk_36m_proxy_target",
    "future_claim_risk_12m_proxy",
    "future_claim_risk_24m_proxy",
    "future_claim_risk_36m_proxy",
    "future_adverse_outcome_12m_proxy",
    "future_adverse_outcome_24m_proxy",
    "future_adverse_outcome_36m_proxy",
    "claimed_target",
    "claimed_vs_not_claimed",
    "business_status",
    "status",
    "predicted_status",
    "predicted_risk_flag",
    "predicted_risk_probability",
    "risk_score",
    "review_risk_score",
    "review_risk_score_0_100",
    "review_risk_level",
    "diagnostic_risk_score",
    "diagnostic_risk_level",
    "diagnostic_claimed_probability",
    "claim_probability",
    "claimed_probability",
}

POST_OUTCOME_LEAKAGE_COLUMNS = {
    "isActive",
    "cancellationDate",
    "cancellationDate.$date",
    "signatureDate",
    "signatureDate.$date",
    "claim_date",
    "claimDate",
    "claimDate.$date",
    "claimed_date",
    "claimedDate",
    "claimedDate.$date",
    "default_date",
    "defaultDate",
    "defaultDate.$date",
    "write_off_date",
    "writeOffDate",
    "writeOffDate.$date",
    "settlement_date",
    "settlementDate",
    "settlementDate.$date",
    "final_status",
    "current_status",
}

REVIEW_RISK_TARGET_LEAKAGE_COLUMNS = DIRECT_TARGET_COLUMNS | POST_OUTCOME_LEAKAGE_COLUMNS | {"riskLevel"}


def _first_existing_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    return next((column for column in aliases if column in df.columns), None)


def _numeric_series(df: pd.DataFrame, aliases: list[str], default: float = np.nan) -> pd.Series:
    column = _first_existing_column(df, aliases)
    if column is None:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _normalized_text_series(df: pd.DataFrame, aliases: list[str]) -> pd.Series:
    column = _first_existing_column(df, aliases)
    if column is None:
        return pd.Series("", index=df.index, dtype="string")
    return (
        df[column]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.lower()
        .str.replace("_", " ", regex=False)
        .str.replace("-", " ", regex=False)
    )


def _boolean_warning_series(df: pd.DataFrame, aliases: list[str]) -> pd.Series:
    column = _first_existing_column(df, aliases)
    if column is None:
        return pd.Series(False, index=df.index, dtype="bool")
    series = df[column]
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).ne(0)
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.lower()
        .isin({"1", "true", "yes", "y", "amended", "restructured", "renewed"})
    )


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    numerator = pd.to_numeric(numerator, errors="coerce")
    return (numerator / denominator).replace([np.inf, -np.inf], np.nan)


def build_review_risk_24m_proxy_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the primary 24-month guarantee review-risk proxy target.

    The target is intentionally conservative and column-safe: every signal is
    used only when present, and direct target/post-outcome fields should be
    removed from model inputs after this target is created.
    """
    result = df.copy()

    loan_amount = _numeric_series(result, ["loan_amount", "loanAmount", "related_loan_amount"])
    guarantee_amount = _numeric_series(
        result,
        ["guarantee_amount", "guaranteeAmount", "guaranteeRequestInformation.totalGuaranteeAmount"],
    )
    outstanding_balance = _numeric_series(
        result,
        ["outstanding_balance", "outstandingBalance", "outstanding_amount", "outstandingAmount"],
    )

    if "outstanding_to_loan_ratio" not in result.columns:
        result["outstanding_to_loan_ratio"] = _safe_ratio(outstanding_balance, loan_amount)
    if "outstanding_to_guarantee_ratio" not in result.columns:
        result["outstanding_to_guarantee_ratio"] = _safe_ratio(outstanding_balance, guarantee_amount)
    if "loan_to_guarantee_ratio" not in result.columns:
        result["loan_to_guarantee_ratio"] = _safe_ratio(loan_amount, guarantee_amount)

    status = _normalized_text_series(result, ["status", "final_status", "current_status", "raw_status"])
    status_signal = status.isin({"claimed", "claim", "default", "defaulted"})

    risk_level = _normalized_text_series(result, ["riskLevel", "risk_level", "bank_risk_level"])
    risk_level_signal = risk_level.isin({"high", "critical", "very high", "high risk", "critical risk"})

    lifecycle_signal = (
        _boolean_warning_series(result, ["is_amended", "amended", "isAmended"])
        | _boolean_warning_series(result, ["is_restructured", "restructured", "isRestructured"])
        | _boolean_warning_series(result, ["is_renewed", "renewed", "isRenewed"])
    )

    performing_loan_ratio = _numeric_series(result, ["performing_loan_ratio", "performingLoanRatio"])
    performing_signal = performing_loan_ratio.lt(0.80) & performing_loan_ratio.notna()

    borrower_score = _numeric_series(result, ["borrower_score", "first_borrower_score", "avg_borrower_score"])
    borrower_signal = ((borrower_score.le(0.40) & borrower_score.ge(0)) | borrower_score.le(550)) & borrower_score.notna()

    guarantee_ratio = _numeric_series(
        result,
        ["guaranteeRatio", "guarantee_ratio", "guarantee_ratio_pct", "guaranteeRequestInformation.guaranteeRatio"],
    )
    guarantee_ratio_normalized = guarantee_ratio.where(guarantee_ratio <= 1.0, guarantee_ratio / 100.0)
    guarantee_ratio_signal = guarantee_ratio_normalized.ge(0.80) & guarantee_ratio_normalized.notna()

    outstanding_to_loan_signal = pd.to_numeric(result["outstanding_to_loan_ratio"], errors="coerce").ge(0.90)
    outstanding_to_guarantee_signal = pd.to_numeric(result["outstanding_to_guarantee_ratio"], errors="coerce").ge(1.50)
    loan_to_guarantee_signal = pd.to_numeric(result["loan_to_guarantee_ratio"], errors="coerce").ge(1.95)

    soft_signal_count = (
        lifecycle_signal.astype(int)
        + performing_signal.astype(int)
        + borrower_signal.astype(int)
        + guarantee_ratio_signal.astype(int)
        + outstanding_to_loan_signal.fillna(False).astype(int)
        + outstanding_to_guarantee_signal.fillna(False).astype(int)
        + loan_to_guarantee_signal.fillna(False).astype(int)
    )
    target = status_signal | (risk_level_signal & soft_signal_count.ge(2)) | soft_signal_count.ge(3)

    result[REVIEW_RISK_24M_PROXY_TARGET] = target.astype("int64")
    counts = result[REVIEW_RISK_24M_PROXY_TARGET].value_counts(dropna=False).reindex([0, 1], fill_value=0)
    logger.info(
        "%s counts: negative=%s positive=%s positive_rate=%.4f",
        REVIEW_RISK_24M_PROXY_TARGET,
        int(counts.loc[0]),
        int(counts.loc[1]),
        float(result[REVIEW_RISK_24M_PROXY_TARGET].mean()) if len(result) else 0.0,
    )
    return result


def drop_review_risk_target_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    leakage_columns = [
        column
        for column in df.columns
        if column in REVIEW_RISK_TARGET_LEAKAGE_COLUMNS
        or "target" in column.lower()
        or "proxy" in column.lower()
        or "claim date" in column.lower()
        or "default date" in column.lower()
    ]
    return df.drop(columns=leakage_columns, errors="ignore")

RISK_ENCODING_CANDIDATE_COLUMNS = [
    "borrower_type",
    "guarantee_product",
    "currency",
    "business_sector",
    "business_type",
    "business_constituency",
    "staff_bucket",
    "borrower_score_bucket",
    "guarantee_ratio_bucket",
    "loan_size_bucket",
    "borrower_currency_segment",
    "business_profile_segment",
    "product_sector_segment",
    "borrower_sector_segment",
    "currency_sector_segment",
    "portfolio_complexity_segment",
]

STATUS_SOURCE_COLUMN = "status"
BUSINESS_STATUS_TARGET = BUSINESS_STATUS_TARGET_NAME
BUSINESS_STATUS_CLASS_ORDER = BUSINESS_STATUS_TARGET_CLASSES
BUSINESS_STATUS_MAPPING = RAW_STATUS_TO_BUSINESS_STATUS

PREDICTION_LEAKAGE_COLUMNS = [
    STATUS_SOURCE_COLUMN,
    BUSINESS_STATUS_TARGET,
    "predicted_status",
    "claimed_flag",
    "claim_risk_label",
    "diagnostic_risk_level",
    "claimed_probability",
    "diagnostic_claimed_probability",
    "risk_score",
    "diagnostic_risk_score",
    "review_flag",
    "recommendation",
    "loan_health",
    "mismatch_severity",
    "cancellationDate",
    "cancellationDate.$date",
    "signatureDate",
    "signatureDate.$date",
    "final_status",
    "claim_date",
    "default_date",
]


def load_raw_data(file_path: str | None = None) -> pd.DataFrame:
    source = file_path or str(DATA_RAW)
    return pd.read_csv(source, low_memory=False)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    return cleaned


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_columns(df)

    if STATUS_SOURCE_COLUMN in cleaned.columns:
        cleaned[STATUS_SOURCE_COLUMN] = cleaned[STATUS_SOURCE_COLUMN].astype("string").str.strip().str.lower()
        cleaned = cleaned[cleaned[STATUS_SOURCE_COLUMN].notna()]

    return cleaned.copy()


def build_business_status_target(status_series: pd.Series) -> pd.Series:
    return build_business_status_series(status_series)


def _normalize_column_token(value: str) -> str:
    return "".join(character.lower() for character in str(value).strip() if character.isalnum())


def drop_prediction_leakage_columns(
    df: pd.DataFrame,
    *,
    preserve_columns: set[str] | None = None,
) -> pd.DataFrame:
    preserved = {str(column) for column in (preserve_columns or set())}
    leakage_tokens = {_normalize_column_token(column) for column in PREDICTION_LEAKAGE_COLUMNS}
    columns_to_drop = [
        column
        for column in df.columns
        if column not in preserved and _normalize_column_token(str(column)) in leakage_tokens
    ]
    if not columns_to_drop:
        return df.copy()
    return df.drop(columns=columns_to_drop, errors="ignore").copy()


def _resolve_model_target(cleaned: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    if target == BUSINESS_STATUS_TARGET:
        if STATUS_SOURCE_COLUMN not in cleaned.columns:
            raise ValueError(
                f"Target column '{BUSINESS_STATUS_TARGET}' requires source column '{STATUS_SOURCE_COLUMN}'."
            )
        y = build_business_status_target(cleaned[STATUS_SOURCE_COLUMN])
    else:
        if target not in cleaned.columns:
            raise ValueError(f"Target column '{target}' not found in dataset.")
        y = cleaned[target].astype("string").str.strip().str.lower()

    valid_rows = y.notna()
    filtered = cleaned.loc[valid_rows].copy()
    return filtered, y.loc[valid_rows].copy()


def infer_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = [column for column in df.columns if column not in categorical_cols]
    return categorical_cols, numeric_cols


def build_model_frame(
    df: pd.DataFrame,
    target: str = "status",
    modeling_mode: Literal["realistic", "current_status"] = "realistic",
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    if modeling_mode != "realistic":
        raise ValueError("Only 'realistic' modeling_mode is supported.")

    cleaned = clean_data(df)
    cleaned, y = _resolve_model_target(cleaned, target)
    X = build_batch_model_input_frame(
        drop_prediction_leakage_columns(cleaned, preserve_columns={target, STATUS_SOURCE_COLUMN})
    )
    categorical_cols, numeric_cols = infer_feature_types(X)
    return X, y, categorical_cols, numeric_cols


def _sort_target_candidates() -> list[TargetCandidate]:
    return sorted(TARGET_CANDIDATES, key=lambda candidate: candidate.business_priority)


def build_candidate_target_report(df: pd.DataFrame) -> dict[str, Any]:
    cleaned = clean_data(df)
    context = build_observation_context_frame(cleaned)
    status = cleaned["status"].astype("string").str.strip().str.lower()

    decision_date = context["decision_date"]
    contractual_outcome_date = context["contractual_outcome_date"]
    observation_end_date = context["updated_at"].dropna().max()
    if pd.isna(observation_end_date):
        observation_end_date = contractual_outcome_date.dropna().max()

    contractual_outcome_days = (contractual_outcome_date - decision_date).dt.days.astype("float64")

    candidates: list[dict[str, Any]] = []
    for candidate in _sort_target_candidates():
        eligible_mask = (decision_date + pd.to_timedelta(candidate.horizon_days, unit="D")) <= observation_end_date
        eligible_mask = eligible_mask.fillna(False)

        y = (
            status.isin(candidate.positive_statuses)
            & contractual_outcome_days.le(candidate.horizon_days)
        ).astype(int)
        y_eligible = y.loc[eligible_mask]
        decision_eligible = decision_date.loc[eligible_mask]

        candidates.append(
            {
                "name": candidate.name,
                "positive_label": candidate.positive_label,
                "negative_label": candidate.negative_label,
                "description": candidate.description,
                "positive_statuses": list(candidate.positive_statuses),
                "horizon_days": candidate.horizon_days,
                "uses_proxy_outcome_date": candidate.uses_proxy_outcome_date,
                "eligible_rows": int(eligible_mask.sum()),
                "positive_rows": int(y_eligible.sum()),
                "positive_rate": float(y_eligible.mean()) if len(y_eligible) else 0.0,
                "decision_date_min": str(decision_eligible.min()) if decision_eligible.notna().any() else None,
                "decision_date_max": str(decision_eligible.max()) if decision_eligible.notna().any() else None,
                "eligible_mask": eligible_mask,
                "target_series": y,
            }
        )

    return {
        "observation_end_date": str(observation_end_date),
        "decision_date_min": str(decision_date.min()),
        "decision_date_max": str(decision_date.max()),
        "candidates": candidates,
    }


def _candidate_is_supported(candidate_report: dict[str, Any]) -> bool:
    return (
        candidate_report["eligible_rows"] >= 10000
        and candidate_report["positive_rows"] >= 500
        and 0.03 <= candidate_report["positive_rate"] <= 0.35
    )


def select_target_candidate(df: pd.DataFrame, target_strategy: str = "auto") -> dict[str, Any]:
    report = build_candidate_target_report(df)
    candidates = report["candidates"]

    if target_strategy != "auto":
        for candidate in candidates:
            if candidate["name"] == target_strategy:
                selected = candidate
                break
        else:
            raise ValueError(
                f"Unknown target strategy '{target_strategy}'. Available: "
                + ", ".join(candidate["name"] for candidate in candidates)
            )
    else:
        selected = next((candidate for candidate in candidates if _candidate_is_supported(candidate)), None)
        if selected is None:
            selected = max(candidates, key=lambda candidate: (candidate["positive_rows"], -candidate["business_priority"] if "business_priority" in candidate else 0))

    selected_name = selected["name"]
    selection_reason = (
        "Automatically selected the earliest business-priority target with enough observed rows and positive events."
        if target_strategy == "auto"
        else f"Selected explicitly via target_strategy='{target_strategy}'."
    )

    supported_candidates = [
        {
            "name": candidate["name"],
            "eligible_rows": candidate["eligible_rows"],
            "positive_rows": candidate["positive_rows"],
            "positive_rate": candidate["positive_rate"],
            "supported": _candidate_is_supported(candidate),
        }
        for candidate in candidates
    ]

    return {
        "selected_name": selected_name,
        "selection_reason": selection_reason,
        "observation_end_date": report["observation_end_date"],
        "supported_candidates": supported_candidates,
        "selected_candidate": selected,
        "all_candidates": candidates,
    }


def build_future_risk_model_frame(
    df: pd.DataFrame,
    target_strategy: str = "auto",
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], dict[str, Any]]:
    cleaned = clean_data(df)
    selection = select_target_candidate(cleaned, target_strategy=target_strategy)
    selected = selection["selected_candidate"]

    context = build_observation_context_frame(cleaned)
    eligible_mask = selected["eligible_mask"].fillna(False)
    decision_date = context.loc[eligible_mask, "decision_date"].copy()

    X = build_batch_model_input_frame(cleaned).loc[eligible_mask].copy()
    y = selected["target_series"].loc[eligible_mask].astype("int64").copy()
    categorical_cols, numeric_cols = infer_feature_types(X)

    metadata = {
        "target_name": selected["name"],
        "positive_label": selected["positive_label"],
        "negative_label": selected["negative_label"],
        "description": selected["description"],
        "horizon_days": selected["horizon_days"],
        "positive_statuses": selected["positive_statuses"],
        "uses_proxy_outcome_date": selected["uses_proxy_outcome_date"],
        "observation_end_date": selection["observation_end_date"],
        "selection_reason": selection["selection_reason"],
        "supported_candidates": selection["supported_candidates"],
        "eligible_row_count": int(len(X)),
        "positive_rate": float(y.mean()) if len(y) else 0.0,
        "decision_date": decision_date,
    }

    return X, y, categorical_cols, numeric_cols, metadata


def build_time_based_split_indices(
    decision_date: pd.Series,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> dict[str, Any]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1.")

    if decision_date.isna().any():
        raise ValueError("decision_date contains missing values; cannot build a time-based split.")

    ordered_index = decision_date.sort_values(kind="mergesort").index.to_numpy()
    total_rows = len(ordered_index)
    train_end = int(total_rows * train_fraction)
    valid_end = int(total_rows * (train_fraction + validation_fraction))

    train_idx = ordered_index[:train_end]
    valid_idx = ordered_index[train_end:valid_end]
    test_idx = ordered_index[valid_end:]

    def _date_range(idx: np.ndarray) -> dict[str, str | None]:
        series = decision_date.loc[idx]
        return {
            "min": str(series.min()) if len(series) else None,
            "max": str(series.max()) if len(series) else None,
        }

    return {
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "ranges": {
            "train": _date_range(train_idx),
            "validation": _date_range(valid_idx),
            "test": _date_range(test_idx),
        },
    }


def get_batch_schema_metadata() -> dict[str, Any]:
    return {
        "schema_fields": get_batch_schema_fields(),
        "all_columns": get_batch_all_columns(),
        "required_columns": get_batch_required_columns(),
        "model_input_columns": get_batch_model_input_columns(),
        "reference_columns": get_batch_reference_columns(),
        "categorical_columns": get_batch_categorical_columns(),
        "numeric_columns": get_batch_numeric_columns(),
    }


def save_processed_data(df: pd.DataFrame, file_name: str = "cleaned_output.csv") -> str:
    ensure_directories()
    output_path = DATA_PROCESSED / file_name
    batch_template = build_batch_template_frame(df)
    batch_template.to_csv(output_path, index=False)
    return str(output_path)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_columns: list[str], min_count: int = 100, min_frequency: float = 0.005):
        self.categorical_columns = list(categorical_columns)
        self.min_count = min_count
        self.min_frequency = min_frequency

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        del y
        frame = X.copy()
        self.feature_names_in_ = frame.columns.tolist()
        self.kept_categories_: dict[str, set[str]] = {}

        sample_size = max(len(frame), 1)
        threshold = max(self.min_count, int(np.ceil(sample_size * self.min_frequency)))

        for column in self.categorical_columns:
            if column not in frame.columns:
                self.kept_categories_[column] = {"unknown"}
                continue

            normalized = (
                frame[column]
                .astype("string")
                .str.strip()
                .fillna("unknown")
                .replace({"": "unknown"})
            )
            counts = normalized.value_counts(dropna=False)
            kept = counts[counts >= threshold].index.tolist()
            self.kept_categories_[column] = set(kept) | {"unknown"}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()

        for column in self.categorical_columns:
            if column not in frame.columns:
                continue

            normalized = (
                frame[column]
                .astype("string")
                .str.strip()
                .fillna("unknown")
                .replace({"": "unknown"})
            )
            kept = self.kept_categories_.get(column, {"unknown"})
            frame[column] = normalized.where(normalized.isin(kept), "other")

        return frame


class FeatureFramePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        categorical_columns: list[str],
        numeric_columns: list[str],
        rare_min_count: int = 100,
        rare_min_frequency: float = 0.005,
        clip_quantiles: tuple[float, float] = (0.01, 0.99),
        skew_threshold: float = 1.5,
        wide_range_ratio: float = 50.0,
        large_value_threshold: float = 1_000_000.0,
        risk_encoding_columns: list[str] | None = None,
        risk_encoding_smoothing: float = 75.0,
    ):
        self.categorical_columns = list(categorical_columns)
        self.numeric_columns = list(numeric_columns)
        self.rare_min_count = rare_min_count
        self.rare_min_frequency = rare_min_frequency
        self.clip_quantiles = clip_quantiles
        self.skew_threshold = skew_threshold
        self.wide_range_ratio = wide_range_ratio
        self.large_value_threshold = large_value_threshold
        self.risk_encoding_columns = list(risk_encoding_columns) if risk_encoding_columns is not None else None
        self.risk_encoding_smoothing = risk_encoding_smoothing

    def _ensure_runtime_state(self) -> None:
        if not hasattr(self, "categorical_columns_"):
            self.categorical_columns_ = list(getattr(self, "categorical_columns", []))
        if not hasattr(self, "numeric_columns_"):
            self.numeric_columns_ = list(getattr(self, "numeric_columns", []))
        if not hasattr(self, "rare_category_grouper_"):
            self.rare_category_grouper_ = None
        if not hasattr(self, "numeric_plan_"):
            self.numeric_plan_ = {}
        if not hasattr(self, "risk_encoding_columns"):
            self.risk_encoding_columns = None
        if not hasattr(self, "risk_encoding_smoothing"):
            self.risk_encoding_smoothing = 75.0
        if not hasattr(self, "risk_encoding_global_rate_"):
            self.risk_encoding_global_rate_ = 0.0
        if not hasattr(self, "risk_encoding_columns_"):
            self.risk_encoding_columns_ = []
        if not hasattr(self, "risk_encoding_maps_"):
            self.risk_encoding_maps_ = {}
        if not hasattr(self, "risk_encoding_output_columns_"):
            self.risk_encoding_output_columns_ = []
        if not hasattr(self, "base_output_columns_"):
            self.base_output_columns_ = list(getattr(self, "output_columns_", []))
        if not hasattr(self, "output_columns_"):
            self.output_columns_ = list(self.base_output_columns_) + list(self.risk_encoding_output_columns_)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._ensure_runtime_state()

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        self._ensure_runtime_state()
        frame = X.copy()
        self.feature_names_in_ = frame.columns.tolist()
        self.categorical_columns_ = [column for column in self.categorical_columns if column in frame.columns]
        self.numeric_columns_ = [column for column in self.numeric_columns if column in frame.columns]
        ordered_columns = list(dict.fromkeys(self.categorical_columns_ + self.numeric_columns_))
        self.base_output_columns_ = [column for column in self.feature_names_in_ if column in set(ordered_columns)]
        self.numeric_plan_: dict[str, dict[str, float | bool | None]] = {}

        self.rare_category_grouper_ = (
            RareCategoryGrouper(
                categorical_columns=self.categorical_columns_,
                min_count=self.rare_min_count,
                min_frequency=self.rare_min_frequency,
            ).fit(frame[self.categorical_columns_])
            if self.categorical_columns_
            else None
        )

        frame_for_encoding = frame.copy()
        for column in self.categorical_columns_:
            frame_for_encoding[column] = (
                frame_for_encoding[column]
                .astype("string")
                .str.strip()
                .fillna("unknown")
                .replace({"": "unknown"})
            )

        if self.rare_category_grouper_ is not None and self.categorical_columns_:
            frame_for_encoding.loc[:, self.categorical_columns_] = self.rare_category_grouper_.transform(
                frame_for_encoding[self.categorical_columns_]
            )

        self.risk_encoding_global_rate_ = 0.0
        self.risk_encoding_columns_ = []
        self.risk_encoding_maps_: dict[str, dict[str, dict[str, float]]] = {}
        self.risk_encoding_output_columns_: list[str] = []

        if y is not None and self.categorical_columns_:
            y_series = pd.to_numeric(pd.Series(y, index=frame.index), errors="coerce").fillna(0.0).astype("float64")
            self.risk_encoding_global_rate_ = float(y_series.mean()) if len(y_series) else 0.0
            candidate_columns = self.risk_encoding_columns or RISK_ENCODING_CANDIDATE_COLUMNS
            self.risk_encoding_columns_ = [column for column in candidate_columns if column in self.categorical_columns_]

            for column in self.risk_encoding_columns_:
                category_series = (
                    frame_for_encoding[column]
                    .astype("string")
                    .str.strip()
                    .fillna("unknown")
                    .replace({"": "unknown"})
                )
                stats = (
                    pd.DataFrame({"category": category_series, "target": y_series})
                    .groupby("category", dropna=False)["target"]
                    .agg(["mean", "count"])
                )
                if stats.empty or stats.shape[0] <= 1:
                    continue

                smoothed_rate = (
                    (stats["mean"] * stats["count"]) + (self.risk_encoding_smoothing * self.risk_encoding_global_rate_)
                ) / (stats["count"] + self.risk_encoding_smoothing)
                log_support = np.log1p(stats["count"].astype("float64"))

                self.risk_encoding_maps_[column] = {
                    "risk_rate": {str(key): float(value) for key, value in smoothed_rate.items()},
                    "support": {str(key): float(value) for key, value in log_support.items()},
                }
                self.risk_encoding_output_columns_.extend(
                    [
                        f"{column}__historical_risk_rate",
                        f"{column}__historical_support",
                    ]
                )

        self.output_columns_ = self.base_output_columns_ + self.risk_encoding_output_columns_

        for column in self.numeric_columns_:
            series = pd.to_numeric(frame[column], errors="coerce").astype("float64")
            non_missing = series.dropna()

            if non_missing.empty:
                self.numeric_plan_[column] = {
                    "clip_lower": None,
                    "clip_upper": None,
                    "signed_log": False,
                    "fill_value": 0.0,
                }
                continue

            q_low = float(non_missing.quantile(self.clip_quantiles[0]))
            q_high = float(non_missing.quantile(self.clip_quantiles[1]))
            median_abs = float(non_missing.abs().median())
            q99_abs = float(non_missing.abs().quantile(self.clip_quantiles[1]))
            unique_count = int(non_missing.nunique())
            skew_value = float(non_missing.skew()) if len(non_missing) > 2 else 0.0
            max_abs = float(non_missing.abs().max())

            use_clip = unique_count > 10 and np.isfinite(q_low) and np.isfinite(q_high) and q_low < q_high
            use_signed_log = (
                unique_count > 10
                and (
                    abs(skew_value) >= self.skew_threshold
                    or max_abs >= self.large_value_threshold
                    or q99_abs / max(median_abs, 1e-9) >= self.wide_range_ratio
                )
            )

            transformed = series.copy()
            if use_clip:
                transformed = transformed.clip(lower=q_low, upper=q_high)
            if use_signed_log:
                transformed = np.sign(transformed) * np.log1p(np.abs(transformed))

            fill_value = float(transformed.median()) if transformed.notna().any() else 0.0
            self.numeric_plan_[column] = {
                "clip_lower": q_low if use_clip else None,
                "clip_upper": q_high if use_clip else None,
                "signed_log": use_signed_log,
                "fill_value": fill_value,
            }

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._ensure_runtime_state()
        frame = X.copy()

        for column in self.categorical_columns_:
            if column not in frame.columns:
                frame[column] = "unknown"
            frame[column] = (
                frame[column]
                .astype("string")
                .str.strip()
                .fillna("unknown")
                .replace({"": "unknown"})
            )

        if self.rare_category_grouper_ is not None and self.categorical_columns_:
            frame.loc[:, self.categorical_columns_] = self.rare_category_grouper_.transform(frame[self.categorical_columns_])

        for column in self.numeric_columns_:
            if column not in frame.columns:
                frame[column] = np.nan

            series = pd.to_numeric(frame[column], errors="coerce").astype("float64")
            plan = self.numeric_plan_[column]

            if plan["clip_lower"] is not None and plan["clip_upper"] is not None:
                series = series.clip(lower=float(plan["clip_lower"]), upper=float(plan["clip_upper"]))
            if bool(plan["signed_log"]):
                series = np.sign(series) * np.log1p(np.abs(series))

            frame[column] = series.fillna(float(plan["fill_value"]))

        for column, mapping in self.risk_encoding_maps_.items():
            category_series = (
                frame[column]
                .astype("string")
                .str.strip()
                .fillna("unknown")
                .replace({"": "unknown"})
            )
            frame[f"{column}__historical_risk_rate"] = (
                category_series.map(mapping["risk_rate"]).astype("float64").fillna(float(self.risk_encoding_global_rate_))
            )
            frame[f"{column}__historical_support"] = (
                category_series.map(mapping["support"]).astype("float64").fillna(0.0)
            )

        return frame.reindex(columns=self.output_columns_)

    def get_report(self) -> dict[str, Any]:
        self._ensure_runtime_state()
        return {
            "categorical_columns": list(self.categorical_columns_),
            "numeric_columns": list(self.numeric_columns_) + list(self.risk_encoding_output_columns_),
            "rare_category_threshold": {
                "min_count": self.rare_min_count,
                "min_frequency": self.rare_min_frequency,
            },
            "numeric_transform_plan": self.numeric_plan_,
            "risk_encoding": {
                "enabled": bool(self.risk_encoding_maps_),
                "global_rate": float(self.risk_encoding_global_rate_),
                "source_columns": list(self.risk_encoding_maps_.keys()),
                "derived_columns": list(self.risk_encoding_output_columns_),
                "smoothing": float(self.risk_encoding_smoothing),
            },
        }


def build_feature_preprocessor(
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> FeatureFramePreprocessor:
    return FeatureFramePreprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
    )


def _select_numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=["number", "bool"]).columns.tolist()


def _select_categorical_feature_columns(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()


def build_model_preprocessor(
    categorical_columns: list[str],
    numeric_columns: list[str],
    encoding: str = "onehot",
) -> Pipeline:
    if encoding == "onehot":
        categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        categorical_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")

    frame_preprocessor = build_feature_preprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", "passthrough", _select_numeric_feature_columns),
            ("cat", categorical_encoder, _select_categorical_feature_columns),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_frame", frame_preprocessor),
            ("encode", column_transformer),
        ]
    )


def clone_feature_preprocessor(preprocessor: FeatureFramePreprocessor) -> FeatureFramePreprocessor:
    return clone(preprocessor)
