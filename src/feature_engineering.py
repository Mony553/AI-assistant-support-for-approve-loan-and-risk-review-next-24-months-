from __future__ import annotations

import ast
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd


DATE_COLUMNS = [
    "createdAt.$date",
    "issuedDate.$date",
    "effectiveDate.$date",
    "maturityDate.$date",
    "expiryDate.$date",
    "cancellationDate.$date",
    "signatureDate.$date",
    "updatedAt.$date",
]

BUSINESS_AMOUNT_COLUMNS = ["annual_turnover", "total_asset"]


def _feature_safe_name(value: str) -> str:
    return value.replace(".", "_").replace("$", "")


def safe_parse(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    return None


def _to_number(value: Any) -> float:
    return pd.to_numeric(value, errors="coerce")


def _get_number(d: Dict[str, Any], keys: Iterable[str]) -> float:
    for key in keys:
        if key in d:
            return _to_number(d.get(key))
    return np.nan


def _safe_divide(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    result = numerator / denominator
    if isinstance(result, pd.Series):
        result = result.replace([np.inf, -np.inf], np.nan)
    return result


def _normalize_gender(value: Any) -> str:
    if pd.isna(value):
        return "unknown"

    gender = str(value).strip().lower()
    if not gender:
        return "unknown"
    if gender in {"female", "f"}:
        return "female"
    if gender in {"male", "m"}:
        return "male"
    return gender


def _as_numeric_series(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index, dtype="float64")
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _as_categorical_series(series: pd.Series | None, index: pd.Index, casing: str = "lower") -> pd.Series:
    if series is None:
        return pd.Series("unknown", index=index, dtype="string")

    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.fillna("unknown").replace({"": "unknown"})

    if casing == "upper":
        return cleaned.str.upper()
    if casing == "title":
        return cleaned.str.title()
    if casing == "lower":
        return cleaned.str.lower()
    return cleaned


def _bucketize_series(series: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    bucketed = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    return bucketed.astype("string").fillna("unknown")


def _ordinal_band_label(series: pd.Series, prefix: str) -> pd.Series:
    rounded = pd.to_numeric(series, errors="coerce").round()
    return rounded.map(lambda value: f"{prefix}_band_{int(value)}" if pd.notna(value) else "unknown").astype("string")


def looks_like_banded_ordinal(series: pd.Series | None, max_unique: int = 20, max_value: float = 20.0) -> bool:
    if series is None:
        return False

    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return False
    if numeric.nunique() > max_unique:
        return False
    if float(numeric.max()) > max_value:
        return False
    return bool(np.allclose(numeric.to_numpy(), np.round(numeric.to_numpy())))


def describe_base_feature_semantics(base_df: pd.DataFrame) -> dict[str, Any]:
    semantics: dict[str, Any] = {"banded_financial_columns": {}, "notes": []}

    for column in BUSINESS_AMOUNT_COLUMNS:
        if column not in base_df.columns:
            continue

        is_banded = looks_like_banded_ordinal(base_df[column])
        semantics["banded_financial_columns"][column] = is_banded
        if is_banded:
            semantics["notes"].append(
                f"{column} behaves like a low-cardinality ordinal code in this dataset, not a monetary amount."
            )

    return semantics


def extract_borrower_features(value: Any) -> pd.Series:
    items = value if isinstance(value, list) else []
    first = items[0] if items and isinstance(items[0], dict) else {}

    scores = []
    genders = []

    for item in items:
        if isinstance(item, dict):
            scores.append(_to_number(item.get("score")))
            genders.append(_normalize_gender(item.get("gender")))

    score_series = pd.Series(scores, dtype="float64")
    first_gender = _normalize_gender(first.get("gender"))

    if score_series.empty or score_series.isna().all():
        first_score = 0
        avg_score = 0
        max_score = 0
        min_score = 0
        score_missing = 1
    else:
        first_score = _to_number(first.get("score"))
        if pd.isna(first_score):
            first_score = 0

        avg_score = score_series.mean()
        max_score = score_series.max()
        min_score = score_series.min()
        score_missing = 0

    return pd.Series(
        {
            "num_borrowers": len(items),
            "first_borrower_gender": first_gender,
            "first_borrower_gender_missing": int(first_gender == "unknown"),
            "first_borrower_score": first_score,
            "avg_borrower_score": avg_score,
            "max_borrower_score": max_score,
            "min_borrower_score": min_score,
            "borrower_score_missing": score_missing,
            "borrower_has_female": int(any(g == "female" for g in genders)) if genders else 0,
            "borrower_has_male": int(any(g == "male" for g in genders)) if genders else 0,
        }
    )


def extract_loan_features(value: Any) -> pd.Series:
    items = value if isinstance(value, list) else []

    rates = []
    tenures = []
    amounts = []

    for item in items:
        if not isinstance(item, dict):
            continue

        rates.append(_get_number(item, ["interestRatePerAnnum", "interestRate", "rate"]))
        tenures.append(_get_number(item, ["loanTenure", "tenure", "tenor"]))
        amounts.append(_get_number(item, ["loanAmount", "amount", "disbursementAmount"]))

    rate_series = pd.Series(rates, dtype="float64")
    tenure_series = pd.Series(tenures, dtype="float64")
    amount_series = pd.Series(amounts, dtype="float64")

    return pd.Series(
        {
            "num_loans": len(items),
            "avg_interest_rate": rate_series.mean(),
            "max_interest_rate": rate_series.max(),
            "avg_loan_tenure": tenure_series.mean(),
            "max_loan_tenure": tenure_series.max(),
            "avg_nested_loan_amount": amount_series.mean(),
            "max_nested_loan_amount": amount_series.max(),
        }
    )


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    nested_cols = ["borrowers", "loans", "securityTypes", "cifIds"]
    for col in nested_cols:
        if col in df.columns:
            df[f"{col}_parsed"] = df[col].apply(safe_parse)

    if "borrowers_parsed" in df.columns:
        borrower_features = df["borrowers_parsed"].apply(extract_borrower_features)
        df = pd.concat([df, borrower_features], axis=1)

    if "loans_parsed" in df.columns:
        loan_features = df["loans_parsed"].apply(extract_loan_features)
        df = pd.concat([df, loan_features], axis=1)

    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True, format="mixed")
            df[f"{_feature_safe_name(col)}_missing"] = df[col].isna().astype(int)
            df[f"{_feature_safe_name(col)}_timestamp"] = df[col].astype("int64") // 10**9
            df.loc[df[col].isna(), f"{_feature_safe_name(col)}_timestamp"] = 0

    return df


def build_candidate_feature_frame(base_df: pd.DataFrame) -> pd.DataFrame:
    feature_df = pd.DataFrame(index=base_df.index)

    loan_amount = _as_numeric_series(base_df.get("loan_amount"), base_df.index)
    guarantee_amount = _as_numeric_series(base_df.get("guarantee_amount"), base_df.index)
    guarantee_ratio_pct = _as_numeric_series(base_df.get("guarantee_ratio"), base_df.index)
    guarantee_tenure_months = _as_numeric_series(base_df.get("guarantee_tenure_months"), base_df.index)
    annual_turnover = _as_numeric_series(base_df.get("annual_turnover"), base_df.index)
    total_asset = _as_numeric_series(base_df.get("total_asset"), base_df.index)
    staff_count = _as_numeric_series(base_df.get("staff_count"), base_df.index)
    borrower_score = _as_numeric_series(base_df.get("borrower_score"), base_df.index)
    related_interest_rate = _as_numeric_series(base_df.get("related_interest_rate"), base_df.index)
    related_loan_tenure_months = _as_numeric_series(base_df.get("related_loan_tenure_months"), base_df.index)
    related_loan_amount = _as_numeric_series(base_df.get("related_loan_amount"), base_df.index)
    loan_duration_days = _as_numeric_series(base_df.get("loan_duration_days"), base_df.index)
    created_to_issued_days = _as_numeric_series(base_df.get("created_to_issued_days"), base_df.index)
    issued_to_effective_days = _as_numeric_series(base_df.get("issued_to_effective_days"), base_df.index)
    effective_to_maturity_days = _as_numeric_series(base_df.get("effective_to_maturity_days"), base_df.index)
    max_loan_amount_current_app = _as_numeric_series(base_df.get("max_loan_amount_current_app"), base_df.index)
    num_borrowers = _as_numeric_series(base_df.get("num_borrowers"), base_df.index)
    num_loans = _as_numeric_series(base_df.get("num_loans"), base_df.index)
    avg_borrower_score = _as_numeric_series(base_df.get("avg_borrower_score"), base_df.index)
    max_borrower_score = _as_numeric_series(base_df.get("max_borrower_score"), base_df.index)
    min_borrower_score = _as_numeric_series(base_df.get("min_borrower_score"), base_df.index)
    max_interest_rate = _as_numeric_series(base_df.get("max_interest_rate"), base_df.index)
    max_loan_tenure = _as_numeric_series(base_df.get("max_loan_tenure"), base_df.index)
    max_nested_loan_amount = _as_numeric_series(base_df.get("max_nested_loan_amount"), base_df.index)
    security_type_count = _as_numeric_series(base_df.get("security_type_count"), base_df.index)
    cif_id_count = _as_numeric_series(base_df.get("cif_id_count"), base_df.index)

    annual_turnover_is_band = looks_like_banded_ordinal(annual_turnover)
    total_asset_is_band = looks_like_banded_ordinal(total_asset)

    feature_df["borrower_type"] = _as_categorical_series(base_df.get("borrower_type"), base_df.index, casing="lower")
    feature_df["guarantee_product"] = _as_categorical_series(base_df.get("guarantee_product"), base_df.index, casing="upper")
    feature_df["currency"] = _as_categorical_series(base_df.get("currency"), base_df.index, casing="upper")
    feature_df["business_sector"] = _as_categorical_series(base_df.get("business_sector"), base_df.index, casing="lower")
    feature_df["business_type"] = _as_categorical_series(base_df.get("business_type"), base_df.index, casing="lower")
    feature_df["borrower_gender"] = _as_categorical_series(base_df.get("borrower_gender"), base_df.index, casing="lower")
    feature_df["business_constituency"] = _as_categorical_series(
        base_df.get("business_constituency"),
        base_df.index,
        casing="lower",
    )
    feature_df["business_type_code"] = _as_categorical_series(
        base_df.get("business_type_code"),
        base_df.index,
        casing="lower",
    )

    feature_df["loan_amount"] = loan_amount
    feature_df["guarantee_amount"] = guarantee_amount
    feature_df["guarantee_ratio_pct"] = guarantee_ratio_pct
    feature_df["guarantee_tenure_months"] = guarantee_tenure_months
    feature_df["annual_turnover_code"] = annual_turnover
    feature_df["total_asset_code"] = total_asset
    feature_df["staff_count"] = staff_count
    feature_df["borrower_score"] = borrower_score
    feature_df["related_interest_rate"] = related_interest_rate
    feature_df["related_loan_tenure_months"] = related_loan_tenure_months
    feature_df["related_loan_amount"] = related_loan_amount
    feature_df["loan_duration_days"] = loan_duration_days
    feature_df["created_to_issued_days"] = created_to_issued_days
    feature_df["issued_to_effective_days"] = issued_to_effective_days
    feature_df["effective_to_maturity_days"] = effective_to_maturity_days
    feature_df["max_loan_amount_current_app"] = max_loan_amount_current_app
    feature_df["num_borrowers"] = num_borrowers
    feature_df["num_loans"] = num_loans
    feature_df["avg_borrower_score"] = avg_borrower_score
    feature_df["max_borrower_score"] = max_borrower_score
    feature_df["min_borrower_score"] = min_borrower_score
    feature_df["max_interest_rate"] = max_interest_rate
    feature_df["max_loan_tenure"] = max_loan_tenure
    feature_df["max_nested_loan_amount"] = max_nested_loan_amount
    feature_df["security_type_count"] = security_type_count
    feature_df["cif_id_count"] = cif_id_count
    feature_df["business_negative_list_flag"] = _as_numeric_series(base_df.get("business_negative_list_flag"), base_df.index)
    feature_df["sector_other_flag"] = _as_numeric_series(base_df.get("sector_other_flag"), base_df.index)
    feature_df["sector_industry_flag"] = _as_numeric_series(base_df.get("sector_industry_flag"), base_df.index)
    feature_df["sector_agriculture_flag"] = _as_numeric_series(base_df.get("sector_agriculture_flag"), base_df.index)
    feature_df["sector_fee_flag"] = _as_numeric_series(base_df.get("sector_fee_flag"), base_df.index)
    feature_df["sgbl_large_firm_flag"] = _as_numeric_series(base_df.get("sgbl_large_firm_flag"), base_df.index)
    feature_df["sgbl_sme_flag"] = _as_numeric_series(base_df.get("sgbl_sme_flag"), base_df.index)
    feature_df["sgbl_current_app_flag"] = _as_numeric_series(base_df.get("sgbl_current_app_flag"), base_df.index)

    feature_df["guarantee_ratio"] = _safe_divide(guarantee_amount, loan_amount)
    feature_df["guarantee_gap_amount"] = loan_amount - guarantee_amount
    feature_df["loan_per_staff"] = _safe_divide(loan_amount, staff_count)
    feature_df["amount_to_tenure_ratio"] = _safe_divide(loan_amount, guarantee_tenure_months)
    feature_df["amount_to_contract_days_ratio"] = _safe_divide(loan_amount, effective_to_maturity_days)
    feature_df["loan_amount_per_month"] = feature_df["amount_to_tenure_ratio"]
    feature_df["log_loan_amount"] = np.log1p(loan_amount.clip(lower=0))
    feature_df["loan_amount_per_borrower"] = _safe_divide(loan_amount, num_borrowers)
    feature_df["loan_to_max_current_app_ratio"] = _safe_divide(loan_amount, max_loan_amount_current_app)
    feature_df["guarantee_coverage_gap_pct"] = 1.0 - feature_df["guarantee_ratio"]
    feature_df["related_loan_amount_ratio"] = _safe_divide(loan_amount, related_loan_amount)
    feature_df["guarantee_to_related_loan_ratio"] = _safe_divide(guarantee_amount, related_loan_amount)
    feature_df["nested_loan_headroom"] = max_nested_loan_amount - loan_amount
    feature_df["loans_per_borrower"] = _safe_divide(num_loans, num_borrowers)
    feature_df["security_types_per_borrower"] = _safe_divide(security_type_count, num_borrowers)
    feature_df["cif_ids_per_borrower"] = _safe_divide(cif_id_count, num_borrowers)
    feature_df["borrower_score_range"] = max_borrower_score - min_borrower_score
    feature_df["borrower_score_mean_gap"] = avg_borrower_score - borrower_score
    feature_df["interest_rate_spread"] = max_interest_rate - related_interest_rate
    feature_df["multiple_borrower_flag"] = (num_borrowers.fillna(0) > 1).astype("float64")
    feature_df["has_security_flag"] = (security_type_count.fillna(0) > 0).astype("float64")
    feature_df["has_collateral"] = feature_df["has_security_flag"]
    feature_df["multi_security_flag"] = (security_type_count.fillna(0) > 1).astype("float64")
    feature_df["security_count"] = security_type_count
    feature_df["borrower_count"] = num_borrowers
    feature_df["loan_age_days"] = (created_to_issued_days.fillna(0) + issued_to_effective_days.fillna(0)).astype("float64")
    feature_df["time_to_maturity_days"] = effective_to_maturity_days
    feature_df["linked_loan_count"] = num_loans
    feature_df["linked_loan_flag"] = (num_loans.fillna(0) > 1).astype("float64")
    feature_df["contract_complexity_score"] = (
        num_borrowers.fillna(0)
        + num_loans.fillna(0)
        + security_type_count.fillna(0)
        + cif_id_count.fillna(0)
    ).astype("float64")
    feature_df["contract_complexity_indicator"] = _bucketize_series(
        feature_df["contract_complexity_score"],
        bins=[-np.inf, 2, 4, 7, np.inf],
        labels=["simple", "moderate", "complex", "very_complex"],
    )

    if not total_asset_is_band:
        feature_df["loan_to_asset_ratio"] = _safe_divide(loan_amount, total_asset)
        feature_df["asset_buffer"] = total_asset - loan_amount

    if not annual_turnover_is_band:
        feature_df["turnover_to_loan_ratio"] = _safe_divide(annual_turnover, loan_amount)
        feature_df["turnover_buffer"] = annual_turnover - loan_amount

    if not annual_turnover_is_band and not total_asset_is_band:
        feature_df["turnover_to_asset_ratio"] = _safe_divide(annual_turnover, total_asset)

    if annual_turnover_is_band:
        feature_df["annual_turnover_band"] = _ordinal_band_label(annual_turnover, "turnover")
    if total_asset_is_band:
        feature_df["total_asset_band"] = _ordinal_band_label(total_asset, "asset")

    feature_df["staff_bucket"] = _bucketize_series(
        staff_count,
        bins=[-np.inf, 5, 20, 50, 200, np.inf],
        labels=["micro", "small", "growing", "mid", "large"],
    )
    feature_df["borrower_score_bucket"] = _bucketize_series(
        borrower_score,
        bins=[-np.inf, 300, 500, 650, 800, np.inf],
        labels=["very_low", "low", "medium", "strong", "excellent"],
    )
    feature_df["guarantee_ratio_bucket"] = _bucketize_series(
        guarantee_ratio_pct,
        bins=[-np.inf, 30, 50, 70, 90, np.inf],
        labels=["very_low", "low", "medium", "high", "very_high"],
    )
    feature_df["guarantee_tenure_bucket"] = _bucketize_series(
        guarantee_tenure_months,
        bins=[-np.inf, 12, 24, 60, 84, np.inf],
        labels=["very_short", "short", "medium", "long", "very_long"],
    )
    feature_df["loan_term_bucket"] = feature_df["guarantee_tenure_bucket"]
    feature_df["contract_days_bucket"] = _bucketize_series(
        effective_to_maturity_days,
        bins=[-np.inf, 30, 180, 365, 730, np.inf],
        labels=["very_short", "short", "medium", "long", "very_long"],
    )
    feature_df["loan_size_bucket"] = _bucketize_series(
        loan_amount,
        bins=[-np.inf, 100_000, 500_000, 1_000_000, 5_000_000, np.inf],
        labels=["micro", "small", "medium", "large", "very_large"],
    )
    non_missing_loan_amount = loan_amount.dropna()
    loan_amount_median = float(non_missing_loan_amount.median()) if not non_missing_loan_amount.empty else np.nan
    feature_df["is_large_loan"] = (
        (loan_amount > loan_amount_median).astype("float64")
        if np.isfinite(loan_amount_median)
        else pd.Series(np.nan, index=feature_df.index, dtype="float64")
    )
    feature_df["borrower_count_bucket"] = _bucketize_series(
        num_borrowers,
        bins=[-np.inf, 1, 2, 4, np.inf],
        labels=["single", "pair", "small_group", "large_group"],
    )
    feature_df["loan_relationship_bucket"] = _bucketize_series(
        num_loans,
        bins=[-np.inf, 1, 2, 4, np.inf],
        labels=["single", "pair", "multi", "complex"],
    )
    feature_df["security_type_bucket"] = _bucketize_series(
        security_type_count,
        bins=[-np.inf, 0, 1, 2, np.inf],
        labels=["none", "single", "dual", "stacked"],
    )
    feature_df["cif_id_bucket"] = _bucketize_series(
        cif_id_count,
        bins=[-np.inf, 1, 2, 4, np.inf],
        labels=["single", "pair", "multi", "complex"],
    )
    feature_df["borrower_currency_segment"] = (
        feature_df["borrower_type"].astype("string").fillna("unknown")
        + "__"
        + feature_df["currency"].astype("string").fillna("unknown")
    )
    feature_df["business_profile_segment"] = (
        feature_df["business_sector"].astype("string").fillna("unknown")
        + "__"
        + feature_df["business_type"].astype("string").fillna("unknown")
    )
    feature_df["product_sector_segment"] = (
        feature_df["guarantee_product"].astype("string").fillna("unknown")
        + "__"
        + feature_df["business_sector"].astype("string").fillna("unknown")
    )
    feature_df["borrower_sector_segment"] = (
        feature_df["borrower_type"].astype("string").fillna("unknown")
        + "__"
        + feature_df["business_sector"].astype("string").fillna("unknown")
    )
    feature_df["currency_sector_segment"] = (
        feature_df["currency"].astype("string").fillna("unknown")
        + "__"
        + feature_df["business_sector"].astype("string").fillna("unknown")
    )
    feature_df["portfolio_complexity_segment"] = (
        feature_df["borrower_count_bucket"].astype("string").fillna("unknown")
        + "__"
        + feature_df["loan_relationship_bucket"].astype("string").fillna("unknown")
        + "__"
        + feature_df["security_type_bucket"].astype("string").fillna("unknown")
    )

    tracked_missing_columns = [
        "loan_amount",
        "guarantee_amount",
        "guarantee_tenure_months",
        "borrower_score",
        "related_interest_rate",
        "related_loan_tenure_months",
        "related_loan_amount",
        "loan_duration_days",
        "created_to_issued_days",
        "issued_to_effective_days",
        "effective_to_maturity_days",
        "staff_count",
        "num_borrowers",
        "num_loans",
        "security_type_count",
    ]
    for column in tracked_missing_columns:
        if column in feature_df.columns:
            feature_df[f"{column}_missing_flag"] = feature_df[column].isna().astype("float64")

    outlier_specs = {
        "loan_amount": loan_amount,
        "guarantee_amount": guarantee_amount,
        "borrower_score": borrower_score,
        "guarantee_tenure_months": guarantee_tenure_months,
        "effective_to_maturity_days": effective_to_maturity_days,
        "amount_to_tenure_ratio": feature_df["amount_to_tenure_ratio"],
    }
    for name, series in outlier_specs.items():
        numeric = pd.to_numeric(series, errors="coerce")
        valid = numeric.dropna()
        if valid.empty:
            feature_df[f"{name}_outlier_flag"] = 0.0
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            feature_df[f"{name}_outlier_flag"] = 0.0
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        feature_df[f"{name}_outlier_flag"] = ((numeric < lower) | (numeric > upper)).astype("float64")

    for column in feature_df.select_dtypes(include=["number"]).columns:
        feature_df.loc[~np.isfinite(feature_df[column]), column] = np.nan

    return feature_df
