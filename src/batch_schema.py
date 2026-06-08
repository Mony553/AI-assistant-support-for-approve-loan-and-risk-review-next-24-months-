from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .feature_engineering import (
    build_candidate_feature_frame,
    extract_borrower_features,
    extract_loan_features,
    safe_parse,
)


MISSING_VALUE_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nat", "-"}

PRODUCTION_BATCH_SCHEMA_FIELDS: list[dict[str, Any]] = [
    {
        "name": "loan_id",
        "type": "categorical",
        "required": False,
        "model_input": False,
        "description": "Unique loan or application identifier used for tracking and exports.",
        "aliases": ["loan id", "application_id", "application id", "appNo", "guaranteeAppId", "lgNo", "_id.$oid"],
    },
    {
        "name": "bank_risk_level",
        "type": "categorical",
        "required": False,
        "model_input": False,
        "description": "Optional bank-assigned risk level used for comparison only.",
        "aliases": ["riskLevel", "risk level", "bank risk level"],
    },
    {
        "name": "borrower_type",
        "type": "categorical",
        "required": True,
        "description": "Primary borrower type, such as individual or company.",
        "aliases": ["typeMainBorrower", "borrower type", "main borrower type"],
    },
    {
        "name": "guarantee_product",
        "type": "categorical",
        "required": True,
        "description": "Guarantee product or scheme code.",
        "aliases": ["acronym", "guarantee product", "product code"],
    },
    {
        "name": "currency",
        "type": "categorical",
        "required": True,
        "description": "Loan currency.",
        "aliases": ["currency"],
    },
    {
        "name": "loan_amount",
        "type": "numeric",
        "required": True,
        "description": "Approved loan amount.",
        "aliases": ["loanAmount", "loan amount"],
    },
    {
        "name": "guarantee_amount",
        "type": "numeric",
        "required": True,
        "description": "Guaranteed amount.",
        "aliases": ["guaranteeRequestInformation.totalGuaranteeAmount", "guarantee amount", "total guarantee amount"],
    },
    {
        "name": "guarantee_ratio",
        "type": "numeric",
        "required": True,
        "description": "Guarantee coverage ratio at approval time.",
        "aliases": ["guaranteeRequestInformation.guaranteeRatio", "guarantee ratio"],
    },
    {
        "name": "guarantee_tenure_months",
        "type": "numeric",
        "required": True,
        "description": "Guarantee tenure in months.",
        "aliases": ["guaranteeRequestInformation.guaranteeTenureMonths", "guarantee tenure months"],
    },
    {
        "name": "annual_turnover",
        "type": "numeric",
        "required": True,
        "description": "Reported annual turnover or turnover band code.",
        "aliases": ["business.annualTurnover", "annual turnover"],
    },
    {
        "name": "total_asset",
        "type": "numeric",
        "required": True,
        "description": "Reported total asset amount or asset band code.",
        "aliases": ["business.totalAsset", "total asset", "total assets"],
    },
    {
        "name": "staff_count",
        "type": "numeric",
        "required": True,
        "description": "Number of full-time staff.",
        "aliases": ["business.numberOfFulltimeStaff", "staff count", "fulltime staff", "full_time_staff"],
    },
    {
        "name": "business_sector",
        "type": "categorical",
        "required": True,
        "description": "Primary business sector.",
        "aliases": ["business.businessSector", "business sector"],
    },
    {
        "name": "business_type",
        "type": "categorical",
        "required": True,
        "description": "Borrower business type or size class.",
        "aliases": ["business.typeOfBusiness", "business type", "business size", "business_size"],
    },
    {
        "name": "borrower_gender",
        "type": "categorical",
        "required": False,
        "description": "Primary borrower gender.",
        "aliases": ["first_borrower_gender", "borrower gender", "genderOwnBiz"],
    },
    {
        "name": "borrower_score",
        "type": "numeric",
        "required": False,
        "description": "Primary borrower score or rating.",
        "aliases": ["first_borrower_score", "borrower score"],
    },
    {
        "name": "related_interest_rate",
        "type": "numeric",
        "required": False,
        "description": "Interest rate for the related or reference facility at decision time, if available.",
        "aliases": ["avg_interest_rate", "related interest rate", "interest rate"],
    },
    {
        "name": "related_loan_tenure_months",
        "type": "numeric",
        "required": False,
        "description": "Tenure in months for the related or reference facility.",
        "aliases": ["avg_loan_tenure", "related loan tenure months", "loan tenure"],
    },
    {
        "name": "related_loan_amount",
        "type": "numeric",
        "required": False,
        "description": "Amount for the related or reference facility.",
        "aliases": ["avg_nested_loan_amount", "related loan amount"],
    },
    {
        "name": "loan_duration_days",
        "type": "numeric",
        "required": False,
        "description": "Total contractual duration in days.",
        "aliases": ["loan duration days", "loan_duration", "loan_duration_day"],
    },
    {
        "name": "created_to_issued_days",
        "type": "numeric",
        "required": False,
        "description": "Days between application creation and issuance.",
        "aliases": ["created_to_issued_days"],
    },
    {
        "name": "issued_to_effective_days",
        "type": "numeric",
        "required": False,
        "description": "Days between issuance and effective date.",
        "aliases": ["issued_to_effective_days"],
    },
    {
        "name": "effective_to_maturity_days",
        "type": "numeric",
        "required": False,
        "description": "Days between effective date and maturity date.",
        "aliases": ["effective_to_maturity_days"],
    },
    {
        "name": "business_constituency",
        "type": "categorical",
        "required": False,
        "description": "Borrower business constituency.",
        "aliases": ["business.businessConstituency", "business constituency"],
    },
    {
        "name": "business_negative_list_flag",
        "type": "boolean",
        "required": False,
        "description": "Whether the borrower is in a business negative list.",
        "aliases": ["business.businessInNegativeList", "business negative list"],
    },
    {
        "name": "business_type_code",
        "type": "categorical",
        "required": False,
        "description": "Underlying business type code from the source system.",
        "aliases": ["business.type", "business type code"],
    },
    {
        "name": "sector_other_flag",
        "type": "boolean",
        "required": False,
        "description": "Sector-other flag from the source system.",
        "aliases": ["sectorOther", "sector other"],
    },
    {
        "name": "sector_industry_flag",
        "type": "boolean",
        "required": False,
        "description": "Sector-industry flag from the source system.",
        "aliases": ["sectorIndustry", "sector industry"],
    },
    {
        "name": "sector_agriculture_flag",
        "type": "boolean",
        "required": False,
        "description": "Sector-agriculture flag from the source system.",
        "aliases": ["sectorAgriculture", "sector agriculture"],
    },
    {
        "name": "sector_fee_flag",
        "type": "boolean",
        "required": False,
        "description": "Sector-fee flag from the source system.",
        "aliases": ["sectorFee", "sector fee"],
    },
    {
        "name": "sgbl_large_firm_flag",
        "type": "boolean",
        "required": False,
        "description": "Large-firm segment flag.",
        "aliases": ["sgblLargeFirm", "large firm flag"],
    },
    {
        "name": "sgbl_sme_flag",
        "type": "boolean",
        "required": False,
        "description": "SME segment flag.",
        "aliases": ["sgblSme", "sme flag"],
    },
    {
        "name": "sgbl_current_app_flag",
        "type": "boolean",
        "required": False,
        "description": "Current-application flag from the source system.",
        "aliases": ["sgblCurrentApp", "current app flag"],
    },
    {
        "name": "max_loan_amount_current_app",
        "type": "numeric",
        "required": False,
        "description": "Maximum loan amount associated with the current application context.",
        "aliases": ["maxLoanAmountCurrentApp", "max loan amount current app"],
    },
    {
        "name": "num_borrowers",
        "type": "numeric",
        "required": False,
        "description": "Number of borrowers linked to the application.",
        "aliases": ["num_borrowers", "borrower count"],
    },
    {
        "name": "num_loans",
        "type": "numeric",
        "required": False,
        "description": "Number of related or nested loans found in the source record.",
        "aliases": ["num_loans", "loan count"],
    },
    {
        "name": "avg_borrower_score",
        "type": "numeric",
        "required": False,
        "description": "Average borrower score across linked borrowers.",
        "aliases": ["avg_borrower_score", "average borrower score"],
    },
    {
        "name": "max_borrower_score",
        "type": "numeric",
        "required": False,
        "description": "Maximum borrower score across linked borrowers.",
        "aliases": ["max_borrower_score", "maximum borrower score"],
    },
    {
        "name": "min_borrower_score",
        "type": "numeric",
        "required": False,
        "description": "Minimum borrower score across linked borrowers.",
        "aliases": ["min_borrower_score", "minimum borrower score"],
    },
    {
        "name": "max_interest_rate",
        "type": "numeric",
        "required": False,
        "description": "Maximum interest rate found across linked loans.",
        "aliases": ["max_interest_rate", "maximum interest rate"],
    },
    {
        "name": "max_loan_tenure",
        "type": "numeric",
        "required": False,
        "description": "Maximum tenor found across linked loans.",
        "aliases": ["max_loan_tenure", "maximum loan tenure"],
    },
    {
        "name": "max_nested_loan_amount",
        "type": "numeric",
        "required": False,
        "description": "Maximum amount found across linked loans.",
        "aliases": ["max_nested_loan_amount", "maximum nested loan amount"],
    },
    {
        "name": "security_type_count",
        "type": "numeric",
        "required": False,
        "description": "Number of security or collateral types attached to the application.",
        "aliases": ["security_type_count", "security count", "collateral type count"],
    },
    {
        "name": "cif_id_count",
        "type": "numeric",
        "required": False,
        "description": "Number of CIF identifiers attached to the application.",
        "aliases": ["cif_id_count", "cif count"],
    },
]


def get_batch_schema_fields() -> list[dict[str, Any]]:
    return [{**field, "aliases": list(field.get("aliases", []))} for field in PRODUCTION_BATCH_SCHEMA_FIELDS]


def get_batch_all_columns() -> list[str]:
    return [str(field["name"]) for field in PRODUCTION_BATCH_SCHEMA_FIELDS]


def get_batch_required_columns() -> list[str]:
    return [str(field["name"]) for field in PRODUCTION_BATCH_SCHEMA_FIELDS if field.get("required", True)]


def get_batch_reference_columns() -> list[str]:
    return [str(field["name"]) for field in PRODUCTION_BATCH_SCHEMA_FIELDS if not field.get("model_input", True)]


def get_batch_model_input_columns() -> list[str]:
    return [str(field["name"]) for field in PRODUCTION_BATCH_SCHEMA_FIELDS if field.get("model_input", True)]


def get_batch_categorical_columns() -> list[str]:
    return [
        str(field["name"])
        for field in PRODUCTION_BATCH_SCHEMA_FIELDS
        if field.get("model_input", True) and field["type"] == "categorical"
    ]


def get_batch_numeric_columns() -> list[str]:
    return [
        str(field["name"])
        for field in PRODUCTION_BATCH_SCHEMA_FIELDS
        if field.get("model_input", True) and field["type"] in {"numeric", "boolean"}
    ]


def _series_missing_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series.isna()

    stringified = series.astype("string")
    normalized = stringified.str.strip().str.lower()
    return stringified.isna() | normalized.isin(MISSING_VALUE_TOKENS)


def _column(df: pd.DataFrame, name: str) -> pd.Series | None:
    return df[name] if name in df.columns else None


def _coalesce_series(index: pd.Index, *series_list: pd.Series | None) -> pd.Series:
    result = pd.Series(pd.NA, index=index, dtype="object")
    for series in series_list:
        if series is None:
            continue
        candidate = series.reindex(index)
        missing_mask = _series_missing_mask(result)
        candidate_mask = _series_missing_mask(candidate)
        fill_mask = missing_mask & ~candidate_mask
        if fill_mask.any():
            result.loc[fill_mask] = candidate.loc[fill_mask].astype("object")
    return result


def _clean_text_series(series: pd.Series, casing: str = "lower") -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.str.lower().isin(MISSING_VALUE_TOKENS), pd.NA)
    if casing == "upper":
        return cleaned.str.upper()
    if casing == "title":
        return cleaned.str.title()
    if casing == "lower":
        return cleaned.str.lower()
    return cleaned


def _numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.mask(_series_missing_mask(series), pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return numeric.astype("float64")


def _boolean_series(series: pd.Series) -> pd.Series:
    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n"}

    normalized = _clean_text_series(series, casing="lower")
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result.loc[normalized.isin(true_values)] = True
    result.loc[normalized.isin(false_values)] = False
    return result


def _boolean_to_float(series: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[series == True] = 1.0
    result.loc[series == False] = 0.0
    return result


def _datetime_series(series: pd.Series) -> pd.Series:
    cleaned = series.mask(_series_missing_mask(series), pd.NA)
    return pd.to_datetime(cleaned, errors="coerce", utc=True, format="mixed")


def _normalized_gender_series(series: pd.Series) -> pd.Series:
    normalized = _clean_text_series(series, casing="lower")
    normalized = normalized.replace({"f": "female", "m": "male"})
    return normalized.fillna("unknown")


def _borrower_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    if "borrowers" not in df.columns:
        return pd.DataFrame(index=df.index)

    parsed = df["borrowers"].apply(safe_parse)
    return parsed.apply(extract_borrower_features)


def _loan_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    if "loans" not in df.columns:
        return pd.DataFrame(index=df.index)

    parsed = df["loans"].apply(safe_parse)
    return parsed.apply(extract_loan_features)


def _parsed_item_count_frame(df: pd.DataFrame, column_name: str, output_name: str) -> pd.DataFrame:
    if column_name not in df.columns:
        return pd.DataFrame(index=df.index)

    parsed = df[column_name].apply(safe_parse)
    counts = parsed.apply(lambda value: float(len(value)) if isinstance(value, list) else np.nan)
    return pd.DataFrame({output_name: counts}, index=df.index)


def build_observation_context_frame(df: pd.DataFrame) -> pd.DataFrame:
    index = df.index
    created = _datetime_series(_coalesce_series(index, _column(df, "createdAt.$date"), _column(df, "created_at")))
    app_created = _datetime_series(
        _coalesce_series(index, _column(df, "appCreatedAt.$date"), _column(df, "app_created_at"))
    )
    issued = _datetime_series(_coalesce_series(index, _column(df, "issuedDate.$date"), _column(df, "issued_date")))
    effective = _datetime_series(
        _coalesce_series(index, _column(df, "effectiveDate.$date"), _column(df, "effective_date"))
    )
    maturity = _datetime_series(
        _coalesce_series(index, _column(df, "maturityDate.$date"), _column(df, "maturity_date"))
    )
    expiry = _datetime_series(_coalesce_series(index, _column(df, "expiryDate.$date"), _column(df, "expiry_date")))
    cancellation = _datetime_series(
        _coalesce_series(index, _column(df, "cancellationDate.$date"), _column(df, "cancellation_date"))
    )
    updated = _datetime_series(_coalesce_series(index, _column(df, "updatedAt.$date"), _column(df, "updated_at")))

    decision_date = effective.combine_first(issued).combine_first(created).combine_first(app_created)
    contractual_outcome_date = expiry.combine_first(maturity)
    loan_duration_days = (contractual_outcome_date - decision_date).dt.days.astype("float64")
    created_to_issued_days = (issued - created).dt.days.astype("float64")
    issued_to_effective_days = (effective - issued).dt.days.astype("float64")
    effective_to_maturity_days = (maturity - effective).dt.days.astype("float64")

    return pd.DataFrame(
        {
            "created_date": created,
            "app_created_date": app_created,
            "issued_date": issued,
            "effective_date": effective,
            "decision_date": decision_date,
            "maturity_date": maturity,
            "expiry_date": expiry,
            "cancellation_date": cancellation,
            "contractual_outcome_date": contractual_outcome_date,
            "updated_at": updated,
            "loan_duration_days": loan_duration_days,
            "created_to_issued_days": created_to_issued_days,
            "issued_to_effective_days": issued_to_effective_days,
            "effective_to_maturity_days": effective_to_maturity_days,
        },
        index=index,
    )


def build_batch_template_frame(df: pd.DataFrame) -> pd.DataFrame:
    working_df = df.copy()
    working_df.columns = [str(column).strip() for column in working_df.columns]

    borrower_features = _borrower_feature_frame(working_df)
    loan_features = _loan_feature_frame(working_df)
    security_type_features = _parsed_item_count_frame(working_df, "securityTypes", "security_type_count")
    cif_features = _parsed_item_count_frame(working_df, "cifIds", "cif_id_count")
    observation_context = build_observation_context_frame(working_df)

    borrower_gender = _coalesce_series(
        working_df.index,
        _column(working_df, "borrower_gender"),
        _column(working_df, "first_borrower_gender"),
        borrower_features.get("first_borrower_gender"),
        _column(working_df, "genderOwnBiz"),
    )
    borrower_score = _coalesce_series(
        working_df.index,
        _column(working_df, "borrower_score"),
        _column(working_df, "first_borrower_score"),
        borrower_features.get("first_borrower_score"),
    )
    related_interest_rate = _coalesce_series(
        working_df.index,
        _column(working_df, "related_interest_rate"),
        _column(working_df, "avg_interest_rate"),
        loan_features.get("avg_interest_rate"),
    )
    related_loan_tenure = _coalesce_series(
        working_df.index,
        _column(working_df, "related_loan_tenure_months"),
        _column(working_df, "avg_loan_tenure"),
        loan_features.get("avg_loan_tenure"),
    )
    related_loan_amount = _coalesce_series(
        working_df.index,
        _column(working_df, "related_loan_amount"),
        _column(working_df, "avg_nested_loan_amount"),
        loan_features.get("avg_nested_loan_amount"),
    )

    template_df = pd.DataFrame(index=working_df.index)
    template_df["loan_id"] = _clean_text_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "loan_id"),
            _column(working_df, "application_id"),
            _column(working_df, "appNo"),
            _column(working_df, "guaranteeAppId"),
            _column(working_df, "lgNo"),
            _column(working_df, "_id.$oid"),
        ),
        casing="none",
    )
    template_df["bank_risk_level"] = _clean_text_series(
        _coalesce_series(working_df.index, _column(working_df, "bank_risk_level"), _column(working_df, "riskLevel")),
        casing="lower",
    )
    template_df["borrower_type"] = _clean_text_series(
        _coalesce_series(working_df.index, _column(working_df, "borrower_type"), _column(working_df, "typeMainBorrower")),
        casing="lower",
    )
    template_df["guarantee_product"] = _clean_text_series(
        _coalesce_series(working_df.index, _column(working_df, "guarantee_product"), _column(working_df, "acronym")),
        casing="upper",
    )
    template_df["currency"] = _clean_text_series(_coalesce_series(working_df.index, _column(working_df, "currency")), casing="upper")
    template_df["loan_amount"] = _numeric_series(
        _coalesce_series(working_df.index, _column(working_df, "loan_amount"), _column(working_df, "loanAmount"))
    )
    template_df["guarantee_amount"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "guarantee_amount"),
            _column(working_df, "guaranteeRequestInformation.totalGuaranteeAmount"),
        )
    )
    template_df["guarantee_ratio"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "guarantee_ratio"),
            _column(working_df, "guaranteeRequestInformation.guaranteeRatio"),
        )
    )
    template_df["guarantee_tenure_months"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "guarantee_tenure_months"),
            _column(working_df, "guaranteeRequestInformation.guaranteeTenureMonths"),
        )
    )
    template_df["annual_turnover"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "annual_turnover"),
            _column(working_df, "business.annualTurnover"),
        )
    )
    template_df["total_asset"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "total_asset"),
            _column(working_df, "business.totalAsset"),
        )
    )
    template_df["staff_count"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "staff_count"),
            _column(working_df, "business.numberOfFulltimeStaff"),
        )
    )
    template_df["business_sector"] = _clean_text_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "business_sector"),
            _column(working_df, "business.businessSector"),
        ),
        casing="lower",
    )
    template_df["business_type"] = _clean_text_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "business_type"),
            _column(working_df, "business.typeOfBusiness"),
        ),
        casing="lower",
    )
    template_df["borrower_gender"] = _normalized_gender_series(borrower_gender)
    template_df["borrower_score"] = _numeric_series(borrower_score)
    template_df["related_interest_rate"] = _numeric_series(related_interest_rate)
    template_df["related_loan_tenure_months"] = _numeric_series(related_loan_tenure)
    template_df["related_loan_amount"] = _numeric_series(related_loan_amount)
    template_df["loan_duration_days"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "loan_duration_days"),
            observation_context.get("loan_duration_days"),
        )
    )
    template_df["created_to_issued_days"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "created_to_issued_days"),
            observation_context.get("created_to_issued_days"),
        )
    )
    template_df["issued_to_effective_days"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "issued_to_effective_days"),
            observation_context.get("issued_to_effective_days"),
        )
    )
    template_df["effective_to_maturity_days"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "effective_to_maturity_days"),
            observation_context.get("effective_to_maturity_days"),
        )
    )
    template_df["business_constituency"] = _clean_text_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "business_constituency"),
            _column(working_df, "business.businessConstituency"),
        ),
        casing="lower",
    )
    template_df["business_negative_list_flag"] = _boolean_to_float(
        _boolean_series(
            _coalesce_series(
                working_df.index,
                _column(working_df, "business_negative_list_flag"),
                _column(working_df, "business.businessInNegativeList"),
            )
        )
    )
    template_df["business_type_code"] = _clean_text_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "business_type_code"),
            _column(working_df, "business.type"),
        ),
        casing="lower",
    )
    template_df["sector_other_flag"] = _boolean_to_float(
        _boolean_series(_coalesce_series(working_df.index, _column(working_df, "sector_other_flag"), _column(working_df, "sectorOther")))
    )
    template_df["sector_industry_flag"] = _boolean_to_float(
        _boolean_series(
            _coalesce_series(working_df.index, _column(working_df, "sector_industry_flag"), _column(working_df, "sectorIndustry"))
        )
    )
    template_df["sector_agriculture_flag"] = _boolean_to_float(
        _boolean_series(
            _coalesce_series(working_df.index, _column(working_df, "sector_agriculture_flag"), _column(working_df, "sectorAgriculture"))
        )
    )
    template_df["sector_fee_flag"] = _boolean_to_float(
        _boolean_series(_coalesce_series(working_df.index, _column(working_df, "sector_fee_flag"), _column(working_df, "sectorFee")))
    )
    template_df["sgbl_large_firm_flag"] = _boolean_to_float(
        _boolean_series(
            _coalesce_series(working_df.index, _column(working_df, "sgbl_large_firm_flag"), _column(working_df, "sgblLargeFirm"))
        )
    )
    template_df["sgbl_sme_flag"] = _boolean_to_float(
        _boolean_series(_coalesce_series(working_df.index, _column(working_df, "sgbl_sme_flag"), _column(working_df, "sgblSme")))
    )
    template_df["sgbl_current_app_flag"] = _boolean_to_float(
        _boolean_series(
            _coalesce_series(working_df.index, _column(working_df, "sgbl_current_app_flag"), _column(working_df, "sgblCurrentApp"))
        )
    )
    template_df["max_loan_amount_current_app"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "max_loan_amount_current_app"),
            _column(working_df, "maxLoanAmountCurrentApp"),
        )
    )
    template_df["num_borrowers"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "num_borrowers"),
            borrower_features.get("num_borrowers"),
        )
    )
    template_df["num_loans"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "num_loans"),
            loan_features.get("num_loans"),
        )
    )
    template_df["avg_borrower_score"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "avg_borrower_score"),
            borrower_features.get("avg_borrower_score"),
        )
    )
    template_df["max_borrower_score"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "max_borrower_score"),
            borrower_features.get("max_borrower_score"),
        )
    )
    template_df["min_borrower_score"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "min_borrower_score"),
            borrower_features.get("min_borrower_score"),
        )
    )
    template_df["max_interest_rate"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "max_interest_rate"),
            loan_features.get("max_interest_rate"),
        )
    )
    template_df["max_loan_tenure"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "max_loan_tenure"),
            loan_features.get("max_loan_tenure"),
        )
    )
    template_df["max_nested_loan_amount"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "max_nested_loan_amount"),
            loan_features.get("max_nested_loan_amount"),
        )
    )
    template_df["security_type_count"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "security_type_count"),
            security_type_features.get("security_type_count"),
        )
    )
    template_df["cif_id_count"] = _numeric_series(
        _coalesce_series(
            working_df.index,
            _column(working_df, "cif_id_count"),
            cif_features.get("cif_id_count"),
        )
    )

    non_negative_columns = [
        "loan_amount",
        "guarantee_amount",
        "guarantee_ratio",
        "guarantee_tenure_months",
        "annual_turnover",
        "total_asset",
        "staff_count",
        "borrower_score",
        "related_interest_rate",
        "related_loan_tenure_months",
        "related_loan_amount",
        "loan_duration_days",
        "created_to_issued_days",
        "issued_to_effective_days",
        "effective_to_maturity_days",
        "max_loan_amount_current_app",
        "num_borrowers",
        "num_loans",
        "avg_borrower_score",
        "max_borrower_score",
        "min_borrower_score",
        "max_interest_rate",
        "max_loan_tenure",
        "max_nested_loan_amount",
        "security_type_count",
        "cif_id_count",
    ]
    for column in non_negative_columns:
        if column in template_df.columns:
            template_df.loc[template_df[column] < 0, column] = np.nan

    return template_df.reindex(columns=get_batch_all_columns())


def build_batch_base_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    template_df = build_batch_template_frame(df)
    return template_df.reindex(columns=get_batch_model_input_columns())


def build_batch_model_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    base_df = build_batch_base_feature_frame(df)
    return build_candidate_feature_frame(base_df)
