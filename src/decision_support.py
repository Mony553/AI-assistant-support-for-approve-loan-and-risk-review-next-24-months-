from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BEHAVIORAL_REPAYMENT_COLUMNS = [
    "days_past_due",
    "missed_payment_count",
    "overdue_amount",
    "repayment_ratio",
    "restructuring_flag",
    "previous_default_count",
    "previous_claim_count",
]

LOW_RISK_RECOMMENDATION = (
    "Generally acceptable: Approve Guarantee subject to standard guarantee policy checks."
)
MEDIUM_RISK_RECOMMENDATION = (
    "Review carefully: Manual Review. Verify guaranteed borrower profile, guarantee coverage, and partner bank conditions."
)
HIGH_RISK_RECOMMENDATION = (
    "Manual review required: Require Collateral or Reduce Guarantee Coverage. Escalate to senior guarantee risk review."
)

SECTOR_REVIEW_KEYWORDS = (
    "construction",
    "real estate",
    "property",
    "transport",
    "agriculture",
    "tourism",
    "hospitality",
)

DEFAULT_RISK_POLICY_PATH = Path(__file__).resolve().parents[1] / "config" / "risk_policy.json"
REVIEW_RISK_DISCLAIMER = (
    "This score supports guarantee risk prioritization only. "
    "Human reviewers make final guarantee approval, coverage, collateral, and rejection decisions."
)
REVIEW_RISK_SCORE_EXPLANATION = (
    "The Guarantee Risk Score combines AI-assisted claim warning analysis and business risk indicators to help "
    "prioritize guarantees that may require earlier review attention."
)

LARGE_GUARANTEE_REVIEW_AMOUNT = 200_000.0
VERY_LARGE_GUARANTEE_AMOUNT = 500_000.0
POOR_PARTNER_BANK_KEYWORDS = ("watch", "poor", "high risk", "underperform", "elevated", "weak")


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _first_value(row: pd.Series, aliases: list[str]) -> Any:
    for alias in aliases:
        if alias in row.index and not _is_missing(row[alias]):
            return row[alias]
    return np.nan


def _numeric(row: pd.Series, aliases: list[str]) -> float:
    value = _first_value(row, aliases)
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else float("nan")


def _text(row: pd.Series, aliases: list[str]) -> str:
    value = _first_value(row, aliases)
    if _is_missing(value):
        return ""
    return str(value).strip().lower()


def _guarantee_amount(row: pd.Series) -> float:
    return _numeric(
        row,
        [
            "guarantee_amount",
            "total_guarantee_amount",
            "guaranteeRequestInformation.totalGuaranteeAmount",
            "guaranteeAmount",
            "guaranteed_amount",
            "dashboard_guarantee_amount",
            "loan_amount",
            "loanAmount",
        ],
    )


def _partner_bank_risk(row: pd.Series) -> float:
    numeric_score = _numeric(
        row,
        [
            "partner_bank_risk_score",
            "partner_performance_risk_score",
            "bank_risk_score",
            "pfi_risk_score",
            "lender_risk_score",
        ],
    )
    if np.isfinite(numeric_score):
        return _clip_score(numeric_score)

    text = _text(
        row,
        [
            "partner_bank_risk",
            "partner_bank_performance",
            "partner_performance",
            "pfi_performance",
            "bank_performance",
            "bank_risk_level",
            "riskLevel",
        ],
    )
    if any(keyword in text for keyword in POOR_PARTNER_BANK_KEYWORDS) or "high" in text:
        return 1.0
    if "medium" in text or "moderate" in text or "watch" in text:
        return 0.55
    if "low" in text or "good" in text or "strong" in text:
        return 0.15
    return float("nan")


def _delinquency_indicator(row: pd.Series) -> float:
    days_past_due = _numeric(row, ["days_past_due", "dpd", "max_days_past_due"])
    missed_payments = _numeric(row, ["missed_payment_count", "missed_payments"])
    previous_default_count = _numeric(row, ["previous_default_count", "prior_default_count"])
    previous_claim_count = _numeric(row, ["previous_claim_count", "prior_claim_count"])
    overdue_amount = _numeric(row, ["overdue_amount", "past_due_amount"])

    if any(np.isfinite(value) and value > 0 for value in [previous_default_count, previous_claim_count]):
        return 1.0
    if np.isfinite(days_past_due) and days_past_due >= 30:
        return 1.0
    if np.isfinite(days_past_due) and days_past_due > 0:
        return 0.55
    if np.isfinite(missed_payments) and missed_payments >= 2:
        return 0.85
    if np.isfinite(missed_payments) and missed_payments > 0:
        return 0.50
    if np.isfinite(overdue_amount) and overdue_amount > 0:
        return 0.55
    return float("nan")


def _clip_score(score: float) -> float:
    if not np.isfinite(score):
        return 0.0
    return float(np.clip(score, 0.0, 1.0))


def _to_unit_score(value: Any, default: float | None = None) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return default
    score = float(parsed)
    if score > 1.0:
        score = score / 100.0
    return _clip_score(score)


def _ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return float("nan")
    return numerator / denominator


@lru_cache(maxsize=1)
def load_risk_policy(path: str | Path | None = None) -> dict[str, Any]:
    policy_path = Path(path) if path is not None else DEFAULT_RISK_POLICY_PATH
    if not policy_path.exists():
        return {}
    with open(policy_path, "r", encoding="utf-8") as handle:
        policy = json.load(handle)
    return policy if isinstance(policy, dict) else {}


def _rule_config(policy: dict[str, Any], rule_name: str) -> dict[str, Any]:
    rules = policy.get("rules", {})
    config = rules.get(rule_name, {}) if isinstance(rules, dict) else {}
    return config if isinstance(config, dict) else {}


def _threshold_points(value: float, thresholds: list[dict[str, Any]]) -> float:
    for threshold in thresholds:
        if not isinstance(threshold, dict):
            continue
        points = float(threshold.get("points", 0.0))
        if "min" in threshold and value >= float(threshold["min"]):
            return points
        if "max" in threshold and value <= float(threshold["max"]):
            return points
    return 0.0


def _add_threshold_rule(points: float, weight: float, value: float, config: dict[str, Any]) -> tuple[float, float]:
    rule_weight = float(config.get("weight", 0.0))
    if rule_weight <= 0 or not np.isfinite(value):
        return points, weight
    thresholds = config.get("thresholds", [])
    if not isinstance(thresholds, list):
        thresholds = []
    return points + _threshold_points(value, thresholds), weight + rule_weight


def calculate_rule_based_risk_score(row: pd.Series) -> float:
    """Estimate guarantee claim risk from application-level fields only."""
    policy = load_risk_policy()
    loan_amount = _numeric(row, ["loan_amount", "loanAmount", "related_loan_amount"])
    guarantee_amount = _guarantee_amount(row)
    borrower_score = _numeric(row, ["borrower_score", "avg_borrower_score", "max_borrower_score"])
    interest_rate = _numeric(row, ["interest_rate", "related_interest_rate", "max_interest_rate"])
    tenure = _numeric(
        row,
        [
            "tenure",
            "guarantee_tenure_months",
            "guaranteeRequestInformation.guaranteeTenureMonths",
            "related_loan_tenure_months",
        ],
    )
    staff_count = _numeric(row, ["staff_count", "business.numberOfFulltimeStaff", "fulltime_staff"])
    sector = _text(row, ["business_sector", "business.businessSector", "sector"])
    partner_bank_risk = _partner_bank_risk(row)
    delinquency_risk = _delinquency_indicator(row)

    points = 0.0
    weight = 0.0

    points, weight = _add_threshold_rule(points, weight, loan_amount, _rule_config(policy, "loan_amount"))

    loan_to_guarantee = _ratio(loan_amount, guarantee_amount)
    points, weight = _add_threshold_rule(
        points,
        weight,
        loan_to_guarantee,
        _rule_config(policy, "loan_to_guarantee_ratio"),
    )

    points, weight = _add_threshold_rule(points, weight, borrower_score, _rule_config(policy, "borrower_score"))

    if np.isfinite(interest_rate):
        normalized_rate = interest_rate * 100 if interest_rate <= 1.0 else interest_rate
        points, weight = _add_threshold_rule(points, weight, normalized_rate, _rule_config(policy, "interest_rate"))

    points, weight = _add_threshold_rule(points, weight, tenure, _rule_config(policy, "tenure"))
    points, weight = _add_threshold_rule(points, weight, staff_count, _rule_config(policy, "staff_count"))

    if sector:
        sector_config = _rule_config(policy, "sector")
        sector_weight = float(sector_config.get("weight", 0.0))
        if sector_weight > 0:
            weight += sector_weight
            review_keywords = sector_config.get("review_keywords", SECTOR_REVIEW_KEYWORDS)
            watch_keywords = sector_config.get("watch_keywords", ["service", "trade"])
            if any(str(keyword).lower() in sector for keyword in review_keywords):
                points += float(sector_config.get("review_points", sector_weight))
            elif any(str(keyword).lower() in sector for keyword in watch_keywords):
                points += float(sector_config.get("watch_points", 0.0))

    partner_bank_config = _rule_config(policy, "partner_bank")
    partner_bank_weight = float(partner_bank_config.get("weight", 0.08))
    if partner_bank_weight > 0 and np.isfinite(partner_bank_risk):
        points += partner_bank_weight * _clip_score(partner_bank_risk)
        weight += partner_bank_weight

    delinquency_config = _rule_config(policy, "delinquency")
    delinquency_weight = float(delinquency_config.get("weight", 0.12))
    if delinquency_weight > 0 and np.isfinite(delinquency_risk):
        points += delinquency_weight * _clip_score(delinquency_risk)
        weight += delinquency_weight

    if weight <= 0:
        return _clip_score(float(policy.get("missing_data_default_score", 0.35)))

    coverage_adjusted_score = points / weight
    missing_penalty = max(0.0, 1.0 - weight) * float(policy.get("missing_weight_penalty", 0.15))
    return _clip_score(coverage_adjusted_score + missing_penalty)


def calculate_business_risk_score(row: pd.Series, model_probability: float | None = None) -> float:
    policy = load_risk_policy()
    rule_score = calculate_rule_based_risk_score(row)
    return calculate_review_risk_assessment(model_probability, rule_score, policy=policy)["raw_score"]


def calculate_review_risk_score(
    diagnostic_claimed_probability: float | int | None,
    rule_based_review_risk_score: float | int | None,
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return calculate_review_risk_assessment(
        diagnostic_claimed_probability,
        rule_based_review_risk_score,
        policy=policy,
    )


def calculate_review_risk_assessment(
    diagnostic_claimed_probability: float | int | None,
    rule_based_review_risk_score: float | int | None,
    *,
    existing_review_risk_score: float | int | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    policy = policy or load_risk_policy()
    diagnostic_score = _to_unit_score(diagnostic_claimed_probability, default=None)
    model_confidence_status = "Available" if diagnostic_score is not None else "Unavailable"
    if diagnostic_score is None:
        diagnostic_score = 0.0

    rule_score = _to_unit_score(rule_based_review_risk_score, default=None)
    existing_score = _to_unit_score(existing_review_risk_score, default=None)

    # Keep the AI-assisted warning component secondary to transparent business
    # indicators because the score is used for prioritization, not decisions.
    model_weight = float(policy.get("model_weight", 0.30))
    rule_weight = float(policy.get("rule_weight", 0.70))
    total_weight = model_weight + rule_weight
    if total_weight <= 0:
        model_weight, rule_weight, total_weight = 0.30, 0.70, 1.0
    normalized_model_weight = model_weight / total_weight
    normalized_rule_weight = rule_weight / total_weight

    if rule_score is None and existing_score is not None and normalized_rule_weight > 0:
        rule_score = _clip_score((existing_score - (normalized_model_weight * diagnostic_score)) / normalized_rule_weight)
    if rule_score is None:
        rule_score = 0.0

    raw_score = existing_score if existing_score is not None else _clip_score(
        (normalized_model_weight * diagnostic_score) + (normalized_rule_weight * rule_score)
    )
    raw_score = _clip_score(raw_score)
    diagnostic_contribution = round(normalized_model_weight * diagnostic_score * 100, 1)
    score_0_100 = round(raw_score * 100, 1)
    rule_contribution = round(max(0.0, min(100.0, score_0_100 - diagnostic_contribution)), 1)
    priority = assign_review_priority(score_0_100)
    badge = score_badge_from_score(score_0_100)

    return {
        "diagnostic_claimed_probability": diagnostic_score,
        "rule_based_review_risk_score": rule_score,
        "diagnostic_score": diagnostic_score,
        "rule_score": rule_score,
        "raw_score": raw_score,
        "review_risk_score": score_0_100,
        "score_0_100": score_0_100,
        "diagnostic_contribution": diagnostic_contribution,
        "diagnostic_model_contribution": diagnostic_contribution,
        "rule_contribution": rule_contribution,
        "rule_based_contribution": rule_contribution,
        "model_weight": normalized_model_weight,
        "rule_weight": normalized_rule_weight,
        "model_confidence_status": model_confidence_status,
        "review_priority": priority,
        "score_badge": badge,
        "score_explanation": REVIEW_RISK_SCORE_EXPLANATION,
        "confidence_interpretation": confidence_interpretation_for_priority(priority),
        "explanation": REVIEW_RISK_SCORE_EXPLANATION,
        "review_risk_explanation": (
            f"Review risk score: {score_0_100:.1f} / 100. "
            "This combines AI-assisted warning analysis with business risk indicators so reviewers can decide "
            "which loans need attention first."
        ),
    }


def assign_risk_level(score: float) -> str:
    levels = load_risk_policy().get("risk_levels", {})
    high_threshold = float(levels.get("high", 0.70)) if isinstance(levels, dict) else 0.70
    medium_threshold = float(levels.get("medium", 0.40)) if isinstance(levels, dict) else 0.40
    score = _clip_score(score)
    if score >= high_threshold:
        return "High"
    if score >= medium_threshold:
        return "Medium"
    return "Low"


def assign_review_priority(score: float | int | None) -> str:
    score_unit = _to_unit_score(score, default=None)
    if score_unit is None:
        return "Low Review Priority"
    score_0_100 = score_unit * 100
    if score_0_100 >= 70:
        return "High Review Priority"
    if score_0_100 >= 40:
        return "Medium Review Priority"
    return "Low Review Priority"


def score_badge_from_score(score: float | int | None) -> str:
    priority = assign_review_priority(score)
    if priority == "High Review Priority":
        return "Senior Review Required"
    if priority == "Medium Review Priority":
        return "Manual Review Required"
    return "Normal Review"


def confidence_interpretation_for_priority(priority: str) -> str:
    normalized = str(priority).strip().lower()
    if normalized.startswith("high"):
        return "This guarantee has strong claim warning signals and should be reviewed by a senior risk officer."
    if normalized.startswith("medium"):
        return "This guarantee has some claim warning signals and should be checked before guarantee approval or renewal."
    return "This guarantee has limited claim warning signals based on the available information. Standard review is recommended."


def guarantee_risk_level_label(level: str) -> str:
    normalized = str(level).strip().lower()
    if normalized.startswith("high"):
        return "High Risk"
    if normalized.startswith("medium"):
        return "Medium Risk"
    return "Low Risk"


def calculate_exposure_score(row: pd.Series, claim_probability: float | int | None) -> float:
    guarantee_amount = _guarantee_amount(row)
    claim_score = _to_unit_score(claim_probability, default=0.0) or 0.0
    if not np.isfinite(guarantee_amount):
        return 0.0
    return round(max(0.0, guarantee_amount) * claim_score, 2)


def early_warning_indicator(row: pd.Series, claim_probability: float | int | None, risk_level: str) -> str:
    claim_score = _to_unit_score(claim_probability, default=0.0) or 0.0
    delinquency_risk = _delinquency_indicator(row)
    partner_bank_risk = _partner_bank_risk(row)
    guarantee_amount = _guarantee_amount(row)
    sector = _text(row, ["business_sector", "business.businessSector", "sector"])

    if (
        claim_score >= 0.70
        or str(risk_level).strip().lower().startswith("high")
        or (np.isfinite(delinquency_risk) and delinquency_risk >= 0.85)
    ):
        return "Critical Warning"
    if (
        claim_score >= 0.40
        or np.isfinite(guarantee_amount) and guarantee_amount >= LARGE_GUARANTEE_REVIEW_AMOUNT
        or np.isfinite(partner_bank_risk) and partner_bank_risk >= 0.55
        or sector and any(keyword in sector for keyword in SECTOR_REVIEW_KEYWORDS)
    ):
        return "Watchlist"
    return "Normal Monitoring"


def guarantee_review_queue(claim_probability: float | int | None, exposure_score: float | int | None, risk_level: str) -> str:
    claim_score = _to_unit_score(claim_probability, default=0.0) or 0.0
    exposure = float(exposure_score) if pd.notna(exposure_score) else 0.0
    if claim_score >= 0.70 or exposure >= 250_000 or str(risk_level).strip().lower().startswith("high"):
        return "Critical Review Queue"
    if claim_score >= 0.40 or exposure >= 75_000 or str(risk_level).strip().lower().startswith("medium"):
        return "Medium Priority Queue"
    return "Low Priority Queue"


def generate_guarantee_recommendation(row: pd.Series, claim_probability: float, risk_level: str) -> str:
    guarantee_amount = _guarantee_amount(row)
    sector = _text(row, ["business_sector", "business.businessSector", "sector"])
    partner_bank_risk = _partner_bank_risk(row)
    delinquency_risk = _delinquency_indicator(row)
    high_risk_sector = bool(sector and any(keyword in sector for keyword in SECTOR_REVIEW_KEYWORDS))

    if claim_probability >= 0.85 or (np.isfinite(delinquency_risk) and delinquency_risk >= 1.0 and claim_probability >= 0.70):
        return "Reject Guarantee"
    if claim_probability >= 0.70 and np.isfinite(guarantee_amount) and guarantee_amount >= VERY_LARGE_GUARANTEE_AMOUNT:
        return "Reduce Guarantee Coverage"
    if str(risk_level).strip().lower().startswith("high") or high_risk_sector or (
        np.isfinite(partner_bank_risk) and partner_bank_risk >= 0.75
    ):
        return "Require Collateral"
    if claim_probability >= 0.40 or (np.isfinite(guarantee_amount) and guarantee_amount >= LARGE_GUARANTEE_REVIEW_AMOUNT):
        return "Manual Review"
    return "Approve Guarantee"


def calculate_review_priority(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    guarantee_amount = pd.to_numeric(
        result.get(
            "guarantee_amount",
            result.get(
                "guaranteeAmount",
                result.get("total_guarantee_amount", result.get("loan_amount", result.get("loanAmount"))),
            ),
        ),
        errors="coerce",
    )
    risk_score = pd.to_numeric(result.get("review_risk_score", result.get("risk_score")), errors="coerce")
    risk_score = risk_score.where(risk_score <= 1.0, risk_score / 100.0).clip(0.0, 1.0)
    result["review_priority_exposure"] = (risk_score * guarantee_amount).round(2)
    result["exposure_score"] = result.get("exposure_score", result["review_priority_exposure"])
    result["expected_claim_exposure"] = result.get("expected_claim_exposure", result["review_priority_exposure"])
    result["review_priority_rank"] = (
        result["review_priority_exposure"]
        .rank(method="first", ascending=False, na_option="bottom")
        .astype("Int64")
    )
    return result


def generate_recommendation(row: pd.Series, risk_score: float, risk_level: str) -> str:
    del row
    normalized_level = str(risk_level).strip().lower()
    if normalized_level.startswith("high"):
        return HIGH_RISK_RECOMMENDATION
    if normalized_level.startswith("medium"):
        return MEDIUM_RISK_RECOMMENDATION
    return LOW_RISK_RECOMMENDATION


def explain_risk_factors(row: pd.Series) -> list[str]:
    factors: list[str] = []

    loan_amount = _numeric(row, ["loan_amount", "loanAmount", "related_loan_amount"])
    guarantee_amount = _guarantee_amount(row)
    borrower_score = _numeric(row, ["borrower_score", "avg_borrower_score", "max_borrower_score"])
    interest_rate = _numeric(row, ["interest_rate", "related_interest_rate", "max_interest_rate"])
    tenure = _numeric(
        row,
        [
            "tenure",
            "guarantee_tenure_months",
            "guaranteeRequestInformation.guaranteeTenureMonths",
            "related_loan_tenure_months",
        ],
    )
    staff_count = _numeric(row, ["staff_count", "business.numberOfFulltimeStaff", "fulltime_staff"])
    sector = _text(row, ["business_sector", "business.businessSector", "sector"])
    partner_bank_risk = _partner_bank_risk(row)
    delinquency_risk = _delinquency_indicator(row)
    loan_to_guarantee = _ratio(loan_amount, guarantee_amount)

    if np.isfinite(loan_to_guarantee) and loan_to_guarantee >= 1.5:
        factors.append("High loan-to-guarantee ratio")
    if np.isfinite(borrower_score) and borrower_score <= 50:
        factors.append("Low guaranteed borrower score")
    if np.isfinite(interest_rate):
        normalized_rate = interest_rate * 100 if interest_rate <= 1.0 else interest_rate
        if normalized_rate >= 14:
            factors.append("High interest rate")
    if np.isfinite(tenure) and tenure >= 36:
        factors.append("Long guarantee tenure")
    if np.isfinite(guarantee_amount) and guarantee_amount >= LARGE_GUARANTEE_REVIEW_AMOUNT:
        factors.append("Large guarantee amount requires manual approval")
    if np.isfinite(staff_count) and staff_count <= 5:
        factors.append("Limited staff count")
    if sector and any(keyword in sector for keyword in SECTOR_REVIEW_KEYWORDS):
        factors.append("High-risk industry increases guarantee risk")
    if np.isfinite(partner_bank_risk) and partner_bank_risk >= 0.55:
        factors.append("Partner bank performance increases guarantee risk")
    if np.isfinite(delinquency_risk) and delinquency_risk >= 0.50:
        factors.append("Delinquency indicators suggest early claim warning")

    return factors


def audit_dataset(df: pd.DataFrame, target_column: str | None = None) -> dict[str, Any]:
    target = target_column if target_column in df.columns else None
    if target is None:
        for candidate in ["status", "business_status", "claimed_target", "review_risk_proxy_target"]:
            if candidate in df.columns:
                target = candidate
                break

    target_distribution = (
        df[target].astype("string").fillna("Missing").value_counts(dropna=False).to_dict()
        if target
        else {}
    )
    missing_rates = df.isna().mean().sort_values(ascending=False).head(20).to_dict()
    available_behavioral = [column for column in BEHAVIORAL_REPAYMENT_COLUMNS if column in df.columns]
    missing_behavioral = [column for column in BEHAVIORAL_REPAYMENT_COLUMNS if column not in df.columns]

    warnings: list[str] = []
    if target_distribution:
        shares = np.array(list(target_distribution.values()), dtype=float)
        shares = shares / shares.sum() if shares.sum() else shares
        if len(shares) > 1 and float(shares.max() - shares.min()) <= 0.02:
            warnings.append("Target classes are very evenly balanced; confirm this is natural and not synthetic sampling.")
    if missing_behavioral:
        warnings.append(
            "Behavioral repayment features are not available. Risk score is based mainly on application-level data."
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "duplicated_rows": int(df.duplicated().sum()),
        "target_column": target,
        "target_distribution": target_distribution,
        "missing_value_rates_top20": {str(k): float(v) for k, v in missing_rates.items()},
        "available_feature_columns": df.columns.astype(str).tolist(),
        "available_behavioral_columns": available_behavioral,
        "missing_behavioral_columns": missing_behavioral,
        "warnings": warnings,
    }


def add_decision_support_outputs(
    df: pd.DataFrame,
    *,
    model_probability_column: str | None = None,
) -> pd.DataFrame:
    result = df.copy()
    scores: list[dict[str, Any]] = []
    levels: list[str] = []
    recommendations: list[str] = []
    factors: list[str] = []
    rule_scores: list[float] = []

    model_probabilities = (
        pd.to_numeric(result[model_probability_column], errors="coerce")
        if model_probability_column and model_probability_column in result.columns
        else pd.Series(np.nan, index=result.index)
    )

    for index, row in result.iterrows():
        model_probability = model_probabilities.loc[index]
        rule_score = calculate_rule_based_risk_score(row)
        score_details = calculate_review_risk_assessment(model_probability, rule_score)
        score = float(score_details["raw_score"])
        level = assign_risk_level(score)
        explanation = explain_risk_factors(row)
        claim_probability = float(score_details["diagnostic_score"]) if pd.notna(model_probability) else score
        exposure_score = calculate_exposure_score(row, claim_probability)

        rule_scores.append(rule_score)
        scores.append(score_details)
        levels.append(level)
        recommendations.append(generate_recommendation(row, score, level))
        factors.append("; ".join(explanation) if explanation else "No elevated rule-based factors identified")

    result["rule_based_review_risk_score"] = np.round(rule_scores, 6)
    result["review_risk_score_raw"] = [round(float(score["raw_score"]), 6) for score in scores]
    result["review_risk_score"] = [float(score["score_0_100"]) for score in scores]
    result["diagnostic_model_contribution"] = [float(score["diagnostic_contribution"]) for score in scores]
    result["rule_based_contribution"] = [float(score["rule_contribution"]) for score in scores]
    result["model_confidence_status"] = [str(score["model_confidence_status"]) for score in scores]
    result["review_risk_level"] = levels
    result["guarantee_risk_level"] = [guarantee_risk_level_label(level) for level in levels]
    result["claim_probability"] = [
        float(score["diagnostic_score"]) if pd.notna(model_probabilities.loc[index]) else float(score["raw_score"])
        for index, score in zip(result.index, scores)
    ]
    result["guarantee_exposure_amount"] = [
        float(_guarantee_amount(row)) if np.isfinite(_guarantee_amount(row)) else np.nan
        for _, row in result.iterrows()
    ]
    result["expected_claim_exposure"] = [
        calculate_exposure_score(row, claim_probability)
        for (_, row), claim_probability in zip(result.iterrows(), result["claim_probability"])
    ]
    result["exposure_score"] = result["expected_claim_exposure"]
    result["guarantee_recommendation"] = [
        generate_guarantee_recommendation(row, float(claim_probability), level)
        for (_, row), claim_probability, level in zip(result.iterrows(), result["claim_probability"], levels)
    ]
    result["early_warning_indicator"] = [
        early_warning_indicator(row, float(claim_probability), level)
        for (_, row), claim_probability, level in zip(result.iterrows(), result["claim_probability"], levels)
    ]
    result["guarantee_review_queue"] = [
        guarantee_review_queue(float(claim_probability), exposure_score, level)
        for claim_probability, exposure_score, level in zip(result["claim_probability"], result["expected_claim_exposure"], levels)
    ]
    result["review_priority"] = [str(score["review_priority"]) for score in scores]
    result["score_badge"] = [str(score["score_badge"]) for score in scores]
    result["score_explanation"] = [str(score["score_explanation"]) for score in scores]
    result["confidence_interpretation"] = [str(score["confidence_interpretation"]) for score in scores]
    result["review_risk_explanation"] = [str(score["review_risk_explanation"]) for score in scores]
    result["estimate_review_risk"] = pd.Series(result["review_risk_score_raw"], index=result.index).ge(0.70).astype(int)
    result["recommendation"] = result["guarantee_recommendation"]
    result["recommended_action"] = result["guarantee_recommendation"]
    result["risk_factors"] = factors
    return calculate_review_priority(result)
