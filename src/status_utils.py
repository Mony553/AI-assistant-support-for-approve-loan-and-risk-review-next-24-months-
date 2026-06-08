from __future__ import annotations

from typing import Any

import pandas as pd


BUSINESS_STATUS_TARGET_NAME = "business_status"
BUSINESS_STATUS_TARGET_CLASSES = ["Approved", "Rejected", "Claimed"]
BUSINESS_STATUS_DISPLAY_ORDER = BUSINESS_STATUS_TARGET_CLASSES + ["Unknown"]

RAW_STATUS_TO_BUSINESS_STATUS = {
    "active": "Approved",
    "approved": "Approved",
    "closed": "Approved",
    "cancelled": "Rejected",
    "canceled": "Rejected",
    "expired": "Rejected",
    "rejected": "Rejected",
    "claimed": "Claimed",
    "claim": "Claimed",
    "default": "Claimed",
    "defaulted": "Claimed",
}

_MISSING_STATUS_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nat", "unknown"}


def normalize_business_status(value: Any, default: str | None = None) -> str | None:
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass

    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    text = " ".join(text.split())
    if not text or text in _MISSING_STATUS_TOKENS:
        return default
    return RAW_STATUS_TO_BUSINESS_STATUS.get(text, default)


def build_business_status_series(status_series: pd.Series) -> pd.Series:
    return status_series.map(lambda value: normalize_business_status(value, default=pd.NA)).astype("string")


def normalize_business_status_series(series: pd.Series, default: str = "Unknown") -> pd.Series:
    normalized = series.map(lambda value: normalize_business_status(value, default=default))
    return normalized.fillna(default).astype("string")


def ordered_business_status_labels(labels: list[str]) -> list[str]:
    preferred = [label for label in BUSINESS_STATUS_TARGET_CLASSES if label in labels]
    remainder = [label for label in labels if label not in preferred]
    return preferred + remainder
