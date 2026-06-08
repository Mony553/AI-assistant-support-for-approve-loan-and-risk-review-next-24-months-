from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_numeric_median(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce")
    median = numeric.median()
    if pd.isna(median):
        return 0.0
    return float(median)


def build_claim_preprocessing_state(
    X_train: pd.DataFrame,
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "categorical_columns": list(categorical_columns),
        "numeric_columns": list(numeric_columns),
        "categorical_fill_value": "unknown",
        "numeric_fill_values": {},
        "categorical_levels": {},
        "feature_names": [],
    }

    for column in numeric_columns:
        if column in X_train.columns:
            state["numeric_fill_values"][column] = _safe_numeric_median(X_train[column])
        else:
            state["numeric_fill_values"][column] = 0.0

    for column in categorical_columns:
        if column in X_train.columns:
            normalized = (
                X_train[column]
                .astype("string")
                .fillna(state["categorical_fill_value"])
                .replace({"": state["categorical_fill_value"]})
            )
            levels = sorted({str(value) for value in normalized.tolist()})
        else:
            levels = []

        if state["categorical_fill_value"] not in levels:
            levels.append(state["categorical_fill_value"])
        state["categorical_levels"][column] = levels

    feature_names = list(numeric_columns)
    for column in categorical_columns:
        feature_names.extend([f"{column}__{level}" for level in state["categorical_levels"][column]])
    state["feature_names"] = feature_names
    return state


def transform_claim_features(X: pd.DataFrame, preprocessing_state: dict[str, Any]) -> pd.DataFrame:
    working = X.copy()
    categorical_columns = list(preprocessing_state.get("categorical_columns", []))
    numeric_columns = list(preprocessing_state.get("numeric_columns", []))
    categorical_fill_value = str(preprocessing_state.get("categorical_fill_value", "unknown"))
    feature_names = list(preprocessing_state.get("feature_names", []))

    transformed_parts: list[pd.DataFrame] = []

    numeric_frame = pd.DataFrame(index=working.index)
    for column in numeric_columns:
        series = pd.to_numeric(working[column], errors="coerce") if column in working.columns else pd.Series(np.nan, index=working.index)
        fill_value = float(preprocessing_state.get("numeric_fill_values", {}).get(column, 0.0))
        numeric_frame[column] = series.fillna(fill_value).astype("float64")
    transformed_parts.append(numeric_frame)

    categorical_data: dict[str, pd.Series] = {}
    categorical_levels = preprocessing_state.get("categorical_levels", {})
    for column in categorical_columns:
        levels = [str(level) for level in categorical_levels.get(column, [categorical_fill_value])]
        series = (
            working[column].astype("string")
            if column in working.columns
            else pd.Series(categorical_fill_value, index=working.index, dtype="string")
        )
        normalized = series.fillna(categorical_fill_value).replace({"": categorical_fill_value}).astype("string")
        normalized = normalized.where(normalized.isin(levels), categorical_fill_value)
        for level in levels:
            categorical_data[f"{column}__{level}"] = (normalized == level).astype("float64")
    categorical_frame = pd.DataFrame(categorical_data, index=working.index)
    transformed_parts.append(categorical_frame)

    transformed = pd.concat(transformed_parts, axis=1)
    if feature_names:
        missing = [column for column in feature_names if column not in transformed.columns]
        for column in missing:
            transformed[column] = 0.0
        transformed = transformed.reindex(columns=feature_names, fill_value=0.0)
    return transformed
