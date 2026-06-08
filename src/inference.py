from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import load_risk_artifacts as load_risk_artifact_bundle
from .batch_schema import build_batch_model_input_frame, get_batch_all_columns, get_batch_schema_fields
from .decision_support import add_decision_support_outputs
from .modeling import predict_model_family
from .preprocess import clean_columns
from .utils import MODELS_DIR


MISSING_VALUE_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nat", "-"}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_column_token(value: str) -> str:
    return "".join(character.lower() for character in str(value).strip() if character.isalnum())


def build_upload_alias_map(schema_fields: list[dict[str, Any]]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for field in schema_fields:
        canonical = str(field["name"])
        alias_map.setdefault(normalize_column_token(canonical), canonical)
        for alias in field.get("aliases", []):
            alias_map.setdefault(normalize_column_token(str(alias)), canonical)
    return alias_map


def _is_missing_like(value: object) -> bool:
    if isinstance(value, str) and value.strip().lower() in MISSING_VALUE_TOKENS:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _collect_invalid_values(df: pd.DataFrame, columns: list[str], parser) -> dict[str, list[str]]:
    invalid: dict[str, list[str]] = {}
    for column in columns:
        if column not in df.columns:
            continue
        values = df[column][~df[column].apply(_is_missing_like)]
        if values.empty:
            continue
        parsed = parser(values)
        bad_values = values[pd.isna(parsed)].astype(str).tolist()
        if bad_values:
            invalid[column] = bad_values[:3]
    return invalid


def _parse_boolean_series(values: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
        "t": True,
        "f": False,
    }

    def parse_value(value: object) -> object:
        if _is_missing_like(value):
            return np.nan
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            if pd.isna(value):
                return np.nan
            if float(value) in {0.0, 1.0}:
                return bool(int(float(value)))
            return np.nan
        return mapping.get(str(value).strip().lower(), np.nan)

    return values.apply(parse_value)


def read_tabular_file(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, low_memory=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    if suffix == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return pd.DataFrame(data if isinstance(data, list) else [data])
    raise ValueError(f"Unsupported input format: {suffix}")


def validate_batch_schema(
    raw_df: pd.DataFrame,
    schema_fields: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fields = schema_fields or get_batch_schema_fields()
    alias_map = build_upload_alias_map(fields)
    known_schema_columns = [str(field["name"]) for field in fields]
    required_columns = [str(field["name"]) for field in fields if field.get("required", True)]
    numeric_columns = [str(field["name"]) for field in fields if field["type"] == "numeric"]
    boolean_columns = [str(field["name"]) for field in fields if field["type"] == "boolean"]

    report: dict[str, Any] = {
        "errors": [],
        "warnings": [],
        "renamed_columns": [],
        "ignored_columns": [],
    }

    working = raw_df.copy()
    working = working.dropna(how="all")
    working = working[[column for column in working.columns if str(column).strip()]]

    if working.empty:
        report["errors"].append("The uploaded file is empty.")
        return working, report

    renamed_columns: dict[Any, str] = {}
    seen_columns: set[str] = set()
    duplicates: set[str] = set()
    for column in working.columns:
        cleaned = str(column).strip()
        canonical = alias_map.get(normalize_column_token(cleaned), cleaned)
        renamed_columns[column] = canonical
        if cleaned != canonical:
            report["renamed_columns"].append((cleaned, canonical))
        if canonical in seen_columns:
            duplicates.add(canonical)
        seen_columns.add(canonical)

    if duplicates:
        report["errors"].append(
            "Duplicate columns found after normalization: " + ", ".join(sorted(duplicates))
        )
        return working, report

    working = working.rename(columns=renamed_columns)

    missing_columns = [column for column in required_columns if column not in working.columns]
    if missing_columns:
        report["errors"].append("Missing required columns: " + ", ".join(missing_columns))

    unknown_columns = [column for column in working.columns if column not in known_schema_columns]
    if unknown_columns:
        report["ignored_columns"] = unknown_columns
        report["warnings"].append(
            "Columns outside the production schema will be ignored by the model if they are not used in feature derivation: "
            + ", ".join(unknown_columns[:15])
        )

    invalid_numeric = _collect_invalid_values(
        working,
        numeric_columns,
        lambda values: pd.to_numeric(values, errors="coerce"),
    )
    if invalid_numeric:
        report["errors"].append(
            "Invalid numeric values: "
            + "; ".join(f"{column} ({', '.join(values)})" for column, values in invalid_numeric.items())
        )

    invalid_boolean = _collect_invalid_values(
        working,
        boolean_columns,
        _parse_boolean_series,
    )
    if invalid_boolean:
        report["errors"].append(
            "Invalid boolean values: "
            + "; ".join(f"{column} ({', '.join(values)})" for column, values in invalid_boolean.items())
        )

    validated = working.copy()
    for column in boolean_columns:
        if column in validated.columns:
            validated[column] = _parse_boolean_series(validated[column])
    return validated, report


def align_to_training_schema(X: pd.DataFrame, feature_metadata: dict[str, Any]) -> pd.DataFrame:
    expected_columns = feature_metadata.get("all_columns", [])
    categorical_columns = set(feature_metadata.get("categorical_columns", []))
    numeric_columns = set(feature_metadata.get("numeric_columns", []))

    aligned = X.copy()
    for column in expected_columns:
        if column not in aligned.columns:
            if column in categorical_columns:
                aligned[column] = "unknown"
            elif column in numeric_columns:
                aligned[column] = np.nan
            else:
                aligned[column] = np.nan

    if expected_columns:
        aligned = aligned.reindex(columns=expected_columns)
    return aligned


def load_risk_artifacts(models_dir: Path = MODELS_DIR) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    artifact_bundle = load_risk_artifact_bundle(models_dir)
    return (
        artifact_bundle["model_bundle"],
        artifact_bundle["feature_metadata"],
        artifact_bundle["schema_metadata"],
    )


def prepare_feature_frame(input_df: pd.DataFrame, feature_metadata: dict[str, Any]) -> pd.DataFrame:
    cleaned = clean_columns(input_df.copy())
    feature_frame = build_batch_model_input_frame(cleaned)
    return align_to_training_schema(feature_frame, feature_metadata)


def _extract_positive_probability(model_obj: Any, probability_matrix: np.ndarray | None) -> np.ndarray | None:
    if probability_matrix is None:
        return None
    if probability_matrix.ndim == 1:
        return np.asarray(probability_matrix).reshape(-1)

    if isinstance(model_obj, dict) and model_obj.get("family") == "catboost":
        class_labels = np.asarray(model_obj["model"].classes_).astype(int)
    elif hasattr(model_obj, "named_steps") and "model" in model_obj.named_steps and hasattr(model_obj.named_steps["model"], "classes_"):
        class_labels = np.asarray(model_obj.named_steps["model"].classes_).astype(int)
    elif hasattr(model_obj, "classes_"):
        class_labels = np.asarray(model_obj.classes_).astype(int)
    else:
        class_labels = np.array([0, 1])

    positive_index = int(np.where(class_labels == 1)[0][0]) if np.any(class_labels == 1) else min(1, probability_matrix.shape[1] - 1)
    return probability_matrix[:, positive_index]


def predict_risk_records(input_df: pd.DataFrame) -> pd.DataFrame:
    model_bundle, feature_metadata, schema_metadata = load_risk_artifacts()
    del schema_metadata

    features = prepare_feature_frame(input_df, feature_metadata)
    model_obj = model_bundle["model"]
    threshold = float(model_bundle.get("decision_threshold", 0.5))
    task_kind = str(model_bundle.get("task_kind", "binary"))
    classes = [str(label) for label in model_bundle.get("classes", [])]
    positive_label = str(model_bundle.get("positive_label", "claimed"))
    adverse_labels = [str(label) for label in model_bundle.get("adverse_labels", [positive_label])]

    raw_predictions, probability_matrix = predict_model_family(model_obj, features)
    positive_probability = _extract_positive_probability(model_obj, probability_matrix)

    if task_kind == "multiclass" and probability_matrix is not None and classes:
        class_to_index = {label: idx for idx, label in enumerate(classes)}
        adverse_indices = [class_to_index[label] for label in adverse_labels if label in class_to_index]
        if adverse_indices:
            risk_score = probability_matrix[:, adverse_indices].sum(axis=1)
        else:
            risk_score = np.max(probability_matrix, axis=1)
        predicted_label = pd.Series(raw_predictions, index=input_df.index).astype(str).values
        predicted_flag = (risk_score >= threshold).astype(int)
    else:
        if positive_probability is None:
            positive_probability = np.asarray(raw_predictions).reshape(-1).astype(float)
        risk_score = positive_probability
        predicted_flag = (risk_score >= threshold).astype(int)
        predicted_label = np.where(predicted_flag == 1, positive_label, f"not_{positive_label}")

    unsupervised_preprocessor = model_bundle.get("unsupervised_preprocessor")
    cluster_scaler = model_bundle.get("cluster_scaler")
    cluster_model = model_bundle.get("cluster_model")
    anomaly_model = model_bundle.get("anomaly_model")
    if unsupervised_preprocessor is not None and cluster_scaler is not None:
        unsup = np.asarray(unsupervised_preprocessor.transform(features), dtype=float)
        scaled = cluster_scaler.transform(unsup)
    else:
        scaled = None

    result = input_df.copy()
    result["predicted_main_label"] = predicted_label
    result["predicted_risk_flag"] = predicted_flag
    result["predicted_risk_probability"] = pd.Series(risk_score, index=result.index).round(6)
    result["model_review_probability"] = pd.Series(risk_score, index=result.index).round(6)
    result["risk_score"] = pd.Series(risk_score, index=result.index).round(6)
    result["internal_risk_score"] = pd.Series(risk_score, index=result.index).round(6)
    result["decision_threshold"] = threshold
    result["predicted_risk_label"] = np.where(predicted_flag == 1, "elevated_attention", "standard_attention")
    if task_kind == "binary":
        result[f"prob_not_{positive_label}"] = pd.Series(1 - risk_score, index=result.index).round(6)
        result[f"prob_{positive_label}"] = pd.Series(risk_score, index=result.index).round(6)
    elif probability_matrix is not None and classes:
        for idx, label in enumerate(classes):
            result[f"prob_{label}"] = pd.Series(probability_matrix[:, idx], index=result.index).round(6)

    if scaled is not None and cluster_model is not None:
        clusters = cluster_model.predict(scaled)
        result["cluster_segment"] = pd.Series([f"segment_{int(label)}" for label in clusters], index=result.index)
    else:
        result["cluster_segment"] = "segment_unknown"

    if scaled is not None and anomaly_model is not None:
        anomaly_flag = anomaly_model.predict(scaled)
        anomaly_score = anomaly_model.decision_function(scaled)
        result["anomaly_flag"] = pd.Series(anomaly_flag == -1, index=result.index)
        result["anomaly_score"] = pd.Series(anomaly_score, index=result.index).round(6)
    else:
        result["anomaly_flag"] = False
        result["anomaly_score"] = np.nan

    result = add_decision_support_outputs(result, model_probability_column="model_review_probability")
    review_score = pd.to_numeric(result["review_risk_score"], errors="coerce")
    result["review_risk_score_0_100"] = review_score.where(review_score > 1.0, review_score * 100).round(1)
    return result.sort_values("review_risk_score", ascending=False).reset_index(drop=True)


# Backward-compatible wrappers for older imports.
def load_status_artifacts(models_dir: Path = MODELS_DIR):
    return load_risk_artifacts(models_dir)


def predict_status_records(input_df: pd.DataFrame) -> pd.DataFrame:
    return predict_risk_records(input_df)
