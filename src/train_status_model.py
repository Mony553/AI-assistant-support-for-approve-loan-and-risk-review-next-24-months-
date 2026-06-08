from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from .artifacts import get_runtime_versions, update_artifact_manifest
from .feature_engineering import describe_base_feature_semantics
from .modeling import classification_report_dict, compute_classification_metrics, summarize_per_class_metrics
from .preprocess import (
    BUSINESS_STATUS_TARGET,
    STATUS_SOURCE_COLUMN,
    build_model_frame,
    get_batch_schema_metadata,
    load_raw_data,
)
from .status_utils import BUSINESS_STATUS_TARGET_CLASSES, RAW_STATUS_TO_BUSINESS_STATUS, ordered_business_status_labels
from .utils import MODELS_DIR, REPORTS_DIR, ensure_directories, save_json


STATUS_MODEL_TYPE = "direct_multiclass_business_status_classifier"
STATUS_TARGET_DESCRIPTION = (
    "Business status classification derived from raw status using the mapping: "
    "active/closed/approved -> Approved, cancelled/canceled/expired/rejected -> Rejected, "
    "claimed/claim/default/defaulted -> Claimed."
)
ACCURACY_BASELINE_WARNING_GAP = 0.02
LOW_STATUS_PERFORMANCE_THRESHOLD = 0.40


@dataclass(slots=True)
class CandidateModel:
    name: str
    estimator: Any
    scale_numeric: bool


def _library_available(module_name: str) -> bool:
    return find_spec(module_name) is not None


def _build_status_preprocessor(
    categorical_columns: list[str],
    numeric_columns: list[str],
    *,
    scale_numeric: bool,
    dense_output: bool,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def _candidate_models(random_state: int) -> list[CandidateModel]:
    candidates = [
        CandidateModel(
            name="baseline_most_frequent",
            estimator=DummyClassifier(strategy="most_frequent"),
            scale_numeric=False,
        ),
        CandidateModel(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
            scale_numeric=True,
        ),
        CandidateModel(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            scale_numeric=False,
        ),
        CandidateModel(
            name="extra_trees",
            estimator=ExtraTreesClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            scale_numeric=False,
        ),
        CandidateModel(
            name="hist_gradient_boosting",
            estimator=HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=300,
                random_state=random_state,
                early_stopping=True,
            ),
            scale_numeric=False,
        ),
    ]

    if _library_available("xgboost"):
        from xgboost import XGBClassifier

        candidates.append(
            CandidateModel(
                name="xgboost",
                estimator=XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
                scale_numeric=False,
            )
        )

    if _library_available("lightgbm"):
        from lightgbm import LGBMClassifier

        candidates.append(
            CandidateModel(
                name="lightgbm",
                estimator=LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                    verbosity=-1,
                ),
                scale_numeric=False,
            )
        )

    return candidates


def _extract_preprocessing_summary(pipeline: Pipeline) -> dict[str, Any]:
    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        return {}

    summary = {
        "numeric_columns": preprocessor.transformers_[0][2] if preprocessor.transformers_ else [],
        "categorical_columns": preprocessor.transformers_[1][2] if len(preprocessor.transformers_) > 1 else [],
        "numeric_imputer": "median",
        "categorical_imputer": "most_frequent",
        "categorical_encoder": "onehot",
    }
    return summary


def _finalize_metric_keys(metrics: dict[str, Any]) -> dict[str, Any]:
    finalized = dict(metrics)
    finalized["macro_f1"] = float(finalized.get("f1_macro", np.nan))
    finalized["weighted_f1"] = float(finalized.get("f1_weighted", np.nan))
    return finalized


def _drop_empty_numeric_columns(
    X: pd.DataFrame,
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    empty_numeric_columns = [
        column
        for column in numeric_columns
        if column in X.columns and pd.to_numeric(X[column], errors="coerce").isna().all()
    ]
    if not empty_numeric_columns:
        return X, categorical_columns, numeric_columns, []

    trimmed = X.drop(columns=empty_numeric_columns, errors="ignore").copy()
    trimmed_categorical = [column for column in categorical_columns if column not in empty_numeric_columns]
    trimmed_numeric = [column for column in numeric_columns if column not in empty_numeric_columns]
    return trimmed, trimmed_categorical, trimmed_numeric, empty_numeric_columns


def _status_metric_priority(metrics: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics.get("macro_f1", float("-inf"))),
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("weighted_f1", float("-inf"))),
        float(metrics.get("roc_auc_ovr", float("-inf"))),
    )


def _status_warnings(
    *,
    accuracy: float,
    baseline_accuracy: float | None,
    balanced_accuracy: float,
    macro_f1: float,
) -> list[str]:
    warnings: list[str] = []
    if baseline_accuracy is not None and accuracy <= baseline_accuracy + ACCURACY_BASELINE_WARNING_GAP:
        warnings.append(
            "Accuracy is too close to the most-frequent baseline, so the model may not be learning useful business-status signal."
        )
    if balanced_accuracy <= LOW_STATUS_PERFORMANCE_THRESHOLD:
        warnings.append(
            "Balanced accuracy is at or below 0.40, which is too weak for dependable business-status support."
        )
    if macro_f1 <= LOW_STATUS_PERFORMANCE_THRESHOLD:
        warnings.append(
            "Macro F1 is at or below 0.40, which means class-level performance remains weak across Approved, Rejected, and Claimed."
        )
    return warnings


def train_status_model(random_state: int = 42, modeling_mode: str = "realistic") -> dict[str, Any]:
    ensure_directories()

    df = load_raw_data().drop_duplicates()
    X, y, categorical_cols, numeric_cols = build_model_frame(
        df,
        target=BUSINESS_STATUS_TARGET,
        modeling_mode=modeling_mode,
    )
    X, categorical_cols, numeric_cols, dropped_empty_columns = _drop_empty_numeric_columns(
        X,
        categorical_cols,
        numeric_cols,
    )
    batch_schema_metadata = get_batch_schema_metadata()
    base_semantics = describe_base_feature_semantics(X)
    source_status_distribution = (
        df[STATUS_SOURCE_COLUMN].astype("string").str.strip().str.lower().value_counts().to_dict()
        if STATUS_SOURCE_COLUMN in df.columns
        else {}
    )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    observed_classes = [str(label) for label in label_encoder.classes_.tolist()]
    target_classes = ordered_business_status_labels(observed_classes)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=random_state,
        stratify=y_encoded,
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=random_state,
        stratify=y_train_full,
    )

    comparison_rows: list[dict[str, Any]] = []
    comparison_results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_valid_metrics: dict[str, Any] = {}

    for candidate in _candidate_models(random_state):
        preprocessor = _build_status_preprocessor(
            categorical_columns=categorical_cols,
            numeric_columns=numeric_cols,
            scale_numeric=candidate.scale_numeric,
            dense_output=candidate.name == "hist_gradient_boosting",
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", candidate.estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        valid_pred = pipeline.predict(X_valid)
        valid_proba = pipeline.predict_proba(X_valid) if hasattr(pipeline, "predict_proba") else None
        valid_metrics = _finalize_metric_keys(
            compute_classification_metrics(
                pd.Series(y_valid, index=X_valid.index),
                pd.Series(valid_pred, index=X_valid.index),
                valid_proba,
            )
        )
        comparison_results[candidate.name] = valid_metrics
        comparison_rows.append({"model": candidate.name, **valid_metrics})

        if _status_metric_priority(valid_metrics) > _status_metric_priority(best_valid_metrics):
            best_name = candidate.name
            best_pipeline = pipeline
            best_valid_metrics = valid_metrics

    if best_pipeline is None:
        raise RuntimeError("Failed to train a business-status model.")

    test_pred = best_pipeline.predict(X_test)
    test_proba = best_pipeline.predict_proba(X_test) if hasattr(best_pipeline, "predict_proba") else None
    test_metrics = _finalize_metric_keys(
        compute_classification_metrics(
            pd.Series(y_test, index=X_test.index),
            pd.Series(test_pred, index=X_test.index),
            test_proba,
        )
    )

    comparison_table = pd.DataFrame(comparison_rows).sort_values(
        by=["macro_f1", "balanced_accuracy", "weighted_f1", "roc_auc_ovr"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    comparison_path = REPORTS_DIR / "status_model_comparison.csv"
    comparison_table.to_csv(comparison_path, index=False)

    y_test_labels = pd.Series(label_encoder.inverse_transform(y_test), index=X_test.index)
    test_pred_labels = pd.Series(label_encoder.inverse_transform(test_pred), index=X_test.index)

    preprocessing_summary = _extract_preprocessing_summary(best_pipeline)
    joblib.dump(best_pipeline, MODELS_DIR / "status_model.joblib")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.joblib")
    joblib.dump(best_pipeline.named_steps["preprocessor"], MODELS_DIR / "preprocessing_pipeline.joblib")

    baseline_accuracy = None
    if "baseline_most_frequent" in comparison_results:
        baseline_accuracy = float(comparison_results["baseline_most_frequent"].get("accuracy", np.nan))
        if not np.isfinite(baseline_accuracy):
            baseline_accuracy = None

    warnings = _status_warnings(
        accuracy=float(test_metrics["accuracy"]),
        baseline_accuracy=baseline_accuracy,
        balanced_accuracy=float(test_metrics["balanced_accuracy"]),
        macro_f1=float(test_metrics["macro_f1"]),
    )

    feature_metadata = {
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "all_columns": X.columns.tolist(),
        "candidate_columns": X.columns.tolist(),
        "best_model": best_name,
        "best_model_name": best_name,
        "modeling_mode": modeling_mode,
        "model_type": STATUS_MODEL_TYPE,
        "target_name": BUSINESS_STATUS_TARGET,
        "target_source_column": STATUS_SOURCE_COLUMN,
        "target_description": STATUS_TARGET_DESCRIPTION,
        "target_mapping": RAW_STATUS_TO_BUSINESS_STATUS,
        "target_classes": target_classes,
        "classes": target_classes,
        "selection_metric": "validation_macro_f1_then_balanced_accuracy_then_weighted_f1_then_roc_auc_ovr",
        "dropped_empty_columns": dropped_empty_columns,
        "batch_schema_fields": batch_schema_metadata["schema_fields"],
        "batch_required_columns": batch_schema_metadata["required_columns"],
        "batch_model_input_columns": batch_schema_metadata["model_input_columns"],
        "batch_reference_columns": batch_schema_metadata["reference_columns"],
        "preprocessing_summary": preprocessing_summary,
        "base_feature_semantics": base_semantics,
        "runtime_versions": get_runtime_versions(),
    }
    save_json(feature_metadata, MODELS_DIR / "feature_columns.json")

    schema = {
        "task_name": "status_prediction",
        "target_name": BUSINESS_STATUS_TARGET,
        "target_source_column": STATUS_SOURCE_COLUMN,
        "target_description": STATUS_TARGET_DESCRIPTION,
        "target_mapping": RAW_STATUS_TO_BUSINESS_STATUS,
        "target_classes": target_classes,
        "classes": target_classes,
        "model_type": STATUS_MODEL_TYPE,
        "best_model": best_name,
        "best_model_name": best_name,
        "dropped_empty_columns": dropped_empty_columns,
        "batch_schema_fields": batch_schema_metadata["schema_fields"],
        "required_columns": batch_schema_metadata["required_columns"],
        "batch_model_input_columns": batch_schema_metadata["model_input_columns"],
        "batch_reference_columns": batch_schema_metadata["reference_columns"],
        "feature_columns": X.columns.tolist(),
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "preprocessing_artifact": "preprocessing_pipeline.joblib",
        "runtime_versions": get_runtime_versions(),
    }
    save_json(schema, MODELS_DIR / "schema.json")

    metrics = {
        "model_type": STATUS_MODEL_TYPE,
        "target_name": BUSINESS_STATUS_TARGET,
        "target_source_column": STATUS_SOURCE_COLUMN,
        "target_description": STATUS_TARGET_DESCRIPTION,
        "target_mapping": RAW_STATUS_TO_BUSINESS_STATUS,
        "target_classes": target_classes,
        "classes": target_classes,
        "best_model": best_name,
        "best_model_name": best_name,
        "modeling_mode": modeling_mode,
        "runtime_versions": get_runtime_versions(),
        "accuracy": float(test_metrics["accuracy"]),
        "balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "macro_f1": float(test_metrics["macro_f1"]),
        "weighted_f1": float(test_metrics["weighted_f1"]),
        "f1_macro": float(test_metrics["macro_f1"]),
        "f1_weighted": float(test_metrics["weighted_f1"]),
        "roc_auc_ovr": float(test_metrics.get("roc_auc_ovr", np.nan)),
        "validation_metrics": best_valid_metrics,
        "test_metrics": test_metrics,
        "data_split": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_valid)),
            "test_rows": int(len(X_test)),
        },
        "class_distribution": y.value_counts().reindex(target_classes, fill_value=0).to_dict(),
        "source_status_distribution": source_status_distribution,
        "baseline_accuracy": baseline_accuracy,
        "dropped_empty_columns": dropped_empty_columns,
        "warnings": warnings,
        "diagnostics": {
            "accuracy_close_to_baseline": bool(
                baseline_accuracy is not None and float(test_metrics["accuracy"]) <= baseline_accuracy + ACCURACY_BASELINE_WARNING_GAP
            ),
            "low_balanced_accuracy_warning": bool(float(test_metrics["balanced_accuracy"]) <= LOW_STATUS_PERFORMANCE_THRESHOLD),
            "low_macro_f1_warning": bool(float(test_metrics["macro_f1"]) <= LOW_STATUS_PERFORMANCE_THRESHOLD),
        },
        "model_comparison": comparison_table.to_dict(orient="records"),
        "model_comparison_path": str(comparison_path),
        "classification_report": classification_report_dict(y_test_labels, test_pred_labels, target_classes),
        "per_class_metrics": summarize_per_class_metrics(y_test_labels, test_pred_labels, target_classes),
        "confusion_matrix": confusion_matrix(y_test_labels, test_pred_labels, labels=target_classes).tolist(),
        "preprocessing_summary": preprocessing_summary,
        "preprocessing_artifact": "preprocessing_pipeline.joblib",
    }
    save_json(metrics, REPORTS_DIR / "metrics.json")

    update_artifact_manifest(
        "status",
        {
            "model_type": metrics["model_type"],
            "best_model": best_name,
            "files": [
                "status_model.joblib",
                "label_encoder.joblib",
                "preprocessing_pipeline.joblib",
                "feature_columns.json",
                "schema.json",
                "status_model_comparison.csv",
            ],
        },
    )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the dashboard business-status classification artifacts.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--modeling-mode", default="realistic")
    args = parser.parse_args()

    metrics = train_status_model(random_state=args.random_state, modeling_mode=args.modeling_mode)
    print("\nTraining finished.")
    print("Model type:", metrics["model_type"])
    print("Best model:", metrics["best_model_name"])
    print("Target classes:", ", ".join(metrics["target_classes"]))
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    if np.isfinite(float(metrics.get("roc_auc_ovr", np.nan))):
        print(f"ROC AUC OVR: {metrics['roc_auc_ovr']:.4f}")
    if metrics.get("warnings"):
        print("Warnings:")
        for warning in metrics["warnings"]:
            print("-", warning)


if __name__ == "__main__":
    main()
