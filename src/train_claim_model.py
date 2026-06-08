from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .artifacts import get_runtime_versions, update_artifact_manifest
from .batch_schema import build_batch_model_input_frame, build_observation_context_frame
from .preprocess import (
    REVIEW_RISK_24M_PROXY_TARGET,
    build_review_risk_24m_proxy_target,
    clean_data,
    drop_review_risk_target_leakage_columns,
    get_batch_schema_metadata,
    load_raw_data,
)
from .utils import MODELS_DIR, REPORTS_DIR, ensure_directories, save_json


TARGET_NAME = REVIEW_RISK_24M_PROXY_TARGET
POSITIVE_CLASS = "high_review_risk"
NEGATIVE_CLASS = "normal_review_risk"
LOW_SIGNAL_AUC_WARNING = 0.55
TOP_K_CAPTURE_FRACTION = 0.10
DIAGNOSTIC_PROBABILITY_NAME = "diagnostic_review_risk_probability"
DIAGNOSTIC_RISK_SCORE_NAME = "diagnostic_risk_score"
DIAGNOSTIC_RISK_LEVEL_NAME = "diagnostic_risk_level"
REVIEW_RISK_SCORE_NAME = "review_risk_score"
REVIEW_RISK_LEVEL_NAME = "review_risk_level"
REVIEW_RISK_FLAG_NAME = "estimate_review_risk"

CORE_BASELINE_FEATURES = [
    "borrower_type",
    "guarantee_product",
    "currency",
    "business_sector",
    "business_type",
    "loan_amount",
    "guarantee_amount",
    "guarantee_ratio_pct",
    "guarantee_tenure_months",
    "staff_count",
    "borrower_score",
    "related_interest_rate",
    "loan_duration_days",
    "effective_to_maturity_days",
]

ENGINEERED_NUMERIC_FEATURES = [
    "guarantee_ratio",
    "guarantee_gap_amount",
    "loan_per_staff",
    "amount_to_tenure_ratio",
    "amount_to_contract_days_ratio",
]

EXPLICITLY_DROPPED_BASELINE_COLUMNS = [
    "annual_turnover_band",
    "total_asset_band",
    "staff_bucket",
    "borrower_score_bucket",
    "guarantee_ratio_bucket",
    "guarantee_tenure_bucket",
    "contract_days_bucket",
    "loan_size_bucket",
    "borrower_currency_segment",
    "business_profile_segment",
    "product_sector_segment",
    "borrower_sector_segment",
    "currency_sector_segment",
    "portfolio_complexity_segment",
]


@dataclass(slots=True)
class SplitData:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    split_strategy: str
    split_note: str
    class_balance: dict[str, float]


def _library_available(module_name: str) -> bool:
    return find_spec(module_name) is not None


def _build_claim_target(status_series: pd.Series) -> pd.Series:
    cleaned_status = status_series.astype("string").str.strip().str.lower()
    return cleaned_status.isin({"claimed", "claim", "default", "defaulted"}).astype("int64")


def load_claim_training_frame() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load raw data once, derive the primary 24-month review-risk proxy target, and build the model frame."""
    raw_df = load_raw_data().drop_duplicates()
    cleaned_df = build_review_risk_24m_proxy_target(clean_data(raw_df))

    feature_frame = drop_review_risk_target_leakage_columns(build_batch_model_input_frame(cleaned_df))
    target = cleaned_df[TARGET_NAME].reindex(feature_frame.index)
    decision_date = build_observation_context_frame(cleaned_df)["decision_date"].reindex(feature_frame.index)
    return feature_frame, target, decision_date


def select_baseline_features(feature_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep a small, business-readable baseline feature set and drop most buckets/segments."""
    requested_columns = CORE_BASELINE_FEATURES + ENGINEERED_NUMERIC_FEATURES
    kept_columns = [column for column in requested_columns if column in feature_frame.columns]
    dropped_columns = [column for column in feature_frame.columns if column not in kept_columns]
    missing_requested_columns = [column for column in requested_columns if column not in feature_frame.columns]

    feature_selection_report = {
        "kept_columns": kept_columns,
        "dropped_columns": dropped_columns,
        "missing_requested_columns": missing_requested_columns,
        "explicitly_dropped_columns_found": [
            column for column in EXPLICITLY_DROPPED_BASELINE_COLUMNS if column in feature_frame.columns
        ],
    }

    return feature_frame[kept_columns].copy(), feature_selection_report


def validate_claim_target(target: pd.Series) -> None:
    if target.empty:
        raise ValueError("Review-risk target is empty after preprocessing.")
    if target.nunique() < 2:
        raise ValueError("Review-risk target contains only one class. Training cannot continue.")


def validate_selected_feature_frame(feature_frame: pd.DataFrame, selection_report: dict[str, Any]) -> None:
    if feature_frame.empty:
        raise ValueError("No baseline feature columns were retained for diagnostic risk training.")
    if not selection_report.get("kept_columns"):
        raise ValueError("Feature selection retained zero columns for the diagnostic risk baseline.")


def detect_feature_types(feature_frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_columns = feature_frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_columns = [column for column in feature_frame.columns if column not in categorical_columns]
    return categorical_columns, numeric_columns


def build_preprocessor(
    categorical_columns: list[str],
    numeric_columns: list[str],
    *,
    scale_numeric: bool,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def evaluate_binary_predictions(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "true_positives": int(tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
        "predicted_positive_rate": float(np.mean(predictions)),
        "observed_positive_rate": float(np.mean(y_true)),
    }


def _threshold_priority(metrics: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics.get("roc_auc", float("-inf"))),
        float(metrics.get("pr_auc", float("-inf"))),
        float(metrics.get("recall", float("-inf"))),
        float(metrics.get("f1", float("-inf"))),
        -float(metrics.get("false_negatives", float("inf"))),
        -abs(float(metrics.get("predicted_positive_rate", 0.0)) - float(metrics.get("observed_positive_rate", 0.0))),
    )


def select_decision_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, dict[str, Any]]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    del precision
    del recall
    observed_positive_rate = float(pd.Series(y_true).mean()) if len(y_true) else 0.0

    finite_probabilities = np.asarray(probabilities)[np.isfinite(probabilities)]
    quantile_thresholds = (
        np.nanquantile(finite_probabilities, np.linspace(0.02, 0.98, 97))
        if len(finite_probabilities)
        else np.array([])
    )
    candidate_thresholds = np.unique(
        np.concatenate(
            [
                np.array([0.5, observed_positive_rate]),
                quantile_thresholds,
                thresholds[:: max(1, len(thresholds) // 100)] if len(thresholds) else np.array([]),
                np.array(
                    [
                        float(np.nanmedian(probabilities)),
                        float(np.nanmean(probabilities)),
                        float(np.nextafter(np.nanmin(probabilities), -np.inf)),
                        float(np.nextafter(np.nanmax(probabilities), np.inf)),
                    ]
                ),
            ]
        )
    )
    candidate_thresholds = candidate_thresholds[np.isfinite(candidate_thresholds)]

    best_threshold = 0.5
    best_metrics: dict[str, Any] | None = None
    for threshold in candidate_thresholds:
        metrics = evaluate_binary_predictions(y_true, probabilities, threshold=float(threshold))
        if best_metrics is None or _threshold_priority(metrics) > _threshold_priority(best_metrics):
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics or evaluate_binary_predictions(y_true, probabilities, threshold=0.5)


def compute_top_k_capture_rate(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    top_fraction: float = TOP_K_CAPTURE_FRACTION,
) -> float:
    if len(y_true) == 0:
        return float("nan")
    positive_total = int(pd.Series(y_true).sum())
    if positive_total <= 0:
        return float("nan")

    top_k = max(1, int(np.ceil(len(y_true) * top_fraction)))
    ranking = pd.DataFrame(
        {
            "y_true": pd.Series(y_true).to_numpy(),
            "score": np.asarray(probabilities),
        }
    ).sort_values("score", ascending=False, kind="stable")
    captured = int(ranking.head(top_k)["y_true"].sum())
    return float(captured / positive_total)


def _build_model_candidates(
    categorical_columns: list[str],
    numeric_columns: list[str],
    *,
    random_state: int,
) -> dict[str, Pipeline]:
    candidates: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_columns, numeric_columns, scale_numeric=True)),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        max_iter=1000,
                        tol=1e-3,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_columns, numeric_columns, scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=160,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_columns, numeric_columns, scale_numeric=False)),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=160,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    if _library_available("lightgbm"):
        from lightgbm import LGBMClassifier

        candidates["lightgbm"] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_columns, numeric_columns, scale_numeric=False)),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=220,
                        learning_rate=0.05,
                        num_leaves=31,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if _library_available("xgboost"):
        from xgboost import XGBClassifier

        candidates["xgboost"] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_columns, numeric_columns, scale_numeric=False)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=220,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=random_state,
                    ),
                ),
            ]
        )

    return candidates


def _time_split_is_viable(decision_date: pd.Series) -> bool:
    valid_dates = decision_date.dropna()
    return len(valid_dates) >= 1000 and valid_dates.nunique() >= 50 and float(decision_date.notna().mean()) >= 0.8


def _build_time_split(
    X: pd.DataFrame,
    y: pd.Series,
    decision_date: pd.Series,
    *,
    test_size: float,
    validation_size: float,
) -> SplitData:
    valid_mask = decision_date.notna()
    if not valid_mask.any():
        raise ValueError("No usable decision_date values were found for time-based validation.")

    dated_X = X.loc[valid_mask].copy()
    dated_y = y.loc[valid_mask].copy()
    dated_decision_date = decision_date.loc[valid_mask].copy()

    ordered_index = dated_decision_date.sort_values(kind="stable").index
    dated_X = dated_X.loc[ordered_index]
    dated_y = dated_y.loc[ordered_index]

    row_count = len(dated_X)
    train_end = int(row_count * (1.0 - test_size - validation_size))
    valid_end = int(row_count * (1.0 - test_size))
    if train_end <= 0 or valid_end <= train_end or valid_end >= row_count:
        raise ValueError("Time-based split produced an empty train, validation, or test partition.")

    X_train = dated_X.iloc[:train_end].copy()
    y_train = dated_y.iloc[:train_end].copy()
    X_valid = dated_X.iloc[train_end:valid_end].copy()
    y_valid = dated_y.iloc[train_end:valid_end].copy()
    X_test = dated_X.iloc[valid_end:].copy()
    y_test = dated_y.iloc[valid_end:].copy()

    if min(y_train.nunique(), y_valid.nunique(), y_test.nunique()) < 2:
        raise ValueError("Time-based split does not preserve both classes in every partition.")

    return SplitData(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        split_strategy="time",
        split_note="Used chronological train/validation/test partitions based on decision_date.",
        class_balance={
            "overall_positive_rate": float(y.mean()),
            "train_positive_rate": float(y_train.mean()),
            "validation_positive_rate": float(y_valid.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
    )


def build_train_valid_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    decision_date: pd.Series,
    *,
    split_strategy: str,
    random_state: int,
    test_size: float = 0.2,
    validation_size: float = 0.2,
) -> SplitData:
    if split_strategy not in {"auto", "time", "stratified"}:
        raise ValueError("split_strategy must be one of: auto, time, stratified")

    if split_strategy in {"auto", "time"} and _time_split_is_viable(decision_date):
        try:
            return _build_time_split(
                X,
                y,
                decision_date,
                test_size=test_size,
                validation_size=validation_size,
            )
        except ValueError:
            if split_strategy == "time":
                raise

    X_train_valid, X_test, y_train_valid, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    valid_relative_size = validation_size / (1.0 - test_size)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_valid,
        y_train_valid,
        test_size=valid_relative_size,
        random_state=random_state,
        stratify=y_train_valid,
    )

    return SplitData(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        split_strategy="stratified",
        split_note="Used stratified random train/validation/test partitions.",
        class_balance={
            "overall_positive_rate": float(y.mean()),
            "train_positive_rate": float(y_train.mean()),
            "validation_positive_rate": float(y_valid.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
    )


def extract_feature_importance(pipeline: Pipeline, *, top_n: int = 25) -> pd.DataFrame:
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": estimator.feature_importances_,
        }
    )
    return importance.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def _stringify_comparison_table(comparison_table: pd.DataFrame) -> str:
    display_columns = [
        "model",
        "roc_auc",
        "pr_auc",
        "top_10_capture_rate",
        "top_20_capture_rate",
        "precision",
        "recall",
        "f1",
        "false_negatives",
        "accuracy",
        "threshold",
    ]
    formatted = comparison_table[display_columns].copy()
    for column in display_columns[1:]:
        formatted[column] = formatted[column].map(lambda value: f"{value:.4f}")
    return formatted.to_string(index=False)


def _diagnostic_messages(best_test_metrics: dict[str, Any], selected_columns: list[str]) -> list[str]:
    messages = []
    roc_auc = float(best_test_metrics["roc_auc"])
    if roc_auc <= LOW_SIGNAL_AUC_WARNING:
        messages.append(
            "Warning: ROC AUC remains near 0.50-0.55. The current simplified feature set shows weak predictive signal."
        )
    messages.append(
        "Diagnostic note: weak performance may be driven by limited static profile features and missing behavioral data "
        "such as repayment history, arrears, restructures, delinquency trends, and collateral quality."
    )
    messages.append(
        f"Top 10% capture rate: {best_test_metrics.get('top_10_capture_rate', float('nan')):.4f}; "
        f"top 20% capture rate: {best_test_metrics.get('top_20_capture_rate', float('nan')):.4f}. "
        "Use this as a business ranking check alongside ROC AUC."
    )
    messages.append(
        "Feature policy: this baseline intentionally avoids most engineered bucket/segment columns so the signal check stays honest."
    )
    messages.append(
        "Selected baseline columns: " + ", ".join(selected_columns)
    )
    return messages


def claim_model_quality_badge(training_status: str, roc_auc: float) -> str:
    if training_status == "diagnostic_only" or roc_auc <= LOW_SIGNAL_AUC_WARNING:
        return "Diagnostic Only"
    if roc_auc >= 0.75:
        return "Ready"
    return "Internal Use"


def train_claim_model(
    random_state: int = 42,
    split_strategy: str = "auto",
) -> dict[str, Any]:
    """Train the primary 24-month guarantee review-risk prioritization model."""
    ensure_directories()

    full_feature_frame, target, decision_date = load_claim_training_frame()
    baseline_frame, feature_selection = select_baseline_features(full_feature_frame)
    validate_claim_target(target)
    validate_selected_feature_frame(baseline_frame, feature_selection)
    categorical_columns, numeric_columns = detect_feature_types(baseline_frame)
    batch_schema_metadata = get_batch_schema_metadata()
    split_data = build_train_valid_test_split(
        baseline_frame,
        target,
        decision_date,
        split_strategy=split_strategy,
        random_state=random_state,
    )

    debug_df = baseline_frame.copy()
    debug_df[TARGET_NAME] = target.values
    debug_df.to_csv("data/processed/debug_claim_training_data.csv", index=False)

    print("Training primary 24-month review-risk model")
    print("Target:", TARGET_NAME)
    print("Positive class:", POSITIVE_CLASS)
    print("Rows:", len(baseline_frame))
    print(f"Class balance (positive rate): {target.mean():.4f}")
    print("Applied split strategy:", split_data.split_strategy)
    print(split_data.split_note)
    print("\nKept baseline columns:")
    for column in feature_selection["kept_columns"]:
        print(f"- {column}")
    print("\nDropped columns:")
    for column in feature_selection["dropped_columns"]:
        print(f"- {column}")

    candidates = _build_model_candidates(categorical_columns, numeric_columns, random_state=random_state)
    comparison_rows: list[dict[str, Any]] = []
    feature_importance_files: dict[str, str] = {}

    for model_name, pipeline in candidates.items():
        print(f"\nTraining baseline model: {model_name}")
        pipeline.fit(split_data.X_train, split_data.y_train)
        valid_probability = pipeline.predict_proba(split_data.X_valid)[:, 1]
        threshold, validation_metrics = select_decision_threshold(split_data.y_valid, valid_probability)
        validation_metrics["top_10_capture_rate"] = compute_top_k_capture_rate(
            split_data.y_valid,
            valid_probability,
        )
        validation_metrics["top_20_capture_rate"] = compute_top_k_capture_rate(
            split_data.y_valid,
            valid_probability,
            top_fraction=0.20,
        )
        comparison_rows.append({"model": model_name, **validation_metrics})

        importance_df = extract_feature_importance(pipeline)
        if not importance_df.empty:
            importance_path = REPORTS_DIR / f"claim_feature_importance_{model_name}.csv"
            importance_df.to_csv(importance_path, index=False)
            feature_importance_files[model_name] = str(importance_path)

        print(
            f"{model_name} -> ROC AUC: {validation_metrics['roc_auc']:.4f}, "
            f"PR AUC: {validation_metrics['pr_auc']:.4f}, "
            f"Precision: {validation_metrics['precision']:.4f}, "
            f"Recall: {validation_metrics['recall']:.4f}, "
            f"F1: {validation_metrics['f1']:.4f}, "
            f"False negatives: {validation_metrics['false_negatives']}, "
            f"Threshold: {validation_metrics['threshold']:.4f}"
        )

    comparison_table = pd.DataFrame(comparison_rows).sort_values(
        by=["roc_auc", "pr_auc", "top_10_capture_rate", "recall", "f1", "false_negatives"],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)

    best_model_name = str(comparison_table.iloc[0]["model"])
    best_threshold = float(comparison_table.iloc[0]["threshold"])
    best_pipeline = candidates[best_model_name]

    X_train_final = pd.concat([split_data.X_train, split_data.X_valid], axis=0)
    y_train_final = pd.concat([split_data.y_train, split_data.y_valid], axis=0)
    best_pipeline.fit(X_train_final, y_train_final)
    test_probability = best_pipeline.predict_proba(split_data.X_test)[:, 1]
    test_metrics = evaluate_binary_predictions(
        split_data.y_test,
        test_probability,
        threshold=best_threshold,
    )
    test_metrics["top_10_capture_rate"] = compute_top_k_capture_rate(
        split_data.y_test,
        test_probability,
    )
    test_metrics["top_20_capture_rate"] = compute_top_k_capture_rate(
        split_data.y_test,
        test_probability,
        top_fraction=0.20,
    )

    final_importance_df = extract_feature_importance(best_pipeline)
    final_importance_path = None
    if not final_importance_df.empty:
        final_importance_path = REPORTS_DIR / "claim_feature_importance_best_model.csv"
        final_importance_df.to_csv(final_importance_path, index=False)

    comparison_path = REPORTS_DIR / "review_risk_24m_model_comparison.csv"
    comparison_table.to_csv(comparison_path, index=False)
    comparison_table.to_csv(REPORTS_DIR / "claimed_model_comparison.csv", index=False)

    training_status = "ready_for_internal_use" if float(test_metrics["roc_auc"]) > LOW_SIGNAL_AUC_WARNING else "diagnostic_only"
    quality_badge = claim_model_quality_badge(training_status, float(test_metrics["roc_auc"]))
    diagnostic_messages = _diagnostic_messages(test_metrics, feature_selection["kept_columns"])

    model_bundle = {
        "model_type": "binary_review_risk_24m_classifier",
        "target_name": TARGET_NAME,
        "decision_threshold": float(best_threshold),
        "diagnostic_output_names": {
            "probability": DIAGNOSTIC_PROBABILITY_NAME,
            "risk_score": DIAGNOSTIC_RISK_SCORE_NAME,
            "risk_level": DIAGNOSTIC_RISK_LEVEL_NAME,
        },
        "decision_support_output_names": {
            "review_risk_score": REVIEW_RISK_SCORE_NAME,
            "review_risk_level": REVIEW_RISK_LEVEL_NAME,
            "estimate_review_risk": REVIEW_RISK_FLAG_NAME,
        },
        "pipeline": best_pipeline,
        "classes": [NEGATIVE_CLASS, POSITIVE_CLASS],
        "positive_label": POSITIVE_CLASS,
        "negative_label": NEGATIVE_CLASS,
        "training_status": training_status,
        "quality_badge": quality_badge,
    }
    joblib.dump(model_bundle, MODELS_DIR / "review_risk_24m_model.pkl")
    joblib.dump(model_bundle, MODELS_DIR / "claimed_risk_model.joblib")

    feature_metadata = {
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "all_columns": feature_selection["kept_columns"],
        "best_model": best_model_name,
        "model_type": "binary_review_risk_24m_classifier",
        "modeling_mode": "realistic",
        "target_name": TARGET_NAME,
        "feature_selection": feature_selection,
        "split_strategy": split_data.split_strategy,
        "decision_threshold": float(best_threshold),
        "diagnostic_output_names": {
            "probability": DIAGNOSTIC_PROBABILITY_NAME,
            "risk_score": DIAGNOSTIC_RISK_SCORE_NAME,
            "risk_level": DIAGNOSTIC_RISK_LEVEL_NAME,
        },
        "decision_support_output_names": {
            "review_risk_score": REVIEW_RISK_SCORE_NAME,
            "review_risk_level": REVIEW_RISK_LEVEL_NAME,
            "estimate_review_risk": REVIEW_RISK_FLAG_NAME,
        },
        "runtime_versions": get_runtime_versions(),
        "training_status": training_status,
        "quality_badge": quality_badge,
        "batch_schema_fields": batch_schema_metadata["schema_fields"],
        "batch_required_columns": batch_schema_metadata["required_columns"],
        "batch_model_input_columns": batch_schema_metadata["model_input_columns"],
        "batch_reference_columns": batch_schema_metadata["reference_columns"],
    }
    save_json(feature_metadata, MODELS_DIR / "review_risk_24m_feature_columns.json")
    save_json(feature_metadata, MODELS_DIR / "claimed_feature_columns.json")

    metrics: dict[str, Any] = {
        "model_type": "binary_review_risk_24m_classifier",
        "training_status": training_status,
        "modeling_mode": "realistic",
        "target_name": TARGET_NAME,
        "positive_class": POSITIVE_CLASS,
        "negative_class": NEGATIVE_CLASS,
        "runtime_versions": get_runtime_versions(),
        "split_strategy": split_data.split_strategy,
        "split_note": split_data.split_note,
        "class_balance": split_data.class_balance,
        "best_model": best_model_name,
        "quality_badge": quality_badge,
        "decision_threshold": float(best_threshold),
        "diagnostic_output_names": {
            "probability": DIAGNOSTIC_PROBABILITY_NAME,
            "risk_score": DIAGNOSTIC_RISK_SCORE_NAME,
            "risk_level": DIAGNOSTIC_RISK_LEVEL_NAME,
        },
        "decision_support_output_names": {
            "review_risk_score": REVIEW_RISK_SCORE_NAME,
            "review_risk_level": REVIEW_RISK_LEVEL_NAME,
            "estimate_review_risk": REVIEW_RISK_FLAG_NAME,
        },
        "accuracy": test_metrics["accuracy"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "roc_auc": test_metrics["roc_auc"],
        "pr_auc": test_metrics["pr_auc"],
        "average_precision": test_metrics["average_precision"],
        "false_negatives": test_metrics["false_negatives"],
        "false_positives": test_metrics["false_positives"],
        "true_negatives": test_metrics["true_negatives"],
        "true_positives": test_metrics["true_positives"],
        "top_10_capture_rate": test_metrics["top_10_capture_rate"],
        "top_20_capture_rate": test_metrics["top_20_capture_rate"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "kept_columns": feature_selection["kept_columns"],
        "dropped_columns": feature_selection["dropped_columns"],
        "missing_requested_columns": feature_selection["missing_requested_columns"],
        "model_comparison": comparison_table.to_dict(orient="records"),
        "model_comparison_path": str(comparison_path),
        "feature_importance_files": feature_importance_files,
        "best_model_feature_importance_path": str(final_importance_path) if final_importance_path else None,
        "diagnostics": {
            "weak_signal_warning": bool(float(test_metrics["roc_auc"]) <= LOW_SIGNAL_AUC_WARNING),
            "messages": diagnostic_messages,
        },
        "recommended_use": "internal_review_support" if training_status != "diagnostic_only" else "diagnostic_only",
        "user_warning": "This result is an AI-assisted review prioritization signal and is not an automatic approval or rejection decision.",
    }
    save_json(metrics, REPORTS_DIR / "review_risk_24m_metrics.json")
    save_json(metrics, REPORTS_DIR / "claimed_metrics.json")

    calibration_report = pd.DataFrame(
        {
            "score_band": pd.cut(
                test_probability,
                bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                include_lowest=True,
                duplicates="drop",
            ).astype(str),
            "y_true": split_data.y_test.to_numpy(),
            "score": test_probability,
        }
    )
    calibration_summary = (
        calibration_report.groupby("score_band", dropna=False)
        .agg(records=("y_true", "size"), positive_rate=("y_true", "mean"), average_score=("score", "mean"))
        .reset_index()
    )
    calibration_summary.to_csv(REPORTS_DIR / "review_risk_24m_calibration_report.csv", index=False)

    update_artifact_manifest(
        "claim",
        {
            "model_type": metrics["model_type"],
            "best_model": best_model_name,
            "training_status": training_status,
            "files": [
                "review_risk_24m_model.pkl",
                "review_risk_24m_feature_columns.json",
                "review_risk_24m_metrics.json",
                "review_risk_24m_calibration_report.csv",
                "claimed_risk_model.joblib",
                "claimed_feature_columns.json",
                "claimed_metrics.json",
                "claimed_model_comparison.csv",
            ],
        },
    )

    print("\nModel comparison table")
    print(_stringify_comparison_table(comparison_table))
    print("\nFinal test metrics")
    print(f"Best model: {best_model_name}")
    print(f"ROC AUC: {test_metrics['roc_auc']:.4f}")
    print(f"PR AUC: {test_metrics['pr_auc']:.4f}")
    print(f"Top 10% capture rate: {test_metrics['top_10_capture_rate']:.4f}")
    print(f"Top 20% capture rate: {test_metrics['top_20_capture_rate']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1: {test_metrics['f1']:.4f}")
    print(f"False negatives: {test_metrics['false_negatives']}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Threshold: {best_threshold:.4f}")
    print("Confusion matrix:", test_metrics["confusion_matrix"])
    print("\nDiagnostics")
    for message in diagnostic_messages:
        print("-", message)

    if final_importance_path:
        print(f"\nSaved best-model feature importance to {final_importance_path}")

    return metrics


def print_training_summary(metrics: dict[str, Any]) -> None:
    print("\nTraining finished.")
    print("Training status:", metrics["training_status"])
    print("Diagnostic risk badge:", metrics.get("quality_badge", "Diagnostic Only"))
    print("Target:", metrics["target_name"])
    print("Best model:", metrics["best_model"])
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"PR AUC: {metrics.get('pr_auc', metrics.get('average_precision', float('nan'))):.4f}")
    print(f"Top 10% capture rate: {metrics.get('top_10_capture_rate', float('nan')):.4f}")
    print(f"Top 20% capture rate: {metrics.get('top_20_capture_rate', float('nan')):.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"False negatives: {metrics.get('false_negatives', 0)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    if metrics.get("diagnostics", {}).get("weak_signal_warning"):
        print("Warning: the current feature set still behaves like a weak-signal baseline.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simplified diagnostic risk baseline model.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--split-strategy",
        choices=["auto", "time", "stratified"],
        default="auto",
        help="Use time-based validation when reliable dates exist, otherwise stratified random split.",
    )
    args = parser.parse_args()

    metrics = train_claim_model(
        random_state=args.random_state,
        split_strategy=args.split_strategy,
    )
    print_training_summary(metrics)


if __name__ == "__main__":
    main()
