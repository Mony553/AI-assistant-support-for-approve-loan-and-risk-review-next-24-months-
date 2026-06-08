from __future__ import annotations

import argparse
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_recall_fscore_support, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .artifacts import get_runtime_versions, update_artifact_manifest
from .batch_schema import build_batch_base_feature_frame, build_batch_model_input_frame
from .evaluate_model import plot_confusion_matrix
from .feature_engineering import describe_base_feature_semantics
from .modeling import (
    build_failure_cases,
    build_feature_importance_frame,
    classification_report_dict,
    compute_classification_metrics,
    summarize_per_class_metrics,
)
from .preprocess import build_model_preprocessor, get_batch_schema_metadata, infer_feature_types, load_raw_data
from .utils import DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_directories, save_json


def library_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


TARGET_CLAIMED = "claimed_vs_not_claimed"
TARGET_STATUS = "final_status"
PROTECTED_FEATURES = {
    "loan_amount",
    "guarantee_amount",
    "guarantee_ratio",
    "loan_duration_days",
    "effective_to_maturity_days",
    "related_interest_rate",
    "borrower_score",
    "business_sector",
    "business_profile_segment",
}


@dataclass(slots=True)
class TargetOption:
    name: str
    task_kind: str
    y: pd.Series
    classes: list[str]
    positive_label: str | None
    adverse_labels: list[str]
    source_column: str
    description: str
    clarity_score: float


@dataclass(slots=True)
class CandidateModel:
    name: str
    encoding: str
    estimator_factory: Any
    supports_smote: bool = True
    skip_reason: str | None = None


def _build_target_options(df: pd.DataFrame) -> list[TargetOption]:
    options: list[TargetOption] = []
    status_source = None
    for candidate in ("final_status", "current_status", "status"):
        if candidate in df.columns:
            status_source = candidate
            break

    if status_source is not None:
        status_series = df[status_source].astype("string").str.strip().str.lower()
        status_series = status_series[status_series.notna()]
        class_counts = status_series.value_counts()
        if class_counts.size >= 2:
            options.append(
                TargetOption(
                    name=TARGET_STATUS,
                    task_kind="multiclass",
                    y=status_series.astype(str),
                    classes=class_counts.index.tolist(),
                    positive_label=None,
                    adverse_labels=[label for label in ["claimed", "expired"] if label in class_counts.index],
                    source_column=status_source,
                    description=f"Direct status classification derived from `{status_source}`.",
                    clarity_score=0.82 if status_source == "status" else 0.9,
                )
            )
        if "claimed" in class_counts.index:
            claimed_binary = status_series.eq("claimed").astype(int)
            options.append(
                TargetOption(
                    name=TARGET_CLAIMED,
                    task_kind="binary",
                    y=claimed_binary,
                    classes=["not_claimed", "claimed"],
                    positive_label="claimed",
                    adverse_labels=["claimed"],
                    source_column=status_source,
                    description=f"Binary claim classification derived from `{status_source}`.",
                    clarity_score=0.95,
                )
            )
    return options


def _low_value_column_report(X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    working = X.copy()
    all_missing_columns = [column for column in working.columns if working[column].notna().sum() == 0]
    constant_columns = [column for column in working.columns if working[column].nunique(dropna=False) <= 1]
    quasi_constant_columns: list[str] = []

    for column in working.columns:
        if column in all_missing_columns or column in constant_columns:
            continue
        value_share = working[column].value_counts(dropna=False, normalize=True)
        top_share = float(value_share.iloc[0]) if not value_share.empty else 1.0
        unique_count = int(working[column].nunique(dropna=False))
        # Remove columns that are technically non-constant but overwhelmingly dominated
        # by a single value, since they usually behave like noise in this dataset.
        if top_share >= 0.999 and unique_count <= 5:
            quasi_constant_columns.append(column)

    duplicate_columns: list[str] = []
    seen_columns: list[str] = []
    for column in working.columns:
        if column in all_missing_columns or column in constant_columns or column in quasi_constant_columns:
            continue
        for seen in seen_columns:
            if working[column].equals(working[seen]):
                duplicate_columns.append(column)
                break
        else:
            seen_columns.append(column)

    drop_columns = list(dict.fromkeys(all_missing_columns + constant_columns + quasi_constant_columns + duplicate_columns))
    cleaned = working.drop(columns=drop_columns, errors="ignore")
    return cleaned, {
        "all_missing_columns": all_missing_columns,
        "constant_columns": constant_columns,
        "quasi_constant_columns": quasi_constant_columns,
        "duplicate_columns": duplicate_columns,
        "dropped_columns": drop_columns,
    }


def _maybe_make_smote(random_state: int):
    if not library_available("imblearn"):
        return None
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=random_state)


def _candidate_models(random_state: int, task_kind: str) -> list[CandidateModel]:
    models = [
        CandidateModel(
            name="baseline_most_frequent",
            encoding="onehot",
            estimator_factory=lambda: DummyClassifier(strategy="most_frequent"),
            supports_smote=False,
        ),
        CandidateModel(
            name="logistic_regression",
            encoding="onehot",
            estimator_factory=lambda: LogisticRegression(
                max_iter=6000,
                solver="saga",
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        CandidateModel(
            name="random_forest",
            encoding="ordinal",
            estimator_factory=lambda: RandomForestClassifier(
                n_estimators=350,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        CandidateModel(
            name="extra_trees",
            encoding="ordinal",
            estimator_factory=lambda: ExtraTreesClassifier(
                n_estimators=450,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        CandidateModel(
            name="hist_gradient_boosting",
            encoding="ordinal",
            estimator_factory=lambda: HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=350,
                max_depth=10,
                random_state=random_state,
                early_stopping=True,
            ),
        ),
    ]

    if library_available("xgboost"):
        from xgboost import XGBClassifier

        def build_xgb() -> Any:
            if task_kind == "binary":
                return XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=350,
                    max_depth=5,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    tree_method="hist",
                    random_state=random_state,
                    n_jobs=-1,
                )
            return XGBClassifier(
                objective="multi:softprob",
                num_class=4,
                eval_metric="mlogloss",
                n_estimators=350,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            )

        models.append(CandidateModel(name="xgboost", encoding="ordinal", estimator_factory=build_xgb))

    if library_available("lightgbm"):
        from lightgbm import LGBMClassifier

        def build_lgbm() -> Any:
            return LGBMClassifier(
                objective="binary" if task_kind == "binary" else "multiclass",
                class_weight="balanced" if task_kind == "binary" else None,
                n_estimators=350,
                num_leaves=63,
                learning_rate=0.08,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            )

        models.append(CandidateModel(name="lightgbm", encoding="ordinal", estimator_factory=build_lgbm))

    return models


def _fit_candidate(
    candidate: CandidateModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    *,
    use_smote: bool,
    random_state: int,
) -> Any:
    preprocessor = build_model_preprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        encoding=candidate.encoding,
    )
    estimator = candidate.estimator_factory()

    if use_smote and candidate.supports_smote and candidate.name != "baseline_most_frequent":
        smote = _maybe_make_smote(random_state=random_state)
        if smote is not None:
            from imblearn.pipeline import Pipeline as ImbPipeline

            smote_steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
            if candidate.name == "logistic_regression":
                smote_steps.append(("scale", StandardScaler()))
            smote_steps.extend(
                [
                    ("smote", smote),
                    ("model", estimator),
                ]
            )
            pipeline = ImbPipeline(steps=smote_steps)
            pipeline.fit(X_train, y_train)
            return pipeline

    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if candidate.name == "logistic_regression":
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    pipeline = Pipeline(steps=steps)
    pipeline.fit(X_train, y_train)
    return pipeline


def _predict_with_scores(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    predictions = model.predict(X)
    probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return np.asarray(predictions).reshape(-1), probabilities


def _average_precision_lift(metrics: dict[str, float]) -> float:
    observed_positive_rate = float(metrics.get("observed_positive_rate", 0.0))
    if observed_positive_rate <= 0.0:
        return 0.0
    return float(metrics.get("average_precision", 0.0)) / observed_positive_rate


def _binary_threshold_priority(metrics: dict[str, float]) -> tuple[float, ...]:
    return (
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("recall_positive", float("-inf"))),
        float(metrics.get("f1_positive", float("-inf"))),
        float(metrics.get("roc_auc", float("-inf"))),
        float(metrics.get("average_precision", float("-inf"))),
        -abs(float(metrics.get("predicted_positive_rate", 0.0)) - float(metrics.get("observed_positive_rate", 0.0))),
    )


def _choose_binary_threshold(y_true: pd.Series, positive_probability: np.ndarray) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, positive_probability)
    observed_positive_rate = float(pd.Series(y_true).mean()) if len(y_true) else 0.0

    candidate_thresholds = np.unique(
        np.concatenate(
            [
                np.array([0.5, observed_positive_rate]),
                thresholds,
                np.array(
                    [
                        float(np.nanmedian(positive_probability)),
                        float(np.nanmean(positive_probability)),
                        float(np.nextafter(np.nanmin(positive_probability), -np.inf)),
                        float(np.nextafter(np.nanmax(positive_probability), np.inf)),
                    ]
                ),
            ]
        )
    )
    candidate_thresholds = candidate_thresholds[np.isfinite(candidate_thresholds)]

    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None
    for threshold in candidate_thresholds:
        y_pred = pd.Series((positive_probability >= threshold).astype(int), index=y_true.index)
        metrics = compute_classification_metrics(y_true, y_pred, positive_probability)
        if best_metrics is None or _binary_threshold_priority(metrics) > _binary_threshold_priority(best_metrics):
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics or {}


def _binary_guardrail(metrics: dict[str, float], baseline_metrics: dict[str, float]) -> dict[str, Any]:
    failures: list[str] = []
    if float(metrics.get("predicted_positive_rate", 0.0)) <= 0.0:
        failures.append("predicted_positive_rate_is_zero")
    if float(metrics.get("f1_positive", 0.0)) <= 0.0:
        failures.append("f1_positive_is_zero")
    if float(metrics.get("recall_positive", 0.0)) < 0.08:
        failures.append("recall_positive_below_minimum")
    if float(metrics.get("balanced_accuracy", 0.0)) < max(0.51, float(baseline_metrics.get("balanced_accuracy", 0.0)) + 0.01):
        failures.append("balanced_accuracy_below_minimum")
    if float(metrics.get("roc_auc", 0.0)) < 0.51:
        failures.append("roc_auc_below_minimum")
    if _average_precision_lift(metrics) < 1.01:
        failures.append("average_precision_not_above_base_rate")
    return {
        "eligible": not failures,
        "failures": failures,
        "average_precision_lift": float(_average_precision_lift(metrics)),
    }


def _multiclass_guardrail(metrics: dict[str, float], baseline_metrics: dict[str, float]) -> dict[str, Any]:
    failures: list[str] = []
    if float(metrics.get("balanced_accuracy", 0.0)) < max(0.28, float(baseline_metrics.get("balanced_accuracy", 0.0)) + 0.02):
        failures.append("balanced_accuracy_below_minimum")
    if float(metrics.get("f1_macro", 0.0)) < max(0.28, float(baseline_metrics.get("f1_macro", 0.0)) + 0.03):
        failures.append("macro_f1_below_minimum")
    if float(metrics.get("roc_auc_ovr", 0.0)) < 0.52:
        failures.append("roc_auc_ovr_below_minimum")
    return {
        "eligible": not failures,
        "failures": failures,
    }


def _binary_selection_key(metrics: dict[str, float]) -> tuple[float, ...]:
    return (
        float(metrics.get("roc_auc", float("-inf"))),
        float(metrics.get("average_precision", float("-inf"))),
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("recall_positive", float("-inf"))),
        float(metrics.get("f1_positive", float("-inf"))),
        float(metrics.get("f1_macro", float("-inf"))),
    )


def _multiclass_selection_key(metrics: dict[str, float]) -> tuple[float, ...]:
    return (
        float(metrics.get("roc_auc_ovr", float("-inf"))),
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("f1_macro", float("-inf"))),
        float(metrics.get("f1_weighted", float("-inf"))),
    )


def _target_selection_key(target_option: TargetOption, metrics: dict[str, float]) -> tuple[float, ...]:
    if target_option.task_kind == "binary":
        return (
            target_option.clarity_score,
            float(metrics.get("roc_auc", float("-inf"))),
            _average_precision_lift(metrics),
            float(metrics.get("recall_positive", float("-inf"))),
            float(metrics.get("f1_positive", float("-inf"))),
            float(metrics.get("balanced_accuracy", float("-inf"))),
        )
    return (
        target_option.clarity_score,
        float(metrics.get("roc_auc_ovr", float("-inf"))),
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("f1_macro", float("-inf"))),
    )


def _scout_targets(
    X: pd.DataFrame,
    targets: list[TargetOption],
    *,
    random_state: int,
) -> tuple[TargetOption, dict[str, Any]]:
    scout_results: list[dict[str, Any]] = []
    best_target = targets[0]
    best_score: tuple[float, ...] | None = None

    for target in targets:
        y = target.y.loc[X.index]
        try:
            X_train, X_valid, y_train, y_valid = train_test_split(
                X,
                y,
                test_size=0.25,
                random_state=random_state,
                stratify=y,
            )
        except ValueError:
            scout_results.append({"target_name": target.name, "status": "skipped", "reason": "stratified split failed"})
            continue

        categorical_columns, numeric_columns = infer_feature_types(X_train)
        candidate = CandidateModel(
            name="logistic_regression",
            encoding="onehot",
            estimator_factory=lambda: LogisticRegression(
                max_iter=6000,
                solver="saga",
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        )
        model = _fit_candidate(
            candidate,
            X_train,
            y_train,
            categorical_columns,
            numeric_columns,
            use_smote=False,
            random_state=random_state,
        )
        valid_pred, valid_proba = _predict_with_scores(model, X_valid)
        if target.task_kind == "binary" and valid_proba is not None:
            threshold, _ = _choose_binary_threshold(y_valid, valid_proba[:, 1])
            valid_pred = (valid_proba[:, 1] >= threshold).astype(int)
        metrics = compute_classification_metrics(y_valid, pd.Series(valid_pred, index=y_valid.index), valid_proba)
        scout_results.append(
            {
                "target_name": target.name,
                "task_kind": target.task_kind,
                "source_column": target.source_column,
                "metrics": metrics,
                "class_distribution": y.value_counts().to_dict(),
                "clarity_score": target.clarity_score,
            }
        )
        score = _target_selection_key(target, metrics)
        if best_score is None or score > best_score:
            best_target = target
            best_score = score

    report = {
        "selection_mode": "auto_target_scout",
        "selected_target": best_target.name,
        "candidates": scout_results,
    }
    return best_target, report


def _plot_target_distribution(y: pd.Series, output_path: Path) -> str:
    counts = y.value_counts()
    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar", color="#1f77b4")
    plt.title("Target Distribution")
    plt.ylabel("Rows")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_missing_values(X: pd.DataFrame, output_path: Path) -> str:
    missing = X.isna().mean().sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 6))
    missing.plot(kind="bar", color="#ff7f0e")
    plt.title("Top Missing Value Rates")
    plt.ylabel("Missing Rate")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_numeric_distributions(X: pd.DataFrame, output_path: Path) -> str:
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()[:4]
    if not numeric_columns:
        return ""
    fig, axes = plt.subplots(len(numeric_columns), 1, figsize=(9, 3.2 * len(numeric_columns)))
    if len(numeric_columns) == 1:
        axes = [axes]
    for axis, column in zip(axes, numeric_columns):
        axis.hist(pd.to_numeric(X[column], errors="coerce").dropna(), bins=30, color="#2ca02c", alpha=0.85)
        axis.set_title(f"{column} distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_correlation_heatmap(X: pd.DataFrame, output_path: Path) -> str:
    numeric = X.select_dtypes(include=["number"]).copy()
    if numeric.shape[1] < 2:
        return ""
    selected = numeric.iloc[:, : min(15, numeric.shape[1])]
    corr = selected.corr().fillna(0.0)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Numeric Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_feature_importance(importance_df: pd.DataFrame, output_path: Path) -> str:
    if importance_df.empty:
        return ""
    value_column = "importance" if "importance" in importance_df.columns else "importance_mean"
    ranked = importance_df.sort_values(value_column, ascending=True).tail(20)
    plt.figure(figsize=(10, 7))
    plt.barh(ranked["feature"], ranked[value_column], color="#9467bd")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_binary_curves(y_true: pd.Series, probabilities: np.ndarray, prefix: str) -> dict[str, str]:
    paths: dict[str, str] = {}
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    roc_path = FIGURES_DIR / f"{prefix}_roc_curve.png"
    plt.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close()
    paths["roc_curve"] = str(roc_path)

    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    pr_path = FIGURES_DIR / f"{prefix}_precision_recall_curve.png"
    plt.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close()
    paths["precision_recall_curve"] = str(pr_path)
    return paths


def _plot_cluster_summary(labels: np.ndarray, output_path: Path) -> str:
    counts = pd.Series(labels).value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar", color="#17becf")
    plt.title("Cluster Segment Summary")
    plt.ylabel("Rows")
    plt.xlabel("Cluster")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_cluster_projection(features: np.ndarray, labels: np.ndarray, output_path: Path) -> str:
    if features.shape[1] < 2:
        return ""
    sample_size = min(len(features), 2500)
    sample_idx = np.linspace(0, len(features) - 1, sample_size, dtype=int)
    sampled = features[sample_idx]
    sampled_labels = labels[sample_idx]
    projected = PCA(n_components=2, random_state=42).fit_transform(sampled)
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(projected[:, 0], projected[:, 1], c=sampled_labels, cmap="tab10", s=12, alpha=0.8)
    plt.colorbar(scatter, label="Cluster")
    plt.title("Cluster Visualization Summary")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _plot_anomaly_summary(flags: np.ndarray, output_path: Path) -> str:
    counts = pd.Series(np.where(flags == 1, "normal", "anomaly")).value_counts()
    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar", color=["#2ca02c", "#d62728"])
    plt.title("Anomaly Summary")
    plt.ylabel("Rows")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def _adverse_probability(probability_matrix: np.ndarray | None, classes: list[str], adverse_labels: list[str]) -> np.ndarray | None:
    if probability_matrix is None:
        return None
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    indices = [class_to_index[label] for label in adverse_labels if label in class_to_index]
    if not indices:
        return np.max(probability_matrix, axis=1)
    return probability_matrix[:, indices].sum(axis=1)


def _extract_supervised_preprocessor(model: Any) -> Any:
    return model.named_steps["preprocessor"]


def _run_candidate_comparison(
    *,
    candidates: list[CandidateModel],
    selected_target: TargetOption,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    random_state: int,
    use_smote: bool,
) -> tuple[dict[str, Any], str, dict[str, float] | None, str, dict[str, float] | None]:
    comparison_results: dict[str, Any] = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    baseline_validation_metrics: dict[str, float] = {}
    best_eligible_name = ""
    best_eligible_metrics: dict[str, float] | None = None
    best_diagnostic_name = ""
    best_diagnostic_metrics: dict[str, float] | None = None

    for candidate in candidates:
        fold_metrics: list[dict[str, float]] = []
        for train_idx, valid_idx in cv.split(X_tune, y_tune):
            X_cv_train = X_tune.iloc[train_idx].copy()
            X_cv_valid = X_tune.iloc[valid_idx].copy()
            y_cv_train = y_tune.iloc[train_idx].copy()
            y_cv_valid = y_tune.iloc[valid_idx].copy()
            model = _fit_candidate(
                candidate,
                X_cv_train,
                y_cv_train,
                categorical_columns,
                numeric_columns,
                use_smote=use_smote and selected_target.task_kind == "binary",
                random_state=random_state,
            )
            cv_pred, cv_proba = _predict_with_scores(model, X_cv_valid)
            if selected_target.task_kind == "binary" and cv_proba is not None:
                threshold, _ = _choose_binary_threshold(y_cv_valid, cv_proba[:, 1])
                cv_pred = (cv_proba[:, 1] >= threshold).astype(int)
            fold_metrics.append(compute_classification_metrics(y_cv_valid, pd.Series(cv_pred, index=y_cv_valid.index), cv_proba))

        cv_metrics: dict[str, float] = {}
        for key in fold_metrics[0]:
            values = [metric[key] for metric in fold_metrics if key in metric]
            cv_metrics[key] = float(np.mean(values))
            cv_metrics[f"{key}_std"] = float(np.std(values))

        model = _fit_candidate(
            candidate,
            X_train,
            y_train,
            categorical_columns,
            numeric_columns,
            use_smote=use_smote and selected_target.task_kind == "binary",
            random_state=random_state,
        )
        train_pred, train_proba = _predict_with_scores(model, X_train)
        valid_pred, valid_proba = _predict_with_scores(model, X_valid)
        threshold = 0.5
        if selected_target.task_kind == "binary" and valid_proba is not None:
            threshold, tuned_metrics = _choose_binary_threshold(y_valid, valid_proba[:, 1])
            valid_pred = (valid_proba[:, 1] >= threshold).astype(int)
            train_pred = (train_proba[:, 1] >= threshold).astype(int)
        else:
            tuned_metrics = {}
        train_metrics = compute_classification_metrics(y_train, pd.Series(train_pred, index=y_train.index), train_proba)
        validation_metrics = compute_classification_metrics(y_valid, pd.Series(valid_pred, index=y_valid.index), valid_proba)
        validation_metrics["decision_threshold"] = float(threshold)
        if selected_target.task_kind == "binary":
            validation_metrics["average_precision_lift"] = float(_average_precision_lift(validation_metrics))
            train_metrics["average_precision_lift"] = float(_average_precision_lift(train_metrics))
        if tuned_metrics:
            validation_metrics.update(
                {
                    key: value
                    for key, value in tuned_metrics.items()
                    if key in {"precision_positive", "recall_positive", "f1_positive", "predicted_positive_rate", "observed_positive_rate"}
                }
            )

        comparison_results[candidate.name] = {
            "status": "evaluated",
            "encoding": candidate.encoding,
            "cv_metrics": cv_metrics,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "decision_threshold": float(threshold),
        }

        if candidate.name == "baseline_most_frequent":
            baseline_validation_metrics = validation_metrics

        if selected_target.task_kind == "binary":
            guardrail = _binary_guardrail(validation_metrics, baseline_validation_metrics or validation_metrics)
            selection_key = _binary_selection_key(validation_metrics)
        else:
            guardrail = _multiclass_guardrail(validation_metrics, baseline_validation_metrics or validation_metrics)
            selection_key = _multiclass_selection_key(validation_metrics)
        comparison_results[candidate.name]["selection_guardrails"] = guardrail

        if candidate.name != "baseline_most_frequent" and (
            best_diagnostic_metrics is None
            or selection_key
            > (_binary_selection_key(best_diagnostic_metrics) if selected_target.task_kind == "binary" else _multiclass_selection_key(best_diagnostic_metrics))
        ):
            best_diagnostic_name = candidate.name
            best_diagnostic_metrics = validation_metrics

        if guardrail["eligible"] and (
            best_eligible_metrics is None
            or selection_key
            > (_binary_selection_key(best_eligible_metrics) if selected_target.task_kind == "binary" else _multiclass_selection_key(best_eligible_metrics))
        ):
            best_eligible_name = candidate.name
            best_eligible_metrics = validation_metrics

    return (
        comparison_results,
        best_eligible_name,
        best_eligible_metrics,
        best_diagnostic_name,
        best_diagnostic_metrics,
    )


def _select_pruned_features(
    *,
    selected_target: TargetOption,
    candidates: list[CandidateModel],
    selected_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    random_state: int,
    use_smote: bool,
) -> tuple[list[str], pd.DataFrame]:
    selected_candidate = next(candidate for candidate in candidates if candidate.name == selected_model_name)
    seed_model = _fit_candidate(
        selected_candidate,
        X_train,
        y_train,
        categorical_columns,
        numeric_columns,
        use_smote=use_smote and selected_target.task_kind == "binary",
        random_state=random_state,
    )
    importance_df = build_feature_importance_frame(
        seed_model,
        X_valid,
        y_valid,
        labels=selected_target.classes,
        max_features=min(40, max(20, len(X_valid.columns))),
    )
    ranked_importance = importance_df.copy()
    ranked_importance["importance_mean"] = ranked_importance["importance_mean"].fillna(0.0)
    ranked_importance = ranked_importance.sort_values(["importance_mean", "importance_std"], ascending=[False, True])
    ranked_features = ranked_importance["feature"].astype(str).tolist()
    positive_signal_features = ranked_importance.loc[
        ranked_importance["importance_mean"] > 0,
        "feature",
    ].astype(str).tolist()
    protected = [feature for feature in X_train.columns if feature in PROTECTED_FEATURES]
    selected_features = list(dict.fromkeys(protected + positive_signal_features[:20]))
    if len(selected_features) < min(12, len(X_train.columns)):
        selected_features = list(dict.fromkeys(selected_features + ranked_features[:18]))
    if len(selected_features) < min(12, len(X_train.columns)):
        remaining = [feature for feature in X_train.columns if feature not in selected_features]
        selected_features.extend(remaining[: max(0, 12 - len(selected_features))])
    selected_features = [feature for feature in selected_features if feature in X_train.columns]
    pruning_df = importance_df.copy()
    pruning_df["selected_for_retrain"] = pruning_df["feature"].isin(selected_features)
    return selected_features, pruning_df


def train_analytics_model(
    random_state: int = 42,
    target_strategy: str = "auto",
    max_training_rows: int | None = None,
    tuning_rows: int = 16000,
    use_smote: bool = False,
) -> dict[str, Any]:
    ensure_directories()

    raw_df = load_raw_data().drop_duplicates()
    base_frame = build_batch_base_feature_frame(raw_df)
    base_semantics = describe_base_feature_semantics(base_frame)
    X_all = build_batch_model_input_frame(raw_df)
    X_all, pruning_report = _low_value_column_report(X_all)

    if max_training_rows and len(X_all) > max_training_rows:
        X_all = X_all.iloc[:max_training_rows].copy()
        raw_df = raw_df.loc[X_all.index].copy()

    target_options = _build_target_options(raw_df)
    if not target_options:
        raise RuntimeError("No supported supervised target could be derived from the dataset.")

    if target_strategy != "auto":
        matching = [option for option in target_options if option.name == target_strategy]
        if not matching:
            raise RuntimeError(f"Unknown target strategy `{target_strategy}`.")
        selected_target = matching[0]
        target_report = {
            "selection_mode": "manual",
            "selected_target": selected_target.name,
            "candidates": [],
        }
    else:
        selected_target, target_report = _scout_targets(X_all, target_options, random_state=random_state)

    y_all = selected_target.y.loc[X_all.index].copy()
    batch_schema_metadata = get_batch_schema_metadata()

    debug_df = X_all.copy()
    debug_target_name = "analytics_target"
    debug_df[debug_target_name] = y_all.values
    debug_df.to_csv(DATA_PROCESSED / "debug_training_data.csv", index=False)

    X_train_valid, X_test, y_train_valid, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=random_state,
        stratify=y_all,
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_valid,
        y_train_valid,
        test_size=0.2,
        random_state=random_state,
        stratify=y_train_valid,
    )

    categorical_columns, numeric_columns = infer_feature_types(X_train)
    X_tune = X_train.copy()
    y_tune = y_train.copy()
    if tuning_rows and len(X_tune) > tuning_rows:
        X_tune, _, y_tune, _ = train_test_split(
            X_tune,
            y_tune,
            train_size=tuning_rows / len(X_tune),
            random_state=random_state,
            stratify=y_tune,
        )

    candidates = _candidate_models(random_state, selected_target.task_kind)
    initial_comparison_results, initial_best_eligible_name, _, initial_best_diagnostic_name, _ = _run_candidate_comparison(
        candidates=candidates,
        selected_target=selected_target,
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_tune=X_tune,
        y_tune=y_tune,
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        random_state=random_state,
        use_smote=use_smote,
    )
    initial_selected_model_name = initial_best_eligible_name or initial_best_diagnostic_name
    selected_feature_columns, feature_pruning_detail = _select_pruned_features(
        selected_target=selected_target,
        candidates=candidates,
        selected_model_name=initial_selected_model_name,
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        random_state=random_state,
        use_smote=use_smote,
    )

    X_train = X_train[selected_feature_columns].copy()
    X_valid = X_valid[selected_feature_columns].copy()
    X_test = X_test[selected_feature_columns].copy()
    X_train_valid = X_train_valid[selected_feature_columns].copy()
    X_tune = X_tune[selected_feature_columns].copy()
    categorical_columns, numeric_columns = infer_feature_types(X_train)

    comparison_results, best_eligible_name, best_eligible_metrics, best_diagnostic_name, best_diagnostic_metrics = _run_candidate_comparison(
        candidates=candidates,
        selected_target=selected_target,
        X_train=X_train,
        y_train=y_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_tune=X_tune,
        y_tune=y_tune,
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        random_state=random_state,
        use_smote=use_smote,
    )

    selected_model_name = best_eligible_name or best_diagnostic_name
    selected_threshold = comparison_results[selected_model_name]["decision_threshold"]
    training_status = "ready_for_internal_use" if best_eligible_name else "diagnostic_only"

    final_candidate = next(candidate for candidate in candidates if candidate.name == selected_model_name)
    final_model = _fit_candidate(
        final_candidate,
        X_train_valid,
        y_train_valid,
        categorical_columns,
        numeric_columns,
        use_smote=use_smote and selected_target.task_kind == "binary",
        random_state=random_state,
    )

    train_valid_pred, train_valid_proba = _predict_with_scores(final_model, X_train_valid)
    test_pred, test_proba = _predict_with_scores(final_model, X_test)
    if selected_target.task_kind == "binary" and test_proba is not None:
        train_valid_pred = (train_valid_proba[:, 1] >= selected_threshold).astype(int)
        test_pred = (test_proba[:, 1] >= selected_threshold).astype(int)

    train_valid_metrics = compute_classification_metrics(
        y_train_valid,
        pd.Series(train_valid_pred, index=y_train_valid.index),
        train_valid_proba,
    )
    test_metrics = compute_classification_metrics(
        y_test,
        pd.Series(test_pred, index=y_test.index),
        test_proba,
    )
    train_valid_metrics["decision_threshold"] = float(selected_threshold)
    test_metrics["decision_threshold"] = float(selected_threshold)
    if selected_target.task_kind == "binary":
        train_valid_metrics["average_precision_lift"] = float(_average_precision_lift(train_valid_metrics))
        test_metrics["average_precision_lift"] = float(_average_precision_lift(test_metrics))

    if selected_target.task_kind == "multiclass":
        label_encoder = None
        class_labels = selected_target.classes
        y_test_labels = y_test.astype(str)
        test_pred_labels = pd.Series(test_pred, index=y_test.index).astype(str)
        risk_score = _adverse_probability(test_proba, class_labels, selected_target.adverse_labels)
        if risk_score is None:
            risk_score = np.ones(len(X_test), dtype=float)
    else:
        label_encoder = None
        class_labels = selected_target.classes
        y_test_labels = y_test.map({0: "not_claimed", 1: "claimed"})
        test_pred_labels = pd.Series(test_pred, index=y_test.index).map({0: "not_claimed", 1: "claimed"})
        risk_score = test_proba[:, 1] if test_proba is not None else np.asarray(test_pred).astype(float)

    preprocessor = _extract_supervised_preprocessor(final_model)
    unsup_preprocessor = build_model_preprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        encoding="ordinal",
    )
    unsup_train = np.asarray(unsup_preprocessor.fit_transform(X_train_valid, y_train_valid), dtype=float)
    unsup_test = np.asarray(unsup_preprocessor.transform(X_test), dtype=float)
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(unsup_train)
    scaled_test = scaler.transform(unsup_test)

    cluster_count = 4 if len(X_train_valid) >= 1000 else 3
    cluster_model = KMeans(n_clusters=cluster_count, n_init=15, random_state=random_state)
    cluster_model.fit(scaled_train)
    train_clusters = cluster_model.predict(scaled_train)
    test_clusters = cluster_model.predict(scaled_test)

    anomaly_model = IsolationForest(
        n_estimators=250,
        contamination=0.03,
        random_state=random_state,
    )
    anomaly_model.fit(scaled_train)
    test_anomaly_flag = anomaly_model.predict(scaled_test)
    test_anomaly_score = anomaly_model.decision_function(scaled_test)

    tracking_df = raw_df.loc[X_test.index].copy()
    tracking_columns = [column for column in ["riskLevel", "status"] if column in tracking_df.columns]
    tracking_df = tracking_df[tracking_columns].copy() if tracking_columns else pd.DataFrame(index=X_test.index)
    failure_cases_df = build_failure_cases(
        tracking_df=tracking_df,
        y_true=y_test_labels,
        y_pred=test_pred_labels,
        y_score=test_proba,
        max_rows=75,
    )
    failure_cases_path = REPORTS_DIR / "top_failure_cases_risk.csv"
    failure_cases_df.to_csv(failure_cases_path, index=False)

    feature_importance_source = X_test if len(X_test) <= 3000 else X_test.sample(n=3000, random_state=random_state)
    feature_importance_target = y_test.loc[feature_importance_source.index]
    importance_df = build_feature_importance_frame(
        final_model,
        feature_importance_source,
        feature_importance_target,
        labels=class_labels,
        max_features=25,
    )
    importance_path = REPORTS_DIR / "feature_importance_risk.csv"
    importance_df.to_csv(importance_path, index=False)
    feature_pruning_detail_path = REPORTS_DIR / "risk_feature_pruning_detail.csv"
    feature_pruning_detail.to_csv(feature_pruning_detail_path, index=False)
    low_value_feature_report_path = REPORTS_DIR / "low_value_features_risk.csv"
    pd.DataFrame(
        [
            {"column": column, "issue": "all_missing"}
            for column in pruning_report.get("all_missing_columns", [])
        ]
        + [
            {"column": column, "issue": "constant"}
            for column in pruning_report.get("constant_columns", [])
        ]
        + [
            {"column": column, "issue": "quasi_constant"}
            for column in pruning_report.get("quasi_constant_columns", [])
        ]
        + [
            {"column": column, "issue": "duplicate"}
            for column in pruning_report.get("duplicate_columns", [])
        ]
    ).to_csv(low_value_feature_report_path, index=False)

    figures = {
        "target_distribution": _plot_target_distribution(y_all, FIGURES_DIR / "analytics_target_distribution.png"),
        "missing_values": _plot_missing_values(X_all, FIGURES_DIR / "analytics_missing_values.png"),
        "numeric_distributions": _plot_numeric_distributions(X_all, FIGURES_DIR / "analytics_numeric_distributions.png"),
        "correlation_heatmap": _plot_correlation_heatmap(X_all, FIGURES_DIR / "analytics_correlation_heatmap.png"),
        "feature_importance": _plot_feature_importance(importance_df, FIGURES_DIR / "analytics_feature_importance.png"),
        "cluster_summary": _plot_cluster_summary(test_clusters, FIGURES_DIR / "analytics_cluster_summary.png"),
        "cluster_projection": _plot_cluster_projection(scaled_test, test_clusters, FIGURES_DIR / "analytics_cluster_projection.png"),
        "anomaly_summary": _plot_anomaly_summary(test_anomaly_flag, FIGURES_DIR / "analytics_anomaly_summary.png"),
    }
    confusion_path = plot_confusion_matrix(
        confusion_values=confusion_matrix(y_test_labels, test_pred_labels, labels=class_labels).tolist(),
        classes=class_labels,
        output_path=FIGURES_DIR / "risk_confusion_matrix.png",
    )
    figures["confusion_matrix"] = confusion_path
    if selected_target.task_kind == "binary":
        figures.update(_plot_binary_curves(y_test, risk_score, "analytics"))

    target_selection_report = {
        "target_strategy_requested": target_strategy,
        "selected_target": {
            "name": selected_target.name,
            "task_kind": selected_target.task_kind,
            "source_column": selected_target.source_column,
            "classes": selected_target.classes,
            "positive_label": selected_target.positive_label,
            "adverse_labels": selected_target.adverse_labels,
            "description": selected_target.description,
            "class_distribution": y_all.value_counts().to_dict(),
        },
        "scout": target_report,
    }
    save_json(target_selection_report, REPORTS_DIR / "risk_target_diagnostics.json")
    save_json(comparison_results, REPORTS_DIR / "model_comparison_risk.json")

    deployment_recommendation = {
        "status": "manual_review_only" if training_status == "ready_for_internal_use" else "do_not_deploy",
        "recommended_use": "internal_decision_support",
        "best_current_model": selected_model_name,
        "reasons": (
            ["At least one model cleared the internal selection guardrails."]
            if training_status == "ready_for_internal_use"
            else [
                "No model cleared the acceptance guardrails for a production-grade supervised classifier.",
                "The selected model is retained only for analytics and internal score support.",
            ]
        ),
        "next_actions": [
            "Treat the probability output as an internal score, not guaranteed future-risk truth.",
            "Use clustering and anomaly results as supporting context for reviewers.",
            "Collect stronger behavioral repayment and event-history data for future model upgrades.",
        ],
    }
    save_json(deployment_recommendation, REPORTS_DIR / "deployment_recommendation_risk.json")

    feature_metadata = {
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "all_columns": selected_feature_columns,
        "candidate_columns": X_all.columns.tolist(),
        "best_model": selected_model_name,
        "model_type": "loan_analytics_classifier",
        "training_status": training_status,
        "selected_target": target_selection_report["selected_target"],
        "selection_metric": "balanced_accuracy_macro_f1_roc_auc_recall_with_guardrails",
        "batch_schema_fields": batch_schema_metadata["schema_fields"],
        "batch_required_columns": batch_schema_metadata["required_columns"],
        "batch_model_input_columns": batch_schema_metadata["model_input_columns"],
        "batch_reference_columns": batch_schema_metadata["reference_columns"],
        "feature_pruning": {
            **pruning_report,
            "selection_stage": "model_importance_retrain",
            "selected_feature_columns": selected_feature_columns,
            "initial_selected_model": initial_selected_model_name,
            "initial_model_comparison": initial_comparison_results,
        },
        "preprocessing_summary": getattr(preprocessor.named_steps.get("feature_frame"), "get_report", lambda: {})(),
        "base_feature_semantics": base_semantics,
        "visualizations": figures,
        "runtime_versions": get_runtime_versions(),
    }
    save_json(feature_metadata, MODELS_DIR / "risk_feature_columns.json")

    schema_metadata = {
        "task_name": "loan_analytics_prediction",
        "target_name": selected_target.name,
        "model_type": "loan_analytics_classifier",
        "task_kind": selected_target.task_kind,
        "best_model": selected_model_name,
        "training_status": training_status,
        "classes": class_labels,
        "positive_label": selected_target.positive_label,
        "adverse_labels": selected_target.adverse_labels,
        "required_columns": batch_schema_metadata["required_columns"],
        "batch_schema_fields": batch_schema_metadata["schema_fields"],
        "batch_model_input_columns": batch_schema_metadata["model_input_columns"],
        "batch_reference_columns": batch_schema_metadata["reference_columns"],
        "feature_columns": selected_feature_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "preprocessing_artifact": "risk_preprocessing_pipeline.joblib",
        "runtime_versions": get_runtime_versions(),
    }
    save_json(schema_metadata, MODELS_DIR / "risk_schema.json")

    model_bundle = {
        "model_type": "loan_analytics_classifier",
        "training_status": training_status,
        "target_name": selected_target.name,
        "task_kind": selected_target.task_kind,
        "classes": class_labels,
        "positive_label": selected_target.positive_label,
        "adverse_labels": selected_target.adverse_labels,
        "decision_threshold": float(selected_threshold),
        "model": final_model,
        "cluster_model": cluster_model,
        "cluster_scaler": scaler,
        "anomaly_model": anomaly_model,
        "unsupervised_preprocessor": unsup_preprocessor,
    }
    joblib.dump(model_bundle, MODELS_DIR / "loan_risk_model.joblib")
    joblib.dump(preprocessor, MODELS_DIR / "risk_preprocessing_pipeline.joblib")

    metrics = {
        "model_type": "loan_analytics_classifier",
        "training_status": training_status,
        "target_name": selected_target.name,
        "target_description": selected_target.description,
        "best_model": selected_model_name,
        "task_kind": selected_target.task_kind,
        "accuracy": test_metrics.get("accuracy", np.nan),
        "balanced_accuracy": test_metrics.get("balanced_accuracy", np.nan),
        "f1_weighted": test_metrics.get("f1_weighted", np.nan),
        "f1_macro": test_metrics.get("f1_macro", np.nan),
        "roc_auc": test_metrics.get("roc_auc", test_metrics.get("roc_auc_ovr", np.nan)),
        "average_precision": test_metrics.get("average_precision", np.nan),
        "average_precision_lift": test_metrics.get("average_precision_lift", np.nan),
        "validation_metrics": comparison_results[selected_model_name]["validation_metrics"],
        "train_metrics": train_valid_metrics,
        "test_metrics": test_metrics,
        "decision_threshold": float(selected_threshold),
        "class_distribution": y_all.value_counts().to_dict(),
        "classes": class_labels,
        "selected_target": target_selection_report["selected_target"],
        "target_scout": target_report,
        "selected_feature_columns": selected_feature_columns,
        "model_comparison": comparison_results,
        "classification_report": classification_report_dict(y_test_labels, test_pred_labels, class_labels),
        "per_class_metrics": summarize_per_class_metrics(y_test_labels, test_pred_labels, class_labels),
        "confusion_matrix": confusion_matrix(y_test_labels, test_pred_labels, labels=class_labels).tolist(),
        "feature_pruning": {
            **pruning_report,
            "selection_stage": "model_importance_retrain",
            "selected_feature_columns": selected_feature_columns,
            "feature_pruning_detail_report": str((REPORTS_DIR / "risk_feature_pruning_detail.csv").name),
            "low_value_feature_report": str(low_value_feature_report_path.name),
            "initial_selected_model": initial_selected_model_name,
        },
        "feature_importance_report": str(importance_path.name),
        "top_failure_cases_report": str(failure_cases_path.name),
        "cluster_summary": {
            "n_clusters": cluster_count,
            "cluster_counts_test": pd.Series(test_clusters).value_counts().sort_index().to_dict(),
        },
        "anomaly_summary": {
            "anomaly_rate_test": float((test_anomaly_flag == -1).mean()),
            "threshold_rule": "IsolationForest predict == -1",
        },
        "visualizations": figures,
        "deployment_recommendation": deployment_recommendation,
        "runtime_versions": get_runtime_versions(),
        "data_split": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_valid)),
            "test_rows": int(len(X_test)),
            "cv_tuning_rows": int(len(X_tune)),
            "split_strategy": "stratified_train_validation_test",
        },
        "smote": {
            "requested": bool(use_smote),
            "available": bool(library_available("imblearn")),
            "applied_to_selected_model": bool(use_smote and library_available("imblearn") and selected_target.task_kind == "binary" and final_candidate.supports_smote),
        },
    }
    save_json(metrics, REPORTS_DIR / "risk_metrics.json")

    update_artifact_manifest(
        "risk",
        {
            "model_type": metrics["model_type"],
            "best_model": selected_model_name,
            "training_status": training_status,
            "files": [
                "loan_risk_model.joblib",
                "risk_preprocessing_pipeline.joblib",
                "risk_feature_columns.json",
                "risk_schema.json",
            ],
        },
    )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the main loan analytics model and supporting analytics artifacts.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--target-strategy", default="auto")
    parser.add_argument("--max-training-rows", type=int, default=None)
    parser.add_argument("--tuning-rows", type=int, default=16000)
    parser.add_argument("--use-smote", action="store_true")
    args = parser.parse_args()

    metrics = train_analytics_model(
        random_state=args.random_state,
        target_strategy=args.target_strategy,
        max_training_rows=args.max_training_rows,
        tuning_rows=args.tuning_rows,
        use_smote=args.use_smote,
    )
    print("\nTraining finished.")
    print("Training status:", metrics["training_status"])
    print("Target:", metrics["target_name"])
    print("Best model:", metrics["best_model"])
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Weighted F1: {metrics['f1_weighted']:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    if pd.notna(metrics.get("roc_auc")):
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    if pd.notna(metrics.get("average_precision")):
        print(f"Average Precision: {metrics['average_precision']:.4f}")
    if metrics["training_status"] != "ready_for_internal_use":
        print("No model cleared the acceptance guardrails; artifacts were saved for diagnostics/internal decision support only.")


if __name__ == "__main__":
    main()
