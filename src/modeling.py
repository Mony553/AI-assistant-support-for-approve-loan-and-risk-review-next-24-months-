from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .preprocess import build_feature_preprocessor, build_model_preprocessor


@dataclass(slots=True)
class ModelSpec:
    name: str
    family: str
    estimator_factory: Any
    param_grid: dict[str, list[Any]]
    available: bool = True
    skip_reason: str | None = None


def library_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def metric_priority_key(metrics: dict[str, float]) -> tuple[float, ...]:
    return (
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("f1_macro", float("-inf"))),
        float(metrics.get("f1_weighted", float("-inf"))),
        -float(metrics.get("balanced_accuracy_std", 0.0)),
        -float(metrics.get("f1_macro_std", 0.0)),
        -float(metrics.get("f1_weighted_std", 0.0)),
    )


def binary_risk_priority_key(metrics: dict[str, float]) -> tuple[float, ...]:
    predicted_positive_rate = float(metrics.get("predicted_positive_rate", 0.0))
    positive_rate_gap = abs(predicted_positive_rate - float(metrics.get("observed_positive_rate", predicted_positive_rate)))

    return (
        float(metrics.get("roc_auc", float("-inf"))),
        float(metrics.get("average_precision", float("-inf"))),
        float(metrics.get("f1_positive", float("-inf"))),
        float(metrics.get("balanced_accuracy", float("-inf"))),
        float(metrics.get("f1_macro", float("-inf"))),
        -positive_rate_gap,
        -float(metrics.get("roc_auc_std", 0.0)),
        -float(metrics.get("average_precision_std", 0.0)),
    )


def build_model_specs(random_state: int) -> list[ModelSpec]:
    specs = [
        ModelSpec(
            name="baseline_most_frequent",
            family="onehot",
            estimator_factory=lambda **params: DummyClassifier(strategy="most_frequent", **params),
            param_grid={"dummy": [0]},
        ),
        ModelSpec(
            name="logistic_regression",
            family="onehot",
            estimator_factory=lambda **params: LogisticRegression(
                max_iter=4000,
                random_state=random_state,
                solver="saga",
                penalty="l2",
                **params,
            ),
            param_grid={
                "C": [0.5, 1.0, 2.0],
                "class_weight": [None, "balanced"],
            },
        ),
        ModelSpec(
            name="random_forest",
            family="onehot",
            estimator_factory=lambda **params: RandomForestClassifier(random_state=random_state, n_jobs=-1, **params),
            param_grid={
                "n_estimators": [300],
                "max_depth": [None, 16],
                "min_samples_leaf": [1, 3],
                "class_weight": [None, "balanced_subsample"],
            },
        ),
        ModelSpec(
            name="extra_trees",
            family="onehot",
            estimator_factory=lambda **params: ExtraTreesClassifier(random_state=random_state, n_jobs=-1, **params),
            param_grid={
                "n_estimators": [400],
                "max_depth": [None, 18],
                "min_samples_leaf": [1, 3],
                "class_weight": [None, "balanced_subsample"],
            },
        ),
        ModelSpec(
            name="hist_gradient_boosting",
            family="ordinal",
            estimator_factory=lambda **params: HistGradientBoostingClassifier(random_state=random_state, **params),
            param_grid={
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [31, 63],
                "min_samples_leaf": [20, 50],
                "l2_regularization": [0.0, 0.1],
            },
        ),
    ]

    if library_available("xgboost"):
        from xgboost import XGBClassifier

        specs.append(
            ModelSpec(
                name="xgboost",
                family="ordinal",
                estimator_factory=lambda task_kind="multiclass", **params: XGBClassifier(
                    random_state=random_state,
                    objective="binary:logistic" if task_kind == "binary" else "multi:softprob",
                    eval_metric="logloss" if task_kind == "binary" else "mlogloss",
                    tree_method="hist",
                    n_jobs=-1,
                    **params,
                ),
                param_grid={
                    "n_estimators": [300],
                    "max_depth": [4, 6],
                    "learning_rate": [0.05, 0.1],
                    "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8, 1.0],
                },
            )
        )
    else:
        specs.append(
            ModelSpec(
                name="xgboost",
                family="ordinal",
                estimator_factory=None,
                param_grid={},
                available=False,
                skip_reason="xgboost is not installed",
            )
        )

    if library_available("lightgbm"):
        from lightgbm import LGBMClassifier

        specs.append(
            ModelSpec(
                name="lightgbm",
                family="ordinal",
                estimator_factory=lambda task_kind="multiclass", **params: LGBMClassifier(
                    random_state=random_state,
                    objective="binary" if task_kind == "binary" else "multiclass",
                    n_jobs=-1,
                    verbosity=-1,
                    **params,
                ),
                param_grid={
                    "n_estimators": [300],
                    "num_leaves": [31, 63],
                    "learning_rate": [0.05, 0.1],
                    "class_weight": [None, "balanced"],
                },
            )
        )
    else:
        specs.append(
            ModelSpec(
                name="lightgbm",
                family="ordinal",
                estimator_factory=None,
                param_grid={},
                available=False,
                skip_reason="lightgbm is not installed",
            )
        )

    if library_available("catboost"):
        from catboost import CatBoostClassifier

        specs.append(
            ModelSpec(
                name="catboost",
                family="catboost",
                estimator_factory=lambda **params: CatBoostClassifier(
                    random_seed=random_state,
                    verbose=False,
                    allow_writing_files=False,
                    loss_function="MultiClass" if params.pop("task_kind", "multiclass") == "multiclass" else "Logloss",
                    **params,
                ),
                param_grid={
                    "iterations": [300, 500],
                    "depth": [4, 6],
                    "learning_rate": [0.05, 0.1],
                    "l2_leaf_reg": [3, 8],
                },
            )
        )
    else:
        specs.append(
            ModelSpec(
                name="catboost",
                family="catboost",
                estimator_factory=None,
                param_grid={},
                available=False,
                skip_reason="catboost is not installed",
            )
        )

    return specs


def expand_param_grid(param_grid: dict[str, list[Any]], max_configs: int) -> list[dict[str, Any]]:
    if not param_grid:
        return [{}]

    keys = list(param_grid.keys())
    values_product = list(product(*(param_grid[key] for key in keys)))
    configs = [dict(zip(keys, values)) for values in values_product]
    return configs[:max_configs]


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    y_true_series = pd.Series(y_true).reset_index(drop=True)
    y_pred_series = pd.Series(y_pred).reset_index(drop=True)
    unique_labels = pd.Index(pd.unique(pd.concat([y_true_series, y_pred_series], ignore_index=True))).dropna().tolist()

    metrics = {
        "accuracy": float(accuracy_score(y_true_series, y_pred_series)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_series, y_pred_series)),
        "f1_weighted": float(f1_score(y_true_series, y_pred_series, average="weighted")),
        "f1_macro": float(f1_score(y_true_series, y_pred_series, average="macro")),
    }

    if len(unique_labels) == 2:
        positive_label = 1 if 1 in unique_labels else unique_labels[-1]
        negative_label = unique_labels[0] if unique_labels[0] != positive_label else unique_labels[-1]

        metrics["precision_positive"] = float(
            precision_score(y_true_series, y_pred_series, pos_label=positive_label, zero_division=0)
        )
        metrics["recall_positive"] = float(
            recall_score(y_true_series, y_pred_series, pos_label=positive_label, zero_division=0)
        )
        metrics["f1_positive"] = float(
            f1_score(y_true_series, y_pred_series, pos_label=positive_label, zero_division=0)
        )
        metrics["specificity"] = float(
            recall_score(y_true_series, y_pred_series, pos_label=negative_label, zero_division=0)
        )
        metrics["predicted_positive_rate"] = float((y_pred_series == positive_label).mean())
        metrics["observed_positive_rate"] = float((y_true_series == positive_label).mean())

    if y_score is not None:
        try:
            score_array = np.asarray(y_score)
            if len(unique_labels) == 2:
                if score_array.ndim == 1:
                    positive_score = score_array.reshape(-1)
                elif score_array.shape[1] == 1:
                    positive_score = score_array.reshape(-1)
                else:
                    positive_score = score_array[:, -1]

                metrics["roc_auc"] = float(roc_auc_score(y_true_series, positive_score))
                metrics["average_precision"] = float(average_precision_score(y_true_series, positive_score))
            elif score_array.ndim == 1 or score_array.shape[1] == 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true_series, score_array))
            else:
                metrics["roc_auc_ovr"] = float(roc_auc_score(y_true_series, score_array, multi_class="ovr"))
        except ValueError:
            pass

    return metrics


def classification_report_dict(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> dict[str, Any]:
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )


def summarize_per_class_metrics(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> list[dict[str, float | str]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    summary = []
    for label, p, r, f, s in zip(labels, precision, recall, f1, support):
        summary.append(
            {
                "label": label,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
        )
    return summary


def fit_model_family(
    spec: ModelSpec,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    class_labels: list[str] | list[int],
) -> Any:
    if spec.family == "catboost":
        from catboost import CatBoostClassifier

        frame_preprocessor = build_feature_preprocessor(
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
        )
        X_train_prepared = frame_preprocessor.fit_transform(X_train, y_train)
        for column in categorical_columns:
            if column in X_train_prepared.columns:
                X_train_prepared[column] = X_train_prepared[column].astype(str)

        task_kind = "binary" if len(class_labels) == 2 else "multiclass"
        model: CatBoostClassifier = spec.estimator_factory(task_kind=task_kind, **params)
        cat_indices = [X_train_prepared.columns.get_loc(column) for column in categorical_columns if column in X_train_prepared.columns]
        model.fit(X_train_prepared, y_train, cat_features=cat_indices)
        return {
            "family": "catboost",
            "preprocessor": frame_preprocessor,
            "model": model,
            "categorical_columns": categorical_columns,
        }

    encoding = "onehot" if spec.family == "onehot" else "ordinal"
    preprocessor = build_model_preprocessor(
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        encoding=encoding,
    )
    estimator_kwargs = {key: value for key, value in params.items() if key != "dummy"}
    if spec.name in {"xgboost", "lightgbm"}:
        estimator_kwargs["task_kind"] = "binary" if len(class_labels) == 2 else "multiclass"
    estimator = spec.estimator_factory(**estimator_kwargs)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_model_family(model_obj: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(model_obj, dict) and model_obj.get("family") == "catboost":
        prepared = model_obj["preprocessor"].transform(X)
        for column in model_obj["categorical_columns"]:
            if column in prepared.columns:
                prepared[column] = prepared[column].astype(str)
        model = model_obj["model"]
        predictions = model.predict(prepared)
        predictions = np.asarray(predictions).reshape(-1)
        probabilities = model.predict_proba(prepared) if hasattr(model, "predict_proba") else None
        return predictions.astype(int), probabilities

    predictions = model_obj.predict(X)
    probabilities = model_obj.predict_proba(X) if hasattr(model_obj, "predict_proba") else None
    return np.asarray(predictions).reshape(-1), probabilities


def evaluate_candidate_with_cv(
    spec: ModelSpec,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    class_labels: list[str] | list[int],
    cv: StratifiedKFold,
) -> dict[str, float]:
    fold_metrics: list[dict[str, float]] = []

    for train_idx, valid_idx in cv.split(X, y):
        X_train = X.iloc[train_idx].copy()
        X_valid = X.iloc[valid_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_valid = y.iloc[valid_idx].copy()

        model_obj = fit_model_family(
            spec=spec,
            params=params,
            X_train=X_train,
            y_train=y_train,
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
            class_labels=class_labels,
        )
        y_pred, y_score = predict_model_family(model_obj, X_valid)
        fold_metrics.append(compute_classification_metrics(y_valid, pd.Series(y_pred, index=y_valid.index), y_score))

    summary: dict[str, float] = {}
    for key in fold_metrics[0]:
        values = [metrics[key] for metrics in fold_metrics if key in metrics]
        summary[key] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def build_feature_importance_frame(
    model_obj: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str],
    max_features: int = 20,
) -> pd.DataFrame:
    if isinstance(model_obj, dict) and model_obj.get("family") == "catboost":
        prepared = model_obj["preprocessor"].transform(X_test)
        for column in model_obj["categorical_columns"]:
            if column in prepared.columns:
                prepared[column] = prepared[column].astype(str)
        model = model_obj["model"]
        values = model.get_feature_importance()
        importance_df = pd.DataFrame({"feature": prepared.columns.tolist(), "importance": values})
        return importance_df.sort_values("importance", ascending=False).head(max_features).reset_index(drop=True)

    result = permutation_importance(
        model_obj,
        X_test,
        y_test,
        scoring="f1_macro" if len(labels) > 2 else "roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns.tolist(),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return importance_df.sort_values("importance_mean", ascending=False).head(max_features).reset_index(drop=True)


def build_failure_cases(
    tracking_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series,
    y_score: np.ndarray | None,
    max_rows: int = 50,
) -> pd.DataFrame:
    failure_df = tracking_df.copy()
    failure_df["actual_label"] = y_true.values
    failure_df["predicted_label"] = y_pred.values
    failure_df["is_error"] = failure_df["actual_label"] != failure_df["predicted_label"]

    if y_score is not None and y_score.ndim == 2:
        confidence = np.max(y_score, axis=1)
        failure_df["prediction_confidence"] = confidence
    elif y_score is not None:
        failure_df["prediction_confidence"] = y_score
    else:
        failure_df["prediction_confidence"] = np.nan

    failure_df = failure_df[failure_df["is_error"]].copy()
    failure_df = failure_df.sort_values("prediction_confidence", ascending=False)
    return failure_df.head(max_rows).reset_index(drop=True)
