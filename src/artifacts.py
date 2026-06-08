from __future__ import annotations

import json
import pickle
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.exceptions import InconsistentVersionWarning

from .claim_preprocessing import transform_claim_features
from .utils import MODELS_DIR, save_json


CORE_VERSION_MODULES = {
    "scikit-learn": "sklearn",
    "joblib": "joblib",
    "pandas": "pandas",
    "numpy": "numpy",
}

ARTIFACT_MANIFEST_NAME = "artifact_manifest.json"


@dataclass(slots=True)
class ArtifactLoadError(RuntimeError):
    code: str
    artifact_name: str
    path: Path
    detail: str

    def __str__(self) -> str:
        return f"{self.code} while loading {self.artifact_name} from {self.path.name}: {self.detail}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_runtime_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
    }
    for display_name, module_name in CORE_VERSION_MODULES.items():
        try:
            module = __import__(module_name)
            versions[display_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - defensive only
            versions[display_name] = f"unavailable ({exc})"
    return versions


def load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ArtifactLoadError("missing_file", path.name, path, "File does not exist.")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ArtifactLoadError("corrupted_artifact", path.name, path, str(exc)) from exc

    if not isinstance(data, dict):
        raise ArtifactLoadError("schema_mismatch", path.name, path, "Expected a JSON object at the top level.")
    return data


def _classify_joblib_exception(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return "missing_file"
    if isinstance(exc, (pickle.UnpicklingError, EOFError)):
        return "corrupted_artifact"

    detail = str(exc).lower()
    version_markers = [
        "has no attribute",
        "can't get attribute",
        "cannot import",
        "unsupported pickle protocol",
        "_fill_dtype",
        "_fit_dtype",
        "multi_class",
    ]
    if any(marker in detail for marker in version_markers):
        return "version_mismatch"
    return "load_failure"


def load_joblib_file(path: Path) -> Any:
    if not path.exists():
        raise ArtifactLoadError("missing_file", path.name, path, "File does not exist.")
    try:
        with warnings.catch_warnings():
            # sklearn emits InconsistentVersionWarning for cross-version pickles.
            # We treat those as compatibility warnings, not immediate hard failures,
            # and rely on the probe checks below to catch truly broken artifacts.
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            obj = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        raise ArtifactLoadError(_classify_joblib_exception(exc), path.name, path, str(exc)) from exc

    return obj


def _validate_feature_metadata(
    feature_metadata: dict[str, Any],
    path: Path,
    *,
    require_schema_fields: bool = True,
) -> None:
    required_keys = {"all_columns", "categorical_columns", "numeric_columns"}
    if require_schema_fields:
        required_keys.add("batch_schema_fields")

    missing = [key for key in sorted(required_keys) if key not in feature_metadata]
    if missing:
        raise ArtifactLoadError(
            "schema_mismatch",
            path.name,
            path,
            "Missing required metadata keys: " + ", ".join(missing),
        )

    if not isinstance(feature_metadata.get("all_columns"), list) or not feature_metadata["all_columns"]:
        raise ArtifactLoadError("schema_mismatch", path.name, path, "`all_columns` must be a non-empty list.")


def _build_probe_frame(feature_metadata: dict[str, Any]) -> pd.DataFrame:
    categorical_columns = set(feature_metadata.get("categorical_columns", []))
    numeric_columns = set(feature_metadata.get("numeric_columns", []))
    row: dict[str, Any] = {}
    for column in feature_metadata.get("all_columns", []):
        if column in categorical_columns:
            row[column] = "unknown"
        elif column in numeric_columns:
            row[column] = np.nan
        else:
            row[column] = np.nan
    return pd.DataFrame([row], columns=feature_metadata.get("all_columns", []))


def _validate_status_bundle(
    model_obj: Any,
    label_encoder: Any,
    feature_metadata: dict[str, Any],
    schema_metadata: dict[str, Any],
    preprocessing_pipeline: Any,
) -> None:
    if not hasattr(model_obj, "predict"):
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("status_model.joblib").name,
            MODELS_DIR / "status_model.joblib",
            "Status model artifact does not expose predict().",
        )
    if not hasattr(label_encoder, "inverse_transform"):
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("label_encoder.joblib").name,
            MODELS_DIR / "label_encoder.joblib",
            "Label encoder artifact does not expose inverse_transform().",
        )

    _validate_feature_metadata(feature_metadata, MODELS_DIR / "feature_columns.json")
    if "classes" not in schema_metadata:
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("schema.json").name,
            MODELS_DIR / "schema.json",
            "Status schema is missing the `classes` entry.",
        )

    probe = _build_probe_frame(feature_metadata)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", PerformanceWarning)
            _ = preprocessing_pipeline.transform(probe)
            _ = model_obj.predict(probe)
            if hasattr(model_obj, "predict_proba"):
                _ = model_obj.predict_proba(probe)
    except Exception as exc:  # noqa: BLE001
        raise ArtifactLoadError(
            _classify_joblib_exception(exc),
            Path("status_model.joblib").name,
            MODELS_DIR / "status_model.joblib",
            f"Probe prediction failed: {exc}",
        ) from exc

    try:
        _ = label_encoder.inverse_transform(np.array([0]))
    except Exception as exc:  # noqa: BLE001
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("label_encoder.joblib").name,
            MODELS_DIR / "label_encoder.joblib",
            f"Label encoder probe failed: {exc}",
        ) from exc


def _validate_claim_bundle(model_bundle: Any, feature_metadata: dict[str, Any]) -> None:
    if not isinstance(model_bundle, dict):
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("claimed_risk_model.joblib").name,
            MODELS_DIR / "claimed_risk_model.joblib",
            "Claim model bundle must be a dictionary.",
        )
    _validate_feature_metadata(feature_metadata, MODELS_DIR / "claimed_feature_columns.json")

    probe = _build_probe_frame(feature_metadata)
    try:
        if "estimator" in model_bundle and "preprocessing" in model_bundle:
            estimator = model_bundle["estimator"]
            if not hasattr(estimator, "predict_proba"):
                raise ArtifactLoadError(
                    "schema_mismatch",
                    Path("claimed_risk_model.joblib").name,
                    MODELS_DIR / "claimed_risk_model.joblib",
                    "Claim model estimator does not expose predict_proba().",
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", PerformanceWarning)
                transformed_probe = transform_claim_features(probe, model_bundle["preprocessing"])
                _ = estimator.predict_proba(transformed_probe)
        elif "pipeline" in model_bundle:
            if not hasattr(model_bundle["pipeline"], "predict_proba"):
                raise ArtifactLoadError(
                    "schema_mismatch",
                    Path("claimed_risk_model.joblib").name,
                    MODELS_DIR / "claimed_risk_model.joblib",
                    "Claim model pipeline does not expose predict_proba().",
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", PerformanceWarning)
                _ = model_bundle["pipeline"].predict_proba(probe)
        else:
            raise ArtifactLoadError(
                "schema_mismatch",
                Path("claimed_risk_model.joblib").name,
                MODELS_DIR / "claimed_risk_model.joblib",
                "Claim model bundle must contain either `estimator` and `preprocessing`, or legacy `pipeline`.",
            )
    except Exception as exc:  # noqa: BLE001
        raise ArtifactLoadError(
            _classify_joblib_exception(exc),
            Path("claimed_risk_model.joblib").name,
            MODELS_DIR / "claimed_risk_model.joblib",
            f"Probe prediction failed: {exc}",
        ) from exc


def _validate_risk_bundle(model_bundle: Any, feature_metadata: dict[str, Any], schema_metadata: dict[str, Any]) -> None:
    if not isinstance(model_bundle, dict) or "model" not in model_bundle:
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("loan_risk_model.joblib").name,
            MODELS_DIR / "loan_risk_model.joblib",
            "Risk model bundle must contain a `model` entry.",
        )
    _validate_feature_metadata(feature_metadata, MODELS_DIR / "risk_feature_columns.json")
    if "preprocessing_artifact" not in schema_metadata:
        raise ArtifactLoadError(
            "schema_mismatch",
            Path("risk_schema.json").name,
            MODELS_DIR / "risk_schema.json",
            "Risk schema is missing the `preprocessing_artifact` entry.",
        )

    probe = _build_probe_frame(feature_metadata)
    try:
        preprocessing_pipeline = load_joblib_file(MODELS_DIR / "risk_preprocessing_pipeline.joblib")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", PerformanceWarning)
            _ = preprocessing_pipeline.transform(probe)
            model_obj = model_bundle["model"]
            if isinstance(model_obj, dict) and model_obj.get("family") == "catboost":
                from .modeling import predict_model_family

                _ = predict_model_family(model_obj, probe)
            else:
                _ = model_obj.predict(probe)
    except Exception as exc:  # noqa: BLE001
        raise ArtifactLoadError(
            _classify_joblib_exception(exc),
            Path("loan_risk_model.joblib").name,
            MODELS_DIR / "loan_risk_model.joblib",
            f"Probe prediction failed: {exc}",
        ) from exc


def load_status_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    model_path = models_dir / "status_model.joblib"
    label_path = models_dir / "label_encoder.joblib"
    feature_path = models_dir / "feature_columns.json"
    schema_path = models_dir / "schema.json"
    preprocessing_path = models_dir / "preprocessing_pipeline.joblib"

    model = load_joblib_file(model_path)
    label_encoder = load_joblib_file(label_path)
    feature_metadata = load_json_file(feature_path)
    schema_metadata = load_json_file(schema_path)
    preprocessing_pipeline = load_joblib_file(preprocessing_path)

    _validate_status_bundle(model, label_encoder, feature_metadata, schema_metadata, preprocessing_pipeline)

    return {
        "model": model,
        "label_encoder": label_encoder,
        "feature_metadata": feature_metadata,
        "schema_metadata": schema_metadata,
        "preprocessing_pipeline": preprocessing_pipeline,
        "paths": {
            "model": model_path,
            "label_encoder": label_path,
            "feature_metadata": feature_path,
            "schema": schema_path,
            "preprocessing_pipeline": preprocessing_path,
        },
    }


def load_claim_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    model_path = models_dir / "review_risk_24m_model.pkl"
    feature_path = models_dir / "review_risk_24m_feature_columns.json"
    if not model_path.exists() or not feature_path.exists():
        model_path = models_dir / "claimed_risk_model.joblib"
        feature_path = models_dir / "claimed_feature_columns.json"

    model_bundle = load_joblib_file(model_path)
    feature_metadata = load_json_file(feature_path)
    _validate_claim_bundle(model_bundle, feature_metadata)

    return {
        "model_bundle": model_bundle,
        "feature_metadata": feature_metadata,
        "paths": {
            "model": model_path,
            "feature_metadata": feature_path,
        },
    }


def load_risk_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    model_path = models_dir / "loan_risk_model.joblib"
    feature_path = models_dir / "risk_feature_columns.json"
    schema_path = models_dir / "risk_schema.json"
    preprocessing_path = models_dir / "risk_preprocessing_pipeline.joblib"

    model_bundle = load_joblib_file(model_path)
    feature_metadata = load_json_file(feature_path)
    schema_metadata = load_json_file(schema_path)
    preprocessing_pipeline = load_joblib_file(preprocessing_path)

    _validate_risk_bundle(model_bundle, feature_metadata, schema_metadata)

    return {
        "model_bundle": model_bundle,
        "feature_metadata": feature_metadata,
        "schema_metadata": schema_metadata,
        "preprocessing_pipeline": preprocessing_pipeline,
        "paths": {
            "model": model_path,
            "feature_metadata": feature_path,
            "schema": schema_path,
            "preprocessing_pipeline": preprocessing_path,
        },
    }


def artifact_health_check(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    runtime_versions = get_runtime_versions()
    report: dict[str, Any] = {
        "ready": True,
        "generated_at": utc_now_iso(),
        "runtime_versions": runtime_versions,
        "artifacts": {},
        "errors": [],
        "warnings": [],
    }

    loaders = {
        "status": {"loader": load_status_artifacts, "required": True},
        "claim": {"loader": load_claim_artifacts, "required": True},
        "risk": {"loader": load_risk_artifacts, "required": False},
    }

    for artifact_name, loader_entry in loaders.items():
        loader = loader_entry["loader"]
        required = bool(loader_entry["required"])
        try:
            bundle = loader(models_dir)
            training_versions = load_manifest_versions(models_dir, artifact_name)
            version_warning = None
            version_diff = summarize_version_diff(training_versions, runtime_versions)
            if version_diff:
                version_warning = (
                    f"{artifact_name} artifact version drift detected ({version_diff}). "
                    "Load probes passed, but retraining in the current runtime is recommended."
                )

            report["artifacts"][artifact_name] = {
                "ready": True,
                "required": required,
                "paths": {key: str(path) for key, path in bundle["paths"].items()},
                "training_versions": training_versions,
                "runtime_versions": runtime_versions,
                "version_diff": version_diff,
                "warning": version_warning,
            }
        except ArtifactLoadError as exc:
            diagnostic = {
                "ready": False,
                "required": required,
                "code": exc.code,
                "detail": exc.detail,
                "path": str(exc.path),
            }
            report["artifacts"][artifact_name] = diagnostic
            if required:
                report["ready"] = False
                report["errors"].append(f"{artifact_name}: {exc}")
            else:
                report["warnings"].append(
                    f"{artifact_name}: optional artifact unavailable ({exc}). "
                    "This does not block the simplified status + claim workflow."
                )

    advisory_artifacts = [
        artifact_name
        for artifact_name, artifact_report in report["artifacts"].items()
        if artifact_report.get("ready") and artifact_report.get("version_diff")
    ]
    if advisory_artifacts:
        artifacts_text = ", ".join(advisory_artifacts)
        distinct_diffs = [
            report["artifacts"][artifact_name]["version_diff"]
            for artifact_name in advisory_artifacts
            if report["artifacts"][artifact_name].get("version_diff")
        ]
        shared_diff = distinct_diffs[0] if distinct_diffs and len(set(distinct_diffs)) == 1 else None
        if shared_diff:
            report["warnings"].append(
                f"Version drift detected for {artifacts_text} ({shared_diff}). "
                "Artifacts loaded successfully, but retraining in the current runtime will remove this advisory."
            )
        else:
            report["warnings"].append(
                f"Version drift detected for {artifacts_text}. "
                "Artifacts loaded successfully, but retraining in the current runtime will remove this advisory."
            )

    return report


def _manifest_path(models_dir: Path = MODELS_DIR) -> Path:
    return models_dir / ARTIFACT_MANIFEST_NAME


def load_manifest(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    path = _manifest_path(models_dir)
    if not path.exists():
        return {
            "generated_at": None,
            "runtime_versions": {},
            "artifacts": {},
        }
    try:
        return load_json_file(path)
    except ArtifactLoadError:
        return {
            "generated_at": None,
            "runtime_versions": {},
            "artifacts": {},
        }


def load_manifest_versions(models_dir: Path, artifact_name: str) -> dict[str, str] | None:
    manifest = load_manifest(models_dir)
    artifact_entry = manifest.get("artifacts", {}).get(artifact_name, {})
    versions = artifact_entry.get("training_versions")
    return versions if isinstance(versions, dict) else None


def summarize_version_diff(
    training_versions: dict[str, str] | None,
    runtime_versions: dict[str, str],
) -> str | None:
    if not training_versions:
        return None

    changed: list[str] = []
    keys = sorted(set(training_versions) | set(runtime_versions))
    for key in keys:
        trained = training_versions.get(key)
        runtime = runtime_versions.get(key)
        if trained != runtime:
            changed.append(f"{key} {trained} -> {runtime}")

    return ", ".join(changed) if changed else None


def update_artifact_manifest(
    artifact_name: str,
    metadata: dict[str, Any],
    *,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    manifest = load_manifest(models_dir)
    manifest["generated_at"] = utc_now_iso()
    manifest["runtime_versions"] = get_runtime_versions()
    manifest.setdefault("artifacts", {})

    artifact_entry = dict(metadata)
    artifact_entry["training_versions"] = get_runtime_versions()
    artifact_entry["updated_at"] = utc_now_iso()
    manifest["artifacts"][artifact_name] = artifact_entry

    save_json(manifest, _manifest_path(models_dir))
    return manifest
