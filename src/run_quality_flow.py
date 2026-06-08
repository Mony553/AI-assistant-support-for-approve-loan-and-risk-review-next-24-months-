from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .artifacts import artifact_health_check, utc_now_iso
from .train_claim_model import train_claim_model
from .train_status_model import train_status_model
from .utils import REPORTS_DIR, ensure_directories, save_json


os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
_mpl_cache_dir = Path(tempfile.gettempdir()) / "loan_ml_project_mpl_cache"
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def build_quality_report() -> dict[str, Any]:
    status_metrics = _load_json(REPORTS_DIR / "metrics.json")
    claim_metrics = _load_json(REPORTS_DIR / "claimed_metrics.json")
    health_report = artifact_health_check()

    warnings: list[str] = []
    if claim_metrics.get("training_status") == "diagnostic_only":
        warnings.append("Diagnostic risk scoring is diagnostic only and should be used for internal review support and manual review prioritization.")
    if claim_metrics.get("diagnostics", {}).get("weak_signal_warning"):
        warnings.append("Diagnostic risk ROC AUC remains near-random. Current features show weak predictive signal.")
    status_weighted_f1 = float(status_metrics.get("weighted_f1", status_metrics.get("f1_weighted", 0.0))) if status_metrics else 0.0
    if status_metrics and status_weighted_f1 < 0.35:
        warnings.append("Status model remains exploratory and should be treated as workflow support, not automation.")
    if not health_report.get("ready", False):
        warnings.append("Artifact health check reported blocking issues.")

    report = {
        "generated_at": utc_now_iso(),
        "artifact_health": health_report,
        "status_model": {
            "best_model": status_metrics.get("best_model_name", status_metrics.get("best_model")),
            "accuracy": status_metrics.get("accuracy"),
            "balanced_accuracy": status_metrics.get("balanced_accuracy"),
            "weighted_f1": status_metrics.get("weighted_f1", status_metrics.get("f1_weighted")),
            "model_comparison_path": status_metrics.get("model_comparison_path"),
        },
        "claim_risk_model": {
            "best_model": claim_metrics.get("best_model"),
            "training_status": claim_metrics.get("training_status"),
            "quality_badge": claim_metrics.get("quality_badge"),
            "roc_auc": claim_metrics.get("roc_auc"),
            "precision": claim_metrics.get("precision"),
            "recall": claim_metrics.get("recall"),
            "f1": claim_metrics.get("f1"),
            "top_10_capture_rate": claim_metrics.get("top_10_capture_rate"),
            "model_comparison_path": claim_metrics.get("model_comparison_path"),
        },
        "warnings": warnings,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the internal quality flow: optional training, artifact health validation, and report generation."
    )
    parser.add_argument("--train-status", action="store_true", help="Retrain the status model before generating the report.")
    parser.add_argument("--train-claim", action="store_true", help="Retrain the diagnostic risk model before generating the report.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--split-strategy",
        choices=["auto", "time", "stratified"],
        default="auto",
        help="Split strategy for diagnostic risk training when --train-claim is used.",
    )
    args = parser.parse_args()

    ensure_directories()

    if args.train_status:
        print("Training status model...")
        train_status_model(random_state=args.random_state)

    if args.train_claim:
        print("Training diagnostic risk model...")
        train_claim_model(random_state=args.random_state, split_strategy=args.split_strategy)

    report = build_quality_report()
    report_path = REPORTS_DIR / "quality_report.json"
    save_json(report, report_path)

    print("Quality flow completed.")
    print(f"Report saved to {report_path}")
    print("Artifact health ready:", report["artifact_health"]["ready"])
    print("Status model best model:", report["status_model"].get("best_model", "unknown"))
    print("Diagnostic risk badge:", report["claim_risk_model"].get("quality_badge", "unknown"))
    print("Diagnostic risk ROC AUC:", report["claim_risk_model"].get("roc_auc", "unknown"))
    if report["warnings"]:
        print("Warnings:")
        for warning in report["warnings"]:
            print("-", warning)


if __name__ == "__main__":
    main()
