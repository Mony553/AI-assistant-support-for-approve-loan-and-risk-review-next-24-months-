from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from .artifacts import artifact_health_check


os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
_mpl_cache_dir = Path(tempfile.gettempdir()) / "loan_ml_project_mpl_cache"
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Print package versions and artifact health diagnostics.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args()

    report = artifact_health_check()

    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return

    print("Artifact health check")
    print("=====================")
    print("Ready:", report["ready"])
    print("Runtime versions:")
    for name, version in report.get("runtime_versions", {}).items():
        print(f"- {name}: {version}")

    print("\nArtifacts:")
    for artifact_name, artifact_report in report.get("artifacts", {}).items():
        ready = artifact_report.get("ready", False)
        print(f"- {artifact_name}: {'ready' if ready else 'not ready'}")
        if artifact_report.get("detail"):
            print(f"  detail: {artifact_report['detail']}")
        if artifact_report.get("warning"):
            print(f"  warning: {artifact_report['warning']}")

    if report.get("errors"):
        print("\nErrors:")
        for message in report["errors"]:
            print(f"- {message}")

    if report.get("warnings"):
        print("\nWarnings:")
        for message in report["warnings"]:
            print(f"- {message}")


if __name__ == "__main__":
    main()
