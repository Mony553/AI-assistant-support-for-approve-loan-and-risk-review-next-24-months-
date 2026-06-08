from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import FIGURES_DIR, REPORTS_DIR, ensure_directories


def load_metrics(metrics_path: Path | None = None) -> dict[str, Any]:
    path = metrics_path or (REPORTS_DIR / "metrics.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def classification_report_frame(report: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "label"})


def plot_confusion_matrix(
    confusion_values: list[list[int]] | np.ndarray | None = None,
    classes: list[str] | None = None,
    output_path: Path | None = None,
) -> str:
    ensure_directories()

    if confusion_values is None or classes is None:
        metrics = load_metrics()
        confusion_values = metrics["confusion_matrix"]
        classes = metrics["classes"]

    cm = np.array(confusion_values)
    labels = list(classes)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.tight_layout()
    final_output_path = output_path or (FIGURES_DIR / "confusion_matrix.png")
    plt.savefig(final_output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(final_output_path)


if __name__ == "__main__":
    path = plot_confusion_matrix()
    print(f"Saved confusion matrix to {path}")
