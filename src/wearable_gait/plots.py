from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_signal_examples(
    df: pd.DataFrame,
    sensor_columns: list[str],
    out_path: Path,
    max_channels: int = 6,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subject = df["subject_id"].iloc[0]
    activity = df["activity"].iloc[0]
    sample = df[(df["subject_id"] == subject) & (df["activity"] == activity)].head(500)
    x = sample["timestamp"].to_numpy() if "timestamp" in sample.columns else np.arange(len(sample))

    plt.figure(figsize=(12, 6))
    for col in sensor_columns[:max_channels]:
        plt.plot(x, sample[col].to_numpy(), label=col, linewidth=1)
    plt.title(f"Example wearable signals: subject={subject}, activity={activity}")
    plt.xlabel("time" if "timestamp" in sample.columns else "sample")
    plt.ylabel("sensor value")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_confusion_matrix_png(y_true, y_pred, labels, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
