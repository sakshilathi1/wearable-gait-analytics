from __future__ import annotations

from pathlib import Path

import numpy as np

from wearable_gait.config import PipelineConfig
from wearable_gait.data_ingestion import load_raw_dataset
from wearable_gait.plots import plot_signal_examples
from wearable_gait.preprocessing import (
    make_sliding_windows,
    normalize_windows_by_train,
    preprocess_dataframe,
    subject_wise_split,
)


def build_windowed_dataset(
    data_dir: Path,
    config: PipelineConfig,
    make_plot: bool = True,
    figures_dir: Path | None = None,
) -> dict[str, object]:
    raw = load_raw_dataset(data_dir)
    processed, sensor_columns = preprocess_dataframe(raw, config)
    if make_plot and figures_dir is not None:
        plot_signal_examples(processed, sensor_columns, figures_dir / "signal_examples.png")
    windowed = make_sliding_windows(processed, sensor_columns, config)
    train_idx, val_idx, test_idx = subject_wise_split(
        windowed.subjects,
        random_state=config.random_state,
        test_fraction=config.test_subject_fraction,
        val_fraction=config.val_subject_fraction,
    )
    normalized_windows, mean, std = normalize_windows_by_train(windowed.windows, train_idx)
    return {
        "raw": raw,
        "processed": processed,
        "windows": windowed.windows,
        "normalized_windows": normalized_windows,
        "labels": windowed.labels,
        "subjects": windowed.subjects,
        "sensor_columns": sensor_columns,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "normalization_mean": mean,
        "normalization_std": std,
        "sampling_rate_hz": config.sampling_rate_hz,
    }


def save_npz_dataset(dataset: dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        windows=dataset["windows"],
        normalized_windows=dataset["normalized_windows"],
        labels=dataset["labels"],
        subjects=dataset["subjects"],
        sensor_columns=np.asarray(dataset["sensor_columns"]),
        train_idx=dataset["train_idx"],
        val_idx=dataset["val_idx"],
        test_idx=dataset["test_idx"],
        normalization_mean=dataset["normalization_mean"],
        normalization_std=dataset["normalization_std"],
        sampling_rate_hz=dataset["sampling_rate_hz"],
    )
