from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from wearable_gait.config import PipelineConfig
from wearable_gait.data_ingestion import infer_sensor_columns, sort_sensor_dataframe


@dataclass
class WindowedDataset:
    windows: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sensor_columns: list[str]
    sampling_rate_hz: int


def fill_missing_values(df: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[sensor_columns] = out.groupby(["subject_id", "activity"], group_keys=False)[sensor_columns].apply(
        lambda g: g.interpolate(method="linear", limit_direction="both")
    )
    out[sensor_columns] = out[sensor_columns].fillna(out[sensor_columns].median(numeric_only=True))
    return out


def smooth_signals(df: pd.DataFrame, sensor_columns: list[str], window: int = 5) -> pd.DataFrame:
    if window <= 1:
        return df.copy()
    out = df.copy()
    out[sensor_columns] = out.groupby(["subject_id", "activity"], group_keys=False)[sensor_columns].apply(
        lambda g: g.rolling(window=window, min_periods=1, center=True).mean()
    )
    return out


def lowpass_filter_signals(
    df: pd.DataFrame,
    sensor_columns: list[str],
    sampling_rate_hz: int,
    cutoff_hz: float,
    order: int = 3,
) -> pd.DataFrame:
    nyquist = 0.5 * sampling_rate_hz
    if cutoff_hz <= 0 or cutoff_hz >= nyquist:
        return df.copy()
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    out = df.copy()
    for _, idx in out.groupby(["subject_id", "activity"]).groups.items():
        idx_list = list(idx)
        if len(idx_list) <= max(len(a), len(b)) * 3:
            continue
        arr = out.loc[idx_list, sensor_columns].to_numpy(dtype=float)
        filtered = filtfilt(b, a, arr, axis=0)
        out.loc[idx_list, sensor_columns] = filtered
    return out


def preprocess_dataframe(
    df: pd.DataFrame,
    config: PipelineConfig,
    apply_lowpass: bool = True,
    apply_smoothing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    df = sort_sensor_dataframe(df)
    sensor_columns = infer_sensor_columns(df)
    out = fill_missing_values(df, sensor_columns)
    if apply_smoothing:
        out = smooth_signals(out, sensor_columns, config.smoothing_window)
    if apply_lowpass:
        out = lowpass_filter_signals(out, sensor_columns, config.sampling_rate_hz, config.lowpass_cutoff_hz)
    return out, sensor_columns


def make_sliding_windows(
    df: pd.DataFrame,
    sensor_columns: list[str],
    config: PipelineConfig,
) -> WindowedDataset:
    windows: list[np.ndarray] = []
    labels: list[str] = []
    subjects: list[str] = []
    grouped = df.groupby(["subject_id", "activity"], sort=False)
    for (subject_id, activity), group in grouped:
        values = group[sensor_columns].to_numpy(dtype=np.float32)
        n = len(values)
        if n < config.window_size:
            continue
        for start in range(0, n - config.window_size + 1, config.step_size):
            end = start + config.window_size
            windows.append(values[start:end])
            labels.append(str(activity))
            subjects.append(str(subject_id))
    if not windows:
        raise ValueError("No windows created. Reduce window_size or check data length per subject/activity.")
    return WindowedDataset(
        windows=np.stack(windows),
        labels=np.asarray(labels),
        subjects=np.asarray(subjects),
        sensor_columns=sensor_columns,
        sampling_rate_hz=config.sampling_rate_hz,
    )


def subject_wise_split(
    subjects: np.ndarray,
    random_state: int = 42,
    test_fraction: float = 0.2,
    val_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    unique_subjects = np.array(sorted(set(subjects)))
    rng.shuffle(unique_subjects)

    n_subjects = len(unique_subjects)
    n_test = max(1, int(round(n_subjects * test_fraction))) if n_subjects >= 3 else 1
    remaining = n_subjects - n_test
    n_val = max(1, int(round(remaining * val_fraction))) if remaining >= 3 else 1

    test_subjects = set(unique_subjects[:n_test])
    val_subjects = set(unique_subjects[n_test : n_test + n_val])
    train_subjects = set(unique_subjects[n_test + n_val :])

    if not train_subjects:
        train_subjects = val_subjects
        val_subjects = set()

    train_idx = np.array([s in train_subjects for s in subjects])
    val_idx = np.array([s in val_subjects for s in subjects])
    test_idx = np.array([s in test_subjects for s in subjects])
    return train_idx, val_idx, test_idx


def normalize_windows_by_train(
    windows: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_values = windows[train_idx].reshape(-1, windows.shape[-1])
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0)
    std[std == 0] = 1.0
    normalized = (windows - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return normalized.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)
