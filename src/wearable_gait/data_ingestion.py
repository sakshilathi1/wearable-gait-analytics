from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wearable_gait.config import COLUMN_ALIASES, DEFAULT_SENSOR_PATTERNS


def discover_csv_files(data_dir: Path) -> list[Path]:
    data_dir = Path(data_dir)
    return sorted(data_dir.glob("*.csv"))


def clean_column_name(name: str) -> str:
    name = str(name).strip().lower()
    for ch in [" ", "-", "/", "\\", ".", "(", ")", "[", "]"]:
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for col in df.columns:
        cleaned = clean_column_name(col)
        rename_map[col] = COLUMN_ALIASES.get(cleaned, cleaned)
    return df.rename(columns=rename_map)


def load_sensor_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = standardize_columns(df)
    df["source_file"] = Path(path).name
    return df


def load_raw_dataset(data_dir: Path) -> pd.DataFrame:
    files = discover_csv_files(Path(data_dir))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. Run generate_sample_data or place real sensor CSVs in data/raw."
        )
    frames = [load_sensor_csv(path) for path in files]
    df = pd.concat(frames, ignore_index=True)
    validate_required_columns(df)
    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in ["subject_id", "activity"] if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Add or rename columns so subject_id and activity exist."
        )


def infer_sensor_columns(df: pd.DataFrame, patterns: tuple[str, ...] = DEFAULT_SENSOR_PATTERNS) -> list[str]:
    ignore = {"subject_id", "activity", "timestamp", "source_file", "trial", "session"}
    sensor_cols: list[str] = []
    for col in df.columns:
        if col in ignore:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        low = col.lower()
        if any(pattern in low for pattern in patterns):
            sensor_cols.append(col)

    if not sensor_cols:
        numeric_cols = [
            col
            for col in df.columns
            if col not in ignore and pd.api.types.is_numeric_dtype(df[col])
        ]
        sensor_cols = numeric_cols

    if not sensor_cols:
        raise ValueError("No numeric sensor columns found.")
    return sensor_cols


def sort_sensor_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = ["subject_id", "activity"]
    if "timestamp" in df.columns:
        sort_cols.append("timestamp")
    return df.sort_values(sort_cols).reset_index(drop=True)


def make_synthetic_sensor_data(
    subjects: int = 12,
    sampling_rate_hz: int = 50,
    seconds_per_activity: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic data to test code paths. Do not use its metrics on a resume."""
    rng = np.random.default_rng(random_state)
    activities = ["walk", "run", "stairs", "stand"]
    rows: list[dict[str, float | int | str]] = []
    n = sampling_rate_hz * seconds_per_activity
    t = np.arange(n) / sampling_rate_hz

    base_freq = {
        "stand": 0.2,
        "walk": 1.6,
        "run": 2.8,
        "stairs": 1.2,
    }
    pressure_amp = {
        "stand": 12.0,
        "walk": 35.0,
        "run": 55.0,
        "stairs": 45.0,
    }

    for subject in range(1, subjects + 1):
        subject_scale = rng.normal(1.0, 0.07)
        for activity in activities:
            freq = base_freq[activity] * rng.normal(1.0, 0.04)
            phase = rng.uniform(0, 2 * np.pi)
            acc_noise = 0.15 if activity != "stand" else 0.05
            gyro_noise = 0.05 if activity != "stand" else 0.02
            pressure_noise = 2.0 if activity != "stand" else 0.8

            acc_x = subject_scale * np.sin(2 * np.pi * freq * t + phase) + rng.normal(0, acc_noise, n)
            acc_y = subject_scale * 0.6 * np.sin(2 * np.pi * freq * t + phase / 2) + rng.normal(0, acc_noise, n)
            acc_z = 9.81 + subject_scale * 0.4 * np.sin(2 * np.pi * freq * t) + rng.normal(0, acc_noise, n)
            gyro_x = 0.3 * np.sin(2 * np.pi * freq * t + phase) + rng.normal(0, gyro_noise, n)
            gyro_y = 0.2 * np.cos(2 * np.pi * freq * t + phase) + rng.normal(0, gyro_noise, n)
            gyro_z = 0.1 * np.sin(2 * np.pi * freq * t * 0.5) + rng.normal(0, gyro_noise, n)

            contact = (np.sin(2 * np.pi * freq * t + phase) > 0).astype(float)
            pressure_l = pressure_amp[activity] * contact + rng.normal(0, pressure_noise, n)
            pressure_r = pressure_amp[activity] * (1 - contact) + rng.normal(0, pressure_noise, n)

            # Inject a small number of realistic artifacts.
            if activity in {"walk", "run", "stairs"}:
                spike_idx = rng.choice(n, size=max(1, n // 200), replace=False)
                acc_x[spike_idx] += rng.normal(3.0, 0.5, len(spike_idx))
                pressure_l[spike_idx] += rng.normal(25.0, 4.0, len(spike_idx))

            for i in range(n):
                rows.append(
                    {
                        "subject_id": f"S{subject:02d}",
                        "activity": activity,
                        "timestamp": round(float(t[i]), 5),
                        "acc_x": float(acc_x[i]),
                        "acc_y": float(acc_y[i]),
                        "acc_z": float(acc_z[i]),
                        "gyro_x": float(gyro_x[i]),
                        "gyro_y": float(gyro_y[i]),
                        "gyro_z": float(gyro_z[i]),
                        "pressure_l": max(0.0, float(pressure_l[i])),
                        "pressure_r": max(0.0, float(pressure_r[i])),
                    }
                )
    return pd.DataFrame(rows)
