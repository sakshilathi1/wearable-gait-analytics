from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def rms(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.sqrt(np.mean(np.square(x), axis=axis))


def zero_crossings(x: np.ndarray) -> np.ndarray:
    centered = x - np.mean(x, axis=0, keepdims=True)
    return np.sum(np.diff(np.signbit(centered), axis=0), axis=0)


def spectral_entropy(power: np.ndarray) -> np.ndarray:
    p = power / (np.sum(power, axis=0, keepdims=True) + 1e-12)
    return -np.sum(p * np.log2(p + 1e-12), axis=0)


def dominant_frequency_and_energy(window: np.ndarray, sampling_rate_hz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fft_values = np.fft.rfft(window, axis=0)
    power = np.abs(fft_values) ** 2
    freqs = np.fft.rfftfreq(window.shape[0], d=1.0 / sampling_rate_hz)
    if len(freqs) > 1:
        power_no_dc = power[1:]
        freqs_no_dc = freqs[1:]
    else:
        power_no_dc = power
        freqs_no_dc = freqs
    dom_idx = np.argmax(power_no_dc, axis=0)
    dom_freq = freqs_no_dc[dom_idx]
    energy = np.sum(power_no_dc, axis=0)
    entropy = spectral_entropy(power_no_dc)
    return dom_freq, energy, entropy


def peak_counts(window: np.ndarray) -> np.ndarray:
    counts = []
    for ch in range(window.shape[1]):
        series = window[:, ch]
        prominence = max(np.std(series) * 0.5, 1e-6)
        peaks, _ = find_peaks(series, prominence=prominence)
        counts.append(len(peaks))
    return np.asarray(counts)


def pressure_feature_values(window: np.ndarray, sensor_columns: list[str]) -> dict[str, float]:
    pressure_idx = [i for i, name in enumerate(sensor_columns) if "pressure" in name.lower() or "force" in name.lower()]
    if not pressure_idx:
        return {}
    pressure = window[:, pressure_idx]
    out = {
        "pressure_peak_mean": float(np.max(pressure, axis=0).mean()),
        "pressure_peak_max": float(np.max(pressure)),
        "pressure_variance_mean": float(np.var(pressure, axis=0).mean()),
    }
    if len(pressure_idx) >= 2:
        left = pressure[:, 0]
        right = pressure[:, 1]
        denom = np.mean(np.abs(left) + np.abs(right)) + 1e-12
        out["pressure_asymmetry"] = float(np.mean(np.abs(left - right)) / denom)
    return out


def extract_features_from_window(
    window: np.ndarray,
    sensor_columns: list[str],
    sampling_rate_hz: int,
) -> dict[str, float]:
    values = np.asarray(window, dtype=float)
    feats: dict[str, float] = {}
    stats = {
        "mean": np.mean(values, axis=0),
        "std": np.std(values, axis=0),
        "min": np.min(values, axis=0),
        "max": np.max(values, axis=0),
        "range": np.max(values, axis=0) - np.min(values, axis=0),
        "rms": rms(values, axis=0),
        "zero_crossings": zero_crossings(values),
        "peak_count": peak_counts(values),
    }
    dom_freq, energy, entropy = dominant_frequency_and_energy(values, sampling_rate_hz)
    stats["dominant_freq"] = dom_freq
    stats["spectral_energy"] = energy
    stats["spectral_entropy"] = entropy

    for stat_name, arr in stats.items():
        for col, val in zip(sensor_columns, arr):
            feats[f"{col}_{stat_name}"] = float(val)

    acc_idx = [i for i, name in enumerate(sensor_columns) if "acc" in name.lower()]
    if acc_idx:
        acc = values[:, acc_idx]
        sma = np.mean(np.sum(np.abs(acc), axis=1))
        feats["acc_signal_magnitude_area"] = float(sma)

    gyro_idx = [i for i, name in enumerate(sensor_columns) if "gyro" in name.lower()]
    if gyro_idx:
        gyro = values[:, gyro_idx]
        feats["gyro_signal_magnitude_area"] = float(np.mean(np.sum(np.abs(gyro), axis=1)))

    feats.update(pressure_feature_values(values, sensor_columns))
    return feats


def extract_feature_table(
    windows: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    sensor_columns: list[str],
    sampling_rate_hz: int,
) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    for window, label, subject in zip(windows, labels, subjects):
        row = extract_features_from_window(window, sensor_columns, sampling_rate_hz)
        row["activity"] = str(label)
        row["subject_id"] = str(subject)
        records.append(row)
    return pd.DataFrame(records)
