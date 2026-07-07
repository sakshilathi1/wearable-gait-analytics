from __future__ import annotations

import numpy as np


def missing_fraction(window: np.ndarray) -> float:
    return float(np.isnan(window).mean())


def flatline_channels(window: np.ndarray, tolerance: float = 1e-6) -> list[int]:
    std = np.nanstd(window, axis=0)
    return [int(i) for i, value in enumerate(std) if value <= tolerance]


def spike_fraction(window: np.ndarray, z_threshold: float = 6.0) -> float:
    values = np.asarray(window, dtype=float)
    med = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - med), axis=0)
    mad[mad == 0] = 1e-6
    robust_z = 0.6745 * (values - med) / mad
    return float(np.nanmean(np.abs(robust_z) > z_threshold))


def high_noise_channels(window: np.ndarray, diff_std_threshold: float = 3.0) -> list[int]:
    diffs = np.diff(np.asarray(window, dtype=float), axis=0)
    diff_std = np.nanstd(diffs, axis=0)
    global_med = np.nanmedian(diff_std)
    global_mad = np.nanmedian(np.abs(diff_std - global_med)) or 1e-6
    score = (diff_std - global_med) / global_mad
    return [int(i) for i, value in enumerate(score) if value > diff_std_threshold]


def quality_flags(window: np.ndarray, channel_names: list[str] | None = None) -> dict[str, object]:
    flat_idx = flatline_channels(window)
    noisy_idx = high_noise_channels(window)
    channel_names = channel_names or [f"ch_{i}" for i in range(window.shape[1])]
    return {
        "missing_fraction": missing_fraction(window),
        "has_missing_values": missing_fraction(window) > 0,
        "flatline_channels": [channel_names[i] for i in flat_idx if i < len(channel_names)],
        "spike_fraction": spike_fraction(window),
        "has_spikes": spike_fraction(window) > 0.01,
        "high_noise_channels": [channel_names[i] for i in noisy_idx if i < len(channel_names)],
        "is_reliable": missing_fraction(window) <= 0.05 and spike_fraction(window) <= 0.05 and len(flat_idx) == 0,
    }


def summarize_quality(windows: np.ndarray, sensor_columns: list[str]) -> dict[str, float | int]:
    flags = [quality_flags(window, sensor_columns) for window in windows]
    return {
        "windows": len(flags),
        "missing_windows": int(sum(bool(f["has_missing_values"]) for f in flags)),
        "spike_windows": int(sum(bool(f["has_spikes"]) for f in flags)),
        "unreliable_windows": int(sum(not bool(f["is_reliable"]) for f in flags)),
        "unreliable_fraction": float(np.mean([not bool(f["is_reliable"]) for f in flags])) if flags else 0.0,
    }
