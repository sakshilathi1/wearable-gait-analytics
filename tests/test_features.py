import numpy as np

from wearable_gait.features import extract_features_from_window
from wearable_gait.signal_quality import quality_flags


def test_feature_extraction_returns_expected_keys():
    rng = np.random.default_rng(0)
    window = rng.normal(size=(100, 8))
    cols = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "pressure_l", "pressure_r"]
    feats = extract_features_from_window(window, cols, sampling_rate_hz=50)
    assert "acc_x_mean" in feats
    assert "acc_signal_magnitude_area" in feats
    assert "pressure_asymmetry" in feats
    assert "pressure_peak_max" in feats


def test_signal_quality_flags():
    window = np.ones((100, 3))
    flags = quality_flags(window, ["a", "b", "c"])
    assert flags["is_reliable"] is False
    assert len(flags["flatline_channels"]) == 3
