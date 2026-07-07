import numpy as np

from wearable_gait.config import PipelineConfig
from wearable_gait.data_ingestion import make_synthetic_sensor_data
from wearable_gait.preprocessing import make_sliding_windows, preprocess_dataframe, subject_wise_split


def test_sliding_windows_are_created():
    df = make_synthetic_sensor_data(subjects=4, seconds_per_activity=4)
    config = PipelineConfig(window_size=50, step_size=25)
    processed, sensor_cols = preprocess_dataframe(df, config, apply_lowpass=False, apply_smoothing=True)
    windowed = make_sliding_windows(processed, sensor_cols, config)
    assert windowed.windows.ndim == 3
    assert windowed.windows.shape[1] == 50
    assert len(windowed.labels) == len(windowed.windows)


def test_subject_wise_split_no_overlap():
    subjects = np.array(["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4", "S5", "S5"])
    train, val, test = subject_wise_split(subjects)
    train_subjects = set(subjects[train])
    val_subjects = set(subjects[val])
    test_subjects = set(subjects[test])
    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)
