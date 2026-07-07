from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    sampling_rate_hz: int = 50
    window_size: int = 100
    step_size: int = 50
    lowpass_cutoff_hz: float = 10.0
    smoothing_window: int = 5
    random_state: int = 42
    test_subject_fraction: float = 0.2
    val_subject_fraction: float = 0.2


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_SENSOR_PATTERNS = (
    "acc",
    "accel",
    "gyro",
    "pressure",
    "force",
    "imu",
    "emg",
    "ecg",
    "ppg",
    "hr",
    "spo2",
)

COLUMN_ALIASES = {
    "subject": "subject_id",
    "participant": "subject_id",
    "participant_id": "subject_id",
    "person": "subject_id",
    "user": "subject_id",
    "label": "activity",
    "class": "activity",
    "target": "activity",
    "act": "activity",
    "time": "timestamp",
    "t": "timestamp",
    "ax": "acc_x",
    "ay": "acc_y",
    "az": "acc_z",
    "accx": "acc_x",
    "accy": "acc_y",
    "accz": "acc_z",
    "gx": "gyro_x",
    "gy": "gyro_y",
    "gz": "gyro_z",
    "gyrox": "gyro_x",
    "gyroy": "gyro_y",
    "gyroz": "gyro_z",
    "left_pressure": "pressure_l",
    "right_pressure": "pressure_r",
    "pressure_left": "pressure_l",
    "pressure_right": "pressure_r",
}
