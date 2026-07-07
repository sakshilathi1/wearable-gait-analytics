# Wearable Gait Analytics Pipeline

End-to-end machine learning pipeline for wearable IMU + plantar-pressure time-series data. The project processes high-frequency movement sensor streams, extracts signal features, trains machine learning models, and evaluates cross-subject generalization.

## Dataset

This project uses real wearable sensor data from the CAPPIMU dataset.

Final experiment:

- 1.8M rows of 50 Hz wearable sensor data
- 30 subjects
- 35,696 sliding windows
- 22 sensor channels
- 16 plantar-pressure channels
- Accelerometer and gyroscope streams
- Subject-wise train/validation/test split

Raw dataset files are not included in this repository. Place downloaded CSV files under `data/raw/` before running the pipeline.

## Pipeline

1. Raw wearable sensor data ingestion
2. Missing-value handling
3. Filtering and smoothing
4. Sliding-window segmentation
5. Subject-wise train/validation/test split
6. Time-domain feature extraction
7. Frequency-domain FFT feature extraction
8. Pressure-based feature extraction
9. Model training and evaluation

## Features Extracted

- RMS
- Signal magnitude area
- Peak pressure
- Pressure asymmetry
- Dominant FFT frequency
- Spectral energy
- Spectral entropy

## Models

- Logistic Regression
- Random Forest
- PyTorch 1D-CNN

## Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.521 | 0.378 |
| Random Forest | 0.664 | 0.485 |
| 1D-CNN | 0.292 | 0.230 |

Best model: **Random Forest**

Random Forest achieved **66.4% accuracy** and **0.485 macro F1** under subject-wise evaluation.

## Key Learning

Cross-subject generalization is much harder than random window-level evaluation. This project highlights the importance of subject-wise validation for wearable movement data.

## Limitation

The initial signal-quality heuristic over-flagged some windows as unreliable, likely because valid plantar-pressure signals often contain flat or zero-pressure intervals. Future work should use sensor-specific thresholds and gait-phase-aware quality checks.

## Tech Stack

Python, PyTorch, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, FastAPI

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Train baselines:

```bash
python -m wearable_gait.train_baselines --data data/raw --out reports/results --sampling-rate-hz 50 --window-size 100 --step-size 50
```

Train 1D-CNN:

```bash
python -m wearable_gait.train_cnn --data data/raw --out reports/results --sampling-rate-hz 50 --window-size 100 --step-size 50 --epochs 5
```

Evaluate:

```bash
python -m wearable_gait.evaluate --results reports/results
```

## Resume Bullets

- Built an end-to-end wearable sensor analytics pipeline over 1.8M rows of 50 Hz IMU + plantar-pressure time-series data, generating 35,696 sliding windows across 30 subjects.
- Processed 22 wearable sensor channels using filtering, smoothing, sliding-window segmentation, FFT-based feature extraction, and subject-wise train/validation/test splits.
- Trained Logistic Regression, Random Forest, and PyTorch 1D-CNN models for movement classification; Random Forest achieved 66.4% accuracy and 0.485 macro F1 under subject-wise evaluation.
