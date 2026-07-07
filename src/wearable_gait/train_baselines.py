from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from wearable_gait.config import FIGURES_DIR, MODELS_DIR, PipelineConfig, RESULTS_DIR
from wearable_gait.dataset import build_windowed_dataset
from wearable_gait.features import extract_feature_table
from wearable_gait.plots import plot_confusion_matrix_png
from wearable_gait.signal_quality import summarize_quality
from wearable_gait.utils import ensure_dirs, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train feature-based baseline models.")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--sampling-rate-hz", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--step-size", type=int, default=50)
    return parser.parse_args()


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, object]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def main() -> None:
    args = parse_args()
    ensure_dirs(args.out, args.models_dir, FIGURES_DIR)
    config = PipelineConfig(
        sampling_rate_hz=args.sampling_rate_hz,
        window_size=args.window_size,
        step_size=args.step_size,
    )
    dataset = build_windowed_dataset(args.data, config, make_plot=True, figures_dir=FIGURES_DIR)
    feature_df = extract_feature_table(
        dataset["windows"],
        dataset["labels"],
        dataset["subjects"],
        dataset["sensor_columns"],
        dataset["sampling_rate_hz"],
    )

    feature_cols = [c for c in feature_df.columns if c not in {"activity", "subject_id"}]
    X = feature_df[feature_cols]
    y = feature_df["activity"].to_numpy()
    labels = sorted(set(y))

    train_idx = dataset["train_idx"]
    val_idx = dataset["val_idx"]
    test_idx = dataset["test_idx"]

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=42,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    all_metrics: dict[str, object] = {}
    best_name = None
    best_macro_f1 = -1.0
    for name, model in models.items():
        model.fit(X.loc[train_idx], y[train_idx])
        val_pred = model.predict(X.loc[val_idx]) if val_idx.any() else model.predict(X.loc[test_idx])
        val_true = y[val_idx] if val_idx.any() else y[test_idx]
        test_pred = model.predict(X.loc[test_idx])
        test_true = y[test_idx]
        model_metrics = {
            "validation": metrics_dict(val_true, val_pred, labels),
            "test": metrics_dict(test_true, test_pred, labels),
        }
        all_metrics[name] = model_metrics
        macro_f1 = model_metrics["test"]["macro_f1"]
        if macro_f1 > best_macro_f1:
            best_macro_f1 = float(macro_f1)
            best_name = name
        plot_confusion_matrix_png(
            test_true,
            test_pred,
            labels,
            FIGURES_DIR / f"{name}_confusion_matrix.png",
            f"{name} confusion matrix",
        )
        joblib.dump(model, args.models_dir / f"baseline_{name}.joblib")

    if best_name is not None:
        joblib.dump(models[best_name], args.models_dir / "baseline_best.joblib")
        (args.models_dir / "baseline_best_name.txt").write_text(best_name, encoding="utf-8")

    (args.models_dir / "baseline_feature_columns.json").write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    save_json(
        {
            "warning": "Use resume metrics only if this was run on real data, not synthetic demo data.",
            "data_dir": str(args.data),
            "sampling_rate_hz": config.sampling_rate_hz,
            "window_size": config.window_size,
            "step_size": config.step_size,
            "sensor_columns": dataset["sensor_columns"],
            "n_rows": len(dataset["raw"]),
            "n_windows": int(len(dataset["windows"])),
            "n_subjects": int(len(set(dataset["subjects"]))),
            "subjects_train": sorted(set(dataset["subjects"][train_idx])),
            "subjects_val": sorted(set(dataset["subjects"][val_idx])),
            "subjects_test": sorted(set(dataset["subjects"][test_idx])),
            "quality_summary": summarize_quality(dataset["windows"], dataset["sensor_columns"]),
            "metrics": all_metrics,
            "best_model": best_name,
        },
        args.out / "baseline_metrics.json",
    )
    print(f"Baseline training complete. Results written to {args.out / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
