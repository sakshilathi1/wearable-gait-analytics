from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from wearable_gait.config import RESULTS_DIR
from wearable_gait.utils import load_json, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate model results.")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def safe_get(obj: dict[str, Any], path: list[str], default=None):
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def main() -> None:
    args = parse_args()
    baseline_path = args.results / "baseline_metrics.json"
    cnn_path = args.results / "cnn_metrics.json"
    summary: dict[str, Any] = {
        "warning": "Use resume metrics only if these results came from real data, not synthetic demo data.",
        "models": {},
    }

    if baseline_path.exists():
        baseline = load_json(baseline_path)
        summary["dataset"] = {
            "n_rows": baseline.get("n_rows"),
            "n_windows": baseline.get("n_windows"),
            "n_subjects": baseline.get("n_subjects"),
            "sampling_rate_hz": baseline.get("sampling_rate_hz"),
            "window_size": baseline.get("window_size"),
            "step_size": baseline.get("step_size"),
            "sensor_columns": baseline.get("sensor_columns"),
            "quality_summary": baseline.get("quality_summary"),
            "subjects_train": baseline.get("subjects_train"),
            "subjects_val": baseline.get("subjects_val"),
            "subjects_test": baseline.get("subjects_test"),
        }
        for name, metrics in baseline.get("metrics", {}).items():
            summary["models"][name] = {
                "accuracy": safe_get(metrics, ["test", "accuracy"]),
                "macro_f1": safe_get(metrics, ["test", "macro_f1"]),
            }
        summary["best_baseline"] = baseline.get("best_model")

    if cnn_path.exists():
        cnn = load_json(cnn_path)
        summary["models"]["cnn_1d"] = {
            "accuracy": safe_get(cnn, ["test", "accuracy"]),
            "macro_f1": safe_get(cnn, ["test", "macro_f1"]),
        }

    best = None
    best_f1 = -1.0
    for name, metric in summary["models"].items():
        macro_f1 = metric.get("macro_f1")
        if macro_f1 is not None and macro_f1 > best_f1:
            best = name
            best_f1 = float(macro_f1)
    summary["best_model_overall"] = best

    save_json(summary, args.results / "summary.json")
    print("Summary written to", args.results / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
