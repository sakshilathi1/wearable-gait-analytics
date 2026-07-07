from __future__ import annotations

import argparse
from pathlib import Path

from wearable_gait.data_ingestion import make_synthetic_sensor_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic wearable sensor data for testing.")
    parser.add_argument("--out", type=Path, default=Path("data/raw/sample_sensor_data.csv"))
    parser.add_argument("--subjects", type=int, default=12)
    parser.add_argument("--sampling-rate-hz", type=int, default=50)
    parser.add_argument("--seconds-per-activity", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_sensor_data(
        subjects=args.subjects,
        sampling_rate_hz=args.sampling_rate_hz,
        seconds_per_activity=args.seconds_per_activity,
        random_state=args.random_state,
    )
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
    print("This is synthetic demo data. Do not use these metrics on a resume.")


if __name__ == "__main__":
    main()
