
"""Seasonal Naive baseline: predict demand using the same hour yesterday."""

import argparse
from pathlib import Path

import numpy as np

from .evaluate import (
    DATA_DIR,
    DATASET_KEYS,
    load_evaluation_data,
    evaluate_forecast,
    save_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "baselines" / "seasonal_naive"


def run(dataset_id):
    # Load the common validation targets.
    data = load_evaluation_data(dataset_id, split="val")

    # Load electricity demand in original units.
    with np.load(DATA_DIR / f"{dataset_id}.npz",
                 allow_pickle=False) as archive:
        values = archive["original_values"]

    # Predict using demand from exactly 24 hours earlier.
    predictions = values[data["positions"] - 24]

    # Evaluate using our shared evaluation functions.
    metrics, records = evaluate_forecast(
        dataset_id,
        "Seasonal Naive",
        predictions,
        data["timestamps"],
        scaled=False,
        split="val",
    )

    save_evaluation(
        metrics, records, OUTPUT_DIR / dataset_id
    )

    print(f"\n{data['dataset']} — Seasonal Naive")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[*DATASET_KEYS, "all"],
        default="all",
    )
    args = parser.parse_args()

    datasets = (
        DATASET_KEYS if args.dataset == "all"
        else [args.dataset]
    )

    for dataset_id in datasets:
        run(dataset_id)
