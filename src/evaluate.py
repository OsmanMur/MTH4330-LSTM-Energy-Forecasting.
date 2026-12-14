
"""Shared evaluation utilities for electricity demand forecasting."""

import csv
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results" / "evaluation"

DATASET_KEYS = {
    "pjm": "PJM",
    "nyis": "NYIS",
    "household": "Household",
}


def calculate_metrics(actual, predicted, threshold=None):
    """Calculate forecasting metrics in original energy units."""

    actual = np.asarray(actual, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()

    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual and predicted arrays must have matching, nonempty shapes.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    error = np.abs(actual - predicted)
    mse = np.mean(error ** 2)

    absolute_actual = np.abs(actual)
    zeros = int((absolute_actual == 0).sum())

    denominator = absolute_actual + np.abs(predicted)

    smape = np.divide(
        2 * error,
        denominator,
        out=np.zeros_like(error),
        where=denominator > 0,
    )

    metrics = {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(error.mean()),
        "MAPE": (
            float(100 * np.mean(error / absolute_actual))
            if zeros == 0 else np.nan
        ),
        "sMAPE": float(100 * smape.mean()),
        "Samples": len(actual),
        "Zero Actual Count": zeros,
    }

    if threshold is not None:
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("MAPE threshold must be finite and positive.")

        mask = absolute_actual >= threshold
        retained = int(mask.sum())

        metrics.update({
            "Masked MAPE": (
                float(100 * np.mean(error[mask] / absolute_actual[mask]))
                if retained else np.nan
            ),
            "MAPE Threshold": float(threshold),
            "MAPE Retained Samples": retained,
            "MAPE Excluded Samples": len(actual) - retained,
            "MAPE Coverage (%)": 100 * retained / len(actual),
        })

    return metrics


def inverse_transform(values, scaler):
    """Reverse training-only Min-Max normalization."""

    values = np.asarray(values, dtype=np.float64)

    return values * scaler["data_range"] + scaler["data_min"]


def load_evaluation_data(dataset_id, split="test"):
    """Load common eligible targets for a dataset and split."""

    if dataset_id not in DATASET_KEYS:
        raise ValueError(f"Unknown dataset: {dataset_id}")

    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    metadata = json.loads(
        (DATA_DIR / "metadata.json").read_text()
    )

    dataset_name = DATASET_KEYS[dataset_id]
    info = metadata["datasets"][dataset_name]

    with np.load(
        DATA_DIR / info["filename"],
        allow_pickle=False,
    ) as archive:

        positions = archive[f"{split}_positions"]
        timestamps = archive["timestamps"][positions]
        actual = archive["original_values"][positions]

        training_actual = archive["original_values"][
            archive["train_positions"]
        ]

    expected_count = info["common_sample_counts"][split]

    if len(positions) != expected_count:
        raise ValueError("Unexpected number of evaluation targets.")

    if not np.all(np.diff(positions) > 0):
        raise ValueError("Target positions must be unique and chronological.")

    if not np.all(np.diff(timestamps) > 0):
        raise ValueError("Target timestamps must be unique and chronological.")

    boundaries = {
        "train": (0, info["train_end"]),
        "val": (info["train_end"], info["val_end"]),
        "test": (info["val_end"], info["total_hours"]),
    }

    lower, upper = boundaries[split]

    if not np.all((positions >= lower) & (positions < upper)):
        raise ValueError("Target positions fall outside the requested split.")

    if not np.isfinite(actual).all():
        raise ValueError("Evaluation targets contain non-finite values.")

    threshold = None

    if dataset_id == "household":
        threshold = float(np.percentile(training_actual, 5))

    return {
        "dataset": dataset_name,
        "dataset_id": dataset_id,
        "split": split,
        "unit": info["unit"],
        "positions": positions,
        "timestamps": timestamps,
        "actual": actual,
        "scaler": info["scaler"],
        "mape_threshold": threshold,
    }


def evaluate_forecast(
    dataset_id,
    model_name,
    predictions,
    timestamps,
    scaled,
    split="test",
):
    """Evaluate predictions against the exact common target hours."""

    data = load_evaluation_data(dataset_id, split)

    predictions = np.asarray(
        predictions, dtype=np.float64
    ).ravel()

    timestamps = np.asarray(timestamps)

    if timestamps.dtype.kind not in ("i", "u"):
        raise ValueError("Timestamps must be integer nanoseconds.")

    if not np.array_equal(timestamps, data["timestamps"]):
        raise ValueError(
            "Prediction timestamps do not match the common target hours."
        )

    if predictions.shape != data["actual"].shape:
        raise ValueError("Incorrect number of predictions.")

    if scaled:
        predictions = inverse_transform(
            predictions, data["scaler"]
        )

    actual = data["actual"]

    metrics = calculate_metrics(
        actual,
        predictions,
        threshold=data["mape_threshold"],
    )

    metrics.update({
        "Dataset": data["dataset"],
        "Model": model_name,
        "Split": split,
        "Unit": data["unit"],
    })

    records = {
        "Timestamp": data["timestamps"],
        "Actual": actual,
        "Predicted": predictions,
        "Residual": actual - predictions,
    }

    return metrics, records


def json_metrics(metrics):
    """Convert undefined metrics to JSON-compatible null values."""

    return {
        key: (
            None
            if isinstance(value, (float, np.floating))
            and not np.isfinite(value)
            else value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in metrics.items()
    }


def save_evaluation(metrics, records, output_dir=RESULTS_DIR):
    """Save evaluation metrics and timestamp-aligned predictions."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = metrics["Dataset"].lower()
    model = metrics["Model"].lower().replace(" ", "_")
    split = metrics["Split"]

    prefix = f"{dataset}_{model}_{split}"

    metrics_path = output_dir / f"{prefix}_metrics.json"
    predictions_path = output_dir / f"{prefix}_predictions.csv"

    metrics_path.write_text(
        json.dumps(
            json_metrics(metrics),
            indent=4,
            allow_nan=False,
        )
    )

    with predictions_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Timestamp",
            "Actual",
            "Predicted",
            "Residual",
            "Dataset",
            "Model",
            "Split",
            "Unit",
        ])

        for timestamp, actual, predicted, residual in zip(
            records["Timestamp"],
            records["Actual"],
            records["Predicted"],
            records["Residual"],
        ):
            writer.writerow([
                timestamp,
                actual,
                predicted,
                residual,
                metrics["Dataset"],
                metrics["Model"],
                metrics["Split"],
                metrics["Unit"],
            ])

    return metrics_path, predictions_path
