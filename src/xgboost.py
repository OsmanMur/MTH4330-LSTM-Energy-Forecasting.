
"""Train and validate the XGBoost electricity demand baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .train_lstm import load_dataset
from .evaluate import (
    DATA_DIR,
    DATASET_KEYS,
    evaluate_forecast,
    save_evaluation,
    json_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "baselines" / "xgboost"

SEED = 42
WINDOW_LENGTHS = [24, 48, 168]

PROFILES = {
    "A": dict(n_estimators=300, max_depth=3,
              learning_rate=0.05, subsample=1.0),
    "B": dict(n_estimators=200, max_depth=3,
              learning_rate=0.10, subsample=1.0),
    "C": dict(n_estimators=300, max_depth=5,
              learning_rate=0.05, subsample=0.8),
}


def make_features(values, positions, window_size):
    """Build lagged input features and next-hour targets."""

    windows = np.lib.stride_tricks.sliding_window_view(
        values, window_size
    )

    X = windows[positions - window_size]
    y = values[positions]

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    columns = [
        f"lag_{lag}"
        for lag in range(window_size, 0, -1)
    ]

    return (
        pd.DataFrame(X.astype(np.float32), columns=columns),
        y.astype(np.float32),
    )


def build_model(profile):
    return xgb.XGBRegressor(
        **profile,
        objective="reg:squarederror",
        eval_metric="rmse",
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=1.0,
        min_child_weight=1,
        gamma=0.0,
        tree_method="hist",
        device="cpu",
        n_jobs=2,
        random_state=SEED,
        verbosity=0,
    )


def run(dataset_id):
    metadata = json.loads(
        (DATA_DIR / "metadata.json").read_text()
    )

    name = DATASET_KEYS[dataset_id]
    info = metadata["datasets"][name]
    path = DATA_DIR / info["filename"]

    values, positions = load_dataset(
        path, info, metadata["window_lengths"]
    )

    train_positions = positions["train"]
    val_positions = positions["val"]

    with np.load(path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"][val_positions]

    output = OUTPUT_DIR / dataset_id
    output.mkdir(parents=True, exist_ok=True)

    results = []
    best = None
    best_model = None
    best_records = None

    print(f"\nDataset: {name}")
    print(f"Training samples: {len(train_positions):,}")
    print(f"Validation samples: {len(val_positions):,}")

    for window_size in WINDOW_LENGTHS:

        X_train, y_train = make_features(
            values, train_positions, window_size
        )

        X_val, _ = make_features(
            values, val_positions, window_size
        )

        for profile_name, profile in PROFILES.items():

            candidate = f"W{window_size}_{profile_name}"

            print(f"\n{name}: training {candidate}",
                  flush=True)

            model = build_model(profile)

            # Train using training examples only.
            model.fit(X_train, y_train)

            # Generate next-hour validation forecasts.
            predictions = model.predict(X_val)

            metrics, records = evaluate_forecast(
                dataset_id,
                "XGBoost",
                predictions,
                timestamps,
                scaled=True,
                split="val",
            )

            metrics.update({
                "Candidate": candidate,
                "Window Length": window_size,
                "Training Samples": len(train_positions),
            })

            result = {
                "candidate": candidate,
                "window_size": window_size,
                "profile": profile,
                "seed": SEED,
                "xgboost_version": xgb.__version__,
                "metrics": json_metrics(metrics),
            }

            results.append(result)

            print(
                f"{candidate} | "
                f"RMSE: {metrics['RMSE']:.6f}",
                flush=True,
            )

            # Keep the model with the lowest validation RMSE.
            if best is None or (
                metrics["RMSE"] < best["metrics"]["RMSE"]
            ):
                best = result
                best_model = model
                best_records = records

            (output / "grid_results.json").write_text(
                json.dumps(results, indent=4, allow_nan=False)
            )

    # Save the selected model and its configuration.
    best_model.save_model(str(output / "model.json"))

    (output / "selected_model.json").write_text(
        json.dumps(best, indent=4, allow_nan=False)
    )

    save_evaluation(
        best["metrics"], best_records, output
    )

    print(f"\n{name} — Best XGBoost: {best['candidate']}")

    for key, value in best["metrics"].items():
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
