
"""Train and validate the SARIMA electricity demand baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .train_lstm import load_dataset
from .evaluate import (
    DATA_DIR,
    DATASET_KEYS,
    evaluate_forecast,
    save_evaluation,
    json_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "baselines" / "sarima"

CHUNK_SIZE = 720
MAXITER = 50

CANDIDATES = {
    "S1": ((1, 0, 0), (1, 0, 0, 24)),
    "S2": ((2, 0, 0), (1, 0, 0, 24)),
    "S3": ((1, 1, 0), (1, 0, 0, 24)),
    "S4": ((1, 0, 1), (0, 1, 0, 24)),
    "S5": ((1, 0, 0), (0, 0, 1, 24)),
}


def build_model(values, order, seasonal_order):
    return SARIMAX(
        values,
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
        simple_differencing=False,
        missing="none",
    )


def rolling_forecast(train, observations, params,
                     order, seasonal_order):
    """Forecast one hour ahead without refitting parameters."""

    state = build_model(
        train[:CHUNK_SIZE], order, seasonal_order
    ).filter(params, cov_type="none")

    # Reconstruct the state using training observations.
    for start in range(CHUNK_SIZE, len(train), CHUNK_SIZE):
        state = state.extend(train[start:start + CHUNK_SIZE])

    predictions = []

    # Predict each hour using only previous observations.
    for start in range(0, len(observations), CHUNK_SIZE):
        block = observations[start:start + CHUNK_SIZE]
        state = state.extend(block)

        forecast = state.get_prediction(
            start=0,
            end=len(block) - 1,
            dynamic=False,
            information_set="predicted",
        ).predicted_mean

        predictions.extend(forecast)

    return np.asarray(predictions)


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

    train_end = info["train_end"]
    val_end = info["val_end"]
    val_positions = positions["val"]

    train = values[:train_end]
    validation = values[train_end:val_end]

    with np.load(path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"][val_positions]

    output = OUTPUT_DIR / dataset_id
    output.mkdir(parents=True, exist_ok=True)

    results = []
    best = None
    best_records = None

    for candidate, (order, seasonal_order) in CANDIDATES.items():

        print(f"\n{name}: fitting {candidate}", flush=True)

        # Estimate parameters using training data only.
        fitted = build_model(
            train, order, seasonal_order
        ).fit(
            method="lbfgs",
            maxiter=MAXITER,
            disp=False,
            low_memory=True,
            cov_type="none",
        )

        params = np.asarray(fitted.params)
        converged = bool(
            fitted.mle_retvals.get("converged", False)
        )

        if not np.isfinite(params).all():
            raise FloatingPointError("Non-finite parameters.")

        predictions = rolling_forecast(
            train, validation, params, order, seasonal_order
        )

        # Evaluate only the common eligible target hours.
        metrics, records = evaluate_forecast(
            dataset_id,
            "SARIMA",
            predictions[val_positions - train_end],
            timestamps,
            scaled=True,
            split="val",
        )

        metrics.update({
            "Candidate": candidate,
            "Converged": converged,
            "Parameter Count": len(params),
        })

        result = {
            "candidate": candidate,
            "order": order,
            "seasonal_order": seasonal_order,
            "parameters": params.tolist(),
            "statsmodels_version": statsmodels.__version__,
            "metrics": json_metrics(metrics),
        }

        results.append(result)

        print(
            f"{candidate} | Converged: {converged} | "
            f"RMSE: {metrics['RMSE']:.6f}",
            flush=True,
        )

        # Select the best converged model.
        if converged and (
            best is None
            or metrics["RMSE"] < best["metrics"]["RMSE"]
        ):
            best = result
            best_records = records

        (output / "grid_results.json").write_text(
            json.dumps(results, indent=4, allow_nan=False)
        )

    if best is None:
        raise RuntimeError("No SARIMA candidate converged.")

    # Save the selected parameters and validation results.
    (output / "selected_model.json").write_text(
        json.dumps(best, indent=4, allow_nan=False)
    )

    save_evaluation(best["metrics"], best_records, output)

    print(f"\n{name} — Best SARIMA: {best['candidate']}")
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
