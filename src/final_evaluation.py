
"""Evaluate all five electricity demand forecasting models."""

import subprocess
import sys
import tempfile

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from . import sarima
from . import rnn

from .lstm import LSTM
from .train_lstm import load_dataset

from .train_full_lstm import (
    restore_weights,
    predict as predict_lstm,
)

from .evaluate import (
    DATA_DIR,
    DATASET_KEYS,
    load_evaluation_data,
    evaluate_forecast,
    save_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]

BASELINES = ROOT / "results" / "baselines"
LSTM_DIR = ROOT / "results" / "lstm_full"
OUTPUT_DIR = ROOT / "results" / "final_evaluation"

# Freeze the LSTM configurations selected on validation.
LSTM_RUNS = {
    "pjm": "pjm_lr0001",
    "nyis": "nyis_lr0001",
    "household": "household",
}


def read_json(path):
    return json.loads(path.read_text())


def verify_validation(dataset_id, model_name, records,
                      metrics, model_dir):

    prefix = (
        f"{dataset_id}_"
        f"{model_name.lower().replace(' ', '_')}_val"
    )

    saved = pd.read_csv(
        model_dir / f"{prefix}_predictions.csv"
    )

    saved_metrics = read_json(
        model_dir / f"{prefix}_metrics.json"
    )

    # Verify identical evaluation hours.
    np.testing.assert_array_equal(
        records["Timestamp"],
        saved["Timestamp"].to_numpy(),
    )

    # Verify actual demand and model predictions.
    for column in ["Actual", "Predicted"]:
        np.testing.assert_allclose(
            records[column],
            saved[column].to_numpy(),
            rtol=1e-6,
            atol=1e-7,
        )

    # Verify reported forecasting metrics.
    for metric in ["MSE", "RMSE", "MAE", "MAPE", "sMAPE"]:
        np.testing.assert_allclose(
            metrics[metric],
            saved_metrics[metric],
            rtol=1e-6,
            atol=1e-7,
        )

    assert metrics["Samples"] == saved_metrics["Samples"]

    print("Validation reproduction: PASSED")


def run(dataset_id, split):
    metadata_path = DATA_DIR / "metadata.json"
    metadata = read_json(metadata_path)

    name = DATASET_KEYS[dataset_id]
    info = metadata["datasets"][name]
    path = DATA_DIR / info["filename"]

    values, _ = load_dataset(
        path, info, metadata["window_lengths"]
    )

    data = load_evaluation_data(dataset_id, split)

    positions = data["positions"]
    timestamps = data["timestamps"]

    with np.load(path, allow_pickle=False) as archive:
        original_values = archive["original_values"]

    output = OUTPUT_DIR / split / dataset_id

    print(f"\nDataset: {name}")
    print(f"Split: {split}")
    print(f"Target hours: {len(positions):,}")

    results = []

    def evaluate(model_name, predictions, scaled, model_dir,
                 extra=None):

        metrics, records = evaluate_forecast(
            dataset_id,
            model_name,
            predictions,
            timestamps,
            scaled=scaled,
            split=split,
        )

        if extra:
            metrics.update(extra)

        if split == "val":
            verify_validation(
                dataset_id, model_name,
                records, metrics, model_dir,
            )

        save_evaluation(metrics, records, output)

        results.append(metrics)

        print(
            f"{model_name} | "
            f"RMSE: {metrics['RMSE']:.6f} | "
            f"MAE: {metrics['MAE']:.6f}",
            flush=True,
        )

    # --------------------------------------------------
    # 1. Seasonal Naive
    # --------------------------------------------------

    model_dir = BASELINES / "seasonal_naive" / dataset_id

    predictions = original_values[positions - 24]

    evaluate(
        "Seasonal Naive",
        predictions,
        False,
        model_dir,
    )

    # --------------------------------------------------
    # 2. SARIMA
    # --------------------------------------------------

    model_dir = BASELINES / "sarima" / dataset_id

    selected = read_json(
        model_dir / "selected_model.json"
    )

    assert selected["metrics"]["Converged"]

    if split == "val":
        start = info["train_end"]
        stop = info["val_end"]
    else:
        start = info["val_end"]
        stop = len(values)

    predictions = sarima.rolling_forecast(
        values[:start],
        values[start:stop],
        np.asarray(selected["parameters"]),
        tuple(selected["order"]),
        tuple(selected["seasonal_order"]),
    )

    evaluate(
        "SARIMA",
        predictions[positions - start],
        True,
        model_dir,
        {
            "Candidate": selected["candidate"],
            "Parameter Count": len(selected["parameters"]),
        },
    )

    
    # --------------------------------------------------
    # 3. XGBoost (isolated process to fix seg fault issue)
    # --------------------------------------------------

    model_dir = BASELINES / "xgboost" / dataset_id

    selected = read_json(
        model_dir / "selected_model.json"
    )

    window_size = selected["window_size"]

    with tempfile.TemporaryDirectory() as temp_dir:

        prediction_path = Path(temp_dir) / "predictions.npy"

        subprocess.run(
            [
                sys.executable,
                "-X", "faulthandler",
                "-m", "src.xgboost_inference",
                "--dataset", dataset_id,
                "--split", split,
                "--output", str(prediction_path),
            ],
            cwd=ROOT,
            check=True,
        )

        predictions = np.load(
            prediction_path,
            allow_pickle=False,
        )

    evaluate(
        "XGBoost",
        predictions,
        True,
        model_dir,
        {
            "Candidate": selected["candidate"],
            "Window Length": window_size,
        },
    )


    # --------------------------------------------------
    # 4. Vanilla RNN
    # --------------------------------------------------

    model_dir = BASELINES / "rnn" / dataset_id

    rnn_config = read_json(model_dir / "config.json")

    model = rnn.build_model(rnn_config["hidden_size"])

    weights = torch.load(
        model_dir / "best_weights.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(weights)

    X, _ = rnn.make_data(
        values,
        positions,
        rnn_config["window_size"],
    )

    predictions = rnn.predict(model, X).ravel()

    evaluate(
        "Vanilla RNN",
        predictions,
        True,
        model_dir,
        {
            "Parameter Count": sum(
                p.numel() for p in model.parameters()
            ),
            "Window Length": rnn_config["window_size"],
        },
    )

    # --------------------------------------------------
    # 5. NumPy LSTM
    # --------------------------------------------------

    model_dir = LSTM_DIR / LSTM_RUNS[dataset_id]

    config = read_json(model_dir / "config.json")

    # Verify that the LSTM was trained on the same data.
    signature = hashlib.sha256(
        path.read_bytes() + metadata_path.read_bytes()
    ).hexdigest()

    assert config["data_signature"] == signature

    # Verify matched recurrent training hyperparameters.
    for key in [
        "hidden_size", "window_size", "learning_rate",
        "optimizer", "epochs", "batch_size", "seed",
        "training_examples", "validation_examples",
    ]:
        assert config[key] == rnn_config[key], (
            f"RNN/LSTM configuration mismatch: {key}"
        )

    model = LSTM(
        input_size=1,
        hidden_size=config["hidden_size"],
        seed=config["seed"],
    )

    with np.load(
        model_dir / "best_weights.npz",
        allow_pickle=False,
    ) as weights:

        restore_weights(model, weights)

    predictions = predict_lstm(
        model,
        values,
        positions,
        config["window_size"],
    )

    evaluate(
        "LSTM",
        predictions,
        True,
        model_dir,
        {
            "Parameter Count": (
                4 * config["hidden_size"]
                * (config["hidden_size"] + 2)
                + config["hidden_size"] + 1
            ),
            "Window Length": config["window_size"],
            "Selected Run": LSTM_RUNS[dataset_id],
        },
    )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=[*DATASET_KEYS, "all"],
        default="all",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    args = parser.parse_args()

    datasets = (
        DATASET_KEYS if args.dataset == "all"
        else [args.dataset]
    )

    results = []

    for dataset_id in datasets:
        results.extend(run(dataset_id, args.split))

    summary = pd.DataFrame(results)

    output = OUTPUT_DIR / args.split
    output.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output / f"summary_{args.dataset}.csv",
        index=False,
    )

    print("\nEvaluation summary:\n")

    print(summary[[
        "Dataset",
        "Model",
        "MSE",
        "RMSE",
        "MAE",
        "MAPE",
        "sMAPE",
        "Samples",
        "Unit",
    ]].to_string(index=False))

    print(f"\nResults saved to {output}")
