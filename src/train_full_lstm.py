
"""Full-data training and validation of the NumPy LSTM."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .lstm import LSTM
from .optimizers import Adam
from .train_lstm import load_dataset, METADATA_PATH, DATASET_KEYS
from .evaluate import evaluate_forecast, save_evaluation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "lstm_full"
FIGURES_DIR = ROOT / "figures" / "lstm_full"

CONFIGS = {
    "pjm": {
        "hidden_size": 4,
        "learning_rate": 0.01,
        "epochs": 15,
    },
    "nyis": {
        "hidden_size": 4,
        "learning_rate": 0.003,
        "epochs": 20,
    },
    "household": {
        "hidden_size": 16,
        "learning_rate": 0.003,
        "epochs": 14,
    },
}

PARAMETERS = [
    "Wf", "Wi", "Wc", "Wo",
    "bf", "bi", "bc", "bo",
    "Wy", "by",
]


def get_weights(model):
    return {
        name: np.asarray(getattr(model, name)).copy()
        for name in PARAMETERS
    }


def restore_weights(model, weights):
    for name in PARAMETERS:
        value = np.asarray(weights[name]).copy()
        setattr(model, name, float(value) if name == "by" else value)


def predict(model, values, positions, window_size):
    return np.array([
        model.forward_sequence(
            values[index - window_size:index]
        )[0]
        for index in positions
    ])


def save_checkpoint(path, model, optimizer, best_weights,
                    history, config):

    payload = {
        "config": np.array(json.dumps(config, sort_keys=True)),
        "history": np.asarray(history),
        "optimizer_t": np.array(optimizer.t),
    }

    for name in PARAMETERS:
        payload[f"last_{name}"] = getattr(model, name)
        payload[f"best_{name}"] = best_weights[name]
        payload[f"adam_m_{name}"] = optimizer.m[name]
        payload[f"adam_v_{name}"] = optimizer.v[name]

    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, config):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(saved["config"].item()) != config:
            raise ValueError("Checkpoint configuration mismatch.")

        restore_weights(model, {
            name: saved[f"last_{name}"]
            for name in PARAMETERS
        })

        best_weights = {
            name: saved[f"best_{name}"].copy()
            for name in PARAMETERS
        }

        optimizer.t = int(saved["optimizer_t"].item())

        optimizer.m = {
            name: saved[f"adam_m_{name}"].copy()
            for name in PARAMETERS
        }

        optimizer.v = {
            name: saved[f"adam_v_{name}"].copy()
            for name in PARAMETERS
        }

        history = saved["history"].tolist()

    return history, best_weights


def train_full(dataset_id, smoke=False, learning_rate=None, run_id=None):
    metadata = json.loads(METADATA_PATH.read_text())
    dataset_name = DATASET_KEYS[dataset_id]
    info = metadata["datasets"][dataset_name]
    archive_path = METADATA_PATH.parent / info["filename"]

    values, positions = load_dataset(
        archive_path, info, metadata["window_lengths"]
    )

    train_positions = positions["train"]
    val_positions = positions["val"]

    config = {
        **CONFIGS[dataset_id],
        "dataset": dataset_name,
        "window_size": 24,
        "optimizer": "adam",
        "seed": 42,
        "batch_size": 1,
        "numpy_version": np.__version__,
        "data_signature": hashlib.sha256(
            archive_path.read_bytes()
            + METADATA_PATH.read_bytes()
        ).hexdigest(),
    }
    if learning_rate is not None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        config["learning_rate"] = learning_rate
    if smoke:
        train_positions = train_positions[:64]
        config["epochs"] = 2

    config["training_examples"] = len(train_positions)
    config["validation_examples"] = len(val_positions)

    run_name = dataset_id

    if run_id:
        run_name += f"_{run_id}"
    elif learning_rate is not None:
        run_name += f"_lr{learning_rate}"

    if smoke:
        run_name += "_smoke"
    run_dir = OUTPUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = run_dir / "checkpoint.npz"

    model = LSTM(
        input_size=1,
        hidden_size=config["hidden_size"],
        seed=config["seed"],
    )

    optimizer = Adam(
        learning_rate=config["learning_rate"]
    )

    parameter_count = sum(
        np.asarray(getattr(model, name)).size
        for name in PARAMETERS
    )

    history = []
    best_weights = None
    best_mse = float("inf")

    if checkpoint_path.exists():
        history, best_weights = load_checkpoint(
            checkpoint_path, model, optimizer, config
        )
        best_mse = min(row[2] for row in history)
        print(f"Resuming after epoch {len(history)}")

    print(f"\nDataset: {dataset_name}")
    print(f"Training examples: {len(train_positions):,}")
    print(f"Validation examples: {len(val_positions):,}")
    print(f"Parameters: {parameter_count}")
    print(f"Configuration: {config}", flush=True)

    window_size = config["window_size"]

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        training_error = 0.0

        for index in train_positions:
            window = values[index - window_size:index]
            actual = float(values[index])

            prediction, hidden, caches = model.forward_sequence(
                window
            )

            training_error += (prediction - actual) ** 2

            gradients = model.backward_sequence(
                prediction, actual, hidden, caches
            )

            optimizer.step(model, gradients)

        train_mse = training_error / len(train_positions)

        val_predictions = predict(
            model, values, val_positions, window_size
        )

        val_mse = float(np.mean(
            (val_predictions - values[val_positions]) ** 2
        ))

        if not np.isfinite([train_mse, val_mse]).all():
            raise FloatingPointError("Non-finite loss detected.")

        history.append([epoch, train_mse, val_mse])

        if val_mse < best_mse:
            best_mse = val_mse
            best_weights = get_weights(model)

        save_checkpoint(
            checkpoint_path, model, optimizer,
            best_weights, history, config
        )

        np.savetxt(
            run_dir / "loss_history.csv",
            history,
            delimiter=",",
            header="epoch,training_mse,validation_mse",
            comments="",
            fmt=["%d", "%.12g", "%.12g"],
        )

        elapsed = time.perf_counter() - start

        print(
            f"Epoch {epoch}/{config['epochs']} | "
            f"Train MSE: {train_mse:.8f} | "
            f"Val MSE: {val_mse:.8f} | "
            f"Time: {elapsed:.1f}s",
            flush=True,
        )

    # Restore the model with the lowest validation loss.
    restore_weights(model, best_weights)

    best_epoch = int(min(history, key=lambda row: row[2])[0])

    val_predictions = predict(
        model, values, val_positions, window_size
    )

    np.testing.assert_allclose(
        np.mean((val_predictions - values[val_positions]) ** 2),
        best_mse,
        rtol=1e-9,
        atol=1e-12,
    )

    with np.load(archive_path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"][val_positions]

    metrics, records = evaluate_forecast(
        dataset_id,
        "LSTM",
        val_predictions,
        timestamps,
        scaled=True,
        split="val",
    )

    metrics["Parameter Count"] = parameter_count
    metrics["Best Epoch"] = best_epoch
    metrics["Normalized Validation MSE"] = best_mse

    save_evaluation(metrics, records, run_dir)

    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    np.savez_compressed(
        run_dir / "best_weights.npz",
        **best_weights,
    )

    print("\nBest validation results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    if not smoke:
        save_figures(run_name, history, records, best_epoch, info["unit"])


def save_figures(dataset_id, history, records, best_epoch, unit):
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    history = np.asarray(history)

    # Learning curve
    plt.figure(figsize=(9, 5))
    plt.plot(history[:, 0], history[:, 1], label="Training MSE")
    plt.plot(history[:, 0], history[:, 2], label="Validation MSE")
    plt.axvline(
        best_epoch, linestyle="--",
        color="gray", label="Best epoch"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Normalized MSE")
    plt.title(f"{dataset_id.upper()} — LSTM Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"{dataset_id}_learning_curve.png",
        dpi=300,
    )
    plt.close()

    # Actual versus predicted demand: first 72 calendar hours.
    timestamps = records["Timestamp"].astype("datetime64[ns]")
    hours = timestamps[0] + np.arange(72).astype("timedelta64[h]")

    actual = np.full(72, np.nan)
    predicted = np.full(72, np.nan)

    indices = np.searchsorted(timestamps, hours)
    valid = indices < len(timestamps)
    valid[valid] = timestamps[indices[valid]] == hours[valid]

    actual[valid] = records["Actual"][indices[valid]]
    predicted[valid] = records["Predicted"][indices[valid]]

    plt.figure(figsize=(12, 5))
    plt.plot(hours, actual, color="black", label="Actual")
    plt.plot(hours, predicted, linestyle="--", label="LSTM")
    plt.ylabel(unit)
    plt.xlabel("Time")
    plt.title(f"{dataset_id.upper()} — Validation Forecast")
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"{dataset_id}_validation_forecast.png",
        dpi=300,
    )
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", required=True, choices=CONFIGS
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--run-id", type=str)

    args = parser.parse_args()

    train_full(
        args.dataset,
        smoke=args.smoke,
        learning_rate=args.learning_rate,
        run_id=args.run_id,
    )
