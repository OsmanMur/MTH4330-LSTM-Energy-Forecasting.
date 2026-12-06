"""Train the NumPy LSTM on a prepared hourly demand archive."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .lstm import LSTM
from .optimizers import Adam


ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "metadata.json"
RESULTS_DIR = ROOT / "results"
DATASET_KEYS = {"pjm": "PJM", "nyis": "NYIS", "household": "Household"}


def load_dataset(archive_path, dataset, window_lengths):
    """Verify archived scaling and split eligibility before returning training data."""
    with np.load(archive_path) as archive:
        raw = archive["original_values"]
        values = archive["scaled_values"]
        timestamps = archive["timestamps"]
        train_end, val_end = dataset["train_end"], dataset["val_end"]
        expected_shape = (dataset["total_hours"],)
        if raw.shape != expected_shape or values.shape != expected_shape:
            raise ValueError(f"{archive_path.name}: demand arrays disagree with metadata")
        if timestamps.shape != expected_shape or not np.all(np.diff(timestamps) == 3_600_000_000_000):
            raise ValueError(f"{archive_path.name}: expected consecutive hourly timestamps")
        if not 0 < train_end < val_end < len(values):
            raise ValueError(f"{archive_path.name}: invalid chronological split boundaries")

        minimum = float(np.nanmin(raw[:train_end]))
        maximum = float(np.nanmax(raw[:train_end]))
        scale = maximum - minimum
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{archive_path.name}: invalid training demand range")
        np.testing.assert_allclose(
            [minimum, maximum, scale],
            [dataset["scaler"][key] for key in ("data_min", "data_max", "data_range")],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            values, (raw - minimum) / scale, rtol=1e-12, atol=1e-12, equal_nan=True
        )

        split_bounds = {
            "train": (0, train_end),
            "val": (train_end, val_end),
            "test": (val_end, len(values)),
        }
        finite = np.isfinite(values)
        for window_size in window_lengths:
            # Include the target as well as the hours preceding it.
            complete_windows = np.lib.stride_tricks.sliding_window_view(
                finite, window_size + 1
            ).all(axis=1)
            complete_targets = np.flatnonzero(complete_windows) + window_size
            for split, (start, stop) in split_bounds.items():
                eligible = complete_targets[(complete_targets >= start) & (complete_targets < stop)]
                np.testing.assert_array_equal(archive[f"eligible_{window_size}_{split}"], eligible)

        positions = {}
        longest_window = max(window_lengths)
        for split in split_bounds:
            common = archive[f"{split}_positions"]
            # A complete longest window includes all shorter histories at the same target.
            np.testing.assert_array_equal(common, archive[f"eligible_{longest_window}_{split}"])
            if common.size != dataset["common_sample_counts"][split]:
                raise ValueError(f"{archive_path.name}: incorrect count of common {split} targets")
            if split != "test":
                if not common.size:
                    raise ValueError(f"{archive_path.name}: no common {split} targets")
                positions[split] = common

    return values, positions


def evenly_spaced(positions, limit):
    if len(positions) <= limit:
        return positions
    indices = np.linspace(0, len(positions) - 1, limit, dtype=int)
    return positions[indices]


def train(values, training_positions, validation_positions, config):
    model = LSTM(input_size=1, hidden_size=config["hidden_size"], seed=config["seed"])
    window_size = config["window_size"]
    history = []

    optimizer_name = config.get("optimizer", "sgd")

    optimizer = (
        Adam(learning_rate=config["learning_rate"])
        if optimizer_name == "adam"
        else None
    )

    for epoch in range(1, config["epochs"] + 1):
        training_error = 0.0
        for target_index in training_positions:
            window = values[target_index - window_size:target_index]
            actual = float(values[target_index])
            prediction, hidden_state, caches = model.forward_sequence(window)
            training_error += (prediction - actual) ** 2
            gradients = model.backward_sequence(prediction, actual, hidden_state, caches)
            if optimizer_name == "adam":
                optimizer.step(model, gradients)
            else:
                model.update_parameters(
                    gradients, config["learning_rate"]
                )

        validation_error = 0.0
        for target_index in validation_positions:
            window = values[target_index - window_size:target_index]
            prediction, _, _ = model.forward_sequence(window)
            validation_error += (prediction - float(values[target_index])) ** 2

        training_mse = training_error / len(training_positions)
        validation_mse = validation_error / len(validation_positions)
        if not np.isfinite([training_mse, validation_mse]).all():
            raise FloatingPointError(f"{config['dataset']}: non-finite loss in epoch {epoch}")
        history.append((epoch, training_mse, validation_mse))
        print(f"{config['dataset']} epoch {epoch}/{config['epochs']} | "
              f"Online training MSE: {training_mse:.6f} | Validation MSE: {validation_mse:.6f}")

    return history


def save_results(dataset_id, config, history):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = config.get("run_id")
    prefix = (
        f"{dataset_id}_{run_id}"
        if run_id
        else dataset_id
    )
    history_path = RESULTS_DIR / f"{prefix}_loss_history.csv"
    config_path = RESULTS_DIR / f"{prefix}_config.json"

    with history_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch", "training_mse", "validation_mse", "window_hours", "hidden_size",
            "seed", "learning_rate", "training_examples", "validation_examples",
        ])
        run_settings = [
            config[key] for key in (
                "window_size", "hidden_size", "seed", "learning_rate",
                "training_examples", "validation_examples",
            )
        ]
        for epoch, training_mse, validation_mse in history:
            writer.writerow([epoch, training_mse, validation_mse, *run_settings])

    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {history_path.relative_to(ROOT)} and {config_path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASET_KEYS)
    parser.add_argument("--window-size", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument(
        "--optimizer",
        choices=["sgd", "adam"],
        default="sgd",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique identifier for saving experiment results",
    )
    parser.add_argument("--seed", type=int, help="defaults to the seed in metadata.json")
    parser.add_argument("--max-training-targets", type=int, default=2048)
    parser.add_argument("--max-validation-targets", type=int, default=512)
    args = parser.parse_args()

    if min(args.hidden_size, args.epochs, args.max_training_targets, args.max_validation_targets) < 1:
        parser.error("hidden size, epochs, and target limits must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")

    metadata = json.loads(METADATA_PATH.read_text())
    window_lengths = metadata["window_lengths"]
    if args.window_size not in window_lengths:
        parser.error(f"window size must be one of {window_lengths}")

    dataset_name = DATASET_KEYS[args.dataset]
    dataset = metadata["datasets"][dataset_name]
    archive_path = METADATA_PATH.parent / dataset["filename"]
    values, positions = load_dataset(archive_path, dataset, window_lengths)
    training_positions = evenly_spaced(positions["train"], args.max_training_targets)
    validation_positions = evenly_spaced(positions["val"], args.max_validation_targets)
    config = {
        **vars(args),
        "dataset": dataset_name,
        "archive": str(archive_path.relative_to(ROOT)),
        "metadata": str(METADATA_PATH.relative_to(ROOT)),
        "seed": metadata["seed"] if args.seed is None else args.seed,
        "input_features": 1,
        "forecast_horizon_hours": 1,
        "original_unit": dataset["unit"],
        "train_end": dataset["train_end"],
        "val_end": dataset["val_end"],
        "scaler": dataset["scaler"],
        "target_selection": "Evenly spaced subset of each common eligible split, in chronological order",
        "training_examples": len(training_positions),
        "validation_examples": len(validation_positions),
        "numpy_version": np.__version__,
    }
    history = train(values, training_positions, validation_positions, config)
    save_results(args.dataset, config, history)


if __name__ == "__main__":
    main()
