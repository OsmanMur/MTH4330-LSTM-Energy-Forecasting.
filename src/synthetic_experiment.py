
"""Evaluate the custom LSTM on a synthetic periodic signal."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from .lstm import LSTM
from .optimizers import Adam


def main():

    # Generate 1,200 hourly observations.
    hours = np.arange(1200)

    # A periodic signal with a 24-hour cycle.
    values = 0.5 + 0.4 * np.sin(
        2 * np.pi * hours / 24
    )

    window_size = 24
    hidden_size = 8
    epochs = 10
    learning_rate = 0.001

    # Chronological 70/15/15 split.
    train_end = int(len(values) * 0.70)
    val_end = int(len(values) * 0.85)

    train_positions = np.arange(
        window_size, train_end
    )

    val_positions = np.arange(
        train_end, val_end
    )

    test_positions = np.arange(
        val_end, len(values)
    )

    model = LSTM(
        input_size=1,
        hidden_size=hidden_size,
        seed=42,
    )

    optimizer = Adam(
        learning_rate=learning_rate
    )

    def evaluate(positions):
        predictions = []

        for t in positions:
            window = values[t - window_size:t]

            prediction, _, _ = (
                model.forward_sequence(window)
            )

            predictions.append(prediction)

        predictions = np.asarray(predictions)

        mse = np.mean(
            (predictions - values[positions]) ** 2
        )

        return mse, predictions

    train_history = []
    val_history = []

    # Measure performance before training
    initial_val_mse, _ = evaluate(val_positions)

    print(
        f"Initial validation MSE: "
        f"{initial_val_mse:.8f}"
    )

    for epoch in range(1, epochs + 1):
        for t in train_positions:
            window = values[t - window_size:t]
            actual = float(values[t])

            prediction, hidden, caches = (
                model.forward_sequence(window)
            )

            gradients = model.backward_sequence(
                prediction,
                actual,
                hidden,
                caches,
            )

            optimizer.step(model, gradients)

        train_mse, _ = evaluate(train_positions)
        val_mse, _ = evaluate(val_positions)

        train_history.append(train_mse)
        val_history.append(val_mse)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train MSE: {train_mse:.8f} | "
            f"Validation MSE: {val_mse:.8f}"
        )

    # Evaluate the final model on unseen data.
    test_mse, predictions = evaluate(test_positions)

    test_rmse = np.sqrt(test_mse)

    test_mae = np.mean(
        np.abs(predictions - values[test_positions])
    )

    # Compare against a persistence baseline.
    persistence = values[test_positions - 1]

    persistence_mse = np.mean(
        (persistence - values[test_positions]) ** 2
    )

    print(f"\nTest MSE: {test_mse:.8f}")
    print(f"Test RMSE: {test_rmse:.8f}")
    print(f"Test MAE: {test_mae:.8f}")
    print(f"Persistence MSE: {persistence_mse:.8f}")

    figures_dir = (
        Path(__file__).resolve().parents[1]
        / "figures"
    )

    figures_dir.mkdir(exist_ok=True)

    # Plot actual and predicted values.
    plt.figure(figsize=(12, 5))

    plt.plot(
        test_positions,
        values[test_positions],
        label="Actual",
    )

    plt.plot(
        test_positions,
        predictions,
        linestyle="--",
        label="LSTM prediction",
    )

    plt.xlabel("Hour")
    plt.ylabel("Synthetic demand")
    plt.title("Synthetic Sine-Wave Forecasting")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figures_dir / "synthetic_predictions.png",
        dpi=200,
    )

    plt.close()

    # Plot learning curves.
    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, epochs + 1),
        train_history,
        label="Training MSE",
    )

    plt.plot(
        range(1, epochs + 1),
        val_history,
        label="Validation MSE",
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Synthetic Experiment Learning Curves")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figures_dir / "synthetic_learning_curve.png",
        dpi=200,
    )

    plt.close()


if __name__ == "__main__":
    main()
