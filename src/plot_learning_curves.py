
"""Compare RNN and LSTM learning curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures" / "final_evaluation"

LSTM_RUNS = {
    "pjm": "pjm_lr0001",
    "nyis": "nyis_lr0001",
    "household": "household",
}


def plot_learning_curves(dataset):

    lstm = pd.read_csv(
        RESULTS / "lstm_full" / LSTM_RUNS[dataset]
        / "loss_history.csv"
    )

    rnn = pd.read_csv(
        RESULTS / "baselines" / "rnn" / dataset
        / "loss_history.csv"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, name, data, epoch, train, val in [
        (axes[0], "NumPy LSTM", lstm,
         "epoch", "training_mse", "validation_mse"),
        (axes[1], "Vanilla RNN", rnn,
         "Epoch", "Training MSE", "Validation MSE"),
    ]:

        best = data.loc[data[val].idxmin()]

        ax.plot(
            data[epoch], data[train],
            label="Training MSE",
            color="royalblue",
        )

        ax.plot(
            data[epoch], data[val],
            label="Validation MSE",
            color="darkorange",
        )

        ax.axvline(
            best[epoch],
            color="gray",
            linestyle="--",
            label=f"Best epoch: {int(best[epoch])}",
        )

        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normalized MSE")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.2)

    # Use identical vertical scales for a fair comparison.
    lower = min(ax.get_ylim()[0] for ax in axes)
    upper = max(ax.get_ylim()[1] for ax in axes)

    for ax in axes:
        ax.set_ylim(lower, upper)

    fig.suptitle(
        f"{dataset.upper()} — RNN vs. LSTM Learning Curves"
    )

    fig.tight_layout()

    path = OUTPUT / f"{dataset}_learning_curves.png"

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {path.name}")


if __name__ == "__main__":

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for dataset in LSTM_RUNS:
        plot_learning_curves(dataset)
