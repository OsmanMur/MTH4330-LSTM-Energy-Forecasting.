
"""Visualize final test performance across all forecasting models."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    ROOT / "results" / "final_evaluation"
    / "test" / "summary_all.csv"
)

OUTPUT_DIR = ROOT / "figures" / "final_evaluation"

MODELS = [
    "Seasonal Naive",
    "SARIMA",
    "XGBoost",
    "Vanilla RNN",
    "LSTM",
]

METRICS = ["MSE", "RMSE", "MAE", "MAPE"]

COLORS = [
    "gray",
    "green",
    "darkorange",
    "purple",
    "royalblue",
]


def plot_results(df, dataset):

    data = (
        df[df["Dataset"] == dataset]
        .set_index("Model")
        .loc[MODELS]
    )

    unit = data["Unit"].iloc[0]

    units = {
        "MSE": f"{unit}²",
        "RMSE": unit,
        "MAE": unit,
        "MAPE": "%",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for ax, metric in zip(axes.flat, METRICS):

        bars = ax.barh(
            data.index,
            data[metric],
            color=COLORS,
            alpha=0.85,
        )

        ax.invert_yaxis()

        ax.set_title(metric, fontweight="bold")
        ax.set_xlabel(units[metric])

        ax.bar_label(
            bars,
            fmt="%.4g",
            padding=5,
            fontsize=9,
        )

        ax.set_xlim(0, data[metric].max() * 1.25)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle(
        f"{dataset} — Final Test Performance",
        fontsize=17,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    path = OUTPUT_DIR / f"{dataset.lower()}_test_comparison.png"

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {path.name}")


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(RESULTS_PATH)

    for dataset in ["PJM", "NYIS", "Household"]:
        plot_results(results, dataset)
