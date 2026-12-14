
"""Compare all five forecasts around peak test demand."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "final_evaluation" / "test"
OUTPUT_DIR = ROOT / "figures" / "final_evaluation"

DATASETS = {
    "pjm": ("PJM", "MW"),
    "nyis": ("NYIS", "MWh"),
    "household": ("Household", "kW"),
}

MODELS = {
    "seasonal_naive": ("Seasonal Naive", "gray"),
    "sarima": ("SARIMA", "green"),
    "xgboost": ("XGBoost", "darkorange"),
    "vanilla_rnn": ("Vanilla RNN", "purple"),
    "lstm": ("NumPy LSTM", "royalblue"),
}


def load_predictions(dataset_id, model):
    path = (
        DATA_DIR / dataset_id
        / f"{dataset_id}_{model}_test_predictions.csv"
    )

    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], unit="ns"
    )

    return df.set_index("Timestamp").sort_index()


def analyze_peak(dataset_id):
    name, unit = DATASETS[dataset_id]

    forecasts = {
        model: load_predictions(dataset_id, model)
        for model in MODELS
    }

    actual = forecasts["lstm"]["Actual"]

    # Verify that all models use identical target hours.
    for df in forecasts.values():
        pd.testing.assert_index_equal(actual.index, df.index)
        np.testing.assert_allclose(actual, df["Actual"])

    # Select the highest observed test demand.
    peak_time = actual.idxmax()

    hours = pd.date_range(
        start=peak_time - pd.Timedelta(hours=24),
        end=peak_time + pd.Timedelta(hours=24),
        freq="h",
    )

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        hours,
        actual.reindex(hours),
        color="black",
        linewidth=2.5,
        label="Actual demand",
    )

    for model, (label, color) in MODELS.items():
        predictions = forecasts[model]["Predicted"]

        ax.plot(
            hours,
            predictions.reindex(hours),
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=label,
        )

    ax.axvline(
        peak_time,
        color="black",
        linestyle=":",
        alpha=0.5,
        label="Peak hour",
    )

    ax.set_title(f"{name} — Peak Demand Forecast Comparison")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Electricity demand ({unit})")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{dataset_id}_peak_demand.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Compare prediction errors at the actual peak.
    peak_demand = actual.loc[peak_time]
    rows = []

    for model, (label, _) in MODELS.items():
        prediction = forecasts[model].loc[
            peak_time, "Predicted"
        ]

        rows.append({
            "Dataset": name,
            "Peak Timestamp": peak_time,
            "Model": label,
            "Actual": peak_demand,
            "Predicted": prediction,
            "Absolute Error": abs(peak_demand - prediction),
            "Unit": unit,
        })

    results = pd.DataFrame(rows)

    print(f"\n{name} — Peak Demand Analysis")
    print(f"Peak timestamp: {peak_time}")
    print(f"Actual demand: {peak_demand:.4f} {unit}")

    print(results[[
        "Model", "Predicted", "Absolute Error"
    ]].to_string(index=False))

    return results


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.concat(
        [analyze_peak(dataset) for dataset in DATASETS],
        ignore_index=True,
    )

    results.to_csv(
        OUTPUT_DIR / "peak_summary.csv",
        index=False,
    )

    print(f"\nResults saved to {OUTPUT_DIR}")
