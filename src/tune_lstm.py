
"""Stage 1: Tune optimizer and learning rate."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .train_lstm import (
    load_dataset,
    evenly_spaced,
    train,
    save_results,
    DATASET_KEYS,
    METADATA_PATH,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASET_KEYS,
    )

    args = parser.parse_args()

    metadata = json.loads(
        METADATA_PATH.read_text()
    )

    dataset_name = DATASET_KEYS[args.dataset]
    dataset = metadata["datasets"][dataset_name]

    archive_path = (
        METADATA_PATH.parent / dataset["filename"]
    )

    values, positions = load_dataset(
        archive_path,
        dataset,
        metadata["window_lengths"],
    )

    training_positions = evenly_spaced(
        positions["train"], 2048
    )

    validation_positions = evenly_spaced(
        positions["val"], 512
    )

    candidates = [
        ("sgd", 0.001),
        ("sgd", 0.01),
        ("sgd", 0.03),
        ("adam", 0.0001),
        ("adam", 0.001),
        ("adam", 0.003),
        ("adam", 0.01),
    ]

    results = []

    for index, (optimizer, lr) in enumerate(
        candidates, start=1
    ):

        run_id = (
            f"stage1_{optimizer}_lr{lr}_h4_w24"
        )

        config = {
            "dataset": dataset_name,
            "window_size": 24,
            "hidden_size": 4,
            "epochs": 5,
            "learning_rate": lr,
            "optimizer": optimizer,
            "seed": metadata["seed"],
            "training_examples": len(training_positions),
            "validation_examples": len(validation_positions),
            "run_id": run_id,
        }

        print("\n" + "=" * 60)

        print(
            f"Experiment {index}/{len(candidates)} | "
            f"{dataset_name} | "
            f"{optimizer.upper()} | LR={lr}"
        )

        start = time.perf_counter()

        try:
            history = train(
                values,
                training_positions,
                validation_positions,
                config,
            )

        except FloatingPointError as error:
            print(f"Experiment failed: {error}")

            results.append({
                **config,
                "best_epoch": "",
                "best_validation_mse": float("inf"),
                "final_validation_mse": float("inf"),
                "runtime_seconds": (
                    time.perf_counter() - start
                ),
                "status": "failed",
            })

            continue

        runtime = time.perf_counter() - start

        best_epoch = min(
            history,
            key=lambda row: row[2],
        )

        result = {
            **config,
            "best_epoch": best_epoch[0],
            "best_validation_mse": best_epoch[2],
            "final_validation_mse": history[-1][2],
            "runtime_seconds": runtime,
            "status": "success",
        }

        results.append(result)

        save_results(
            args.dataset,
            config,
            history,
        )

        print(
            f"Best validation MSE: "
            f"{best_epoch[2]:.8f}"
        )

        print(f"Runtime: {runtime:.2f} seconds")

    # Rank configurations by validation performance
    results.sort(
        key=lambda row: row["best_validation_mse"]
    )

    RESULTS_DIR.mkdir(exist_ok=True)

    output_path = (
        RESULTS_DIR
        / f"{args.dataset}_stage1_summary.csv"
    )

    with output_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("STAGE 1 RESULTS — RANKED BY VALIDATION MSE")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(
            f"{rank}. "
            f"{result['optimizer'].upper():4s} | "
            f"LR={result['learning_rate']:<7} | "
            f"Best Val MSE="
            f"{result['best_validation_mse']:.8f} | "
            f"Epoch={result['best_epoch']} | "
            f"Time={result['runtime_seconds']:.2f}s"
        )

    print(f"\nSaved summary: {output_path}")


if __name__ == "__main__":
    main()
