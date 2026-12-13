
"""Match the additional full-data LSTM learning-rate experiments."""

from .rnn import run, ROOT

OUTPUT_DIR = ROOT / "results" / "baselines" / "rnn_sensitivity"

EXPERIMENTS = [
    ("pjm", 0.01, "pjm_lr01"),
    ("nyis", 0.003, "nyis_lr003"),
    ("nyis", 0.001, "nyis_lr001"),
    ("nyis", 0.0003, "nyis_lr0003"),
]


if __name__ == "__main__":

    for dataset, learning_rate, name in EXPERIMENTS:

        print(f"\n{'=' * 60}")
        print(f"Experiment: {name}")
        print(f"{'=' * 60}")

        run(
            dataset,
            learning_rate=learning_rate,
            output_dir=OUTPUT_DIR / name,
        )

    print("\nAll sensitivity experiments completed.")
