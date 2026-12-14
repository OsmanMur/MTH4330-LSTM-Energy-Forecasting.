
"""Run saved XGBoost inference in an isolated process."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from .xgboost import make_features
from .evaluate import DATA_DIR, DATASET_KEYS, load_evaluation_data

ROOT = Path(__file__).resolve().parents[1]


def run(dataset_id, split, output):
    metadata = json.loads(
        (DATA_DIR / "metadata.json").read_text()
    )

    info = metadata["datasets"][DATASET_KEYS[dataset_id]]

    model_dir = (
        ROOT / "results" / "baselines"
        / "xgboost" / dataset_id
    )

    selected = json.loads(
        (model_dir / "selected_model.json").read_text()
    )

    with np.load(
        DATA_DIR / info["filename"], allow_pickle=False
    ) as archive:
        values = archive["scaled_values"]

    data = load_evaluation_data(dataset_id, split)

    X, _ = make_features(
        values,
        data["positions"],
        selected["window_size"],
    )

    model = xgb.XGBRegressor()
    model.load_model(str(model_dir / "model.json"))
    model.set_params(n_jobs=2)

    predictions = model.predict(X)

    np.save(output, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    run(args.dataset, args.split, args.output)
