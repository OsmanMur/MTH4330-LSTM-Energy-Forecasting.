
"""Full-data training of the vanilla RNN baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .train_lstm import load_dataset
from .evaluate import (
    DATA_DIR,
    DATASET_KEYS,
    evaluate_forecast,
    save_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "baselines" / "rnn"

SEED = 42
WINDOW_SIZE = 24

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

CONFIGS = {
    "pjm": {
        "hidden_size": 4,
        "learning_rate": 0.0001,
        "optimizer": "adam",
        "epochs": 15,
    },
    "nyis": {
        "hidden_size": 4,
        "learning_rate": 0.0001,
        "optimizer": "adam",
        "epochs": 20,
    },
    "household": {
        "hidden_size": 16,
        "learning_rate": 0.003,
        "optimizer": "adam",
        "epochs": 14,
    },
}

class VanillaRNN(nn.Module):
    """Single recurrent layer with a linear prediction head."""

    def __init__(self, hidden_size):
        super().__init__()

        self.hidden_size = hidden_size

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=1,
            nonlinearity="tanh",
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, 1)

        for name, parameter in self.named_parameters():
            if "weight" in name:
                nn.init.normal_(parameter, mean=0, std=0.1)
            else:
                nn.init.zeros_(parameter)

    def forward(self, x):
        h0 = x.new_zeros(1, x.shape[0], self.hidden_size)
        _, hidden = self.rnn(x, h0)

        return self.fc(hidden[-1])


def build_model(hidden_size):
    torch.manual_seed(SEED)
    return VanillaRNN(hidden_size).double()


def make_data(values, positions, window_size=WINDOW_SIZE):
    windows = np.lib.stride_tricks.sliding_window_view(
        values, window_size
    )

    X = windows[positions - window_size]
    y = values[positions]

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    return (
        torch.tensor(X[..., None], dtype=torch.float64),
        torch.tensor(y[:, None], dtype=torch.float64),
    )


def predict(model, X):
    model.eval()

    with torch.no_grad():
        predictions = torch.cat([
            model(batch)
            for batch in X.split(512)
        ])

    return predictions.numpy()


def train_model(X_train, y_train, X_val, y_val,
                config, output):

    model = build_model(config["hidden_size"])

    if config["optimizer"] == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
        )

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=1,
        shuffle=False,
        generator=torch.Generator().manual_seed(SEED),
    )

    loss_fn = nn.MSELoss()

    history = []
    best_mse = float("inf")
    best_weights = None
    best_epoch = 0

    checkpoint = output / "checkpoint.pt"

    # Resume after the last completed epoch if interrupted.
    if checkpoint.exists():
        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        if saved["config"] != config:
            raise ValueError("Checkpoint configuration mismatch.")

        model.load_state_dict(saved["last_weights"])
        optimizer.load_state_dict(saved["optimizer_state"])

        history = saved["history"]
        best_weights = saved["best_weights"]
        best_mse = saved["best_mse"]
        best_epoch = saved["best_epoch"]

        print(f"Resuming after epoch {len(history)}")

    for epoch in range(len(history) + 1, config["epochs"] + 1):

        model.train()
        total_loss = 0.0

        # Chronological, single-example training.
        for X, y in loader:

            optimizer.zero_grad()

            prediction = model(X)
            loss = loss_fn(prediction, y)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_mse = total_loss / len(X_train)

        val_predictions = predict(model, X_val)
        val_mse = float(np.mean(
            (val_predictions - y_val.numpy()) ** 2
        ))

        if not np.isfinite(val_mse):
            raise FloatingPointError("Non-finite validation loss.")

        history.append({
            "Epoch": epoch,
            "Training MSE": train_mse,
            "Validation MSE": val_mse,
        })

        # Retain the best validation model.
        if val_mse < best_mse:
            best_mse = val_mse
            best_epoch = epoch
            best_weights = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

        # Save progress after every epoch.
        temporary = output / "checkpoint.tmp"

        torch.save({
            "config": config,
            "last_weights": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_weights": best_weights,
            "best_epoch": best_epoch,
            "best_mse": best_mse,
            "history": history,
        }, temporary)

        temporary.replace(checkpoint)

        pd.DataFrame(history).to_csv(
            output / "loss_history.csv", index=False
        )

        print(
            f"Epoch {epoch}/{config['epochs']} | "
            f"Train MSE: {train_mse:.8f} | "
            f"Val MSE: {val_mse:.8f}",
            flush=True,
        )

    model.load_state_dict(best_weights)

    torch.save(best_weights, output / "best_weights.pt")

    return model, best_epoch, best_mse


def run(dataset_id, *, learning_rate=None, output_dir=None):
    metadata = json.loads(
        (DATA_DIR / "metadata.json").read_text()
    )

    name = DATASET_KEYS[dataset_id]
    info = metadata["datasets"][name]
    path = DATA_DIR / info["filename"]

    values, positions = load_dataset(
        path, info, metadata["window_lengths"]
    )

    X_train, y_train = make_data(
        values, positions["train"]
    )

    X_val, y_val = make_data(
        values, positions["val"]
    )

    config = {
        **CONFIGS[dataset_id],
        "dataset": name,
        "window_size": WINDOW_SIZE,
        "seed": SEED,
        "batch_size": 1,
        "training_examples": len(X_train),
        "validation_examples": len(X_val),
        "torch_version": str(torch.__version__),
    }

    if learning_rate is not None:
        config["learning_rate"] = learning_rate

    output = (
        OUTPUT_DIR / dataset_id
        if output_dir is None
        else Path(output_dir)
    )
    output.mkdir(parents=True, exist_ok=True)

    print(f"\nDataset: {name}")
    print(f"Training samples: {len(X_train):,}")
    print(f"Validation samples: {len(X_val):,}")
    print(config)

    model, best_epoch, best_mse = train_model(
        X_train, y_train, X_val, y_val,
        config, output
    )

    predictions = predict(model, X_val).ravel()

    # Verify that the restored model reproduces its best loss.
    np.testing.assert_allclose(
        np.mean((predictions - y_val.numpy().ravel()) ** 2),
        best_mse,
        rtol=1e-9,
        atol=1e-12,
    )

    with np.load(path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"][positions["val"]]

    metrics, records = evaluate_forecast(
        dataset_id,
        "Vanilla RNN",
        predictions,
        timestamps,
        scaled=True,
        split="val",
    )

    metrics.update({
        "Best Epoch": best_epoch,
        "Normalized Validation MSE": best_mse,
        "Parameter Count": sum(
            p.numel() for p in model.parameters()
        ),
    })

    save_evaluation(metrics, records, output)

    (output / "config.json").write_text(
        json.dumps(config, indent=4)
    )

    print(f"\n{name} — Best Vanilla RNN")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=[*DATASET_KEYS, "all"],
        default="all",
    )

    args = parser.parse_args()

    datasets = (
        DATASET_KEYS if args.dataset == "all"
        else [args.dataset]
    )

    for dataset_id in datasets:
        run(dataset_id)
