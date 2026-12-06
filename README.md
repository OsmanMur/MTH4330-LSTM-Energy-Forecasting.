# LSTM Energy Forecasting

This MTH 4330 project forecasts next-hour electricity demand with a from-scratch NumPy LSTM. The training script supports PJM, EIA NYIS, and UCI Household.

## Run the three dataset smoke tests

From the repository root, install the dependencies in `requirements.txt` in a Python 3.10 environment, then run:

```bash
python -m src.train_lstm --dataset pjm
python -m src.train_lstm --dataset nyis
python -m src.train_lstm --dataset household
```

The defaults are a 24-hour window, four hidden units, five epochs, a learning rate of 0.01, and seed 42 from `data/metadata.json`. Each run uses a fixed, evenly spaced subset of up to 2,048 training targets and 512 validation targets. Both subsets come from the archive's common eligible indices, so changing the window length preserves the target hours. The test split is checked for eligibility during setup.

Each command writes `results/<dataset>_loss_history.csv` and `results/<dataset>_config.json`, replacing that dataset's previous outputs. Training MSE averages the pre-update squared errors. Validation MSE is measured with the fixed end-of-epoch model. Both use scaled demand. Run `python -m src.train_lstm --help` for the available configuration options.

## Reproduce the PJM experiment

Run these commands from the repository root with Python 3.10. They run the numerical gradient test and execute the notebook's code cells in order without a Jupyter server. To display the plot inline, open `notebook/train_lstm.ipynb` with the same Python environment and run all cells.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_lstm_gradients.py -v
MPLBACKEND=Agg python - <<'PY'
import json
from pathlib import Path

path = Path("notebook/train_lstm.ipynb")
namespace = {}
for number, cell in enumerate(json.loads(path.read_text())["cells"], 1):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"{path} cell {number}", "exec"), namespace)
PY
```

The PJM configuration cell sets the 24-hour input window, four hidden units, seed 42, five epochs, learning rate 0.01, and evenly spaced subsets of 2,048 training and up to 512 validation targets. Each epoch visits the same targets in chronological order. Set `max_training_examples = None` to use all common eligible training targets.

Each run overwrites `results/pjm_loss_history.csv` with one row per epoch and the run settings. `training_mse` is the online mean squared error measured before each example's update. `validation_mse` uses the fixed end-of-epoch model. Both are on the archived Min-Max scale. With the default settings the final training and validation MSE round to 0.016441 and 0.019870, respectively.

## Data and teammate handoff

- `data/pjm.npz` contains hourly timestamps, original and scaled demand, and target indices. `data/metadata.json` records split boundaries and the fitted scale. This experiment starts from the committed processed archive.
- Prediction targets are assigned chronologically. Training targets are below index 101774, validation targets are from 101774 through 123582, and test targets start at 123583. The notebook trains and validates on the corresponding common eligible lists, which are also eligible for each of the 24-, 48-, and 168-hour windows. The test targets are checked during setup and excluded from training and loss reporting.
- A target at index `t` uses the preceding `window_size` observed hours. History may cross a split boundary because those hours precede the target in rolling one-step forecasting. Each history and its target must be complete and finite. Use the same target indices and sample counts when comparing forecasts.
- PJM Min-Max scaling uses the raw training minimum of 14544 MW and maximum of 62009 MW. The notebook checks that the same transform reproduces the archived values across the full timeline.
- `src/lstm.py` contains the model, and `tests/test_lstm_gradients.py` checks every parameter group against numerical finite differences.
