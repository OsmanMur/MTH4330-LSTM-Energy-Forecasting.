# LSTM Energy Forecasting

An MTH 4330 project that forecasts next-hour electricity demand from recent hourly observations. The model is implemented from scratch in Python and NumPy. The repository includes prepared datasets, a reusable training script, a PJM walkthrough notebook, and saved training and validation results.

## Quick start

**1. Set up Python 3.10 from the repository root.**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Check the LSTM gradients.**

```bash
python -m unittest discover -s tests -p test_lstm_gradients.py -v
```

The test compares backpropagation through time with central finite differences on a short synthetic sequence. It checks every trainable parameter and reports the maximum absolute and relative errors for each group.

**3. Run one or more dataset smoke tests.**

```bash
python -m src.train_lstm --dataset pjm
python -m src.train_lstm --dataset nyis
python -m src.train_lstm --dataset household
```

Each run writes or replaces `results/<dataset>_loss_history.csv` and `results/<dataset>_config.json`. The history contains one row per epoch. The configuration records the input archive, split boundaries, scaler, run settings, and sample counts.

## Training configuration

| Setting | Smoke-test default | CLI option |
| --- | --- | --- |
| Dataset | Required | `--dataset` |
| Input window | 24 hours | `--window-size` |
| Hidden units | 4 | `--hidden-size` |
| Epochs | 5 | `--epochs` |
| Learning rate | 0.01 | `--learning-rate` |
| Random seed | 42, from metadata | `--seed` |
| Training target cap | 2,048 | `--max-training-targets` |
| Validation target cap | 512 | `--max-validation-targets` |

Supported windows are 24, 48, and 168 hours. For example, to run NYIS with a 48-hour window, use `python -m src.train_lstm --dataset nyis --window-size 48`. Run `python -m src.train_lstm --help` for all options.

- The LSTM processes one demand reading per hour. Its final hidden state goes through a linear layer to predict the next hour.
- The training loop computes gradients through the input window and applies one gradient-descent update per example.
- Each run selects evenly spaced targets from the common eligible lists. It visits the same training targets in chronological order each epoch and uses a fixed set of validation targets with the end-of-epoch model.

## Datasets and preprocessing

| Dataset | Archive | Date range | Original unit | Common targets (train / validation / test) |
| --- | --- | --- | --- | --- |
| PJM | [pjm.npz](data/pjm.npz) | 2002–2018 | MW | 97,550 / 20,964 / 20,964 |
| EIA NYIS | [nyis.npz](data/nyis.npz) | 2022–2024 | MWh | 18,075 / 3,946 / 3,776 |
| UCI Household | [household.npz](data/household.npz) | 2006–2010 | kW | 22,221 / 4,766 / 4,644 |

The experiment starts from the committed processed archives. Each stores consecutive hourly timestamps, original and scaled demand, and target indices. [Dataset metadata](data/metadata.json) records exact dates, split boundaries, fitted scaling parameters, and target counts.

1. **Chronological splits.** The target timestamp determines the split. Training, validation, and test targets are disjoint. A validation or test window can use observed history from an earlier split because those observations precede the prediction target.
2. **Training-only normalization.** Each archive uses a Min-Max transform fitted to its raw training slice. For PJM, the fitted endpoints are 14,544 MW and 62,009 MW. The script checks that the training-only transform reproduces the archived scaled values.
3. **Common targets across windows.** The script checks that each eligible target and its preceding input window have finite readings. The common lists keep targets eligible for all three window lengths, so changing the window can preserve the same prediction hours.

### Dataset selection and forecasting targets

| Dataset | Target variable | Forecast unit |
| --- | --- | --- |
| PJM East | `PJME_MW` | MW |
| EIA NYIS | `demand_mwh` | MWh |
| UCI Household | Hourly mean of `Global_active_power` | kW |

All models perform rolling one-hour-ahead forecasting using historical electricity demand.

PJM East is identified by the actual dataset column, `PJME_MW`, despite the original filename containing AEP.

The EIA dataset is the supplied NYIS hourly demand extract covering 2022–2024. NYIS and PJM are separate balancing authorities serving distinct regional markets. NYIS was selected to avoid using another PJM demand series. The two systems are interconnected, and the exact historical geographic boundaries of the PJM East dataset have not been independently established.

The supplied NYIS CSV contains only timestamps and demand values. Its original extraction parameters, including the observed-demand selection, require source provenance confirmation.

Household minute-level readings are aggregated into average hourly power in kW, requiring at least 45 valid minute readings per hour.

The complete raw-data preprocessing pipeline is available in [notebook/data_preprocessing.ipynb](notebook/data_preprocessing.ipynb).

**Source references:**

- EIA Hourly Electric Grid Monitor: https://www.eia.gov/electricity/930-content/about.html
- FERC NYISO: https://www.ferc.gov/industries-data/electric/electric-power-markets/nyiso
- FERC PJM: https://ferc.gov/industries-data/electric/electric-power-markets/pjm

## Smoke-test results

| Dataset | Online training MSE, epoch 5 | Validation MSE, epoch 1 | Validation MSE, epoch 5 | Saved outputs |
| --- | ---: | ---: | ---: | --- |
| PJM | 0.016441 | 0.022077 | 0.019870 | [History](results/pjm_loss_history.csv) · [Config](results/pjm_config.json) |
| EIA NYIS | 0.016354 | 0.031595 | 0.029112 | [History](results/nyis_loss_history.csv) · [Config](results/nyis_config.json) |
| UCI Household | 0.019469 | 0.024384 | 0.024066 | [History](results/household_loss_history.csv) · [Config](results/household_config.json) |

- **Online training MSE** averages each training example’s squared error before its parameter update.
- **Validation MSE** averages squared errors with the fixed end-of-epoch parameters.
- Both metrics use each dataset’s own Min-Max scale. These runs cover training and validation. Full-model tuning, baseline comparisons, and final test evaluation are documented below.

## PJM notebook

Open [train_lstm.ipynb](notebook/train_lstm.ipynb) in a Jupyter-compatible editor with the Python environment from setup and run all cells. The notebook walks through the forward pass, prediction, and BPTT before training the model and plotting the two loss curves.

The default notebook settings reproduce the CLI’s PJM loss history. Set `max_training_examples = None` in the notebook configuration cell to use every common eligible PJM training target.

<details>
<summary>Run the notebook without a Jupyter server</summary>

Run this command from the repository root in the same Python environment. It executes the code cells in order and writes the PJM loss history to `results/`.

```bash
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

</details>

## Repository layout

| Path | Contents |
| --- | --- |
| [src/lstm.py](src/lstm.py) | NumPy LSTM gates, sequence prediction, BPTT, and parameter updates |
| [src/train_lstm.py](src/train_lstm.py) | Dataset checks, training and validation loops, and result export |
| [notebook/](notebook/) | PJM walkthrough and loss plots |
| [data/](data/) | Processed archives and dataset metadata |
| [tests/test_lstm_gradients.py](tests/test_lstm_gradients.py) | Numerical gradient checks |
| [results/](results/) | Loss histories, run configurations, and preprocessing summaries |

## Final forecasting experiments

The project evaluates five forecasting models:

- Seasonal Naive (same hour on the previous day)
- SARIMA
- XGBoost
- Vanilla RNN (PyTorch)
- Custom LSTM (NumPy)

All models are evaluated on identical eligible target timestamps
using chronological train, validation, and test splits.
Min-Max scaling is fitted exclusively on training data.
Model selection uses validation performance, not test performance.

## Baseline implementations

| Script | Purpose |
| --- | --- |
| `src/seasonal_naive.py` | Seasonal Naive forecasting |
| `src/sarima.py` | SARIMA training and tuning |
| `src/xgboost.py` | XGBoost training and tuning |
| `src/rnn.py` | Vanilla RNN training |
| `src/xgboost_inference.py` | Isolated XGBoost inference |
| `src/final_evaluation.py` | Unified model evaluation |
| `src/peak_analysis.py` | Peak-demand analysis |
| `src/plot_results.py` | Test metric comparisons |
| `src/plot_learning_curves.py` | RNN and LSTM learning curves |

The custom LSTM forward pass, BPTT, Adam optimizer,
and inference are implemented using NumPy.
PyTorch is used only for the Vanilla RNN baseline
and numerical correctness verification.

## Final neural network configurations

| Setting | PJM | NYIS | Household |
| --- | ---: | ---: | ---: |
| Window size | 24 | 24 | 24 |
| Hidden size | 4 | 4 | 16 |
| Learning rate | 0.0001 | 0.0001 | 0.003 |
| Maximum epochs | 15 | 20 | 14 |
| Batch size | 1 | 1 | 1 |
| Random seed | 42 | 42 | 42 |
| RNN parameters | 33 | 33 | 321 |
| LSTM parameters | 101 | 101 | 1169 |

The final RNN and LSTM experiments use matched
training configurations and validation-based checkpoint selection.

### Recurrent model comparison

Both recurrent models underwent an initial three-stage tuning procedure consisting of 51 experiments per model, investigating optimizer choice, learning rate, hidden size, window length, and training duration.

The final RNN and LSTM configurations use identical inputs, window lengths, hidden sizes, learning rates, maximum epochs, batch sizes, and random seeds.

Supplementary RNN learning-rate experiments conducted using training and validation data confirmed the existing learning-rate selections among the matched full-data configurations. These checks occurred after the initial test evaluation and did not change the selected models or reported test results.

The complete historical tuning budgets were not identical. The recurrent models also differ in their trainable parameter counts due to architectural differences.

## Final test results

RMSE in each dataset's original units (lower is better):

| Model | PJM (MW) | NYIS (MWh) | Household (kW) |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 3053.29 | 1253.74 | 0.7609 |
| SARIMA | **342.66** | **162.03** | 0.5418 |
| XGBoost | 453.65 | 206.29 | **0.4740** |
| Vanilla RNN | 641.61 | 267.66 | 0.5893 |
| NumPy LSTM | 650.67 | 257.43 | 0.6027 |

SARIMA achieves the lowest test RMSE on PJM and NYIS,
while XGBoost achieves the lowest test RMSE on Household.
The LSTM improves upon Seasonal Naive in RMSE
across all three datasets.

Complete evaluation metrics:

- [Validation results](results/final_evaluation/val/summary_all.csv)
- [Test results](results/final_evaluation/test/summary_all.csv)

## Peak-demand analysis

The highest eligible observed test demand is selected
for each dataset. Forecasts from all five models are
compared over the surrounding 24 hours on either side.

The LSTM reduces absolute error relative to Seasonal Naive
at the selected peak hours by approximately:

- PJM: 82.63%
- NYIS: 42.88%
- Household: 24.10%

These observations describe three selected peak hours
and do not establish performance across all demand spikes.

[Peak-demand results](figures/final_evaluation/peak_summary.csv)

## Reproducing the visualizations

From the repository root:

```bash
python -m src.peak_analysis
python -m src.plot_results
python -m src.plot_learning_curves
```

These scripts use saved predictions and training histories.
No additional model training is required.

Generated figures are available in
[figures/final_evaluation/](figures/final_evaluation/).

## Experimental limitations

- The final RNN and LSTM configurations are matched,
  but their complete hyperparameter search budgets differ.
- The recurrent models have different parameter counts.
- Household MAPE is sensitive to near-zero demand.
  Masked MAPE and sMAPE provide supplementary metrics.
- All four automated numerical correctness tests passed.
  The four-step finite-difference gradient check achieved
  a maximum relative error of 2.747e-7, below 1e-5.
- Forward states, predictions, and gradients were verified
  against PyTorch's LSTMCell using identical parameters.
- Dependencies record the local baseline and evaluation
  environment. Fresh-environment reproducibility has
  not yet been independently verified.


## Reproducing baseline experiments and evaluation

Run the following commands from the repository root.

### Train and tune baselines

```bash
python -u -m src.seasonal_naive --dataset all
python -u -m src.sarima --dataset all
python -u -m src.xgboost --dataset all
python -u -m src.rnn --dataset all
```

Baseline results, configurations, and trained model
artifacts are saved in `results/baselines/`.

### Reproduce validation and test results

```bash
python -u -m src.final_evaluation --dataset all --split val
python -u -m src.final_evaluation --dataset all --split test
```

The evaluation uses saved baseline models and the
selected NumPy LSTM checkpoints in `results/lstm_full/`.

Results are saved in `results/final_evaluation/`,
including individual predictions, evaluation metrics,
and combined summary tables.

The dataset argument supports `pjm`, `nyis`,
`household`, and `all`.

Training is not required when the saved model
artifacts are already available.
