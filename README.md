# LSTM-Based Electricity Demand Forecasting

**MTH 4330 Final Project — Osman, Thiri, and Ye**

This project investigates whether a Long Short-Term Memory (LSTM) network can predict next-hour electricity demand more accurately than a forecast based on yesterday's demand. We implement the LSTM from scratch using NumPy and compare it with four forecasting baselines across three real-world datasets.

## Datasets

| Dataset | Period | Forecast target |
| --- | --- | --- |
| PJM East | 2002–2018 | Hourly demand (MW) |
| EIA NYIS | 2022–2024 | Hourly demand (MWh) |
| UCI Household | 2006–2010 | Average hourly active power (kW) |

The [preprocessing notebook](notebook/data_preprocessing.ipynb) handles timestamp ordering, duplicate and invalid readings, and missing hours. Household readings are converted from minute-level data to hourly averages using at least 45 valid readings per hour.

- Chronological 70% / 15% / 15% training, validation, and test splits by target hour.
- Min-Max scaling fitted only on training data.
- Common eligible target hours across all models and window lengths, without crossing missing-data gaps.

Processed datasets and scaling metadata are included in [`data/`](data/).

## Model implementation

The custom LSTM processes historical demand one hour at a time and uses its final hidden state to predict the next hour. Its forward pass, backpropagation through time (BPTT), Adam optimizer, and inference are implemented using NumPy.

We compare the LSTM against:

- **Seasonal Naive:** same-hour demand from the previous day.
- **SARIMA:** statistical forecasting with daily seasonality.
- **XGBoost:** boosted decision trees using lagged demand readings.
- **Vanilla RNN:** recurrent neural network implemented with PyTorch.

The recurrent models follow the same initial tuning procedure, with 51 experiments per model and matched final training settings. Model checkpoints are selected using validation error.

| Final setting | PJM | NYIS | Household |
| --- | ---: | ---: | ---: |
| Input window (hours) | 24 | 24 | 24 |
| Hidden size | 4 | 4 | 16 |
| Learning rate | 0.0001 | 0.0001 | 0.003 |
| Maximum epochs | 15 | 20 | 14 |
| LSTM parameters | 101 | 101 | 1,169 |
| RNN parameters | 33 | 33 | 321 |

Both recurrent models use Adam, a batch size of 1, and random seed 42. Numerical gradient checks, PyTorch reference comparisons, and synthetic learning experiments are documented in [correctness and tuning](docs/correctness-and-tuning.md).

## Results

Final test RMSE in original demand units (lower is better):

| Model | PJM (MW) | NYIS (MWh) | Household (kW) |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 3,053.29 | 1,253.74 | 0.7609 |
| SARIMA | **342.66** | **162.03** | 0.5418 |
| XGBoost | 453.65 | 206.29 | **0.4740** |
| Vanilla RNN | 641.61 | 267.66 | 0.5893 |
| NumPy LSTM | 650.67 | 257.43 | 0.6027 |

The LSTM improves upon Seasonal Naive in RMSE and MAE on all three datasets. SARIMA achieves the lowest RMSE on both regional datasets, while XGBoost performs best on Household. The LSTM also reduces absolute error at the highest eligible test demand hour in each dataset compared with Seasonal Naive.

[Full test metrics](results/final_evaluation/test/summary_all.csv) · [Validation metrics](results/final_evaluation/val/summary_all.csv) · [Peak-demand analysis](figures/final_evaluation/peak_summary.csv) · [All figures](figures/final_evaluation/)

## Getting started

Clone the repository and set up the Python environment (Python 3.10):

```bash
git clone https://github.com/OsmanMur/MTH4330-LSTM-Energy-Forecasting.
cd MTH4330-LSTM-Energy-Forecasting.
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Reproduce evaluation and plots

The processed datasets, trained model artifacts, and saved results are included, so retraining is not necessary to reproduce evaluation with the existing models.

```bash
python -m src.final_evaluation --dataset all --split test
python -m src.peak_analysis
python -m src.plot_results
python -m src.plot_learning_curves
```

Use `--split val` for validation results, or replace `all` with `pjm`, `nyis`, or `household` to evaluate a single dataset.

### Train the LSTM

Run the selected full-data configurations:

```bash
python -m src.train_full_lstm --dataset pjm --learning-rate 0.0001 --run-id lr0001
python -m src.train_full_lstm --dataset nyis --learning-rate 0.0001 --run-id lr0001
python -m src.train_full_lstm --dataset household
```

Training can resume from existing checkpoints. These commands use the existing selected run directories.

### Train the baselines

```bash
python -m src.seasonal_naive --dataset all
python -m src.sarima --dataset all
python -m src.xgboost --dataset all
python -m src.rnn --dataset all
```

For numerical verification, run `python -m unittest discover -s tests -v`.

## Repository structure

| Directory | Description |
| --- | --- |
| [`src/`](src/) | NumPy LSTM, optimizers, training, baselines, evaluation, and plotting |
| [`notebook/`](notebook/) | Data preprocessing, LSTM walkthrough, and testing notebooks |
| [`data/`](data/) | Datasets and preprocessing metadata |
| [`tests/`](tests/) | Numerical correctness tests |
| [`results/`](results/) | Training histories, checkpoints, predictions, and metrics |
| [`figures/`](figures/) | Learning curves, forecast comparisons, and peak-demand plots |
| [`docs/`](docs/) | Detailed experiment methodology |
