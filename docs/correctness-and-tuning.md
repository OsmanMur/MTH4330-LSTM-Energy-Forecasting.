# LSTM Correctness Verification and Hyperparameter Tuning

## 1. Correctness Verification

The custom NumPy LSTM was verified using numerical gradient
checking and comparison against PyTorch.

### Numerical Gradient Checking

Central finite differences were used to verify analytical
gradients across all ten parameter groups.

Four configurations were tested with varying input dimensions,
hidden sizes, sequence lengths, and random seeds.

All gradient checks passed, with a maximum absolute error
of approximately 1.23e-11.

### PyTorch Reference Comparison

The NumPy implementation was compared against PyTorch's
LSTMCell using identical parameters and float64 precision.

The comparison included:
- Hidden states and cell states
- Output predictions
- Parameter gradients through time
- Sequence lengths up to 168 time steps

All comparisons passed, with differences close to
floating-point precision.

## 2. Adam Optimizer

Adam was implemented from scratch using NumPy, including:
- First and second moment estimates
- Bias correction
- Adaptive parameter updates

The implementation was verified against torch.optim.Adam
over 100 consecutive updates for three configurations.

The maximum parameter difference was approximately 1.67e-16.

The training pipeline supports both SGD and Adam.

## 3. Synthetic Data Experiment

A sinusoidal time series containing 1,200 observations
was used to verify that the LSTM could learn periodic patterns.

Configuration:
- Window length: 24 hours
- Hidden size: 8
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 10
- Seed: 42

### Results

| Metric | Value |
|---|---:|
| Test MSE | 0.00000723 |
| Test RMSE | 0.00268924 |
| Test MAE | 0.00231290 |
| Persistence MSE | 0.00545187 |

The LSTM reduced MSE by approximately 99.87% relative
to the persistence baseline on this synthetic dataset.

![Synthetic predictions](../figures/synthetic_predictions.png)

![Synthetic learning curve](../figures/synthetic_learning_curve.png)

## 4. Hyperparameter Tuning

A sequential three-stage search was conducted across
PJM, NYIS, and Household.

Each tuning run used:
- 2,048 evenly spaced training targets
- 512 evenly spaced validation targets
- Random seed 42
- One-hour-ahead forecasting
- Normalized validation MSE for model selection

The held-out real-world test sets were not used for tuning.

### Stage 1: Optimizer and Learning Rate

21 experiments were conducted.

SGD learning rates:
- 0.001
- 0.01
- 0.03

Adam learning rates:
- 0.0001
- 0.001
- 0.003
- 0.01

Window length, hidden size, and epochs were fixed
at 24, 4, and 5, respectively.

Adam produced the lowest validation MSE on all three datasets.

Selected learning rates:
- PJM: 0.01
- NYIS: 0.003
- Household: 0.003

For Household, 0.003 was selected over 0.01 because
their best validation losses were nearly identical,
while 0.003 showed more stable validation performance.

### Stage 2: Architecture Tuning

27 experiments were conducted using the selected
optimizer and learning rates.

Candidate window lengths: 24, 48, and 168 hours.
Candidate hidden sizes: 4, 8, and 16.

Longer input windows provided negligible improvements
while substantially increasing computational cost.

A 24-hour window was selected for all three datasets.

PJM and NYIS performed best with four hidden units,
while Household benefited slightly from 16 hidden units.

### Stage 3: Epoch Tuning

Each selected configuration was trained for 20 epochs.
The epoch with the lowest validation MSE was selected.

Household validation performance began deteriorating
after epoch 14 despite decreasing online training loss,
suggesting overfitting.

## 5. Selected Hyperparameters

| Parameter | PJM | NYIS | Household |
|---|---:|---:|---:|
| Optimizer | Adam | Adam | Adam |
| Learning rate | 0.01 | 0.003 | 0.003 |
| Window length | 24 | 24 | 24 |
| Hidden size | 4 | 4 | 16 |
| Epochs | 15 | 20 | 14 |
| Seed | 42 | 42 | 42 |

## 6. Validation Results

| Dataset | Initial SGD MSE | Tuned Adam MSE | Reduction |
|---|---:|---:|---:|
| PJM | 0.01987002 | 0.00021497 | 98.92% |
| NYIS | 0.02911218 | 0.00026122 | 99.10% |
| Household | 0.02406595 | 0.01047381 | 56.48% |

These improvements reflect the combined effects of
optimizer selection, learning rate, architecture,
and training duration.

They are sampled validation results, not final
held-out test results or isolated optimizer comparisons.

## 7. Reproducing Experiments

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run correctness tests:

```bash
python -m unittest discover -s tests -v
```

Run the synthetic experiment:

```bash
python -m src.synthetic_experiment
```

Run Stage 1:

```bash
for dataset in pjm nyis household; do
    python -m src.tune_lstm --dataset "$dataset"
done
```

Run Stage 2:

```bash
for dataset in pjm nyis household; do
    python -m src.tune_architecture --dataset "$dataset"
done
```

Run Stage 3:

```bash
python -m src.train_lstm --dataset pjm --optimizer adam --learning-rate 0.01 --hidden-size 4 --window-size 24 --epochs 20 --max-training-targets 2048 --max-validation-targets 512 --run-id stage3_epochs

python -m src.train_lstm --dataset nyis --optimizer adam --learning-rate 0.003 --hidden-size 4 --window-size 24 --epochs 20 --max-training-targets 2048 --max-validation-targets 512 --run-id stage3_epochs

python -m src.train_lstm --dataset household --optimizer adam --learning-rate 0.003 --hidden-size 16 --window-size 24 --epochs 20 --max-training-targets 2048 --max-validation-targets 512 --run-id stage3_epochs
```

All 51 tuning runs are documented in the results directory,
including configurations, loss histories, and summary tables.

## 8. Limitations and Training Handoff

- Hyperparameter tuning used sampled training and validation data.
- Experiments used a single random seed.
- The sequential search does not guarantee a global optimum.
- NYIS achieved its best validation loss at the maximum
  tested epoch, so convergence has not been established.
- Selected epoch counts may require adjustment during
  full dataset training because each epoch contains
  substantially more parameter updates.
- Final performance must be evaluated on the untouched
  test sets after full dataset training and model selection.

The selected configurations are recommended starting
points for full dataset training and baseline comparison.

## Full-Data Training and Learning Rate Sensitivity

### Full-Data Training

The LSTM was trained on all eligible training samples using a 24-hour input window, Adam optimizer, and random seed 42. The training pipeline saves checkpoints, retains the weights with the lowest validation MSE, and exports evaluation metrics, predictions, and learning curves.

| Dataset | Training Samples | Validation Samples | Parameters |
|---|---:|---:|---:|
| PJM | 97,550 | 20,964 | 101 |
| NYIS | 18,075 | 3,946 | 101 |
| Household | 22,221 | 4,766 | 1,169 |

### Learning Rate Sensitivity

The learning rates selected during initial tuning on sampled data resulted in unstable validation performance on the full PJM and NYIS datasets. Additional experiments were conducted using smaller learning rates while keeping the architecture and other training settings unchanged.

| Dataset | Learning Rate | Normalized Validation MSE | Validation RMSE | Best Epoch |
|---|---:|---:|---:|---:|
| NYIS | 0.003 | 0.00112518 | 629.38 | 1 |
| NYIS | 0.001 | 0.00044561 | 396.08 | 2 |
| NYIS | 0.0003 | 0.00028966 | 319.33 | 7 |
| NYIS | 0.0001 | 0.00021951 | 277.99 | 20 |
| PJM | 0.01 | 0.00045871 | 1016.58 | 7 |
| PJM | 0.0001 | 0.00020920 | 686.53 | 6 |
| Household | 0.003 | 0.00887267 | 0.6063 | 13 |

RMSE is reported in the original dataset units: MW for PJM, MWh for NYIS, and kW for Household.

Reducing the learning rate improved validation RMSE by 55.8% for NYIS and 32.5% for PJM. Household exhibited stable training with its original configuration and was not retuned.

### Selected Configurations

| Dataset | Learning Rate | Hidden Size | Window Size | Best Epoch |
|---|---:|---:|---:|---:|
| PJM | 0.0001 | 4 | 24 | 6 |
| NYIS | 0.0001 | 4 | 24 | 20 |
| Household | 0.003 | 16 | 24 | 13 |

### Reproduction

```bash
python -m src.train_full_lstm --dataset nyis
python -m src.train_full_lstm --dataset pjm
python -m src.train_full_lstm --dataset household

python -m src.train_full_lstm --dataset nyis --learning-rate 0.001 --run-id lr001
python -m src.train_full_lstm --dataset nyis --learning-rate 0.0003 --run-id lr0003
python -m src.train_full_lstm --dataset nyis --learning-rate 0.0001 --run-id lr0001
python -m src.train_full_lstm --dataset pjm --learning-rate 0.0001 --run-id lr0001
```

Results and checkpoints are stored in `results/lstm_full/`, and figures are stored in `figures/lstm_full/`.

### Limitations

These results are based on validation data and a single random seed. The additional LSTM tuning experiments must be accounted for when comparing against the vanilla RNN under an equal tuning budget. Final held-out test evaluation remains pending.