# WPF Using Frequency-Time Routing

Wind Power Forecasting (WPF) research implementation of **RouteTS — Frequency-Time Routing for Time Series Forecasting** in MATLAB.

The model routes a lookback window between a frequency-domain branch and a time-domain branch based on spectral amplitude, then combines both branches to forecast future timesteps. This repository contains the MATLAB implementation together with the ETTh1 and ETTh2 benchmark datasets used for long-term time series forecasting experiments.

![RouteTS frequency-time routing architecture](images/architecture.png)

## How It Works

1. **Load and split the data** — `ETTh1.csv` is loaded (17,420 hourly timesteps, 7 channels) and split chronologically into training / validation / test sets in a **7 : 1 : 2** ratio. Channels are standardised using training-set statistics only.
2. **Sliding windows** — lookback windows of length **L = 336** are paired with forecast horizons **T = 96, 192, 336 and 720**.
3. **RevIN normalisation** — each window is instance-normalised (reversible instance normalisation) before modelling, and the forecast is de-normalised at the end.
4. **Frequency-time routing** — the window is transformed with an FFT. Spectral components are routed by amplitude: the top-K components go to the frequency branch and the remainder to the time branch. For the ETT setting in this code, **K = full**, so all components are handled by the frequency branch.
5. **Frequency branch** — a learnable complex-valued linear map transforms the spectrum from lookback length to horizon length, followed by an inverse transform back to the time domain.
6. **Time branch** — the remaining components are returned to the time domain and passed through an MLP (hidden size 256, GELU activation).
7. **Aggregation** — both branch outputs are summed and de-normalised to produce the final forecast.

## Training

- Optimiser: **Adam** (β₁ = 0.9, β₂ = 0.999), implemented manually
- Learning rate: **5e-3**, batch size: **32**
- Maximum epochs: **100**, early stopping patience: **12** on validation loss
- Loss: mean squared error, gradients via MATLAB `dlfeval` / `dlgradient` (Deep Learning Toolbox)
- Random seed: **42**

## Dataset

![ETTh1 and ETTh2 oil temperature overview](images/dataset-overview.png)

| File | Rows | Channels | Period |
|---|---|---|---|
| `ETTh1.csv` | 17,420 | HUFL, HULL, MUFL, MULL, LUFL, LULL, OT | 2016-07-01 00:00 to 2018-06-26 19:00 (hourly) |
| `ETTh2.csv` | 17,420 | HUFL, HULL, MUFL, MULL, LUFL, LULL, OT | 2016-07-01 00:00 to 2018-06-26 19:00 (hourly) |

ETTh1 and ETTh2 are the hourly Electricity Transformer Temperature (ETT) benchmark datasets. The current script trains and evaluates on **ETTh1**; `ETTh2.csv` is included so the same experiment can be run on the second dataset by changing the file name in the load section.

## Results

Real run on ETTh1 (L = 336, K = full, batch 32, lr 0.005, early stopping patience 12). Metrics are on the standardised scale. Full details, per-horizon training logs and the complete console output are in [`results.md`](results.md) and [`output.txt`](output.txt).

| Horizon | Test MSE | Test MAE |
|---:|---:|---:|
| 96 | **0.4455** | **0.4618** |
| 192 | 0.4898 | 0.4906 |
| 336 | 0.5362 | 0.5217 |
| 720 | 0.6804 | 0.6132 |
| **Average** | **0.5380** | **0.5218** |

![Test MSE and MAE by forecast horizon](images/results-by-horizon.png)

![MATLAB Command Window output](images/output-screenshot.png)

## Repository Structure

```text
WPF-using-FrequencyTimeRouting/
├── FrequencyTimeRouting.m   # RouteTS implementation (data loading, routing, training, evaluation)
├── ETTh1.csv                # ETT hourly dataset 1 (used by the script)
├── ETTh2.csv                # ETT hourly dataset 2 (included for the same experiment)
├── images/
│   ├── architecture.png       # Frequency-time routing architecture diagram
│   ├── dataset-overview.png   # ETTh1 / ETTh2 oil temperature overview
│   ├── results-by-horizon.png # Test MSE / MAE chart by horizon
│   └── output-screenshot.png  # MATLAB Command Window output screenshot
├── results.md                 # Results tables and per-horizon training details
├── output.txt                 # Complete MATLAB console output of the run
├── README.md
└── .gitignore
```

## How to Run

Requirements: MATLAB with the **Deep Learning Toolbox** (for `dlarray`, `dlfeval` and `dlgradient`).

1. Clone or download this repository.
2. Open MATLAB and set the repository folder as the current folder, so `ETTh1.csv` is on the path.
3. Run:

```matlab
FrequencyTimeRouting
```

The script loads the data, trains and tests the model for each horizon (96, 192, 336, 720), and prints the MSE / MAE summary.

## Author

**Muhammad Bilal** — Final-year Computer Engineering student at COMSATS University.
Final Year Project: Wind Power Forecasting using a hybrid AI/ML + WAsP model.
GitHub: [@muhammadbilal1010](https://github.com/muhammadbilal1010)
