# Results — RouteTS Frequency-Time Routing on ETTh1 (MATLAB)

Real run output of `FrequencyTimeRouting.m` on ETTh1, provided by the author. The complete MATLAB Command Window output is saved in [`output.txt`](output.txt) and shown as a screenshot below.

## Configuration

- Dataset: ETTh1 — 17,420 timesteps, 7 channels
- Lookback **L = 336**, horizons **T = 96, 192, 336, 720**, **K = full** (pure frequency-domain routing, as per the paper for ETT)
- Batch size 32, learning rate 0.005, max epochs 100, early-stopping patience 12
- Chronological 70% / 10% / 20% train-validation-test split; channels standardised with training-set statistics, so the MSE/MAE below are on the **standardised scale**

## Summary

| Horizon | Test MSE | Test MAE |
|---:|---:|---:|
| 96 | **0.4455** | **0.4618** |
| 192 | 0.4898 | 0.4906 |
| 336 | 0.5362 | 0.5217 |
| 720 | 0.6804 | 0.6132 |
| **Average** | **0.5380** | **0.5218** |

As expected, error grows with the forecast horizon: the 96-step forecast is the most accurate (MSE 0.4455), and the 720-step forecast is the hardest (MSE 0.6804).

![Test MSE and MAE by forecast horizon](images/results-by-horizon.png)

## Per-horizon training details

| Horizon | Train windows | Validation windows | Test windows | Epoch 1 train / val | Epoch 10 train / val | Early stop | Best validation |
|---:|---:|---:|---:|---|---|---:|---:|
| 96 | 11,763 | 1,311 | 3,053 | 0.6127 / 0.3674 | 0.3760 / 0.3738 | epoch 14 | 0.3646 |
| 192 | 11,667 | 1,215 | 2,957 | 0.5577 / 0.3924 | 0.4546 / 0.3936 | epoch 15 | 0.3907 |
| 336 | 11,523 | 1,071 | 2,813 | 0.6003 / 0.3813 | 0.5307 / 0.3900 | epoch 13 | 0.3813 |
| 720 | 11,139 | 687 | 2,429 | 0.7857 / 0.4058 | 0.6804 / 0.4065 | epoch 14 | 0.4000 |

Every horizon early-stopped between epochs 13–15, well before the 100-epoch cap, with the best-validation weights used for the test scores above.

## Output screenshot

![MATLAB Command Window output](images/output-screenshot.png)
