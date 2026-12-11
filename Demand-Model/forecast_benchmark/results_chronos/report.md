# Chronos-2 (Amazon) against the trained benchmark

Model: `amazon/chronos-2`, zero-shot (no training on this data), quantiles [0.1, 0.5, 0.9], CPU only. The whole run took 11s, model load included.

Three variants use the same model with different inputs: the series alone, the series plus temperature as a known future value, and the series plus temperature and the four holiday and flag columns (the inputs of the classic models).

The trained models are the ones of `run_benchmark.py` and `run_generation.py`. Their scores are read from `results/` and `results_generation/`, not retrained.

## 1. Year holdout, demand (356 days)

|                      |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|
| Chronos-2+temp       | 28.163 | 33.156 |    6.52  |     6.672 |  1.402 |  0.19  | 15.542 |
| SARIMAX+exog         | 29.187 | 34.485 |    6.746 |     6.98  |  1.452 |  0.124 | 20.736 |
| Ridge(+exog,lags)    | 29.538 | 35.364 |    6.844 |     7.02  |  1.47  |  0.078 | 16.353 |
| LightGBM(+exog,lags) | 29.835 | 35.615 |    6.962 |     7.12  |  1.485 |  0.065 | 14.97  |
| Ensemble             | 31.866 | 39.559 |    7.242 |     7.535 |  1.586 | -0.153 | 21.659 |
| Chronos-2            | 32.487 | 39.555 |    7.425 |     7.718 |  1.617 | -0.153 | 21.916 |
| RandomWalkDrift      | 32.73  | 41.591 |    7.457 |     7.74  |  1.629 | -0.275 | 19.072 |
| SeasonalNaive(7)     | 33.656 | 42.549 |    7.669 |     7.976 |  1.675 | -0.334 | 20.208 |
| MSTL                 | 34.628 | 43.727 |    7.841 |     8.214 |  1.723 | -0.409 | 24.07  |
| AutoETS              | 35.115 | 44.272 |    7.942 |     8.336 |  1.748 | -0.444 | 25.182 |
| Chronos-2+exog       | 35.12  | 41.988 |    8.022 |     8.354 |  1.748 | -0.299 | 24.032 |
| AutoTheta            | 35.135 | 44.297 |    7.946 |     8.341 |  1.748 | -0.446 | 25.225 |
| AutoARIMA            | 35.156 | 44.476 |    7.951 |     8.342 |  1.75  | -0.458 | 24.824 |
| WeeklyMean           | 38.916 | 48.596 |    8.757 |     9.294 |  1.937 | -0.74  | 32.181 |

Best model overall: **Chronos-2+temp**. The best Chronos variant is Chronos-2+temp at number 1 of 14, so Chronos wins this holdout with no training.

The 80% interval (10% to 90% quantile) holds the actual value on 63% (Chronos-2+temp), 62% (Chronos-2+exog), 59% (Chronos-2) of the days.

## 2. Rolling 30-day backtest, demand

|                      |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|
| WeeklyMean           | 23.178 | 26.602 |    5.852 |     5.816 |  1.157 |  0.026 |  0.019 |
| Ridge(+exog,lags)    | 24.39  | 30.889 |    6.21  |     6.101 |  1.218 | -0.314 | -4.718 |
| SARIMAX+exog         | 25.957 | 33.278 |    6.328 |     6.558 |  1.296 | -0.525 | 15.968 |
| LightGBM(+exog,lags) | 27.438 | 34.645 |    6.907 |     6.896 |  1.37  | -0.652 |  0.563 |
| Chronos-2            | 30.358 | 35.789 |    7.597 |     7.625 |  1.515 | -0.763 |  5.059 |
| Chronos-2+temp       | 30.963 | 36.167 |    7.707 |     7.79  |  1.546 | -0.801 |  6.864 |
| Chronos-2+exog       | 31.761 | 37.514 |    7.916 |     7.964 |  1.586 | -0.937 |  6.682 |
| Ensemble             | 31.892 | 38.003 |    7.857 |     8.036 |  1.592 | -0.988 | 14.809 |
| AutoARIMA            | 33.082 | 39.598 |    8.23  |     8.312 |  1.652 | -1.159 |  9.66  |
| SeasonalNaive(7)     | 36.009 | 42.962 |    8.883 |     9.157 |  1.798 | -1.541 | 15.42  |
| MSTL                 | 46.557 | 53.663 |   11.386 |    12.084 |  2.324 | -2.965 | 33.151 |
| AutoTheta            | 47.051 | 54.44  |   11.492 |    12.219 |  2.349 | -3.08  | 34.09  |
| AutoETS              | 47.095 | 54.493 |   11.503 |    12.234 |  2.351 | -3.088 | 34.204 |
| RandomWalkDrift      | 48.144 | 55.913 |   11.76  |    12.511 |  2.403 | -3.304 | 34.077 |

Best model overall: **WeeklyMean**. The best Chronos variant is Chronos-2 at number 5 (+1.75 points of MAPE).

## 3. Generation holdout (90 days)

|                      |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|
| SARIMAX+exog         | 27.908 | 35.875 |    7.583 |     7.721 |  0.942 | -0.182 | 11.053 |
| RandomWalkDrift      | 29.924 | 36.801 |    8.076 |     8.284 |  1.01  | -0.244 | 16.301 |
| AutoARIMA            | 31.457 | 37.854 |    8.471 |     8.722 |  1.062 | -0.316 | 18.548 |
| AutoETS              | 31.741 | 38.097 |    8.541 |     8.804 |  1.072 | -0.333 | 19.039 |
| Ensemble             | 34.412 | 40.977 |    9.152 |     9.59  |  1.162 | -0.542 | 25.889 |
| Chronos-2            | 36.044 | 42.089 |    9.6   |    10.054 |  1.217 | -0.627 | 26.534 |
| WeeklyMean           | 38.754 | 45.035 |   10.279 |    10.853 |  1.308 | -0.862 | 30.542 |
| Chronos-2+exog       | 40.11  | 45.812 |   10.68  |    11.257 |  1.354 | -0.927 | 30.956 |
| Chronos-2+temp       | 40.804 | 46.023 |   10.898 |    11.473 |  1.377 | -0.945 | 31.341 |
| LightGBM(+exog,lags) | 43.047 | 52.242 |   11.35  |    12.29  |  1.453 | -1.506 | 40.08  |
| SeasonalNaive(7)     | 44.791 | 53.859 |   11.824 |    12.726 |  1.512 | -1.664 | 37.957 |

Best model overall: **SARIMAX+exog**. The best Chronos variant is Chronos-2 at number 6 (+8.14 MAE).

## Charts

| File | Content |
| --- | --- |
| `ch_01_compare.png` | MAE and MAPE of every model, Chronos in colour |
| `ch_02_year_overlay.png` | year holdout, Chronos with its 80% interval vs the best trained model |
| `ch_03_rolling.png` | rolling 30-day backtest, Chronos vs the best trained model |
| `ch_04_generation.png` | generation holdout, Chronos vs the best trained model |

## What this run shows

- Chronos-2 needs no training, no feature work and no tuning. One call gives a forecast and an interval, and the whole run takes seconds.
- On the year holdout Chronos-2+temp reaches MAE 28.16 and MAPE 6.52%. The best trained model, SARIMAX+exog, reaches 29.19 and 6.75%. So the zero-shot model is the most accurate model of the whole benchmark on this holdout.
- The covariate set matters more than the model. Temperature alone moves the year-holdout MAE from 32.49 to 28.16. Adding the four flag columns moves it back to 35.12. The flags are mostly zero, and the model reads them as noise.
- The bias on the year holdout is 16 units for Chronos-2+temp (actual minus forecast). Every model under-forecasts 2017, because demand steps up above the 2014-2016 level and no model sees that step.
- On the rolling 30-day folds Chronos-2 reaches 7.60% MAPE, against 5.85% for WeeklyMean. At this short horizon a trained model still wins, because the recent weekly pattern is inside its training window.
- On generation Chronos-2 reaches 9.60% MAPE, against 7.58% for SARIMAX+exog. Nine months of history is short for a zero-shot model.
- The 80% interval is narrow on the year holdout: it holds the actual value on 63% of the days, not 80%. On the generation holdout it is wide (87% for Chronos-2). Use it as a guide to uncertainty, not as a calibrated range.

## Limits

- Chronos-3 (`amazon/chronos-3-*`, the model of the quickstart notebook) needs `torch>=2.7` and `transformers>=5`. PyTorch stopped Intel-macOS builds at 2.2.2, so Chronos-3 cannot run on this machine. Chronos-2 is the newest version that runs here.
- The repo venv on Python 3.13 cannot import Chronos at all (no `torch` wheel). This stage uses `.venv-chronos` on Python 3.12 with `numpy<2`, because torch 2.2.2 is built against numpy 1.x.
- Zero-shot only. Chronos-2 supports fine-tuning (`fit`), and a fine-tune on 2014-2016 would probably close part of the 2017 gap. That is not part of this run.
- Same data limits as the main report: one state, 3.5 years of demand, one year of generation.

## Reproduce

```bash
cd Demand-Model/forecast_benchmark
../../.venv/bin/python run_benchmark.py        # trained demand benchmark (about 15 min)
../../.venv/bin/python run_generation.py       # trained generation benchmark
python3.12 -m venv .venv-chronos
.venv-chronos/bin/pip install -r requirements-chronos.txt
.venv-chronos/bin/python run_chronos.py
```
