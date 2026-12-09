# Forecasting benchmark: Maharashtra daily demand

Data: `Demand-Model/data/Daily/consolidated_to_be_used.csv`, 1298 daily rows, 2014-06-01 to 2017-12-19.

Temperature and holiday flags in the test windows are the observed values (known future covariates).

## 1. Year holdout

Train: 2014-06-01 to 2016-12-28 (942 days). Test: 2016-12-29 to 2017-12-19 (356 days, the same holdout as the repo notebooks).

|                      |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|
| SARIMAX+exog         | 29.187 | 34.485 |    6.746 |     6.98  |  1.453 |  0.124 | 20.736 |
| Ridge(+exog,lags)    | 29.538 | 35.364 |    6.844 |     7.02  |  1.47  |  0.079 | 16.353 |
| LightGBM(+exog,lags) | 29.835 | 35.615 |    6.961 |     7.12  |  1.485 |  0.065 | 14.97  |
| Ensemble             | 31.866 | 39.559 |    7.242 |     7.535 |  1.586 | -0.153 | 21.659 |
| RandomWalkDrift      | 32.73  | 41.591 |    7.457 |     7.74  |  1.629 | -0.275 | 19.071 |
| SeasonalNaive(7)     | 33.656 | 42.549 |    7.669 |     7.976 |  1.675 | -0.334 | 20.208 |
| MSTL                 | 34.628 | 43.727 |    7.841 |     8.214 |  1.723 | -0.409 | 24.07  |
| AutoETS              | 35.115 | 44.272 |    7.942 |     8.336 |  1.748 | -0.444 | 25.182 |
| AutoTheta            | 35.135 | 44.297 |    7.946 |     8.341 |  1.749 | -0.446 | 25.225 |
| AutoARIMA            | 35.156 | 44.476 |    7.951 |     8.342 |  1.75  | -0.458 | 24.824 |
| WeeklyMean           | 38.916 | 48.596 |    8.757 |     9.294 |  1.937 | -0.74  | 32.181 |

Best model: **SARIMAX+exog**.

## 2. Rolling 30-day backtest

5 origins from 2017-06-23 to 2017-11-19, every model retrained at each origin, 30 days ahead. Metrics aggregate all folds.

|                      |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|
| WeeklyMean           | 23.178 | 26.602 |    5.852 |     5.816 |  1.157 |  0.026 |  0.019 |
| Ridge(+exog,lags)    | 24.39  | 30.889 |    6.21  |     6.101 |  1.218 | -0.314 | -4.718 |
| SARIMAX+exog         | 25.957 | 33.278 |    6.328 |     6.558 |  1.296 | -0.525 | 15.968 |
| LightGBM(+exog,lags) | 27.438 | 34.645 |    6.907 |     6.896 |  1.37  | -0.652 |  0.563 |
| Ensemble             | 31.893 | 38.003 |    7.857 |     8.036 |  1.592 | -0.988 | 14.809 |
| AutoARIMA            | 33.082 | 39.598 |    8.23  |     8.312 |  1.652 | -1.159 |  9.66  |
| SeasonalNaive(7)     | 36.009 | 42.962 |    8.883 |     9.157 |  1.798 | -1.541 | 15.42  |
| MSTL                 | 46.557 | 53.663 |   11.386 |    12.084 |  2.324 | -2.965 | 33.151 |
| AutoTheta            | 47.051 | 54.44  |   11.492 |    12.219 |  2.349 | -3.08  | 34.09  |
| AutoETS              | 47.095 | 54.493 |   11.503 |    12.234 |  2.351 | -3.088 | 34.204 |
| RandomWalkDrift      | 48.144 | 55.913 |   11.76  |    12.511 |  2.403 | -3.304 | 34.077 |

Best model: **WeeklyMean**.

MAPE % per fold (top 6 models):

|                                       |   WeeklyMean |   Ridge(+exog,lags) |   SARIMAX+exog |   LightGBM(+exog,lags) |   Ensemble |   AutoARIMA |
|:--------------------------------------|-------------:|--------------------:|---------------:|-----------------------:|-----------:|------------:|
| (1, Timestamp('2017-06-23 00:00:00')) |         6    |                8.8  |           5.1  |                   8.78 |       9.29 |       11.37 |
| (2, Timestamp('2017-07-23 00:00:00')) |         7.19 |                7.68 |          10.82 |                   9.42 |       8.92 |        7.1  |
| (3, Timestamp('2017-08-22 00:00:00')) |         4.77 |                3.64 |           3.68 |                   4.37 |       3.54 |        4.47 |
| (4, Timestamp('2017-09-21 00:00:00')) |         5.66 |                7.11 |           5.61 |                   8.18 |       7.65 |        6.36 |
| (5, Timestamp('2017-10-21 00:00:00')) |         5.64 |                3.82 |           6.44 |                   3.79 |       9.88 |       11.85 |

## Models

| Model | Family | Inputs |
| --- | --- | --- |
| SeasonalNaive(7) | baseline | repeats the same weekday of last week |
| RandomWalkDrift | baseline | last value plus average growth |
| WeeklyMean | baseline | mean demand per weekday of the train set |
| AutoETS | exponential smoothing | demand only |
| AutoTheta | theta decomposition | demand only |
| MSTL | STL + ETS trend | demand only (STL trend + weekly seasonality, ETS on the trend) |
| AutoARIMA | ARIMA | demand only |
| SARIMAX+exog | state-space ARIMA | demand + temperature + holiday flags |
| Ridge(+exog,lags) | linear ML | calendar, temperature, flags, lags, extrapolated level |
| LightGBM(+exog,lags) | gradient boosting | calendar, temperature, flags, lags, extrapolated level |
| Ensemble | mean of ARIMA + ETS + LightGBM | fixed mean of AutoARIMA, AutoETS and LightGBM |

## Top features (LightGBM gain)

|             |   gain |
|:------------|-------:|
| doy_sin2    |  458.5 |
| doy_sin     |  261   |
| doy_cos     |  199.5 |
| doy_cos2    |  168.8 |
| Election    |   81.5 |
| Temperature |   72   |
| temp_roll7  |   64.3 |
| mean_28     |   62.4 |
| dow         |   60.6 |
| rel_28      |   50.4 |

## Charts

| File | Content |
| --- | --- |
| `01_history_split.png` | full series with the year holdout marked |
| `02_forecast_overlay.png` | actual vs every forecast on the year holdout |
| `03_metrics_year.png` | MAE and MAPE per model, year holdout |
| `04_error_by_month.png` | error per month, year holdout |
| `05_best_model_diagnostics.png` | scatter, residuals over time, residual histogram |
| `06_forecast_zoom.png` | first 8 weeks of the year holdout |
| `07_feature_importance.png` | what the tree model relies on |
| `08_rolling_backtest.png` | rolling 30-day backtest, actual vs top 4 |
| `09_error_by_horizon.png` | MAPE against days ahead |
| `10_fold_heatmap.png` | MAPE per fold |

## Findings

- Year holdout: **SARIMAX+exog** has the lowest MAE (29.2, MAPE 6.7%), then Ridge(+exog,lags) (29.5) and LightGBM(+exog,lags) (29.8). The weakest model is WeeklyMean (38.9).
- Every model under-forecasts on the year holdout: bias runs from 15 to 32 units (bias = actual minus forecast). Demand in 2017 sits above the 2014-2016 level, and no model trained on the earlier years sees that step.
- The error is largest in the spring peak (February to May 2017), where actual demand reaches 480 to 500 and the models stay near 420 to 450. See `04_error_by_month.png`.
- Rolling 30-day backtest: **WeeklyMean** is best (5.9% MAPE), then Ridge(+exog,lags) (6.2%) and SARIMAX+exog (6.3%). The weekly profile of the last year is a strong predictor at this horizon, and the level is still inside the training window.
- The univariate models (AutoETS, AutoTheta, RandomWalkDrift, MSTL) fail on the rolling folds: they extrapolate the June decline and land 30 to 35 units low.
- MAPE grows with the horizon for every model; the spread between models is small at 1 to 5 days and wide at 25 to 30 days. See `09_error_by_horizon.png`.
- The annual Fourier terms dominate the tree model, then temperature and the election and holiday flags. Weekly lags matter less than the yearly shape.

## Limits

- One dataset, one state, 3.5 years. Results do not transfer to other states without a rerun.
- The level in the annual view is driven by an external scenario (EPS/GDP/energy-sales growth in the repo notebooks), not by the series itself. For a plan-year forecast, scale the shape by the scenario total, as the original notebook does.
- `pyflux` used in the repo does not install on Python 3.13, so `SARIMAX+exog` stands in for the original ARIMAX model.
- No deep-learning or foundation models: the CPU-only Python 3.13 environment has no `torch` build, so models such as N-HiTS or Chronos cannot run here.
