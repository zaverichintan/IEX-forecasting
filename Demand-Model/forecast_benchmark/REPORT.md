# Demand and generation forecasting: results

Scope: daily electricity **demand** and **generation** for Maharashtra. One model set is
scored on both series. Price forecasting is out of scope here.

All numbers below come from the files in this folder. Images are in `results/` (demand)
and `results_generation/` (generation). To rebuild them, run the two scripts in the
"Reproduce" section at the end.

---

## 1. Data

| Series | File | Period | Rows | Notes |
| --- | --- | --- | --- | --- |
| Demand | `../data/Daily/consolidated_to_be_used.csv` | 2014-06-01 to 2017-12-19 | 1,298 | daily, with temperature and holiday flags |
| Generation | `../../../Generation-Supply-Model/data/Maharashtra-Gen-Consolidated.xlsx` | 2016-01-01 to 2016-12-31 | 366 | daily, 10 fuels; the 2017 rows in the file are all zero |

Demand has 3.5 years, so it gets a 356-day holdout (the same split as the original
notebooks) and a rolling 30-day backtest. Generation has one year, so it gets the last
90 days as holdout.

![Demand over time](results/01_history_split.png)

---

## 2. Models

Eleven models, from simple baselines to a gradient boosting model:

| Model | Family | Inputs |
| --- | --- | --- |
| SeasonalNaive(7) | baseline | same weekday of last week |
| RandomWalkDrift | baseline | last value plus average growth |
| WeeklyMean | baseline | mean per weekday of the train set |
| AutoETS | exponential smoothing | demand or generation only |
| AutoTheta | theta decomposition | series only |
| MSTL | STL + ETS trend | series only |
| AutoARIMA | automatic ARIMA | series only |
| SARIMAX+exog | state-space ARIMA | series + temperature + holiday flags + annual Fourier terms |
| Ridge(+exog,lags) | regularised linear | calendar, temperature, flags, lags, extrapolated level |
| LightGBM(+exog,lags) | gradient boosting | same inputs, direct multi-horizon (28-day blocks) |
| Ensemble | mean of AutoARIMA, AutoETS, LightGBM | as above |

The forecasts are multi-step (356 or 90 days ahead), not one day ahead.

---

## 3. Demand results

### 3.1 Year holdout (356 days, 2016-12-29 to 2017-12-19)

| Model | MAE | MAPE % | MASE | R² | Bias |
| --- | --- | --- | --- | --- | --- |
| **SARIMAX+exog** | **29.19** | **6.75** | 1.45 | **0.12** | 20.7 |
| Ridge(+exog,lags) | 29.54 | 6.84 | 1.47 | 0.08 | 16.4 |
| LightGBM(+exog,lags) | 29.84 | 6.96 | 1.48 | 0.07 | 15.0 |
| Ensemble | 31.87 | 7.24 | 1.59 | -0.15 | 21.7 |
| RandomWalkDrift | 32.73 | 7.46 | 1.63 | -0.27 | 19.1 |
| SeasonalNaive(7) | 33.66 | 7.67 | 1.67 | -0.33 | 20.2 |
| MSTL | 34.63 | 7.84 | 1.72 | -0.41 | 24.1 |
| AutoETS | 35.11 | 7.94 | 1.75 | -0.44 | 25.2 |
| AutoTheta | 35.13 | 7.95 | 1.75 | -0.45 | 25.2 |
| AutoARIMA | 35.16 | 7.95 | 1.75 | -0.46 | 24.8 |
| WeeklyMean | 38.92 | 8.76 | 1.94 | -0.74 | 32.2 |

Bias is actual minus forecast. Every model under-forecasts: demand in 2017 sits above
the 2014-2016 level, and no model trained on the earlier years sees that step.

![Demand: actual vs forecast](results/02_forecast_overlay.png)

![Demand: model comparison](results/03_metrics_year.png)

The error is largest in the spring peak, February to May 2017, where demand reaches
480-500 and the models stay near 420-450.

![Demand: error by month](results/04_error_by_month.png)

![Demand: diagnostics of the best model](results/05_best_model_diagnostics.png)

### 3.2 Rolling 30-day backtest (5 origins, June to November 2017)

| Model | MAE | MAPE % | MASE | Bias |
| --- | --- | --- | --- | --- |
| **WeeklyMean** | **23.18** | **5.85** | 1.16 | 0.0 |
| Ridge(+exog,lags) | 24.39 | 6.21 | 1.22 | -4.7 |
| SARIMAX+exog | 25.96 | 6.33 | 1.30 | 16.0 |
| LightGBM(+exog,lags) | 27.44 | 6.91 | 1.37 | 0.6 |
| Ensemble | 31.89 | 7.86 | 1.59 | 14.8 |
| AutoARIMA | 33.08 | 8.23 | 1.65 | 9.7 |
| SeasonalNaive(7) | 36.01 | 8.88 | 1.80 | 15.4 |
| MSTL | 46.56 | 11.39 | 2.32 | 33.2 |
| AutoTheta | 47.05 | 11.49 | 2.35 | 34.1 |
| AutoETS | 47.10 | 11.50 | 2.35 | 34.2 |
| RandomWalkDrift | 48.14 | 11.76 | 2.40 | 34.1 |

At one month ahead the weekly profile of the last year is hard to beat. The univariate
models fail here: they extrapolate the June decline and land 30-35 units low.

![Demand: rolling backtest](results/08_rolling_backtest.png)

![Demand: error by horizon](results/09_error_by_horizon.png)

![Demand: MAPE per fold](results/10_fold_heatmap.png)

### 3.3 What the tree model uses

![Demand: feature importance](results/07_feature_importance.png)

The annual cycle (two Fourier harmonics) dominates, then temperature and the election
and holiday flags. Weekly lags matter less than the yearly shape.

---

## 4. Generation results

Same model set. Best demand model (SARIMAX) is the reference. One change: the annual
Fourier terms are dropped, because the training window is 9 months, shorter than one
annual cycle. With those terms fitted, SARIMAX dropped to 25.6% MAPE.

### 4.1 Holdout (90 days, 2016-10-03 to 2016-12-31)

| Model | MAE | MAPE % | MASE | R² | Bias |
| --- | --- | --- | --- | --- | --- |
| **SARIMAX+exog** | **27.91** | **7.58** | 0.94 | -0.18 | 11.1 |
| RandomWalkDrift | 29.92 | 8.08 | 1.01 | -0.24 | 16.3 |
| AutoARIMA | 31.46 | 8.47 | 1.06 | -0.32 | 18.5 |
| AutoETS | 31.74 | 8.54 | 1.07 | -0.33 | 19.0 |
| Ensemble | 34.41 | 9.15 | 1.16 | -0.54 | 25.9 |
| WeeklyMean | 38.75 | 10.28 | 1.31 | -0.86 | 30.5 |
| LightGBM(+exog,lags) | 43.05 | 11.35 | 1.45 | -1.51 | 40.1 |
| SeasonalNaive(7) | 44.79 | 11.82 | 1.51 | -1.66 | 38.0 |

![Generation: actual vs forecast](results_generation/gen_02_forecast_overlay.png)

![Generation: model comparison](results_generation/gen_03_metrics.png)

![Generation: diagnostics](results_generation/gen_04_diagnostics.png)

### 4.2 Forecast by fuel

The total forecast is split with the mean weekday fuel shares of the last 28 training
days. Coal carries 72.6% of the 2016 total, then nuclear 8.1%, gas 7.4%, wind 5.0%,
hydro 3.8% and biomass 2.1%.

![Generation: fuel mix](results_generation/gen_05_fuel_mix.png)

### 4.3 Demand minus generation

Demand and generation forecasts for the same 90 days. A positive gap means the state
buys from the market; a negative gap means it has a surplus.

![Demand-supply gap](results_generation/gen_06_demand_supply_gap.png)

The gap is positive until mid-November, then flips negative as generation rises.

---

## 5. Chronos-2: a pretrained model with no training

Amazon Chronos-2 is a foundation model. It is used as it comes: no training on this
data, no feature work, one call per forecast. It also returns 10% and 90% quantiles.
The script is `run_chronos.py`. It needs PyTorch, so it runs in a separate Python 3.12
environment (`.venv-chronos`); the repo venv on Python 3.13 has no `torch` build.

Three inputs are compared: the series alone, the series with temperature as a known
future value, and the series with temperature and the four holiday and flag columns.

| Model | Year MAE | Year MAPE % | Rolling MAE | Rolling MAPE % | Gen MAE | Gen MAPE % |
| --- | --- | --- | --- | --- | --- | --- |
| Chronos-2+temp | **28.16** | **6.52** | 30.96 | 7.71 | 40.80 | 10.90 |
| Chronos-2 | 32.49 | 7.43 | **30.36** | **7.60** | **36.04** | **9.60** |
| Chronos-2+exog | 35.12 | 8.02 | 31.76 | 7.92 | 40.11 | 10.68 |
| Best trained model | 29.19 (SARIMAX) | 6.75 | 23.18 (WeeklyMean) | 5.85 | 27.91 (SARIMAX) | 7.58 |

![Chronos against the trained models](results_chronos/ch_01_compare.png)

![Chronos on the year holdout](results_chronos/ch_02_year_overlay.png)

![Chronos on generation](results_chronos/ch_04_generation.png)

What this shows:

- With temperature as an input, Chronos-2 is the most accurate model on the 356-day
  demand holdout: MAE 28.2 against 29.2 for SARIMAX, with no training at all.
- The input set matters more than the model. Temperature alone moves the year-holdout
  MAE from 32.5 to 28.2. Adding the four flag columns, which are mostly zero, puts it
  back at 35.1.
- At 30 days ahead the trained models still win: 5.9% MAPE for the weekly profile
  against 7.6% for Chronos-2.
- On generation Chronos-2 is 6th of 11: 9.6% MAPE against 7.6% for SARIMAX. Nine months
  of history is short for a zero-shot model.
- The 80% interval is too narrow on the year holdout (63% of the days inside it) and
  too wide on generation (87%). It shows uncertainty, but it is not calibrated.
- Chronos-3, the model of the quickstart notebook, needs `torch>=2.7` and
  `transformers>=5`. PyTorch stopped Intel-macOS builds at 2.2.2, so Chronos-3 cannot
  run on this machine. Chronos-2 is the newest version that runs here.

### Fine-tuning on 2014-2016 did not help

Chronos-2 was also fine-tuned on the 2014-2016 days (LoRA, 600 steps), with a 90-day and a
356-day training horizon. **Fine-tuning did not help.** Both settings cut the annual
under-forecast of 2017: total bias falls from 5,533 units (zero-shot with temperature) to
1,768. But the error rises: MAE 32.1 and 32.7, against 28.2 for zero-shot, because the
fine-tuned model over-forecasts from June to September. It trades a steady low bias for a
seasonal error. It does not close the gap, and it does not beat the model it came from.

![Bias per month, fine-tuned against zero-shot](results_chronos_finetune/ft_02_monthly_bias.png)

Full numbers and the remaining charts: [`results_chronos/report.md`](results_chronos/report.md)
and [`results_chronos_finetune/report.md`](results_chronos_finetune/report.md).

---

## 6. Findings

1. **Feature-based models win.** With temperature, holiday flags and the annual cycle,
   SARIMAX is best on both series: 6.75% MAPE on demand, 7.58% on generation. The one
   exception is the 356-day demand holdout, where Chronos-2 with temperature is better
   (6.52%).
2. **The annual cycle is the main signal** in demand. Without it, the same SARIMAX model
   is the weakest model on the generation file.
3. **Long horizons under-forecast.** Demand for a full year is under-predicted by 15-32
   units, because the level steps up in 2017. Treat the plan-year forecast as a shape,
   then scale it with a known annual total, as the original notebooks do.
4. **One month ahead is a different problem.** There the simple weekly profile wins
   (5.9% MAPE), because the level is still inside the training window.
5. **Trees cannot extrapolate.** LightGBM needs the level as a feature and a
   level-scaled target; without that it lands 34 units low on the year holdout.
6. **A pretrained model is close, but not a replacement.** Chronos-2 needs no training
   and wins the long demand holdout by 1 unit of MAE. It loses at 30 days ahead and on
   generation, and it needs a good covariate set to do well.
7. **Fine-tuning Chronos-2 did not help.** Training it on 2014-2016 lowers the 2017
   under-forecast (bias 5,533 to 1,768 units) but raises the error (MAE 28.2 to 32.1),
   with a new over-forecast from June to September. The 2017 level step is not in the
   training years, so more training on those years cannot learn it.

---

## 7. Limits

- One state, 1,298 demand days and 366 generation days. Other states need a rerun.
- Temperature and holiday flags in the test window are the observed values, not
  forecasts. This is a known-covariate evaluation.
- The generation fuel split is a shares method, not a separate model per fuel.
- `pyflux` from the original notebooks does not install on Python 3.13, so SARIMAX
  (statsmodels) stands in for the original ARIMAX.
- Deep models were tested through Chronos-2 only (section 5): zero-shot, and one LoRA
  fine-tune with two settings. Other deep models (N-HiTS and similar) were not tested.
- Price forecasting is out of scope. The optional stage is in `price/run_price.py`
  (2023-2025 IEX data, a different period).

---

## 8. Reproduce

```bash
cd Demand-Model/forecast_benchmark
../../.venv/bin/python run_benchmark.py                # demand: results/
../../.venv/bin/python run_generation.py               # generation: results_generation/
../../.venv/bin/python price/run_price.py              # optional price stage: price/results_price/

# Chronos stage, Python 3.12 (no torch build for 3.13 on Intel macOS)
python3.12 -m venv .venv-chronos
.venv-chronos/bin/pip install -r requirements-chronos.txt
.venv-chronos/bin/python run_chronos.py                # Chronos-2 zero-shot: results_chronos/
.venv-chronos/bin/python run_chronos_finetune.py       # fine-tune + report: results_chronos_finetune/
```

Metrics and predictions are written as CSV next to the charts. Outputs are deterministic:
the random seeds and the LightGBM settings are fixed.

| File | Content |
| --- | --- |
| `results/metrics_year_holdout.csv` | demand, 356-day holdout |
| `results/metrics_rolling_30d.csv` | demand, rolling backtest |
| `results/predictions_year_holdout.csv` | demand, actual and every forecast |
| `results_generation/gen_metrics.csv` | generation, 90-day holdout |
| `results_generation/gen_predictions.csv` | generation, actual and every forecast |
| `results_generation/demand_supply_gap.csv` | demand minus generation, 90 days |
| `results_chronos/compare_year.csv` | Chronos-2 and every trained model, year holdout |
| `results_chronos/compare_rolling.csv` | same, rolling 30-day backtest |
| `results_chronos/compare_generation.csv` | same, generation holdout |
| `results_chronos_finetune/ft_compare.csv` | fine-tuned Chronos-2 and every other model, year holdout |
| `results_chronos_finetune/ft_monthly_bias.csv` | bias per month, fine-tuned and zero-shot |
