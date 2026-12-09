# Generation forecast, Maharashtra, daily

Source: `Generation-Supply-Model/data/Maharashtra-Gen-Consolidated.xlsx`. Real data covers 2016-01-01 to 2016-12-31 (the 2017 rows in the file are zero). The holdout is the last 90 days.

|                      |    MAE |   RMSE |   MAPE_% |   MASE |     R2 |   Bias |
|:---------------------|-------:|-------:|---------:|-------:|-------:|-------:|
| SARIMAX+exog         | 27.908 | 35.875 |    7.583 |  0.942 | -0.182 | 11.053 |
| RandomWalkDrift      | 29.924 | 36.801 |    8.075 |  1.01  | -0.244 | 16.301 |
| AutoARIMA            | 31.457 | 37.854 |    8.471 |  1.062 | -0.316 | 18.548 |
| AutoETS              | 31.741 | 38.097 |    8.541 |  1.072 | -0.333 | 19.039 |
| Ensemble             | 34.412 | 40.977 |    9.152 |  1.162 | -0.542 | 25.889 |
| WeeklyMean           | 38.754 | 45.035 |   10.279 |  1.308 | -0.863 | 30.542 |
| LightGBM(+exog,lags) | 43.047 | 52.242 |   11.35  |  1.453 | -1.506 | 40.08  |
| SeasonalNaive(7)     | 44.791 | 53.859 |   11.824 |  1.512 | -1.664 | 37.957 |

Best model: **SARIMAX+exog**.

The model set is the one from the demand benchmark. SARIMAX with temperature and holiday flags won that benchmark (with annual Fourier terms; those are dropped here), so it is the reference model for generation too. The annual terms are left out because the training window is 9 months, shorter than one annual cycle: with them fitted, SARIMAX fell to 25.6% MAPE, without them it is the best model. Run `score(..., use_fourier=True)` to see that.

Fuel split of the forecast: total forecast multiplied by the mean weekday fuel shares of the last 28 training days. See `gen_05_fuel_mix.png`.

Demand-minus-generation gap: demand is forecast with the same best model on the same 90 days. See `gen_06_demand_supply_gap.png` and `demand_supply_gap.csv`.

## Limits

- Generation data: one year, one state, daily. A 90-day holdout is the most the data allows.
- The 2017 rows of the generation file are zero, so they are dropped.
- The fuel split is a simple shares method, not a separate model per fuel.
- Temperature and holiday flags in the holdout are the observed values, not forecasts.
- Price forecasting is out of scope here: the optional stage lives in `price/run_price.py`.

## Charts

| File | Content |
| --- | --- |
| `gen_01_history_split.png` | generation with the holdout marked |
| `gen_02_forecast_overlay.png` | actual vs top 3 forecasts |
| `gen_03_metrics.png` | MAE and MAPE per model |
| `gen_04_diagnostics.png` | scatter, residuals, residual histogram |
| `gen_05_fuel_mix.png` | actual vs forecast generation by fuel |
| `gen_06_demand_supply_gap.png` | demand minus generation forecast |
