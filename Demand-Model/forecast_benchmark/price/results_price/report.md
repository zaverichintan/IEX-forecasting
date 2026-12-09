# IEX day-ahead price forecast

File: `Demand-Model/forecast_benchmark/price/data/iex_dam_daily_price.csv`, column `mcp`. Daily mean of the 96 IEX day-ahead blocks, in Rs/kWh. Period 2023-01-01 to 2025-10-01.

Source: `IEX_Market_Data.csv` from github.com/divyeshBhartiya/IEXInsiderMCP (MIT licence), compiled from IEX public disclosures. `prepare_iex_prices.py` reduces the block file to one row per day.

Train: 2023-01-01 to 2024-10-01. Test: 2024-10-02 to 2025-10-01 (365 days).

Inputs: weekday, annual Fourier terms, and the IEX cleared demand and supply of the same day. Demand and supply are the observed values, so this is a known-covariate run, not a real-time one.

|                      |   MAE |   RMSE |   MAPE_% |   MASE |     R2 |   Bias |
|:---------------------|------:|-------:|---------:|-------:|-------:|-------:|
| SARIMAX+exog         | 0.444 |  0.56  |   11.347 |  0.397 |  0.633 | -0.062 |
| LightGBM(+exog,lags) | 0.907 |  1.186 |   24.16  |  0.811 | -0.645 | -0.193 |
| Ensemble             | 0.922 |  1.145 |   27.098 |  0.824 | -0.532 | -0.727 |
| AutoARIMA            | 0.954 |  1.202 |   28.689 |  0.853 | -0.689 | -0.768 |
| SeasonalNaive(7)     | 1.128 |  1.356 |   32.274 |  1.008 | -1.149 | -1     |
| WeeklyMean           | 1.221 |  1.42  |   35.384 |  1.092 | -1.358 | -1.143 |
| AutoETS              | 1.287 |  1.483 |   37.171 |  1.151 | -1.571 | -1.22  |
| RandomWalkDrift      | 1.386 |  1.61  |   40.765 |  1.238 | -2.031 | -1.317 |

Best model: **SARIMAX+exog**.

## Limits

- The price series is 2023-2025, so it does not overlap the demand and generation data of this repo (2014-2017). The three series cannot be joined into one experiment.
- IEX demand and supply are observed inputs, not forecasts.
- Out of scope for the demand and generation report. See `../../REPORT.md` for that.

## Charts

| File | Content |
| --- | --- |
| `price_01_history_split.png` | IEX price with the holdout marked |
| `price_02_forecast_overlay.png` | actual vs top 3 price forecasts |
| `price_03_metrics.png` | price MAE and MAPE per model |
| `price_04_diagnostics.png` | price residuals |
