# Electricity demand and generation forecasting

Forecasting for Indian state electricity systems. The repository holds the data
preparation notebooks and a benchmark of modern forecasting models for daily
**demand** and daily **generation**.

Full results with all charts: [`Demand-Model/forecast_benchmark/REPORT.md`](Demand-Model/forecast_benchmark/REPORT.md).

## What is in the repo

| Folder | Content |
| --- | --- |
| `Demand-Model/` | daily and hourly demand data, notebooks, temperature series |
| `Generation-Supply-Model/` | state-wise generation, installed capacity, PLF, outages |
| `IEX_Demand/` | C&I demand and industrial tariff data |
| `Temperate-Model/` | temperature models |
| `python-server-integration/` | notebooks that read the results from MongoDB |
| `Demand-Model/forecast_benchmark/` | model benchmark: demand and generation scripts, results, charts, report |
| `Demand-Model/forecast_benchmark/price/` | optional IEX price stage, kept apart from this study |

## Results at a glance

Daily demand, Maharashtra, 356-day holdout (2016-12-29 to 2017-12-19):

| Model | MAE | MAPE |
| --- | --- | --- |
| SARIMAX + temperature + holidays + annual cycle | **29.2** | **6.7%** |
| Ridge regression with lag features | 29.5 | 6.8% |
| LightGBM with lag features | 29.8 | 7.0% |
| Seasonal naive (same weekday last week) | 33.7 | 7.7% |

![Demand: actual vs forecast](Demand-Model/forecast_benchmark/results/02_forecast_overlay.png)

![Demand: model comparison](Demand-Model/forecast_benchmark/results/03_metrics_year.png)

### Chronos-2: a pretrained model, no training

Amazon Chronos-2 is a foundation model. Used as it comes, with temperature as an input,
it is the most accurate model on this holdout: **28.2 MAE and 6.5% MAPE**, against 29.2
and 6.7% for SARIMAX. It wins by 1 unit on the long holdout only. At 30 days ahead the
weekly profile is better (5.9% against 7.6%), and on generation SARIMAX is better (7.6%
against 9.6%).

A fine-tune of Chronos-2 on the 2014-2016 days did not help. It cuts the 2017
under-forecast, but it raises the error (MAE 32.1 against 28.2), so it does not close the
gap. See
[`results_chronos_finetune/report.md`](Demand-Model/forecast_benchmark/results_chronos_finetune/report.md).

![Chronos against the trained models](Demand-Model/forecast_benchmark/results_chronos/ch_01_compare.png)

Daily generation, Maharashtra, 90-day holdout (2016-10-03 to 2016-12-31):

| Model | MAE | MAPE |
| --- | --- | --- |
| SARIMAX + temperature + holidays | **27.9** | **7.6%** |
| Random walk with drift | 29.9 | 8.1% |
| AutoARIMA | 31.5 | 8.5% |
| Seasonal naive (same weekday last week) | 44.8 | 11.8% |

![Generation: actual vs forecast](Demand-Model/forecast_benchmark/results_generation/gen_02_forecast_overlay.png)

![Generation: forecast by fuel](Demand-Model/forecast_benchmark/results_generation/gen_05_fuel_mix.png)

Demand forecast minus generation forecast, same 90 days. A positive gap means the state
buys from the market.

![Demand minus generation](Demand-Model/forecast_benchmark/results_generation/gen_06_demand_supply_gap.png)

## Main finding

The annual cycle and temperature carry most of the signal. A SARIMAX model with
temperature, holiday flags and annual Fourier terms is best on both series. Across a
full year every model under-forecasts, because demand steps up in 2017. Use the yearly
forecast as a shape, then scale it with a known annual total.

## Run the benchmark

```bash
python -m venv .venv
.venv/bin/pip install -r Demand-Model/forecast_benchmark/requirements.txt

cd Demand-Model/forecast_benchmark
../../.venv/bin/python run_benchmark.py                # demand -> results/
../../.venv/bin/python run_generation.py               # generation -> results_generation/
```

The price stage is optional and separate: `../../.venv/bin/python price/run_price.py`
writes to `price/results_price/`.

The Chronos stage needs PyTorch, which has no build for Python 3.13 on Intel macOS, so
it runs in its own Python 3.12 environment:

```bash
python3.12 -m venv .venv-chronos
.venv-chronos/bin/pip install -r requirements-chronos.txt
.venv-chronos/bin/python run_chronos.py               # Chronos-2 -> results_chronos/
```

Metrics, predictions, charts and a written report are written to the `results/` and
`results_generation/` folders, and the Chronos results to `results_chronos/`. The
trained scripts are deterministic.
