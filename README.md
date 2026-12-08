# Elekore

**Electricity price forecasting for India's deregulated power markets.**

Elekore is a collection of Jupyter notebooks and Python experiments that model the
building blocks of short-term power prices — demand, temperature and generation —
for Maharashtra, and wire them into a weekly forecasting pipeline driven by
ARIMAX / VARMAX time-series models.

Electricity prices are not forecast directly. They are treated as the outcome of a
market clearing between demand and supply, so each driver is forecast separately and
then recombined.

---

## Table of contents

- [How it fits together](#how-it-fits-together)
- [Repository layout](#repository-layout)
- [Model catalogue](#model-catalogue)
- [Getting started](#getting-started)
- [Data](#data)
- [Working with the notebooks](#working-with-the-notebooks)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)

---

## How it fits together

```mermaid
flowchart LR
    T[Temperature model<br/>ARIMA] --> D
    H[Historical demand<br/>exogenous: holidays, GDP,<br/>energy sales] --> D
    D[Demand model<br/>ARIMAX / VARMAX] --> S
    G[Generation &amp; supply model<br/>ARIMA / VARMA] --> S
    C[C&amp;I demand at IEX] --> P
    S[Supply–demand balance] --> P[Price outlook]
```

The same three-stage shape repeats for every resolution the models support — hourly,
daily and daily-by-time-block — because the load curve, and therefore the price curve,
looks different at each one.

## Repository layout

| Path | What's in it |
| --- | --- |
| `Demand-Model/` | State demand forecasting: data preparation from Excel, per-time-block ARIMAX models, scenario forecasts (2/3/4), peak vs. off-peak, and daily → hourly disaggregation. `old/` keeps early ARIMA, gradient boosting and scratch experiments. |
| `Temperate-Model/` | ARIMA models for temperature, the main exogenous driver of demand. |
| `Generation-Supply-Model/` | Supply-side modelling for Maharashtra: conventional and renewable generation, fuel-wise output, and a consolidated VARMA model. |
| `IEX_Demand/` | Commercial & industrial (C&I) demand and exchange-level demand used on the price side. |
| `python-server-integration/` | Notebooks that read inputs from MongoDB, run the models per state, and write forecasts back to the database. The production-shaped version of the pipeline. |
| `input_format/` | The canonical input contract — CSVs a model expects, so new data can be dropped in without touching notebook code. |
| `tut_scripts/` | Reference material: ARIMA, VARMA/VARIMAX in [PyFlux](https://github.com/RJT1990/pyflux), a multivariate LSTM in Keras, and AdaBoost. Useful as worked examples and a sanity check on the production models. |

## Model catalogue

| Model | Notebook | Target | Key inputs |
| --- | --- | --- | --- |
| ARIMAX (per time block) | `Demand-Model/Multi_ARIMA_daily_time_block.ipynb` | Daily demand, one model per time block | Temperature, occasion, election, gazetted holiday, weekend |
| Scenario demand forecast | `Demand-Model/daily_forecast_maharashtra_data_peak_off_peak_final_scenario234.ipynb` | Demand under scenarios 2/3/4, peak and off-peak | GDP, energy sales, historical base demand |
| Daily → hourly | `Demand-Model/Data_daily_to_hourly.ipynb` | Hourly demand | Daily forecast + historical load shape |
| ARIMA (temperature) | `Temperate-Model/ARIMA_temperture.ipynb` | Hourly / daily temperature | Historical temperature series |
| ARIMA / VARMA (supply) | `Generation-Supply-Model/maharashtra/*` | Conventional and RE generation, fuel-wise | Installed capacity, historical generation |
| VARMAX | `tut_scripts/PyFlux_VARMA.ipynb`, `Varma_complete.ipynb`, `Varmax_try.ipynb` | Multivariate series (demand + exogenous) | Multiple endogenous series |
| LSTM | `tut_scripts/Multi-variate-LSTM-lsdataset.ipynb` | Univariate series from multivariate inputs | Pollution / weather style multivariate data |

Most of the fitted models are ARIMAX with `ar=4, ma=4`, estimated by MLE through
PyFlux, e.g.:

```python
model = pf.ARIMAX(data=train, formula='Demand~Temperature+Occasion+Election+GH+Weekend',
                  ar=4, ma=4, family=pf.Normal())
result = model.fit("MLE")
```

## Getting started

```bash
git clone https://github.com/zaverichintan/elekore.git
cd elekore
python3.7 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
jupyter lab
```

**A note on PyFlux.** PyFlux is no longer maintained: the last release, 0.4.15, is from
2017 and does not build on Python 3.11 or newer. `requirements.txt` therefore targets
CPython 3.7, which is the path of least resistance. The `tut_scripts/` LSTM example
also needs `keras` and a TensorFlow 1.x backend; those lines are commented out in
`requirements.txt` because they are a large download most runs never need.

Suggested reading order:

1. `tut_scripts/` — get a feel for ARIMA and VARMAX on small datasets.
2. `Demand-Model/daily_forecast_maharashtra_data_prep.ipynb` — build the demand inputs.
3. `Demand-Model/Multi_ARIMA_daily_time_block.ipynb` — fit and evaluate the demand model.
4. `Temperate-Model/` and `Generation-Supply-Model/` — the remaining drivers.
5. `python-server-integration/Code/` — the end-to-end, database-backed version.

## Data

Sample data ships with the repo so the notebooks run out of the box:

- `Demand-Model/data/` — historical Maharashtra base demand (CSV and XLSX), scenario
  inputs (GDP, energy sales), and generated ARIMA outputs.
- `Temperate-Model/data/temperature_data.csv` — historical temperature series.
- `Generation-Supply-Model/maharashtra/data/` — conventional and renewable generation.
- `IEX_Demand/` — C&I demand at the exchange.
- `tut_scripts/data/` — small public datasets used by the tutorial notebooks.

`input_format/` defines the shape new data must take before a model will accept it:

| File | Feeds |
| --- | --- |
| `input_format/Demand_model/sce1/consolidate_demand_to_be_used.csv` | Demand model, scenario 1 |
| `input_format/Demand_model/sce234/*.xlsx` | Demand model, scenarios 2/3/4 |
| `input_format/Temperature_model/temp_mumbai_hourly_formated.csv` | Temperature model |

The `python-server-integration/` notebooks expect a local MongoDB instance on
`localhost:27017` with an `epf_db` database containing the `hourly_state_demand_input`,
`temperature_input` and `temperature_output` collections. Point `MongoClient` at your
own host if you keep the data elsewhere.

## Working with the notebooks

- Notebooks carry saved outputs. To see a model's actual fit and error metrics, scroll
  to the cells calling `model.plot_fit()`, `model.predict()` and the RMSE calculation —
  the demand model reports RMSE on a held-out tail of the series.
- Paths are relative to each model folder, so start Jupyter from the folder you are
  working in (or adjust the `read_csv` / `read_excel` calls at the top).
- `.ipynb_checkpoints/` folders are checked in from years of local editing. They are
  regenerated by Jupyter and can be ignored or removed.

## Known limitations

- The notebooks are research code, not a packaged library: no CLI, no tests, no module
  layout. Expect to edit cells rather than import functions.
- Some cells retain Python 2-era pandas idioms (`.append` on a `DataFrame`,
  `convert_objects`) and will need small updates on modern pandas.
- Scenario and peak/off-peak logic is embedded in individual notebooks rather than
  shared, so changes have to be repeated across them.
- Forecast quality is only as good as the exogenous inputs; GDP and energy-sales
  projections are supplied as spreadsheets.

## Contributing

Issues and pull requests are welcome — particularly around packaging the demand and
temperature models into reusable modules, replacing the PyFlux dependency with a
maintained ARIMAX/VARMAX implementation (`statsmodels`), and adding backtests with
reported error metrics per horizon.

## License

Elekore is released under the [PolyForm Noncommercial License 1.0.0](LICENSE).

In short: you are free to read, copy, modify and share the code for **noncommercial**
purposes — personal study, research, teaching, and use by non-profits, educational
institutions and government bodies. **Commercial use is not granted.** Using it in a
business, in a commercial product, or to deliver paid services requires a separate
written licence from the copyright holder. There is no warranty of any kind.

The full terms are in [`LICENSE`](LICENSE). If you need commercial rights, open an
issue or contact the maintainer to discuss one.
