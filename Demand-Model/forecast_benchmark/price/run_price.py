"""
Optional price stage: IEX day-ahead price forecast.

Out of scope for the demand and generation study. This file keeps the stage so the
same model set can be scored on a price series when one is available.

Input : a CSV with a date column and a price column. The default is the bundled
        daily IEX day-ahead series in `data/iex_dam_daily_price.csv` (2023-2025,
        built by `prepare_iex_prices.py`).
Model : the model set of run_generation.py, with weekday, annual Fourier terms and,
        when present, the same-day IEX demand and supply as inputs.

Run:
  ../../.venv/bin/python price/run_price.py                      # bundled IEX data
  ../../.venv/bin/python price/run_price.py --price prices.csv --price-col price
Out: price/results_price/  (metrics, predictions, report.md, *.png)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # sibling stage: run_generation.py

import run_benchmark as rb  # noqa: E402
import run_generation as g  # noqa: E402

ROOT = HERE.parents[2]
OUT = HERE / "results_price"
OUT.mkdir(parents=True, exist_ok=True)

PRICE_HOLDOUT = 365  # days used for scoring price
DEFAULT_PRICE = HERE / "data" / "iex_dam_daily_price.csv"
PRICE_EXOG = ["Weekend", "IEX_Demand", "IEX_Supply"]

plt.rcParams.update(
    {"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
     "axes.spines.top": False, "axes.spines.right": False}
)


# --------------------------------------------------------------------------- data
def load_price_csv(path: Path, col: str) -> tuple[pd.Series, pd.DataFrame]:
    """Read a price CSV and keep the market columns that can act as inputs."""
    p = pd.read_csv(path)
    date_col = next((c for c in p.columns if "date" in c.lower()), None)
    if date_col is None or col not in p.columns:
        raise SystemExit(f"price file needs a date column and a '{col}' column; found {list(p.columns)}")
    p[date_col] = pd.to_datetime(p[date_col])
    p = p.set_index(date_col).sort_index().asfreq("D")
    series = p[col].astype(float).interpolate()
    extra = pd.DataFrame(index=p.index)
    for src, dst in [("iex_demand", "IEX_Demand"), ("iex_supply", "IEX_Supply")]:
        if src in p.columns:
            extra[dst] = p[src].astype(float).interpolate()
    return series, extra


def build_price_frame(y: pd.Series, extra: pd.DataFrame) -> pd.DataFrame:
    """Price frame: no temperature or holiday flags exist for these dates, so the
    inputs are the date itself plus the IEX demand and supply columns when present."""
    df = pd.DataFrame({"y": y}).join(extra, how="left")
    ang = 2 * np.pi * df.index.dayofyear / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(ang), np.cos(ang)
    df["doy_sin2"], df["doy_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    df["Weekend"] = (df.index.dayofweek >= 5).astype(float)
    return df


# ------------------------------------------------------------------------ report
def write_report(table: pd.DataFrame, best: str, info: dict[str, str], path: Path, col: str) -> None:
    cols = ["MAE", "RMSE", "MAPE_%", "MASE", "R2", "Bias"]
    lines = [
        "# IEX day-ahead price forecast",
        "",
        f"File: `{info['file']}`, column `{col}`. Daily mean of the 96 IEX day-ahead blocks, "
        f"in Rs/kWh. Period {info['period']}.",
        "",
        "Source: `IEX_Market_Data.csv` from github.com/divyeshBhartiya/IEXInsiderMCP (MIT licence), "
        "compiled from IEX public disclosures. `prepare_iex_prices.py` reduces the block file to "
        "one row per day.",
        "",
        f"Train: {info['train']}. Test: {info['test']} ({PRICE_HOLDOUT} days).",
        "",
        "Inputs: weekday, annual Fourier terms, and the IEX cleared demand and supply of the "
        "same day. Demand and supply are the observed values, so this is a known-covariate run, "
        "not a real-time one.",
        "",
        table[cols].round(3).to_markdown(),
        "",
        f"Best model: **{best}**.",
        "",
        "## Limits",
        "",
        "- The price series is 2023-2025, so it does not overlap the demand and generation data of "
        "this repo (2014-2017). The three series cannot be joined into one experiment.",
        "- IEX demand and supply are observed inputs, not forecasts.",
        "- Out of scope for the demand and generation report. See `../../REPORT.md` for that.",
        "",
        "## Charts",
        "",
        "| File | Content |",
        "| --- | --- |",
        "| `price_01_history_split.png` | IEX price with the holdout marked |",
        "| `price_02_forecast_overlay.png` | actual vs top 3 price forecasts |",
        "| `price_03_metrics.png` | price MAE and MAPE per model |",
        "| `price_04_diagnostics.png` | price residuals |",
    ]
    (path).write_text("\n".join(lines) + "\n")


# -------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", type=str, default="auto", help="CSV file with prices, or 'auto' for the bundled series")
    ap.add_argument("--price-col", type=str, default="mcp", help="name of the price column")
    args = ap.parse_args()

    price_file = DEFAULT_PRICE if args.price == "auto" else Path(args.price)
    if not price_file.exists():
        raise SystemExit(f"no price file at {price_file}")

    series, extra = load_price_csv(price_file, args.price_col)
    df = build_price_frame(series, extra)
    print(f"price {price_file.name}: {len(df)} days, {df.index[0]:%Y-%m-%d}..{df.index[-1]:%Y-%m-%d}")

    table, preds, fc = g.score(
        df,
        "price",
        use_fourier=len(df) > 730,
        exog_cols=PRICE_EXOG,
        holdout=PRICE_HOLDOUT,
    )
    best = table.index[0]
    print(table[["MAE", "MAPE_%", "Bias"]].round(2).to_string())
    table.round(4).to_csv(OUT / "price_metrics.csv")
    preds.round(3).to_csv(OUT / "price_predictions.csv")

    train, test = df.iloc[:-PRICE_HOLDOUT], df.iloc[-PRICE_HOLDOUT:]
    g.plot_split(train, test, "IEX day-ahead price", "Rs/kWh", "price", out=OUT)
    g.plot_overlay(test, fc, table, "IEX day-ahead price", "Rs/kWh", "price", out=OUT)
    g.plot_metrics(table, "Price holdout: model comparison", "price", out=OUT)
    g.plot_diagnostics(test, fc, best, "Price", "Rs/kWh", "price", out=OUT)

    info = {
        "file": str(price_file.relative_to(ROOT)) if price_file.is_relative_to(ROOT) else str(price_file),
        "period": f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}",
        "train": f"{train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d}",
        "test": f"{test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d}",
    }
    write_report(table, best, info, OUT / "report.md", args.price_col)
    meta = {"price": {"best_model": best, "metrics": table.round(4).to_dict("index")}}
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {len(list(OUT.glob('*')))} files to {OUT}")


if __name__ == "__main__":
    main()
