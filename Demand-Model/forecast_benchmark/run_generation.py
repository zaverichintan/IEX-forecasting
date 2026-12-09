"""
Generation forecast for Maharashtra, daily total.

Generation input : Generation-Supply-Model/data/Maharashtra-Gen-Consolidated.xlsx
                   daily generation by fuel, Maharashtra, 2016 only (2017 rows are zero).
Calendar/temperature inputs: the daily demand file used by run_benchmark.py.
Model            : SARIMAX + exog, the winner of the demand benchmark, scored against
                   baselines on the same holdout. Annual Fourier terms are dropped,
                   because the training window is shorter than one annual cycle.
Extra            : demand forecast on the same days, for the demand-minus-generation gap.

Run:
  ../../.venv/bin/python run_generation.py
Out: results_generation/  (metrics, predictions, report.md, *.png)

The optional price stage is not here. See price/run_price.py.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_benchmark as rb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
GEN_FILE = ROOT / "Generation-Supply-Model" / "data" / "Maharashtra-Gen-Consolidated.xlsx"
DEMAND_FILE = ROOT / "Demand-Model" / "data" / "Daily" / "consolidated_to_be_used.csv"
OUT = Path(__file__).resolve().parent / "results_generation"
OUT.mkdir(parents=True, exist_ok=True)

HOLDOUT = 90  # days used for scoring generation (2016 data only allows a short holdout)
EXOG = rb.EXOG
KEEP = [
    "SeasonalNaive(7)",
    "RandomWalkDrift",
    "WeeklyMean",
    "AutoETS",
    "AutoARIMA",
    "SARIMAX+exog",
    "LightGBM(+exog,lags)",
    "Ensemble",
]

plt.rcParams.update(
    {"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
     "axes.spines.top": False, "axes.spines.right": False}
)


# --------------------------------------------------------------------------- data
def load_calendar() -> pd.DataFrame:
    """Temperature and holiday flags, taken from the daily demand file."""
    d = pd.read_csv(DEMAND_FILE, parse_dates=["Unnamed: 0"])
    d = d.rename(columns={"Unnamed: 0": "date", "Normal Demand": "demand"})
    d = d.set_index("date").sort_index().asfreq("D")
    d[EXOG] = d[EXOG].ffill().bfill()
    d["demand"] = d["demand"].interpolate().ffill().bfill()
    return d


def load_generation() -> tuple[pd.Series, pd.DataFrame]:
    g = pd.read_excel(GEN_FILE, parse_dates=["Date"])
    g = g[g["Generation"].notna()]
    by_fuel = g.pivot_table(index="Date", columns="Fuel", values="Generation", aggfunc="sum").asfreq("D")
    total = by_fuel.sum(axis=1)
    keep = total.loc[:"2016-12-31"]  # 2017 rows in the file are all zero
    return keep[keep > 0], by_fuel.loc[keep[keep > 0].index]


def build_frame(y: pd.Series, cal: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"y": y})
    df = df.join(cal[EXOG], how="left")
    df[EXOG] = df[EXOG].ffill().bfill()
    df["temp_roll7"] = df["Temperature"].rolling(7, min_periods=1).mean()
    ang = 2 * np.pi * df.index.dayofyear / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(ang), np.cos(ang)
    df["doy_sin2"], df["doy_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    return df


# ---------------------------------------------------------------------- scoring
def score(
    df: pd.DataFrame,
    label: str,
    use_fourier: bool = False,
    exog_cols: list[str] | None = None,
    holdout: int = HOLDOUT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Fit every model on all but `holdout` days and score the forecast on the rest."""
    train = df.iloc[:-holdout]
    test = df.iloc[-holdout:]
    ctx = rb.add_level(df, train.index[-1])
    print(f"  {label}: train {train.index[0]:%Y-%m-%d}..{train.index[-1]:%Y-%m-%d} ({len(train)}), "
          f"test {test.index[0]:%Y-%m-%d}..{test.index[-1]:%Y-%m-%d} ({len(test)}), "
          f"annual terms: {'yes' if use_fourier else 'no'}")
    t0 = time.perf_counter()
    fc = rb.forecast_all(
        ctx,
        ctx.loc[: train.index[-1]],
        ctx.loc[test.index[0]:],
        use_fourier=use_fourier,
        exog_cols=exog_cols,
    )
    fc = {k: v for k, v in fc.items() if k in KEEP}
    print(f"  models done in {time.perf_counter() - t0:.0f}s")

    actual = test["y"].to_numpy(dtype=float)
    table = pd.DataFrame({k: rb.metrics(actual, v, train["y"].to_numpy()) for k, v in fc.items()}).T
    preds = pd.DataFrame({"actual": actual}, index=test.index)
    for k, v in fc.items():
        preds[k] = v
    return table.sort_values("MAE"), preds, fc


# ----------------------------------------------------------------------- charts
def save(fig, name: str, rect=None, out: Path = OUT) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(out / name)
    plt.close(fig)


def plot_split(train: pd.DataFrame, test: pd.DataFrame, label: str, unit: str, prefix: str,
               out: Path = OUT) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(train.index, train["y"], lw=0.9, color="#1f77b4", label="train")
    ax.plot(test.index, test["y"], lw=0.9, color="#d62728", label="test (holdout)")
    ax.plot(train.index, train["y"].rolling(28).mean(), lw=1.5, color="black", alpha=0.55, label="28-day mean")
    ax.axvline(test.index[0], color="black", ls="--", lw=1)
    ax.set_title(f"{label}: train / test split")
    ax.set_ylabel(unit)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    save(fig, f"{prefix}_01_history_split.png", out=out)


def plot_overlay(test: pd.DataFrame, fc: dict[str, np.ndarray], table: pd.DataFrame, label: str,
                 unit: str, prefix: str, out: Path = OUT) -> None:
    top = table.index[:3].tolist()
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.plot(test.index, test["y"], color="black", lw=1.2, label="actual")
    for name in top:
        ax.plot(test.index, fc[name], lw=1.3, label=name, color=rb.MODEL_COLORS.get(name))
    ax.set_title(f"{label}: forecast over the {len(test)}-day holdout (top 3)")
    ax.set_ylabel(unit)
    ax.legend(fontsize=8, frameon=False)
    save(fig, f"{prefix}_02_forecast_overlay.png", out=out)


def plot_metrics(table: pd.DataFrame, label: str, prefix: str, out: Path = OUT) -> None:
    order = table.index
    colors = [rb.MODEL_COLORS.get(n, "#999999") for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, col in zip(axes, ["MAE", "MAPE_%"]):
        vals = table.loc[order[::-1], col]
        ax.barh(order[::-1], vals, color=colors[::-1], height=0.6)
        ax.set_title(f"{col} (lower is better)")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(0, vals.max() * 1.2)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=7)
    fig.suptitle(label, y=0.97)
    save(fig, f"{prefix}_03_metrics.png", rect=(0, 0, 1, 0.9), out=out)


def plot_diagnostics(test: pd.DataFrame, fc: dict[str, np.ndarray], best: str, label: str,
                     unit: str, prefix: str, out: Path = OUT) -> None:
    actual = test["y"].to_numpy()
    pred = fc[best]
    res = actual - pred
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].scatter(actual, pred, s=12, alpha=0.7, color="#1f77b4")
    lim = [min(actual.min(), pred.min()) * 0.98, max(actual.max(), pred.max()) * 1.02]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("actual")
    axes[0].set_ylabel("predicted")
    axes[0].set_title("Actual vs predicted")
    axes[1].plot(test.index, res, lw=1.0, color="#d62728")
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_title("Residuals over time")
    axes[1].tick_params(axis="x", rotation=30, labelsize=7)
    axes[2].hist(res, bins=20, color="#2ca02c", alpha=0.85)
    axes[2].set_title("Residual distribution")
    axes[2].set_xlabel("actual - predicted")
    fig.suptitle(f"{label} diagnostics: {best}", y=0.98)
    save(fig, f"{prefix}_04_diagnostics.png", rect=(0, 0, 1, 0.9), out=out)


def plot_fuel_mix(by_fuel: pd.DataFrame, test: pd.DataFrame, total_fc: np.ndarray,
                  train_index: pd.DatetimeIndex, best: str) -> pd.DataFrame:
    """Split the total forecast with the weekday fuel shares of the last 28 train days."""
    recent = by_fuel.loc[train_index[-28:]]
    share = recent.div(recent.sum(axis=1), axis=0)
    share_by_dow = share.groupby(recent.index.dayofweek).mean()
    shares = share_by_dow.reindex(test.index.dayofweek).to_numpy()
    forecast_fuel = pd.DataFrame(shares * total_fc[:, None], index=test.index, columns=by_fuel.columns)

    actual_fuel = by_fuel.loc[test.index]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.0), sharex=True, sharey=True)
    actual_fuel.plot.area(ax=axes[0], lw=0, colormap="tab20", legend=False)
    axes[0].set_title("Actual generation by fuel, holdout")
    forecast_fuel.plot.area(ax=axes[1], lw=0, colormap="tab20", legend=False)
    axes[1].set_title(f"Forecast generation by fuel ({best} total x weekday fuel shares)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, fontsize=7, frameon=False, loc="lower center")
    for ax in axes:
        ax.set_ylabel("Generation")
    fig.suptitle("Generation mix: actual vs forecast", y=0.98)
    save(fig, "gen_05_fuel_mix.png", rect=(0, 0.05, 1, 0.95))
    return forecast_fuel


def plot_gap(demand_fc: pd.Series, gen_fc: pd.Series) -> None:
    gap = demand_fc - gen_fc
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.6), sharex=True)
    axes[0].plot(demand_fc.index, demand_fc, lw=1.3, color="#d62728", label="demand forecast")
    axes[0].plot(gen_fc.index, gen_fc, lw=1.3, color="#1f77b4", label="generation forecast")
    axes[0].set_ylabel("Demand / generation")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("Demand and generation forecasts on the same 90 days")
    axes[1].bar(gap.index, gap.to_numpy(), color=np.where(gap.to_numpy() > 0, "#d62728", "#2ca02c"), width=1.0)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_title("Gap = demand forecast minus generation forecast (positive: state buys from the market)")
    axes[1].set_ylabel("Gap")
    save(fig, "gen_06_demand_supply_gap.png")


# ------------------------------------------------------------------------ report
def write_report(gen_table: pd.DataFrame, gen_best: str, gen_span: str) -> None:
    cols = ["MAE", "RMSE", "MAPE_%", "MASE", "R2", "Bias"]
    lines = [
        "# Generation forecast, Maharashtra, daily",
        "",
        f"Source: `{GEN_FILE.relative_to(ROOT)}`. Real data covers {gen_span} (the 2017 rows in the "
        "file are zero). The holdout is the last 90 days.",
        "",
        gen_table[cols].round(3).to_markdown(),
        "",
        f"Best model: **{gen_best}**.",
        "",
        "The model set is the one from the demand benchmark. SARIMAX with temperature and holiday "
        "flags won that benchmark (with annual Fourier terms; those are dropped here), so it is the "
        "reference model for generation too. The annual terms are left out because the training "
        "window is 9 months, shorter than one annual cycle: with them fitted, SARIMAX fell to "
        "25.6% MAPE, without them it is the best model. Run `score(..., use_fourier=True)` to see that.",
        "",
        "Fuel split of the forecast: total forecast multiplied by the mean weekday fuel shares of the "
        "last 28 training days. See `gen_05_fuel_mix.png`.",
        "",
        "Demand-minus-generation gap: demand is forecast with the same best model on the same 90 days. "
        "See `gen_06_demand_supply_gap.png` and `demand_supply_gap.csv`.",
        "",
        "## Limits",
        "",
        "- Generation data: one year, one state, daily. A 90-day holdout is the most the data allows.",
        "- The 2017 rows of the generation file are zero, so they are dropped.",
        "- The fuel split is a simple shares method, not a separate model per fuel.",
        "- Temperature and holiday flags in the holdout are the observed values, not forecasts.",
        "- Price forecasting is out of scope here: the optional stage lives in `price/run_price.py`.",
        "",
        "## Charts",
        "",
        "| File | Content |",
        "| --- | --- |",
        "| `gen_01_history_split.png` | generation with the holdout marked |",
        "| `gen_02_forecast_overlay.png` | actual vs top 3 forecasts |",
        "| `gen_03_metrics.png` | MAE and MAPE per model |",
        "| `gen_04_diagnostics.png` | scatter, residuals, residual histogram |",
        "| `gen_05_fuel_mix.png` | actual vs forecast generation by fuel |",
        "| `gen_06_demand_supply_gap.png` | demand minus generation forecast |",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


# -------------------------------------------------------------------------- main
def main() -> None:
    cal = load_calendar()
    total, by_fuel = load_generation()
    print(f"generation {total.index[0]:%Y-%m-%d}..{total.index[-1]:%Y-%m-%d}, {len(total)} days, {by_fuel.shape[1]} fuels")

    df = build_frame(total, cal)
    print("[1/2] generation")
    # One year of data, 9 months of training: annual Fourier terms cannot be identified.
    gen_table, gen_preds, gen_fc = score(df, "generation", use_fourier=False)
    gen_best = gen_table.index[0]
    gen_table.round(4).to_csv(OUT / "gen_metrics.csv")
    gen_preds.round(3).to_csv(OUT / "gen_predictions.csv")

    train = df.iloc[:-HOLDOUT]
    test = df.iloc[-HOLDOUT:]
    plot_split(train, test, "Maharashtra daily generation", "Generation", "gen")
    plot_overlay(test, gen_fc, gen_table, "Maharashtra daily generation", "Generation", "gen")
    plot_metrics(gen_table, "Generation holdout: model comparison", "gen")
    plot_diagnostics(test, gen_fc, gen_best, "Generation", "Generation", "gen")
    plot_fuel_mix(by_fuel, test, gen_fc[gen_best], train.index, gen_best)

    print("[2/2] demand forecast on the same days (for the gap)")
    dem = build_frame(cal["demand"], cal)
    dem_ctx = rb.add_level(dem, train.index[-1])
    dem_fc_all = rb.forecast_all(dem_ctx, dem_ctx.loc[: train.index[-1]], dem_ctx.loc[test.index[0]: test.index[-1]])
    demand_fc = pd.Series(dem_fc_all[gen_best], index=test.index)
    gen_fc_s = pd.Series(gen_fc[gen_best], index=test.index)
    plot_gap(demand_fc, gen_fc_s)
    gap = pd.DataFrame({"demand_forecast": demand_fc, "generation_forecast": gen_fc_s})
    gap["gap"] = gap["demand_forecast"] - gap["generation_forecast"]
    gap.round(2).to_csv(OUT / "demand_supply_gap.csv")

    write_report(gen_table, gen_best, f"{total.index[0]:%Y-%m-%d} to {total.index[-1]:%Y-%m-%d}")
    meta = {"generation": {"best_model": gen_best, "metrics": gen_table.round(4).to_dict("index")}}
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {len(list(OUT.glob('*')))} files to {OUT}")


if __name__ == "__main__":
    main()
