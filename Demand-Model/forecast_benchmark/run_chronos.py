"""
Chronos-2 (Amazon) zero-shot forecast of Maharashtra demand and generation.

Chronos is a pretrained foundation model. It is used as it comes, with no
training on this data, and the result goes into the same holdouts as the
classic benchmark in run_benchmark.py and run_generation.py.

It needs PyTorch. PyTorch has no build for Python 3.13 on Intel macOS, so this
stage runs in its own Python 3.12 environment:

  python3.12 -m venv .venv-chronos
  .venv-chronos/bin/pip install -r requirements-chronos.txt

Run:  .venv-chronos/bin/python run_chronos.py
Out:  results_chronos/  (metrics, predictions, report.md, *.png)

The other models are not retrained here. Their scores are read from
results/ and results_generation/, so run those two stages first.

Three variants run on every holdout:
  Chronos-2        the series alone
  Chronos-2+temp   with temperature as a known future covariate
  Chronos-2+exog   with temperature and the four holiday/flag columns

Note on versions: Chronos-3 (amazon/chronos-3-*, the model of the quickstart
notebook) needs torch>=2.7 and transformers>=5, and neither has an Intel-macOS
build. This stage therefore uses Chronos-2.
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

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEMAND_FILE = ROOT / "Demand-Model" / "data" / "Daily" / "consolidated_to_be_used.csv"
GEN_FILE = ROOT / "Generation-Supply-Model" / "data" / "Maharashtra-Gen-Consolidated.xlsx"
OUT = HERE / "results_chronos"
OUT.mkdir(parents=True, exist_ok=True)
BENCH = HERE / "results"
GEN_BENCH = HERE / "results_generation"

MODEL_ID = "amazon/chronos-2"
YEAR_HORIZON = 356  # same holdout as run_benchmark.py
ROLL_HORIZON = 30
ROLL_STEP = 30
ROLL_START = "2017-06-23"
HOLDOUT = 90  # same holdout as run_generation.py
EXOG = ["Temperature", "Weekend", "Occasion", "GH", "Election"]
QUANTILES = [0.1, 0.5, 0.9]
VARIANTS = {
    "Chronos-2": [],
    "Chronos-2+temp": ["Temperature"],
    "Chronos-2+exog": EXOG,
}
COLORS = {"Chronos-2": "#6a3d9a", "Chronos-2+temp": "#ff9f1c", "Chronos-2+exog": "#b15928"}
BENCH_COLOR = "#999999"

plt.rcParams.update(
    {"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
     "axes.spines.top": False, "axes.spines.right": False}
)


# --------------------------------------------------------------------------- data
def load_demand() -> pd.DataFrame:
    df = pd.read_csv(DEMAND_FILE, parse_dates=["Unnamed: 0"])
    df = df.rename(columns={"Unnamed: 0": "date", "Normal Demand": "y"})
    df = df.set_index("date").sort_index().asfreq("D")
    df["y"] = df["y"].interpolate().ffill().bfill()
    df[EXOG] = df[EXOG].ffill().bfill()
    return df


def load_generation(cal: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_excel(GEN_FILE, parse_dates=["Date"])
    g = g[g["Generation"].notna()]
    total = g.pivot_table(index="Date", columns="Fuel", values="Generation", aggfunc="sum").asfreq("D").sum(axis=1)
    total = total.loc[:"2016-12-31"]  # 2017 rows in the file are all zero
    total = total[total > 0]
    df = pd.DataFrame({"y": total}).join(cal[EXOG], how="left")
    df[EXOG] = df[EXOG].ffill().bfill()
    return df


def metrics(actual: np.ndarray, pred: np.ndarray, y_train: np.ndarray) -> dict[str, float]:
    """The metric set of run_benchmark.py, so the numbers are comparable."""
    ok = ~np.isnan(pred)
    a, p = actual[ok], pred[ok]
    err = a - p
    mae = float(np.mean(np.abs(err)))
    scale = float(np.mean(np.abs(y_train[7:] - y_train[:-7])))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / np.maximum(np.abs(a), 1e-9)) * 100),
        "sMAPE_%": float(np.mean(2 * np.abs(err) / np.maximum(np.abs(a) + np.abs(p), 1e-9)) * 100),
        "MASE": mae / scale if scale else np.nan,
        "R2": float(1 - np.sum(err**2) / np.sum((a - a.mean()) ** 2)),
        "Bias": float(np.mean(err)),
    }


# ----------------------------------------------------------------------- chronos
def _long(df: pd.DataFrame, cols: list[str], with_target: bool = True) -> pd.DataFrame:
    """Long format: one id, one row per day, the target and the covariate columns."""
    out = pd.DataFrame({"id": "maharashtra", "timestamp": df.index})
    if with_target:
        out["target"] = df["y"].to_numpy(dtype=float)
    for c in cols:
        out[c] = df[c].to_numpy(dtype=float)
    return out


def _col(pred: pd.DataFrame, q: float) -> np.ndarray:
    for name in (f"{q}", f"{q:.1f}", q):
        if name in pred.columns:
            return pred[name].to_numpy(dtype=float)
    raise KeyError(f"quantile {q} not in {list(pred.columns)}")


def forecast(pipe, train: pd.DataFrame, future: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    """One zero-shot call. Columns in `cols` are known future covariates."""
    ctx = _long(train, cols)
    fut = _long(future, cols, with_target=False) if cols else None
    t0 = time.perf_counter()
    pred = pipe.predict_df(
        ctx,
        future_df=fut,
        prediction_length=len(future),
        quantile_levels=QUANTILES,
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    pred = pred.sort_values("timestamp")
    print(f"    {len(future)}d in {time.perf_counter() - t0:.1f}s")
    return {"median": _col(pred, 0.5), "low": _col(pred, 0.1), "high": _col(pred, 0.9)}


def coverage(fc: dict[str, np.ndarray], actual: np.ndarray) -> float:
    inside = (actual >= fc["low"]) & (actual <= fc["high"])
    return float(np.mean(inside) * 100)


def forecast_variants(pipe, train, future) -> dict[str, dict[str, np.ndarray]]:
    return {name: forecast(pipe, train, future, cols) for name, cols in VARIANTS.items()}


def score(actual, fc, y_train) -> dict[str, dict[str, float]]:
    rows = {}
    for name, r in fc.items():
        rows[name] = {**metrics(actual, r["median"], y_train), "coverage_80": coverage(r, actual)}
    return rows


# -------------------------------------------------------------------- evaluation
def run_year(df: pd.DataFrame, pipe) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train, test = df.iloc[:-YEAR_HORIZON], df.iloc[-YEAR_HORIZON:]
    actual = test["y"].to_numpy(dtype=float)
    print(f"  year holdout: train {train.index[0]:%Y-%m-%d}..{train.index[-1]:%Y-%m-%d} ({len(train)}), "
          f"test {test.index[0]:%Y-%m-%d}..{test.index[-1]:%Y-%m-%d} ({len(test)})")
    for name, cols in VARIANTS.items():
        print(f"  {name} covariates={cols or 'none'}")
    fc = forecast_variants(pipe, train, test)
    table = pd.DataFrame(score(actual, fc, train["y"].to_numpy())).T.sort_values("MAE")
    preds = pd.DataFrame({k: v["median"] for k, v in fc.items()}, index=test.index)
    preds.insert(0, "actual", actual)
    return table, preds, {"fc": fc, "test": test, "train": train}


def run_rolling(df: pd.DataFrame, pipe) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    origins = pd.date_range(ROLL_START, df.index[-1] - pd.Timedelta(days=ROLL_HORIZON), freq=f"{ROLL_STEP}D")
    frames, rows = [], []
    for i, origin in enumerate(origins):
        train = df.loc[: origin - pd.Timedelta(days=1)]
        test = df.loc[origin : origin + pd.Timedelta(days=ROLL_HORIZON - 1)]
        actual = test["y"].to_numpy(dtype=float)
        print(f"  fold {i + 1}/{len(origins)} origin {origin:%Y-%m-%d}")
        fc = forecast_variants(pipe, train, test)
        row = {"fold": i + 1, "origin": origin}
        frame = pd.DataFrame({"actual": actual}, index=test.index)
        for name, r in fc.items():
            row[name] = metrics(actual, r["median"], train["y"].to_numpy())["MAPE_%"]
            frame[name] = r["median"]
        frames.append(frame)
        rows.append(row)
    preds = pd.concat(frames).sort_index()
    preds["fold"] = np.repeat(np.arange(1, len(frames) + 1), [len(f) for f in frames])
    preds["h"] = preds.groupby("fold").cumcount() + 1
    by_fold = pd.DataFrame(rows).set_index(["fold", "origin"])
    actual = preds["actual"].to_numpy(dtype=float)
    y_before = df["y"].to_numpy()[: len(df) - len(preds)]
    table = pd.DataFrame(
        { c: metrics(actual, preds[c].to_numpy(dtype=float), y_before) for c in VARIANTS}
    ).T
    return table.sort_values("MAE"), preds, by_fold


def run_generation(df: pd.DataFrame, pipe) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train, test = df.iloc[:-HOLDOUT], df.iloc[-HOLDOUT:]
    actual = test["y"].to_numpy(dtype=float)
    print(f"  generation: train {train.index[0]:%Y-%m-%d}..{train.index[-1]:%Y-%m-%d} ({len(train)}), "
          f"test {test.index[0]:%Y-%m-%d}..{test.index[-1]:%Y-%m-%d} ({len(test)})")
    fc = forecast_variants(pipe, train, test)
    table = pd.DataFrame(score(actual, fc, train["y"].to_numpy())).T.sort_values("MAE")
    preds = pd.DataFrame({k: v["median"] for k, v in fc.items()}, index=test.index)
    preds.insert(0, "actual", actual)
    return table, preds, {"fc": fc, "test": test}


# ----------------------------------------------------------------------- charts
def save(fig, name: str, rect=None) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / name)
    plt.close(fig)


def plot_compare(year_all: pd.DataFrame, roll_all: pd.DataFrame, best: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, table, col, title in [
        (axes[0], year_all, "MAE", "Year holdout, 356 days"),
        (axes[1], roll_all, "MAPE_%", "Rolling 30-day backtest"),
    ]:
        order = table[col].sort_values(ascending=True).index[::-1]
        colors = [COLORS.get(n, BENCH_COLOR) for n in order]
        ax.barh(order, table.loc[order, col], color=colors, height=0.68)
        ax.set_title(f"{title}: {col} (lower is better)")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(0, table[col].max() * 1.16)
        for i, v in enumerate(table.loc[order, col]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=7)
    fig.suptitle("Chronos-2 (purple/orange/brown) against the trained models (grey)", y=1.0)
    save(fig, "ch_01_compare.png")


def plot_year(test: pd.DataFrame, fc: dict, best_chronos: str, best_bench: str, bench_preds: pd.Series) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, sharey=True)
    for ax, name in zip(axes, [best_chronos, "Chronos-2"]):
        r = fc[name]
        ax.fill_between(test.index, r["low"], r["high"], color=COLORS[name], alpha=0.18, label="80% interval")
        ax.plot(test.index, test["y"], color="black", lw=1.0, label="actual")
        ax.plot(test.index, r["median"], color=COLORS[name], lw=1.3, label=name)
        ax.plot(test.index, bench_preds, color="#1f77b4", lw=1.0, ls="--", label=f"best trained: {best_bench}")
        ax.set_ylabel("Demand")
        ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper left")
        ax.set_title(name)
    fig.suptitle("Year holdout: Chronos-2 zero-shot against the best trained model", y=1.0)
    save(fig, "ch_02_year_overlay.png")


def plot_rolling(preds: pd.DataFrame, bench: pd.DataFrame, best_bench: str, best_chronos: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(preds.index, preds["actual"], color="black", lw=1.2, label="actual")
    if best_bench in bench.columns:
        ax.plot(bench.index, bench[best_bench], lw=1.0, ls="--", color="#1f77b4", label=f"best trained: {best_bench}")
    for name in dict.fromkeys([best_chronos, "Chronos-2"]):
        ax.plot(preds.index, preds[name], lw=1.1, color=COLORS[name], label=name)
    for origin in preds.groupby("fold").apply(lambda d: d.index[0]):
        ax.axvline(origin, color="grey", ls=":", lw=0.8)
    ax.set_title("Rolling 30-day backtest: Chronos-2 against the best trained model")
    ax.set_ylabel("Demand")
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper left")
    save(fig, "ch_03_rolling.png")


def plot_generation(test: pd.DataFrame, fc: dict, best_chronos: str, best_bench: str, bench_preds: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    r = fc[best_chronos]
    ax.fill_between(test.index, r["low"], r["high"], color=COLORS[best_chronos], alpha=0.18, label="80% interval")
    ax.plot(test.index, test["y"], color="black", lw=1.2, label="actual")
    for name in dict.fromkeys([best_chronos, "Chronos-2"]):
        ax.plot(test.index, fc[name]["median"], color=COLORS[name], lw=1.4 if name == best_chronos else 1.1,
                label=name)
    ax.plot(test.index, bench_preds, color="#1f77b4", lw=1.2, ls="--", label=f"best trained: {best_bench}")
    ax.set_title(f"Generation holdout (90 days): Chronos-2 against {best_bench}")
    ax.set_ylabel("Generation")
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper left")
    save(fig, "ch_04_generation.png")


# ----------------------------------------------------------------------- report
def write_report(year_all, roll_all, gen_all, year_t, roll_t, gen_t, info: dict) -> None:
    cols = ["MAE", "RMSE", "MAPE_%", "sMAPE_%", "MASE", "R2", "Bias"]
    best_y, best_r, best_g = year_all["MAE"].idxmin(), roll_all["MAE"].idxmin(), gen_all["MAE"].idxmin()
    cy, cr, cg = year_t["MAE"].idxmin(), roll_t["MAE"].idxmin(), gen_t["MAE"].idxmin()
    trained = year_all.drop(index=list(VARIANTS))
    best_t = trained["MAE"].idxmin()

    def rank(table, name, col="MAE"):
        return int(list(table[col].sort_values().index).index(name)) + 1

    def gap(table, name, best, col="MAE"):
        return table.loc[name, col] - table.loc[best, col]

    lines = [
        "# Chronos-2 (Amazon) against the trained benchmark",
        "",
        f"Model: `{MODEL_ID}`, zero-shot (no training on this data), quantiles {QUANTILES}, CPU only. "
        f"The whole run took {info['secs']:.0f}s, model load included.",
        "",
        "Three variants use the same model with different inputs: the series alone, the series plus "
        "temperature as a known future value, and the series plus temperature and the four holiday and "
        "flag columns (the inputs of the classic models).",
        "",
        "The trained models are the ones of `run_benchmark.py` and `run_generation.py`. Their scores are "
        "read from `results/` and `results_generation/`, not retrained.",
        "",
        "## 1. Year holdout, demand (356 days)",
        "",
        year_all[cols].round(3).to_markdown(),
        "",
        f"Best model overall: **{best_y}**. The best Chronos variant is {cy} at number "
        f"{rank(year_all, cy)} of {len(year_all)}"
        + (", so Chronos wins this holdout with no training." if rank(year_all, cy) == 1
           else f" ({gap(year_all, cy, best_y):+.2f} MAE against {best_y})."),
        "",
        "The 80% interval (10% to 90% quantile) holds the actual value on "
        + ", ".join(f"{v:.0f}% ({k})" for k, v in year_t["coverage_80"].sort_values(ascending=False).items())
        + " of the days.",
        "",
        "## 2. Rolling 30-day backtest, demand",
        "",
        roll_all[cols].round(3).to_markdown(),
        "",
        f"Best model overall: **{best_r}**. The best Chronos variant is {cr} at number "
        f"{rank(roll_all, cr)} ({gap(roll_all, cr, best_r, 'MAPE_%'):+.2f} points of MAPE).",
        "",
        "## 3. Generation holdout (90 days)",
        "",
        gen_all[cols].round(3).to_markdown(),
        "",
        f"Best model overall: **{best_g}**. The best Chronos variant is {cg} at number "
        f"{rank(gen_all, cg)} ({gap(gen_all, cg, best_g):+.2f} MAE).",
        "",
        "## Charts",
        "",
        "| File | Content |",
        "| --- | --- |",
        "| `ch_01_compare.png` | MAE and MAPE of every model, Chronos in colour |",
        "| `ch_02_year_overlay.png` | year holdout, Chronos with its 80% interval vs the best trained model |",
        "| `ch_03_rolling.png` | rolling 30-day backtest, Chronos vs the best trained model |",
        "| `ch_04_generation.png` | generation holdout, Chronos vs the best trained model |",
        "",
        "## What this run shows",
        "",
        "- Chronos-2 needs no training, no feature work and no tuning. One call gives a forecast and an "
        "interval, and the whole run takes seconds.",
        f"- On the year holdout {cy} reaches MAE {year_t.loc[cy, 'MAE']:.2f} and MAPE "
        f"{year_t.loc[cy, 'MAPE_%']:.2f}%. The best trained model, {best_t}, reaches "
        f"{trained.loc[best_t, 'MAE']:.2f} and {trained.loc[best_t, 'MAPE_%']:.2f}%."
        + (" So the zero-shot model is the most accurate model of the whole benchmark on this holdout."
           if rank(year_all, cy) == 1 else ""),
        f"- The covariate set matters more than the model. Temperature alone moves the year-holdout MAE "
        f"from {year_t.loc['Chronos-2', 'MAE']:.2f} to {year_t.loc['Chronos-2+temp', 'MAE']:.2f}. "
        f"Adding the four flag columns moves it back to {year_t.loc['Chronos-2+exog', 'MAE']:.2f}. "
        "The flags are mostly zero, and the model reads them as noise.",
        f"- The bias on the year holdout is {year_t.loc[cy, 'Bias']:.0f} units for {cy} (actual minus "
        "forecast). Every model under-forecasts 2017, because demand steps up above the 2014-2016 level "
        "and no model sees that step.",
        f"- On the rolling 30-day folds {cr} reaches {roll_t.loc[cr, 'MAPE_%']:.2f}% MAPE, against "
        f"{roll_all.loc[best_r, 'MAPE_%']:.2f}% for {best_r}. At this short horizon a trained model still "
        "wins, because the recent weekly pattern is inside its training window.",
        f"- On generation {cg} reaches {gen_t.loc[cg, 'MAPE_%']:.2f}% MAPE, against "
        f"{gen_all.loc[best_g, 'MAPE_%']:.2f}% for {best_g}. Nine months of history is short for "
        "a zero-shot model.",
        f"- The 80% interval is narrow on the year holdout: it holds the actual value on "
        f"{year_t.loc[cy, 'coverage_80']:.0f}% of the days, not 80%. On the generation holdout it is wide "
        f"({gen_t.loc['Chronos-2', 'coverage_80']:.0f}% for Chronos-2). Use it as a guide to uncertainty, "
        "not as a calibrated range.",
        "",
        "## Limits",
        "",
        "- Chronos-3 (`amazon/chronos-3-*`, the model of the quickstart notebook) needs `torch>=2.7` and "
        "`transformers>=5`. PyTorch stopped Intel-macOS builds at 2.2.2, so Chronos-3 cannot run on this "
        "machine. Chronos-2 is the newest version that runs here.",
        "- The repo venv on Python 3.13 cannot import Chronos at all (no `torch` wheel). This stage uses "
        "`.venv-chronos` on Python 3.12 with `numpy<2`, because torch 2.2.2 is built against numpy 1.x.",
        "- Zero-shot only. Chronos-2 supports fine-tuning (`fit`), and a fine-tune on 2014-2016 would "
        "probably close part of the 2017 gap. That is not part of this run.",
        "- Same data limits as the main report: one state, 3.5 years of demand, one year of generation.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd Demand-Model/forecast_benchmark",
        "../../.venv/bin/python run_benchmark.py        # trained demand benchmark (about 15 min)",
        "../../.venv/bin/python run_generation.py       # trained generation benchmark",
        "python3.12 -m venv .venv-chronos",
        ".venv-chronos/bin/pip install -r requirements-chronos.txt",
        ".venv-chronos/bin/python run_chronos.py",
        "```",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------- main
def main() -> None:
    from chronos import Chronos2Pipeline

    t_start = time.perf_counter()
    print(f"loading {MODEL_ID} (about 480 MB on the first run)")
    t0 = time.perf_counter()
    pipe = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cpu")
    print(f"  loaded in {time.perf_counter() - t0:.0f}s")

    demand = load_demand()
    print(f"demand {demand.index[0]:%Y-%m-%d}..{demand.index[-1]:%Y-%m-%d}, {len(demand)} days")

    print("[1/3] year holdout")
    year_t, year_preds, year_info = run_year(demand, pipe)
    year_t.round(4).to_csv(OUT / "chronos_year_metrics.csv")
    year_preds.round(2).to_csv(OUT / "chronos_year_predictions.csv")

    print("[2/3] rolling 30-day backtest")
    roll_t, roll_preds, by_fold = run_rolling(demand, pipe)
    roll_t.round(4).to_csv(OUT / "chronos_rolling_metrics.csv")
    roll_preds.round(2).to_csv(OUT / "chronos_rolling_predictions.csv")
    by_fold.round(3).to_csv(OUT / "chronos_rolling_by_fold.csv")

    print("[3/3] generation holdout")
    gen = load_generation(demand)
    gen_t, gen_preds, gen_info = run_generation(gen, pipe)
    gen_t.round(4).to_csv(OUT / "chronos_generation_metrics.csv")
    gen_preds.round(3).to_csv(OUT / "chronos_generation_predictions.csv")

    # join with the saved trained results
    bench_year = pd.read_csv(BENCH / "metrics_year_holdout.csv", index_col=0)
    bench_roll = pd.read_csv(BENCH / "metrics_rolling_30d.csv", index_col=0)
    bench_gen = pd.read_csv(GEN_BENCH / "gen_metrics.csv", index_col=0)
    bench_year_preds = pd.read_csv(BENCH / "predictions_year_holdout.csv", index_col=0, parse_dates=True)
    bench_roll_preds = pd.read_csv(BENCH / "predictions_rolling_30d.csv", index_col=0, parse_dates=True)
    bench_gen_preds = pd.read_csv(GEN_BENCH / "gen_predictions.csv", index_col=0, parse_dates=True)

    def join(bench: pd.DataFrame, mine: pd.DataFrame) -> pd.DataFrame:
        shared = [c for c in mine.columns if c in bench.columns]
        return pd.concat([bench[shared], mine]).sort_values("MAE")

    year_all, roll_all, gen_all = join(bench_year, year_t), join(bench_roll, roll_t), join(bench_gen, gen_t)
    year_all.round(4).to_csv(OUT / "compare_year.csv")
    roll_all.round(4).to_csv(OUT / "compare_rolling.csv")
    gen_all.round(4).to_csv(OUT / "compare_generation.csv")

    best_bench_year, best_bench_roll, best_bench_gen = (
        bench_year["MAE"].idxmin(), bench_roll["MAE"].idxmin(), bench_gen["MAE"].idxmin(),
    )
    cy, cr, cg = year_t["MAE"].idxmin(), roll_t["MAE"].idxmin(), gen_t["MAE"].idxmin()

    plot_compare(year_all, roll_all, {})
    plot_year(year_info["test"], year_info["fc"], cy, best_bench_year, bench_year_preds[best_bench_year])
    plot_rolling(roll_preds, bench_roll_preds, best_bench_roll, cr)
    plot_generation(gen_info["test"], gen_info["fc"], cg, best_bench_gen, bench_gen_preds[best_bench_gen])

    info = {"secs": time.perf_counter() - t_start, "model": MODEL_ID}
    write_report(year_all, roll_all, gen_all, year_t, roll_t, gen_t, info)
    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "zero_shot": True,
                "variants": {k: v or "univariate" for k, v in VARIANTS.items()},
                "year_holdout": year_t.round(4).to_dict("index"),
                "rolling_30d": roll_t.round(4).to_dict("index"),
                "generation": gen_t.round(4).to_dict("index"),
                "seconds": round(info["secs"], 1),
            },
            indent=2,
        )
    )

    view = ["MAE", "MAPE_%", "Bias", "coverage_80"]
    print("\nYear holdout (all models)")
    print(year_all[[c for c in view if c in year_all]].round(2).to_string())
    print("\nRolling 30-day (all models)")
    print(roll_all[[c for c in view if c in roll_all]].round(2).to_string())
    print("\nGeneration (all models)")
    print(gen_all[[c for c in view if c in gen_all]].round(2).to_string())
    print(f"\nwrote {len(list(OUT.glob('*')))} files to {OUT}")


if __name__ == "__main__":
    main()
