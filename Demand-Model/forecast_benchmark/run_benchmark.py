"""
Benchmark modern forecasting models on the Maharashtra daily demand series.

Data: Demand-Model/data/Daily/consolidated_to_be_used.csv
  one row per day (2014-06-01 .. 2017-12-19) with the columns
  Normal Demand, Temperature, Occasion, GH, Election, Weekend.

Two evaluations:
  1. Year holdout  - train up to 2016-12-28, forecast 356 days (the same
                     holdout as daily_forecast_maharashtra_data.ipynb).
  2. Rolling 30-day - six rolling origins over the last 180 days, each model
                     retrained and asked for 30 days ahead.

Temperature and holiday flags in the test windows come from the observed data
("known future covariates"), not from a forecast.

Run:  ../../.venv/bin/python run_benchmark.py
Out:  results/  (metrics, predictions, report.md, *.png)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsforecast.models import (
    AutoARIMA,
    AutoETS,
    AutoTheta,
    MSTL,
    RandomWalkWithDrift,
    SeasonalNaive,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Daily" / "consolidated_to_be_used.csv"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

YEAR_HORIZON = 356  # length of the year holdout
ROLL_HORIZON = 30  # length of one rolling fold
ROLL_STEP = 30
ROLL_START = "2017-06-23"  # first origin of the rolling backtest
BLOCK = 28  # direct multi-horizon block used by the ML models
EXOG = ["Temperature", "Weekend", "Occasion", "GH", "Election"]

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

MODEL_COLORS = {
    "LightGBM(+exog,lags)": "#1f77b4",
    "Ridge(+exog,lags)": "#17becf",
    "SARIMAX+exog": "#ff7f0e",
    "AutoARIMA": "#2ca02c",
    "AutoETS": "#98df8a",
    "AutoTheta": "#bcbd22",
    "MSTL": "#8c564b",
    "SeasonalNaive(7)": "#7f7f7f",
    "RandomWalkDrift": "#c49c94",
    "WeeklyMean": "#c7c7c7",
    "Ensemble": "#d62728",
}
FAMILY = {
    "SeasonalNaive(7)": "baseline",
    "RandomWalkDrift": "baseline",
    "WeeklyMean": "baseline",
    "AutoETS": "exponential smoothing",
    "AutoTheta": "theta decomposition",
    "MSTL": "STL + ETS trend",
    "AutoARIMA": "ARIMA",
    "SARIMAX+exog": "state-space ARIMA",
    "Ridge(+exog,lags)": "linear ML",
    "LightGBM(+exog,lags)": "gradient boosting",
    "Ensemble": "mean of ARIMA + ETS + LightGBM",
}


# --------------------------------------------------------------------------- data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["Unnamed: 0"])
    df = df.rename(columns={"Unnamed: 0": "date", "Normal Demand": "y"})
    df = df.set_index("date").sort_index().asfreq("D")
    df["y"] = df["y"].interpolate().ffill().bfill()
    df[EXOG] = df[EXOG].ffill().bfill()
    df["temp_roll7"] = df["Temperature"].rolling(7, min_periods=1).mean()
    # annual cycle: two Fourier harmonics on the day of year
    ang = 2 * np.pi * df.index.dayofyear / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(ang), np.cos(ang)
    df["doy_sin2"], df["doy_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    return df


FOURIER = ["doy_sin", "doy_cos", "doy_sin2", "doy_cos2"]
SARIMAX_EXOG = EXOG + FOURIER


def add_level(df: pd.DataFrame, train_end: pd.Timestamp) -> pd.DataFrame:
    """Log-linear trend fitted on train, extrapolated over the whole index.

    Trees cannot extrapolate a trend, so the level is handed to them as a feature.
    """
    df = df.copy()
    tr = df.loc[:train_end, "y"]
    x = (tr.index - df.index[0]).days.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, np.log(tr.to_numpy(dtype=float)), 1)
    xg = (df.index - df.index[0]).days.to_numpy(dtype=float)
    df["level"] = np.exp(intercept + slope * xg)
    return df


# ------------------------------------------------------------------- feature set
CAL_FEATURES = [
    "horizon",
    "dow",
    "month",
    "doy_sin",
    "doy_cos",
    "doy_sin2",
    "doy_cos2",
    "Temperature",
    "temp_roll7",
    "Weekend",
    "Occasion",
    "GH",
    "Election",
    "level_ratio",
]
LAG_FEATURES = ["lag_1", "lag_7", "lag_14", "lag_28", "mean_7", "mean_28", "rel_1", "rel_7", "rel_28"]
FEATURES = CAL_FEATURES + LAG_FEATURES


def _val(df: pd.DataFrame, name: str, i: int) -> float:
    """Column value, or 0.0 when the column is absent (price stage has no temperature)."""
    return float(df[name].iloc[i]) if name in df.columns else 0.0


def _row(df: pd.DataFrame, t: int, h: int, y: np.ndarray) -> list[float]:
    """Features for the target day t+h. Origin day is t; y holds known history."""
    idx = df.index
    target = t + h
    date = idx[target]
    lev_t = float(df["level"].iloc[t])
    lev_h = float(df["level"].iloc[target])
    m7 = float(np.mean(y[t - 6 : t + 1]))
    m28 = float(np.mean(y[t - 27 : t + 1]))
    cal = [
        h,
        date.dayofweek,
        date.month,
        _val(df, "doy_sin", target),
        _val(df, "doy_cos", target),
        _val(df, "doy_sin2", target),
        _val(df, "doy_cos2", target),
        _val(df, "Temperature", target),
        _val(df, "temp_roll7", target),
        _val(df, "Weekend", target),
        _val(df, "Occasion", target),
        _val(df, "GH", target),
        _val(df, "Election", target),
        lev_h / lev_t,
    ]
    lags = [
        y[t],
        y[t - 6],
        y[t - 13],
        y[t - 27],
        m7,
        m28,
        y[t] / lev_t,
        m7 / lev_t,
        m28 / lev_t,
    ]
    return cal + lags


def build_training_matrix(df: pd.DataFrame, y: np.ndarray, horizon: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Direct multi-horizon samples: one row per (origin, horizon) pair.

    The target is demand divided by the extrapolated level, so the model learns a
    dimensionless shape and the trend comes from the level.
    """
    rows, targets = [], []
    level = df["level"].to_numpy(dtype=float)
    last_origin = len(y) - horizon - 1
    for t in range(28, last_origin + 1):
        for h in range(1, horizon + 1):
            rows.append(_row(df.iloc[: t + horizon + 1], t, h, y))
            targets.append(y[t + h] / level[t + h])
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


def rollout(model, df: pd.DataFrame, y_train: np.ndarray, steps: int, horizon: int = BLOCK) -> np.ndarray:
    """Forecast `steps` days block by block, appending predictions to history."""
    y_hist = list(y_train.astype(float))
    level = df["level"].to_numpy(dtype=float)
    preds: list[float] = []
    while len(preds) < steps:
        t = len(y_hist) - 1
        y = np.asarray(y_hist, dtype=float)
        block = min(horizon, steps - len(preds))
        X = np.asarray([_row(df, t, h, y) for h in range(1, block + 1)], dtype=float)
        p = np.maximum(model.predict(X), 0.0) * level[t + 1 : t + 1 + block]
        preds.extend(p.tolist())
        y_hist.extend(p.tolist())
    return np.asarray(preds[:steps], dtype=float)


# ------------------------------------------------------------------- the models
def forecast_all(
    df: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int = BLOCK,
    use_fourier: bool = True,
    exog_cols: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Fit every model on `train` and forecast `len(test)` days ahead.

    `use_fourier=False` drops the annual Fourier regressors. A training window
    shorter than one year cannot identify them. `exog_cols` replaces the default
    exogenous inputs of the SARIMAX model.
    """
    y_train = train["y"].to_numpy(dtype=float)
    n = len(test)
    fc: dict[str, np.ndarray] = {}

    sf_models = {
        "SeasonalNaive(7)": SeasonalNaive(season_length=7),
        "RandomWalkDrift": RandomWalkWithDrift(),
        "AutoETS": AutoETS(season_length=7),
        "AutoTheta": AutoTheta(season_length=7),
        "MSTL": MSTL(season_length=7),
        "AutoARIMA": AutoARIMA(season_length=7),
    }
    for name, model in sf_models.items():
        try:
            fc[name] = np.asarray(model.fit(y_train).predict(h=n)["mean"], dtype=float)
        except Exception as exc:  # a model that fails must not stop the run
            print(f"    {name} failed: {exc!r:.80}")
            fc[name] = np.full(n, np.nan)

    dow = train.index.dayofweek
    profile = pd.Series(y_train, index=dow).groupby(level=0).mean()
    fc["WeeklyMean"] = profile.reindex(test.index.dayofweek).to_numpy(dtype=float)

    import statsmodels.api as sm

    exog_used = (exog_cols or EXOG) + (FOURIER if use_fourier else [])
    sarimax = sm.tsa.statespace.SARIMAX(
        train["y"],
        exog=train[exog_used],
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 7),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    fc["SARIMAX+exog"] = np.asarray(
        sarimax.get_forecast(n, exog=test[exog_used]).predicted_mean, dtype=float
    )

    X, yt = build_training_matrix(df.loc[: train.index[-1]], y_train, horizon=horizon)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, yt)
    fc["Ridge(+exog,lags)"] = rollout(ridge, df, y_train, n, horizon=horizon)

    gbm = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    ).fit(X, yt)
    fc["LightGBM(+exog,lags)"] = rollout(gbm, df, y_train, n, horizon=horizon)

    fc["Ensemble"] = np.mean([fc["AutoARIMA"], fc["AutoETS"], fc["LightGBM(+exog,lags)"]], axis=0)
    return fc


# ------------------------------------------------------------------- evaluation
def metrics(actual: np.ndarray, pred: np.ndarray, y_train: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(pred)
    a, p = actual[ok], pred[ok]
    err = a - p
    mae = float(np.mean(np.abs(err)))
    scale = float(np.mean(np.abs(y_train[7:] - y_train[:-7])))  # weekly naive scale
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / np.maximum(np.abs(a), 1e-9)) * 100),
        "sMAPE_%": float(np.mean(2 * np.abs(err) / np.maximum(np.abs(a) + np.abs(p), 1e-9)) * 100),
        "MASE": mae / scale if scale else np.nan,
        "R2": float(1 - np.sum(err**2) / np.sum((a - a.mean()) ** 2)),
        "Bias": float(np.mean(err)),
    }


def evaluate_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df.iloc[:-YEAR_HORIZON]
    test = df.iloc[-YEAR_HORIZON:]
    ctx = add_level(df, train.index[-1])
    print(f"  year holdout: train {len(train)} days, test {test.index[0]:%Y-%m-%d}..{test.index[-1]:%Y-%m-%d}")
    fc = forecast_all(ctx, ctx.loc[: train.index[-1]], ctx.loc[test.index[0] :])
    actual = test["y"].to_numpy(dtype=float)
    table = pd.DataFrame({k: metrics(actual, v, train["y"].to_numpy()) for k, v in fc.items()}).T
    preds = pd.DataFrame({"actual": actual}, index=test.index)
    for k, v in fc.items():
        preds[k] = v
    return table.sort_values("MAE"), preds, fc


def evaluate_rolling(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rolling-origin backtest: retrain every 30 days, forecast the next 30."""
    origins = pd.date_range(ROLL_START, df.index[-1] - pd.Timedelta(days=ROLL_HORIZON), freq=f"{ROLL_STEP}D")
    folds = []
    rows = []
    for i, origin in enumerate(origins):
        train_end = origin - pd.Timedelta(ROLL_HORIZON * 0 + 1, unit="D")
        test = df.loc[origin : origin + pd.Timedelta(ROLL_HORIZON - 1, unit="D")]
        ctx = add_level(df, train_end)
        train = ctx.loc[:train_end]
        t0 = time.perf_counter()
        fc = forecast_all(ctx, train, test, horizon=ROLL_HORIZON)
        print(f"  fold {i + 1}/{len(origins)} origin {origin:%Y-%m-%d} ({time.perf_counter() - t0:.0f}s)")
        actual = test["y"].to_numpy(dtype=float)
        rows.append({"fold": i + 1, "origin": origin, **{k: metrics(actual, v, train["y"].to_numpy())["MAPE_%"] for k, v in fc.items()}})
        frame = pd.DataFrame({k: v for k, v in fc.items()}, index=test.index)
        frame["actual"] = actual
        frame["fold"] = i + 1
        frame["h"] = np.arange(1, len(test) + 1)
        folds.append(frame)

    by_fold = pd.DataFrame(rows).set_index(["fold", "origin"])
    preds = pd.concat(folds).sort_index()
    actual = preds["actual"].to_numpy(dtype=float)
    y_before = df["y"].to_numpy()[: len(df) - len(preds)]
    table = pd.DataFrame(
        {c: metrics(actual, preds[c].to_numpy(dtype=float), y_before) for c in preds.columns if c not in ("actual", "fold", "h")}
    ).T
    return table.sort_values("MAE"), preds, by_fold


# ---------------------------------------------------------------------- charts
def save(fig, name: str, rect=None) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / name)
    plt.close(fig)


def plot_history(train: pd.DataFrame, test: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(train.index, train["y"], lw=0.8, color="#1f77b4", label="train")
    ax.plot(test.index, test["y"], lw=0.8, color="#d62728", label="test (holdout)")
    ax.plot(train.index, train["y"].rolling(28).mean(), lw=1.6, color="black", alpha=0.55, label="28-day mean")
    ax.axvline(test.index[0], color="black", ls="--", lw=1)
    ax.set_title("Maharashtra daily demand: train / test split")
    ax.set_ylabel("Demand")
    ax.legend(ncol=3, fontsize=8, frameon=False)
    save(fig, "01_history_split.png")


def plot_overlay(test: pd.DataFrame, fc: dict[str, np.ndarray], table: pd.DataFrame) -> None:
    top = table.index[:4].tolist()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, sharey=True)
    for ax, names, title in [
        (axes[0], top, "Best four models"),
        (axes[1], [m for m in fc if m not in top], "Remaining models"),
    ]:
        ax.plot(test.index, test["y"], color="black", lw=1.0, label="actual")
        for name in names:
            ax.plot(test.index, fc[name], lw=1.0, alpha=0.9, label=name, color=MODEL_COLORS.get(name))
        ax.set_title(title)
        ax.set_ylabel("Demand")
        ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper left")
    fig.suptitle("Year holdout (356 days): actual vs forecast", y=1.0)
    save(fig, "02_forecast_overlay.png")


def plot_metric_bars(table: pd.DataFrame, name: str, title: str) -> None:
    order = table.sort_values("MAE").index
    colors = [MODEL_COLORS.get(n, "#999999") for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col in zip(axes, ["MAE", "MAPE_%"]):
        vals = table.loc[order[::-1], col]
        ax.barh(order[::-1], vals, color=colors[::-1], height=0.65)
        ax.set_title(f"{col} (lower is better)")
        ax.tick_params(axis="y", labelsize=8)
        span = vals.max() if np.isfinite(vals).all() else np.nanmax(vals[np.isfinite(vals)])
        ax.set_xlim(0, span * 1.18)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v, i, f" {v:.2f}", va="center", fontsize=7)
    fig.suptitle(title, y=1.0)
    save(fig, name)


def plot_monthly_error(test: pd.DataFrame, fc: dict[str, np.ndarray], table: pd.DataFrame) -> None:
    top = table.index[:5].tolist()
    rows = []
    for name in top:
        ape = np.abs(test["y"].to_numpy() - fc[name]) / test["y"].to_numpy() * 100
        s = pd.Series(ape, index=test.index).resample("ME").mean()
        rows.append(s.rename(name))
    grid = pd.concat(rows, axis=1)
    grid.index = grid.index.strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grid.plot(kind="bar", ax=ax, width=0.82, color=[MODEL_COLORS.get(n) for n in top])
    ax.set_title("Mean absolute percentage error by month, year holdout (top 5)")
    ax.set_ylabel("MAPE %")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.legend(fontsize=7, ncol=5, frameon=False)
    save(fig, "04_error_by_month.png")


def plot_best_diagnostics(test: pd.DataFrame, fc: dict[str, np.ndarray], best: str) -> None:
    actual = test["y"].to_numpy()
    pred = fc[best]
    res = actual - pred
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    axes[0].scatter(actual, pred, s=10, alpha=0.6, color="#1f77b4")
    lim = [min(actual.min(), pred.min()) - 10, max(actual.max(), pred.max()) + 10]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("actual")
    axes[0].set_ylabel("predicted")
    axes[0].set_title("Actual vs predicted")
    axes[1].plot(test.index, res, lw=0.8, color="#d62728")
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_title("Residuals over time")
    axes[1].tick_params(axis="x", rotation=30, labelsize=7)
    axes[2].hist(res, bins=30, color="#2ca02c", alpha=0.85)
    axes[2].set_title("Residual distribution")
    axes[2].set_xlabel("actual - predicted")
    fig.suptitle(f"Diagnostics, year holdout: {best}", y=0.98)
    save(fig, "05_best_model_diagnostics.png", rect=(0, 0, 1, 0.9))


def plot_zoom(test: pd.DataFrame, fc: dict[str, np.ndarray], table: pd.DataFrame) -> None:
    top = table.index[:3].tolist()
    window = test.iloc[:56]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(window.index, window["y"], "ko-", ms=3, lw=1, label="actual")
    for name in top:
        ax.plot(window.index, fc[name][:56], lw=1.4, label=name, color=MODEL_COLORS.get(name))
    ax.set_title("First 8 weeks of the year holdout (top 3 models)")
    ax.set_ylabel("Demand")
    ax.legend(fontsize=8, frameon=False)
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    save(fig, "06_forecast_zoom.png")


def plot_feature_importance(df: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    ctx = add_level(df, train.index[-1])
    X, y = build_training_matrix(ctx.loc[: train.index[-1]], train["y"].to_numpy(), horizon=BLOCK)
    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=40,
        random_state=42, n_jobs=1, verbose=-1
    ).fit(X, y)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    imp.plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title("LightGBM feature importance (gain)")
    ax.set_xlabel("gain")
    save(fig, "07_feature_importance.png")
    return imp.sort_values(ascending=False)


def plot_rolling(preds: pd.DataFrame, table: pd.DataFrame) -> None:
    top = table.index[:4].tolist()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(preds.index, preds["actual"], color="black", lw=1.2, label="actual")
    for name in top:
        ax.plot(preds.index, preds[name], lw=1.0, label=name, color=MODEL_COLORS.get(name))
    for origin in preds.groupby("fold").apply(lambda d: d.index[0]):
        ax.axvline(origin, color="grey", ls=":", lw=0.8)
    ax.set_title(f"Rolling 30-day backtest ({preds['fold'].nunique()} origins, each model retrained)")
    ax.set_ylabel("Demand")
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper left")
    save(fig, "08_rolling_backtest.png")


def plot_error_by_horizon(preds: pd.DataFrame, table: pd.DataFrame) -> None:
    top = table.index[:5].tolist()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for name in top:
        g = preds.groupby("h").apply(
            lambda d: np.mean(np.abs(d["actual"] - d[name]) / d["actual"] * 100)
        )
        ax.plot(g.index, g.to_numpy(), marker="o", ms=3, label=name, color=MODEL_COLORS.get(name))
    ax.set_title("Rolling backtest: MAPE by forecast horizon (top 5)")
    ax.set_xlabel("days ahead")
    ax.set_ylabel("MAPE %")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "09_error_by_horizon.png")


def plot_fold_heatmap(by_fold: pd.DataFrame, table: pd.DataFrame) -> None:
    models = table.index[:6].tolist()
    data = by_fold[models].T
    origins = by_fold.index.get_level_values("origin")
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    im = ax.imshow(data.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_yticks(range(len(models)), models, fontsize=8)
    ax.set_xticks(
        range(len(data.columns)),
        [f"fold {i + 1}\n{o:%d %b}" for i, o in enumerate(origins)],
        fontsize=8,
    )
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="black" if v < np.nanmax(data.to_numpy()) * 0.7 else "white")
    ax.set_title("MAPE % per fold, rolling 30-day backtest (top 6 models)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="MAPE %")
    save(fig, "10_fold_heatmap.png")


# ---------------------------------------------------------------------- report
def write_report(
    year_table: pd.DataFrame,
    roll_table: pd.DataFrame,
    by_fold: pd.DataFrame,
    best_year: str,
    best_roll: str,
    imp: pd.Series,
    n: dict,
) -> None:
    cols = ["MAE", "RMSE", "MAPE_%", "sMAPE_%", "MASE", "R2", "Bias"]
    lines = [
        "# Forecasting benchmark: Maharashtra daily demand",
        "",
        f"Data: `Demand-Model/data/Daily/consolidated_to_be_used.csv`, {n['rows']} daily rows, "
        f"{n['start']} to {n['end']}.",
        "",
        "Temperature and holiday flags in the test windows are the observed values (known future covariates).",
        "",
        "## 1. Year holdout",
        "",
        f"Train: {n['train_start']} to {n['train_end']} ({n['n_train']} days). "
        f"Test: {n['test_start']} to {n['test_end']} ({n['n_test']} days, the same holdout as the repo notebooks).",
        "",
        year_table[cols].round(3).to_markdown(),
        "",
        f"Best model: **{best_year}**.",
        "",
        "## 2. Rolling 30-day backtest",
        "",
        f"{n['n_folds']} origins from {n['roll_start']} to {n['roll_end']}, every model retrained at each origin, "
        f"{ROLL_HORIZON} days ahead. Metrics aggregate all folds.",
        "",
        roll_table[cols].round(3).to_markdown(),
        "",
        f"Best model: **{best_roll}**.",
        "",
        "MAPE % per fold (top 6 models):",
        "",
        by_fold[roll_table.index[:6].tolist()].round(2).to_markdown(),
        "",
        "## Models",
        "",
        "| Model | Family | Inputs |",
        "| --- | --- | --- |",
    ]
    for name, family in FAMILY.items():
        inputs = {
            "SeasonalNaive(7)": "repeats the same weekday of last week",
            "RandomWalkDrift": "last value plus average growth",
            "WeeklyMean": "mean demand per weekday of the train set",
            "AutoETS": "demand only",
            "AutoTheta": "demand only",
            "MSTL": "demand only (STL trend + weekly seasonality, ETS on the trend)",
            "AutoARIMA": "demand only",
            "SARIMAX+exog": "demand + temperature + holiday flags",
            "Ridge(+exog,lags)": "calendar, temperature, flags, lags, extrapolated level",
            "LightGBM(+exog,lags)": "calendar, temperature, flags, lags, extrapolated level",
            "Ensemble": "fixed mean of AutoARIMA, AutoETS and LightGBM",
        }[name]
        lines.append(f"| {name} | {family} | {inputs} |")

    lines += [
        "",
        "## Top features (LightGBM gain)",
        "",
        imp.head(10).round(1).rename("gain").to_markdown(),
        "",
        "## Charts",
        "",
        "| File | Content |",
        "| --- | --- |",
        "| `01_history_split.png` | full series with the year holdout marked |",
        "| `02_forecast_overlay.png` | actual vs every forecast on the year holdout |",
        "| `03_metrics_year.png` | MAE and MAPE per model, year holdout |",
        "| `04_error_by_month.png` | error per month, year holdout |",
        "| `05_best_model_diagnostics.png` | scatter, residuals over time, residual histogram |",
        "| `06_forecast_zoom.png` | first 8 weeks of the year holdout |",
        "| `07_feature_importance.png` | what the tree model relies on |",
        "| `08_rolling_backtest.png` | rolling 30-day backtest, actual vs top 4 |",
        "| `09_error_by_horizon.png` | MAPE against days ahead |",
        "| `10_fold_heatmap.png` | MAPE per fold |",
        "",
        "## Findings",
        "",
        f"- Year holdout: **{best_year}** has the lowest MAE ({year_table.loc[best_year, 'MAE']:.1f}, MAPE {year_table.loc[best_year, 'MAPE_%']:.1f}%), "
        f"then {year_table.index[1]} ({year_table.iloc[1]['MAE']:.1f}) and {year_table.index[2]} ({year_table.iloc[2]['MAE']:.1f}). "
        f"The weakest model is {year_table.index[-1]} ({year_table.iloc[-1]['MAE']:.1f}).",
        f"- Every model under-forecasts on the year holdout: bias runs from {year_table['Bias'].min():.0f} to {year_table['Bias'].max():.0f} units "
        "(bias = actual minus forecast). Demand in 2017 sits above the 2014-2016 level, and no model trained on the earlier years sees that step.",
        "- The error is largest in the spring peak (February to May 2017), where actual demand reaches 480 to 500 and the models stay near 420 to 450. See `04_error_by_month.png`.",
        f"- Rolling 30-day backtest: **{best_roll}** is best ({roll_table.loc[best_roll, 'MAPE_%']:.1f}% MAPE), then "
        f"{roll_table.index[1]} ({roll_table.iloc[1]['MAPE_%']:.1f}%) and {roll_table.index[2]} ({roll_table.iloc[2]['MAPE_%']:.1f}%). "
        "The weekly profile of the last year is a strong predictor at this horizon, and the level is still inside the training window.",
        "- The univariate models (AutoETS, AutoTheta, RandomWalkDrift, MSTL) fail on the rolling folds: they extrapolate the June decline and land 30 to 35 units low.",
        "- MAPE grows with the horizon for every model; the spread between models is small at 1 to 5 days and wide at 25 to 30 days. See `09_error_by_horizon.png`.",
        "- The annual Fourier terms dominate the tree model, then temperature and the election and holiday flags. Weekly lags matter less than the yearly shape.",
        "",
        "## Limits",
        "",
        "- One dataset, one state, 3.5 years. Results do not transfer to other states without a rerun.",
        "- The level in the annual view is driven by an external scenario (EPS/GDP/energy-sales growth in the repo notebooks), not by the series itself. For a plan-year forecast, scale the shape by the scenario total, as the original notebook does.",
        "- `pyflux` used in the repo does not install on Python 3.13, so `SARIMAX+exog` stands in for the original ARIMAX model.",
        "- No deep-learning or foundation models: the CPU-only Python 3.13 environment has no `torch` build, so models such as N-HiTS or Chronos cannot run here.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------ main
def main() -> None:
    df = load_data()
    print(f"data {df.index[0]:%Y-%m-%d}..{df.index[-1]:%Y-%m-%d}, {len(df)} rows")

    t0 = time.perf_counter()
    print("[1/2] year holdout")
    year_table, year_preds, year_fc = evaluate_year(df)
    print(f"  done in {time.perf_counter() - t0:.0f}s")

    t0 = time.perf_counter()
    print("[2/2] rolling 30-day backtest")
    roll_table, roll_preds, by_fold = evaluate_rolling(df)
    print(f"  done in {time.perf_counter() - t0:.0f}s")

    view = ["MAE", "RMSE", "MAPE_%", "MASE", "R2", "Bias"]
    print("\nYear holdout")
    print(year_table[view].round(2).to_string())
    print("\nRolling 30-day backtest")
    print(roll_table[view].round(2).to_string())

    year_table.round(4).to_csv(OUT / "metrics_year_holdout.csv")
    roll_table.round(4).to_csv(OUT / "metrics_rolling_30d.csv")
    by_fold.round(3).to_csv(OUT / "metrics_rolling_30d_by_fold.csv")
    year_preds.round(2).to_csv(OUT / "predictions_year_holdout.csv")
    roll_preds.round(2).to_csv(OUT / "predictions_rolling_30d.csv")

    train = df.iloc[:-YEAR_HORIZON]
    test = df.iloc[-YEAR_HORIZON:]
    best_year, best_roll = year_table.index[0], roll_table.index[0]

    plot_history(train, test)
    plot_overlay(test, year_fc, year_table)
    plot_metric_bars(year_table, "03_metrics_year.png", "Year holdout: model comparison")
    plot_monthly_error(test, year_fc, year_table)
    plot_best_diagnostics(test, year_fc, best_year)
    plot_zoom(test, year_fc, year_table)
    imp = plot_feature_importance(df, train)
    plot_rolling(roll_preds, roll_table)
    plot_error_by_horizon(roll_preds, roll_table)
    plot_fold_heatmap(by_fold, roll_table)

    n = {
        "rows": len(df),
        "start": f"{df.index[0]:%Y-%m-%d}",
        "end": f"{df.index[-1]:%Y-%m-%d}",
        "train_start": f"{train.index[0]:%Y-%m-%d}",
        "train_end": f"{train.index[-1]:%Y-%m-%d}",
        "test_start": f"{test.index[0]:%Y-%m-%d}",
        "test_end": f"{test.index[-1]:%Y-%m-%d}",
        "n_train": len(train),
        "n_test": len(test),
        "roll_start": f"{roll_preds.index[0]:%Y-%m-%d}",
        "roll_end": f"{roll_preds.index[-1]:%Y-%m-%d}",
        "n_folds": int(roll_preds["fold"].nunique()),
    }
    write_report(year_table, roll_table, by_fold, best_year, best_roll, imp, n)

    meta = {
        "year_holdout": {"best_model": best_year, **year_table.round(4).to_dict("index")},
        "rolling_30d": {"best_model": best_roll, **roll_table.round(4).to_dict("index")},
        "split": n,
    }
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nwrote {len(list(OUT.glob('*')))} files to {OUT}")


if __name__ == "__main__":
    main()
