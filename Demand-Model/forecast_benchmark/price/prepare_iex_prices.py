"""
Build a daily IEX day-ahead price series from public block data.

Source: https://github.com/divyeshBhartiya/IEXInsiderMCP (MIT licence),
file `IEX_Market_Data.csv`. It holds IEX DAM, GDAM and RTM block data for
2023-01-01 .. 2025-10-01, compiled from IEX public disclosures.
Columns: TYPE, Year, Date, Time_Block, IEX_Demand (GW), IEX_Supply (GW),
MCP (Rs./kWh), MCV (GW), No of Blocks.

Output: price/data/iex_dam_daily_price.csv, one row per day:
  date, mcp, mcp_vw, mcv, iex_demand, iex_supply, blocks
  mcp    = simple mean of the 96 DAM block prices (Rs/kWh)
  mcp_vw = volume-weighted mean (weights = MCV)
  mcv    = summed cleared volume (GW, sum over blocks)

Run:  ../../.venv/bin/python price/prepare_iex_prices.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/divyeshBhartiya/IEXInsiderMCP/main/IEX_Market_Data.csv"
OUT = Path(__file__).resolve().parent / "data" / "iex_dam_daily_price.csv"


def main() -> None:
    raw = pd.read_csv(URL, low_memory=False)
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
    dam = raw[raw["TYPE"] == "DAM"].copy()

    dam["date"] = pd.to_datetime(dam["Date"], errors="coerce")
    dam["mcp"] = pd.to_numeric(dam["MCP (Rs./kWh)"], errors="coerce")
    dam["mcv"] = pd.to_numeric(dam["MCV (GW)"], errors="coerce")
    dam["demand"] = pd.to_numeric(dam["IEX_Demand (GW)"], errors="coerce")
    dam["supply"] = pd.to_numeric(dam["IEX_Supply (GW)"], errors="coerce")
    dam = dam.dropna(subset=["date", "mcp"])

    dam["w_price"] = dam["mcp"] * dam["mcv"]
    daily = dam.groupby("date").agg(
        mcp=("mcp", "mean"),
        w_price=("w_price", "sum"),
        mcv=("mcv", "sum"),
        iex_demand=("demand", "mean"),
        iex_supply=("supply", "mean"),
        blocks=("mcp", "size"),
    )
    daily["mcp_vw"] = (daily.pop("w_price") / daily["mcv"]).round(4)
    daily = daily.round(4).asfreq("D").interpolate()
    daily.index.name = "date"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT)
    print(f"{len(daily)} days, {daily.index[0]:%Y-%m-%d}..{daily.index[-1]:%Y-%m-%d}")
    print(f"price Rs/kWh: mean {daily.mcp.mean():.2f}, min {daily.mcp.min():.2f}, max {daily.mcp.max():.2f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
