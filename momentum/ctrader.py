"""cTrader (Samuel & Co live feed) data and costs for the momentum engine.

* ``load_ctrader_market()`` builds the engine's :class:`engine.Market` from the D1
  parquet bars in ``data/ctrader/<snapshot>/bars/D1``. Bars are anchored to the New
  York close, so a bar's trading date is ``(timestamp_utc + 3h).date()`` (snapshot
  README). EURUSD is used only from 2024-10-23 (a ~6-month hole before that).
* ``cost_table(scenario)`` turns Rohan's "Instruments Summary.xlsx" into the engine's
  ``COSTS`` entries: the spreadsheet's round-trip cost per unit (spread + commission +
  slippage) is charged half on each fill, and the broker's swaps become per-direction
  annual financing rates (negative = a credit).
* ``use_costs(table)`` swaps the engine's cost table in for the duration of a run.

Scenarios: ``london_median`` (base case), ``london_p95`` (stress) and
``fx_rollover_median`` (FX filled at the daily open, i.e. right at the rollover; the
non-FX markets are closed then, so they keep the London p95 cost).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E

SNAPSHOT = Path(__file__).resolve().parent / "data" / "ctrader" / "2026-12-08"
SPREADSHEET = SNAPSHOT / "Instruments Summary.xlsx"   # Rohan's cost sheet, kept with the snapshot
EURUSD_FROM = pd.Timestamp("2024-10-23")

# spreadsheet rows (sheet "Info", header row 0): one block of specs, then a block of
# round-trip costs (London median / p95, Asian rollover median / p95) in price units
_SPEC_ROWS = slice(1, 16)
_COST_ROWS = slice(18, 33)
PIP = {"JPY": 0.01}          # FX pip size by quote currency (default 0.0001)


def _trading_date(ts: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex((ts + pd.Timedelta(hours=3)).dt.tz_convert("UTC")
                            .dt.tz_localize(None).dt.normalize())


def load_ctrader_market(snapshot: Path = SNAPSHOT, start=None, end=None) -> E.Market:
    log: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    for s in E.SYMBOLS:
        raw = pd.read_parquet(snapshot / "bars" / "D1" / f"{s}_D1.parquet")
        d = raw.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]].astype(float)
        d.index = _trading_date(raw["timestamp_utc"])
        if d.index.duplicated().any():
            log.append(f"{s}: {int(d.index.duplicated().sum())} duplicate trading dates "
                       "(kept the last bar)")
            d = d[~d.index.duplicated(keep="last")]
        if s == "EURUSD":
            n = int((d.index < EURUSD_FROM).sum())
            d = d[d.index >= EURUSD_FROM]
            log.append(f"EURUSD: dropped {n} bars before {EURUSD_FROM.date()} (data hole)")
        bad = (d <= 0).any(axis=1)
        if bad.any():
            log.append(f"{s}: dropped {int(bad.sum())} bars with non-positive prices")
            d = d[~bad]
        frames[s] = d.sort_index()

    dates = pd.DatetimeIndex(sorted(set().union(*[f.index for f in frames.values()])))
    dates = dates[dates.dayofweek < 5]
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]

    def panel(fld):
        return pd.concat({s: frames[s][fld] for s in E.SYMBOLS}, axis=1).reindex(dates)

    C = panel("Close")
    fresh = C.notna().to_numpy()
    C = C.ffill()
    O, H, L = (panel(f).ffill() for f in ("Open", "High", "Low"))
    for arr in (O, H, L):
        arr.values[~fresh] = C.values[~fresh]
    # USD value of one unit of each quote currency, from the same feed (EURUSD before
    # its first usable bar takes its first value: GER40 conversion only, a few % at most)
    fxc = pd.concat({k: frames[k]["Close"] for k in ("EURUSD", "USDJPY", "USDCAD")}, axis=1)
    fxc = fxc.reindex(fxc.index.union(dates)).ffill().bfill().reindex(dates)
    quote_usd = {"USD": np.ones(len(dates)), "EUR": fxc["EURUSD"].to_numpy(),
                 "JPY": 1.0 / fxc["USDJPY"].to_numpy(), "CAD": 1.0 / fxc["USDCAD"].to_numpy()}
    usd = np.column_stack([quote_usd[E.COSTS[s]["quote"]] for s in E.SYMBOLS])
    for j, s in enumerate(E.SYMBOLS):
        first = int(np.argmax(fresh[:, j])) if fresh[:, j].any() else len(dates)
        log.append(f"{s}: first bar {dates[min(first, len(dates) - 1)].date()}")
    return E.Market(dates, list(E.SYMBOLS), O.to_numpy(), H.to_numpy(), L.to_numpy(),
                    C.to_numpy(), fresh, usd, log)


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_spreadsheet(path: Path = SPREADSHEET) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Info", header=None)
    spec = raw.iloc[_SPEC_ROWS, :24].copy()
    spec.columns = ["instrument", "symbol", "spread_lon_med", "spread_lon_p95", "spread_roll_med",
                    "spread_roll_p95", "commission_side_lot", "min_lot", "lot_step", "swap_long",
                    "swap_short", "triple_day", "tick", "lot_size", "margin_pct", "quote_ccy",
                    "fx_to_quote", "contract_size", "k", "commission_rt", "slip_lon_med",
                    "slip_lon_p95", "slip_roll_med", "slip_roll_p95"]
    cost = raw.iloc[_COST_ROWS, :6].copy()
    cost.columns = ["instrument", "symbol", "cost_lon_med", "cost_lon_p95", "cost_roll_med",
                    "cost_roll_p95"]
    df = spec.merge(cost.drop(columns="instrument"), on="symbol")
    for c in df.columns:
        if c not in ("instrument", "symbol", "triple_day", "lot_size", "quote_ccy"):
            df[c] = df[c].map(_num)
    return df.set_index("symbol")


def cost_table(scenario: str = "london_median", path: Path = SPREADSHEET,
               swap_credits: bool = True) -> dict[str, dict]:
    """The engine's COSTS with this broker's costs. ``swap_credits=False`` ignores
    positive swaps (a conservative variant)."""
    sheet = read_spreadsheet(path)
    out = {}
    for s, base in E.COSTS.items():
        r = sheet.loc[s]
        fx = base["asset_class"] == "fx"
        if scenario == "london_median":
            rt = r.cost_lon_med
        elif scenario == "london_p95":
            rt = r.cost_lon_p95
        elif scenario == "fx_rollover_median":
            rt = r.cost_roll_med if fx else r.cost_lon_p95
        else:
            raise ValueError(f"unknown cost scenario '{scenario}'")
        # swaps: FX in pips per unit-lot per night, everything else in % p.a. of
        # notional; the sheet's sign is the trader's (negative = the trader pays).
        # Engine rates are charges per year of notional (negative = a credit).
        if fx:
            pip = PIP.get(base["quote"], 0.0001)
            px = _ref_price(s)
            long_r, short_r = (-r.swap_long * pip / px * 365, -r.swap_short * pip / px * 365)
        else:
            long_r, short_r = -r.swap_long / 100.0, -r.swap_short / 100.0
        if not swap_credits:
            long_r, short_r = max(long_r, 0.0), max(short_r, 0.0)
        out[s] = {**base,
                  "spread": float(rt),             # round trip: half charged per fill
                  "stop_slip": float(r.spread_lon_p95),  # extra on stop fills
                  "commission": 0.0,               # already inside the round-trip cost
                  "financing_long": float(long_r), "financing_short": float(short_r)}
    return out


def _ref_price(sym: str) -> float:
    """Latest close, to turn a pip swap into a % of notional."""
    raw = pd.read_parquet(SNAPSHOT / "bars" / "D1" / f"{sym}_D1.parquet")
    return float(raw["close"].iloc[-1])


@contextmanager
def use_costs(table: dict[str, dict]):
    saved = {s: E.COSTS[s] for s in table}
    E.COSTS.update(table)
    try:
        yield
    finally:
        E.COSTS.update(saved)
