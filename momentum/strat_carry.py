"""FX carry for the Samuel & Co 100K funded account, and historical FX swaps.

Rules are pre-registered in out/preregistration_carry.md (committed before any test):
  * d = 3-month rate(base) - rate(quote), in percentage points, from OECD/FRED monthly
    data used only from the first day of the month after next (publication lag).
  * Weekly (Friday close, fresh bar): long if d >= 1.0, short if d <= -1.0; hold while the
    sign agrees and |d| >= 0.5, otherwise exit at the next open.
  * Size and stop as the frozen tsmom: 0.25% at risk to a 5 x ATR(20) stop, re-set and
    re-sized weekly. USD pairs and JPY crosses each capped at 0.5% open risk.
historical_fx_financing() turns the rate history plus today's broker markup into the
engine's per-day swap charges (COSTS[sym]["financing_ts"]).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

RATES_DIR = HERE / "data" / "rates"
CCY_SERIES = {"USD": "US", "EUR": "EZ", "GBP": "GB", "JPY": "JP", "AUD": "AU", "CAD": "CA"}
PAIRS = ("EURUSD", "GBPUSD", "AUDUSD", "USDCAD", "USDJPY", "EURJPY", "GBPJPY", "AUDJPY")
BASE_RISK = 0.0025


def load_rates(lag_months: int = 2) -> pd.DataFrame:
    """Monthly 3-month rates (%) per currency, indexed by the date each value becomes
    usable: the first day of the month ``lag_months`` after the observation month."""
    cols = {}
    for ccy, code in CCY_SERIES.items():
        sid = f"IR3TIB01{code}M156N"
        df = pd.read_csv(RATES_DIR / f"{sid}.csv", parse_dates=["observation_date"])
        s = pd.to_numeric(df[sid], errors="coerce").dropna()
        s.index = df.loc[s.index, "observation_date"] + pd.DateOffset(months=lag_months)
        cols[ccy] = s
    return pd.DataFrame(cols).sort_index().ffill()


def rate_diff(rates: pd.DataFrame, pair: str) -> pd.Series:
    return rates[pair[:3]] - rates[pair[3:]]


def historical_fx_financing(costs: dict, rates: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per FX pair: DataFrame(long, short) of annual swap charges by date.
    markup = today's broker charge minus today's rate differential (floored at 0);
    past charge = past differential + markup. Uses the latest rates as 'today'."""
    now = rates.iloc[-1]
    out = {}
    for pair in PAIRS:
        c = costs[pair]
        d_now = (now[pair[3:]] - now[pair[:3]]) / 100.0          # long pays quote, earns base
        mk_long = max(c["financing_long"] - d_now, 0.0)
        mk_short = max(c["financing_short"] + d_now, 0.0)
        d = (rates[pair[3:]] - rates[pair[:3]]) / 100.0
        out[pair] = pd.DataFrame({"long": d + mk_long, "short": -d + mk_short})
    return out


def carry_risk(base: float = BASE_RISK) -> E.RiskConfig:
    return E.RiskConfig(risk_per_trade=base, max_trade_risk=0.01, max_open_risk=0.015,
                        cluster_caps={"usd_fx": 2 * base, "jpy_cross": 2 * base,
                                      "metals": 2 * base, "oil": 2 * base,
                                      "equities": 1 * base})


class Carry(E.Strategy):
    name = "carry"

    def __init__(self, rates: pd.DataFrame | None = None, enter=1.0, hold=0.5, stop_atr=5.0,
                 atr_n=20, risk_pct=BASE_RISK, rebalance_weekday=4):
        self.rates = load_rates() if rates is None else rates
        self.enter, self.hold, self.stop_atr, self.atr_n = enter, hold, stop_atr, atr_n
        self.risk_pct, self.wd = risk_pct, rebalance_weekday
        self.name = f"carry_e{enter:g}_h{hold:g}_s{stop_atr:g}"

    def prepare(self, market: E.Market) -> None:
        T, N = market.close.shape
        self.d = np.full((T, N), np.nan)
        self.atr = np.full((T, N), np.nan)
        for j, sym in enumerate(market.symbols):
            if sym not in PAIRS:
                continue
            self.d[:, j] = rate_diff(self.rates, sym).reindex(market.dates, method="ffill").to_numpy()
            idx = np.flatnonzero(market.fresh[:, j])
            c = pd.Series(market.close[idx, j])
            h = pd.Series(market.high[idx, j])
            lo = pd.Series(market.low[idx, j])
            prev = c.shift(1)
            tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
            a = tr.ewm(alpha=1.0 / self.atr_n, adjust=False, min_periods=self.atr_n).mean()
            col = np.full(T, np.nan)
            col[idx] = a.to_numpy()
            self.atr[:, j] = pd.Series(col).ffill().to_numpy()
        self.weekday = market.dates.weekday.to_numpy()

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        if self.weekday[t] != self.wd:
            return {}
        out: dict[str, E.Intent] = {}
        for sym in PAIRS:
            if sym not in v.symbols:
                continue
            j = v.col(sym)
            if not v.fresh[t, j]:
                continue
            d, a = self.d[t, j], self.atr[t, j]
            if not (np.isfinite(d) and np.isfinite(a) and a > 0):
                continue
            p = v.positions.get(sym)
            dist = self.stop_atr * a
            if p is None:
                if abs(d) >= self.enter:
                    out[sym] = E.Intent(int(np.sign(d)), stop_dist=dist, risk_pct=self.risk_pct,
                                        tag="carry")
            elif np.sign(d) != p.side or abs(d) < self.hold:
                out[sym] = E.Intent(0, tag="carry")
            else:
                out[sym] = E.Intent(p.side, stop_dist=dist, risk_pct=self.risk_pct,
                                    resize=True, tag="carry")
        return out
