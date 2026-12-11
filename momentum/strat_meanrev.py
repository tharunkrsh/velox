"""Index mean reversion (RSI-2) for the Samuel & Co 100K funded account.

Rules are pre-registered in out/preregistration_meanrev.md (committed before any test):
  * Universe SPX500, NAS100, GER40, JPN225; long only.
  * At the close of a fresh bar: close > SMA(200) and RSI(2) < 10 (Wilder) -> buy at the
    next open.
  * Exit at the next open after a close above SMA(5), or after 10 bars held; catastrophe
    stop 3 x ATR(20) from the fill.
  * 0.25% of $100k at risk to the stop; the four indices share a 0.5% open-risk cap.
All indicators are computed on each symbol's fresh bars only and are causal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

BASE_RISK = 0.0025
UNIVERSE = ("SPX500", "NAS100", "GER40", "JPN225")


def meanrev_risk(base: float = BASE_RISK) -> E.RiskConfig:
    return E.RiskConfig(risk_per_trade=base, max_trade_risk=0.01, max_open_risk=0.015,
                        cluster_caps={"usd_fx": 0.01, "jpy_cross": 0.0075, "metals": 0.0075,
                                      "oil": 0.005, "equities": 2 * base})


def _rsi_wilder(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn > 0, 100.0)


class MeanReversion(E.Strategy):
    name = "meanrev"

    def __init__(self, rsi_n=2, rsi_entry=10.0, trend_n=200, exit_n=5, max_hold=10,
                 stop_atr=3.0, atr_n=20, risk_pct=BASE_RISK, universe=UNIVERSE):
        self.rsi_n, self.rsi_entry, self.trend_n, self.exit_n = rsi_n, rsi_entry, trend_n, exit_n
        self.max_hold, self.stop_atr, self.atr_n = max_hold, stop_atr, atr_n
        self.risk_pct = risk_pct
        self.universe = tuple(universe)
        self.name = f"meanrev_rsi{rsi_n}<{rsi_entry:g}_sma{trend_n}_x{exit_n}"

    def prepare(self, market: E.Market) -> None:
        T, N = market.close.shape
        self.entry = np.zeros((T, N), bool)
        self.exit = np.zeros((T, N), bool)
        self.atr = np.full((T, N), np.nan)
        for j, sym in enumerate(market.symbols):
            if sym not in self.universe:
                continue
            idx = np.flatnonzero(market.fresh[:, j])
            c = pd.Series(market.close[idx, j])
            h = pd.Series(market.high[idx, j])
            lo = pd.Series(market.low[idx, j])
            prev = c.shift(1)
            rsi = _rsi_wilder(c, self.rsi_n)
            trend = c.rolling(self.trend_n).mean()
            fast = c.rolling(self.exit_n).mean()
            tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
            atr = tr.ewm(alpha=1.0 / self.atr_n, adjust=False, min_periods=self.atr_n).mean()
            self.entry[idx, j] = ((c > trend) & (rsi < self.rsi_entry)).to_numpy()
            self.exit[idx, j] = (c > fast).to_numpy()
            self.atr[idx, j] = atr.to_numpy()

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        out: dict[str, E.Intent] = {}
        for sym in self.universe:
            j = v.col(sym)
            if not v.fresh[t, j]:
                continue
            p = v.positions.get(sym)
            if p is not None:
                if self.exit[t, j] or p.bars_held >= self.max_hold:
                    out[sym] = E.Intent(0, tag="meanrev")
            elif self.entry[t, j] and np.isfinite(self.atr[t, j]) and self.atr[t, j] > 0:
                out[sym] = E.Intent(1, stop_dist=self.stop_atr * self.atr[t, j],
                                    risk_pct=self.risk_pct, tag="meanrev")
        return out
