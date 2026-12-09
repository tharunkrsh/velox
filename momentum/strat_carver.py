"""Carver-style continuous trend following (after R. Carver, "Systematic Trading", 2015,
and "Leveraged Trading", 2019). Every setting is fixed a priori from those books' defaults
or from the team's research; nothing was tuned on our data.

Per instrument, on its own fresh daily bars:
  * price vol sigma_p = EWMA std of daily price changes (span 35), in price units.
  * EWMAC(f, 4f) raw = (EMA_f - EMA_4f) / sigma_p for f in 16, 32, 64 (the slow speeds
    Carver suggests for costly instruments; no fast rule, per research finding 1).
  * forecast = raw * scalar, with Carver's published scalars (16/64: 3.75, 32/128: 2.65,
    64/256: 1.87), so each averages |10|; combined = mean * FDM (1.1), capped at +-20.
Positions (continuous, long or short):
  * units = forecast/10 * (annual_vol_target * 100k / 16) * weight * IDM
            / (sigma_p * USD per point)
    i.e. at an average forecast each instrument contributes its weight's share of the
    portfolio's daily cash-vol target (16 ~ sqrt(256 trading days)).
  * weights: equal per risk cluster from the correlation research (USD-FX, JPY crosses,
    metals, oil, equities = 1/5 each), split equally inside a cluster, so the four
    equity indices together are one bet. IDM fixed at 1.5 (conservative for ~6-9
    effective bets).
  * buffering: trade only when the current position is outside +-10% of the
    average-forecast position around the target, and then only to the buffer's edge
    (Carver's cost control).
  * no trading stop (Carver's systems use none); a catastrophe stop 15 sigma_p away is
    set only because the engine needs one, and is re-set every day.
Daily decisions at the close, fills at the next open (engine rule).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

SPEEDS = (16, 32, 64)
SCALARS = {16: 3.75, 32: 2.65, 64: 1.87}
FDM, IDM, CAP = 1.1, 1.5, 20.0
VOL_SPAN = 35
BUFFER = 0.10
CAT_STOP = 15.0


def weights(symbols) -> dict[str, float]:
    by = {}
    for s in symbols:
        by.setdefault(E.COSTS[s]["cluster"], []).append(s)
    return {s: 1.0 / len(by) / len(members) for members in by.values() for s in members}


def carver_risk() -> E.RiskConfig:
    """Sizing comes from the vol target, so the stop-based risk caps are opened up; the
    leverage (margin) cap still applies."""
    big = {c: 1.0 for c in E.CLUSTERS}
    return E.RiskConfig(risk_per_trade=0.01, max_trade_risk=1.0, max_open_risk=1.0,
                        cluster_caps=big, resize_threshold=0.0, enforce_open_risk=False,
                        min_fill_fraction=0.0)


class CarverTrend(E.Strategy):
    def __init__(self, vol_target: float = 0.06):
        self.vol_target = vol_target
        self.name = f"carver_ewmac_vt{vol_target:g}"

    def prepare(self, market: E.Market) -> None:
        T, N = market.close.shape
        fc = np.full((T, N), np.nan)
        sig = np.full((T, N), np.nan)
        for j in range(N):
            idx = np.flatnonzero(market.fresh[:, j])
            if len(idx) < 300:
                continue
            c = pd.Series(market.close[idx, j])
            sd = c.diff().ewm(span=VOL_SPAN, min_periods=VOL_SPAN).std()
            parts = [((c.ewm(span=f, min_periods=4 * f).mean()
                       - c.ewm(span=4 * f, min_periods=4 * f).mean()) / sd * SCALARS[f])
                     for f in SPEEDS]
            comb = (pd.concat(parts, axis=1).mean(axis=1, skipna=False) * FDM).clip(-CAP, CAP)
            fc[idx, j] = comb.to_numpy()
            sig[idx, j] = sd.to_numpy()
        self.fc = pd.DataFrame(fc).ffill().to_numpy()
        self.sd = pd.DataFrame(sig).ffill().to_numpy()
        self.w = weights(market.symbols)
        self.daily_cash = self.vol_target * E.BASE_EQUITY / 16.0

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        out: dict[str, E.Intent] = {}
        for j, sym in enumerate(v.symbols):
            if not v.fresh[t, j]:
                continue
            f, sd = self.fc[t, j], self.sd[t, j]
            per_point = v.usd_per_point(sym)
            if not (np.isfinite(f) and np.isfinite(sd) and sd > 0 and per_point > 0):
                continue
            avg_pos = self.daily_cash * self.w[sym] * IDM / (sd * per_point)  # at |forecast| 10
            target = f / 10.0 * avg_pos
            p = v.positions.get(sym)
            cur = 0.0 if p is None else p.side * p.units
            lo, hi = target - BUFFER * avg_pos, target + BUFFER * avg_pos
            if lo <= cur <= hi:
                if p is not None:  # keep the catastrophe stop trailing
                    out[sym] = E.Intent(p.side, stop_dist=CAT_STOP * sd)
                continue
            want = lo if cur < lo else hi
            side = int(np.sign(want))
            if side == 0 or abs(want) < 1e-9:
                if p is not None:
                    out[sym] = E.Intent(0)
                continue
            out[sym] = E.Intent(side, stop_dist=CAT_STOP * sd, units=abs(want),
                                resize=p is not None and p.side == side, priority=abs(f),
                                tag="carver")
        return out
