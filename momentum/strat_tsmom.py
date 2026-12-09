"""Multi-horizon time-series momentum (TSMOM) for the Samuel & Co 100K funded account.

Design (fixed a priori, applied identically to all 15 symbols):
  * Per symbol, on its own FRESH bars only: daily simple returns, EWMA vol (span 60),
    and ATR(20).
  * Signal for horizon h (in fresh bars):  z_h = R_h / (sigma_daily * sqrt(h)),
    the vol-normalised h-bar return (a t-stat-like strength). Each z_h is clipped to
    [-2, 2] and divided by 2 so it lies in [-1, 1]; the signal s is the mean over
    horizons. No fast daily signal (research finding 1): the shortest horizon is ~1 month.
  * Rebalance WEEKLY (Friday close, symbol must be fresh that day). Entries need
    |s| >= entry_thr; a position is HELD while sign(s) agrees with it (signal persists),
    and exits/flips when the blended sign turns.
  * Sizing = inverse ATR: risk at the stop is a constant 0.25% of 100k with the stop at
    stop_atr * ATR, so units ~ 1/ATR (vol targeting, research finding 2). Every week
    the stop is re-set to stop_atr * ATR from the close and the position re-sized
    (resize=True, 20% dead-band), keeping per-position risk/vol constant.
  * The stop is a wide catastrophe stop; between weekly rebalances it is fixed.
  * Priority = |s| so the strongest trends get the scarce risk budget.
  * Risk caps (RiskConfig, see tsmom_risk): 1.5% total open risk, equities = one
    position's risk (one bet), every other cluster = two positions' risk.

All indicators are trailing (causal); check_no_lookahead is run in __main__.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import metrics as M  # noqa: E402

BASE_RISK = 0.0025


def tsmom_risk(base: float = BASE_RISK) -> E.RiskConfig:
    return E.RiskConfig(
        risk_per_trade=base,
        max_trade_risk=0.01,
        max_open_risk=0.015,
        cluster_caps={"usd_fx": 2 * base, "jpy_cross": 2 * base, "metals": 2 * base,
                      "oil": 2 * base, "equities": 1 * base},
    )


def _fresh_series_indicators(close, high, low, fresh, horizons, vol_span, atr_n):
    """Compute indicators per column on fresh bars only, then forward-fill onto the
    calendar. Returns (signal, atr) arrays of shape (T, N); NaN where not ready."""
    T, N = close.shape
    sig = np.full((T, N), np.nan)
    atr_out = np.full((T, N), np.nan)
    for j in range(N):
        m = fresh[:, j]
        idx = np.flatnonzero(m)
        if len(idx) < max(horizons) + 2:
            continue
        c = pd.Series(close[idx, j])
        h = pd.Series(high[idx, j])
        lo = pd.Series(low[idx, j])
        prev = c.shift(1)
        ret = c / prev - 1.0
        ret[(prev <= 0) | (c <= 0)] = np.nan          # WTI negative-price guard
        sd = ret.ewm(span=vol_span, min_periods=vol_span // 2 + 10).std()
        comps = []
        for hz in horizons:
            past = c.shift(hz)
            rh = c / past - 1.0
            rh[(past <= 0) | (c <= 0)] = np.nan
            z = rh / (sd * np.sqrt(hz))
            comps.append(z.clip(-2, 2) / 2.0)
        s = pd.concat(comps, axis=1).mean(axis=1, skipna=False)
        tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
        a = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()
        sig[idx, j] = s.to_numpy()
        atr_out[idx, j] = a.to_numpy()
    sig = pd.DataFrame(sig).ffill().to_numpy()
    atr_out = pd.DataFrame(atr_out).ffill().to_numpy()
    return sig, atr_out


class TSMOM(E.Strategy):
    name = "tsmom"

    def __init__(self, horizons=(21, 63, 126), stop_atr=4.0, entry_thr=0.25,
                 vol_span=60, atr_n=20, risk_pct=BASE_RISK, rebalance_weekday=4):
        self.horizons = tuple(horizons)
        self.stop_atr = float(stop_atr)
        self.entry_thr = float(entry_thr)
        self.vol_span, self.atr_n = vol_span, atr_n
        self.risk_pct = risk_pct
        self.wd = rebalance_weekday
        self.name = f"tsmom_h{'-'.join(map(str, self.horizons))}_s{stop_atr:g}_e{entry_thr:g}"

    def prepare(self, market: E.Market) -> None:
        self.sig, self.atr = _fresh_series_indicators(
            market.close, market.high, market.low, market.fresh,
            self.horizons, self.vol_span, self.atr_n)
        self.weekday = market.dates.weekday.to_numpy()

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        if self.weekday[t] != self.wd:
            return {}
        out: dict[str, E.Intent] = {}
        for j, sym in enumerate(v.symbols):
            if not v.fresh[t, j]:
                continue
            s, a = self.sig[t, j], self.atr[t, j]
            if not (np.isfinite(s) and np.isfinite(a) and a > 0):
                continue
            p = v.positions.get(sym)
            dist = self.stop_atr * a
            sgn = int(np.sign(s))
            if p is None:
                if abs(s) >= self.entry_thr and sgn != 0:
                    out[sym] = E.Intent(sgn, stop_dist=dist, risk_pct=self.risk_pct,
                                        priority=abs(s), tag="tsmom")
            elif sgn == p.side:
                # signal persists: re-set catastrophe stop and re-target risk (vol targeting)
                out[sym] = E.Intent(p.side, stop_dist=dist, risk_pct=self.risk_pct,
                                    resize=True, priority=abs(s))
            elif abs(s) >= self.entry_thr and sgn != 0:
                out[sym] = E.Intent(sgn, stop_dist=dist, risk_pct=self.risk_pct,
                                    priority=abs(s), tag="tsmom")   # flip
            else:
                out[sym] = E.Intent(0)                                # signal faded/turned
        return out


GRID = [dict(horizons=h, stop_atr=k, entry_thr=e)
        for h in [(21, 63, 126), (42, 126, 252)]
        for k in [3.0, 4.0, 5.0]
        for e in [0.0, 0.25]]

IS_START, IS_END = "2008-01-01", "2019-12-31"


def run_grid(mkt):
    rows = []
    for g in GRID:
        res = E.run_backtest(TSMOM(**g), mkt, start=IS_START, end=IS_END, risk=tsmom_risk())
        s = M.summarize(res)
        rows.append({"params": f"h={g['horizons']} stop={g['stop_atr']} thr={g['entry_thr']}",
                     "sharpe": s["sharpe"], "ann_ret": s["ann_return_simple"], "ann_vol": s["ann_vol"],
                     "maxdd_pct": s["max_dd_pct_of_100k"], "trail5_intra": s["trail5_events_intraday"],
                     "pos_months": s["pct_positive_months"], "trades_py": s["trades_per_year"],
                     "worst_month": s["worst_month_return"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
    # Load only in-sample data (nothing after 2019-12-31 is read into the panel).
    mkt = E.load_market(end=IS_END)
    outdir = HERE / "out"
    outdir.mkdir(exist_ok=True)
    if mode == "grid":
        df = run_grid(mkt)
        pd.set_option("display.width", 200)
        print(df.to_string(index=False))
        df.to_csv(outdir / "tsmom_is_grid.csv", index=False)
    elif mode == "final":
        g = json.loads(sys.argv[2])
        g["horizons"] = tuple(g["horizons"])
        E.check_no_lookahead(lambda: TSMOM(**g), mkt, "2014-06-30", start="2010-01-01")
        print("lookahead check passed")
        res = E.run_backtest(TSMOM(**g), mkt, start=IS_START, end=IS_END, risk=tsmom_risk())
        txt = M.format_summary(M.summarize(res))
        print(txt)
        (outdir / "tsmom_is_summary.txt").write_text(txt)
        paths = E.export_velox(res, outdir / "tsmom_is")
        print({k: str(v) for k, v in paths.items()})
