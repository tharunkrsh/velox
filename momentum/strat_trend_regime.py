"""EMA-trend + ATR-percentile vol-regime gate + pullback-to-fast-EMA entries, ATR stops.

Design (research findings):
* No fast daily edge (finding 1) -> trend is defined on multi-week/multi-month EMAs:
  long regime when EMA_fast > EMA_slow AND EMA_slow is rising over the last `slope_n` days
  (mirror for shorts). Same rules on all 15 symbols.
* Entries are NOT breakouts: in an up-regime we buy when the day's Low came within
  `pb_atr` ATRs of the fast EMA (a pullback) while the close held above the slow EMA and
  closed up on the day (resumption). Mirror for shorts.
* Vol regime gate (findings 2-3): ATR(20)/Close ranked against its own trailing 252-day
  history; new entries only when that percentile <= `gate_hi` (avoid entering into vol
  spikes, which are persistent and where trend stops get gapped). Exits ignore the gate.
* Sizing is ATR-based through the engine (risk_pct at a `stop_atr` * ATR stop), i.e.
  inverse-vol (finding 2). Risk caps per cluster handled by RiskConfig (findings 4-5).
* Exits: initial stop `stop_atr` ATR; ratcheting chandelier `trail_atr` ATR from the
  close (only ever tightened); flat when the EMA alignment flips.

Run: python momentum/strat_trend_regime.py   (in-sample 2008-2019 only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import metrics as M  # noqa: E402

IS_START, IS_END = "2008-01-01", "2019-12-31"


class TrendRegime(E.Strategy):
    name = "trend_regime"

    def __init__(self, fast=30, slow=120, stop_atr=3.0, gate_hi=0.80, trail_atr=3.0,
                 pb_atr=0.5, slope_n=10, atr_n=20, pct_n=252, risk_pct=0.0025):
        self.fast, self.slow, self.stop_atr, self.gate_hi = fast, slow, stop_atr, gate_hi
        self.trail_atr, self.pb_atr, self.slope_n = trail_atr, pb_atr, slope_n
        self.atr_n, self.pct_n, self.risk_pct = atr_n, pct_n, risk_pct
        self.name = f"trend_regime_f{fast}_s{slow}_st{stop_atr:g}_g{gate_hi:g}"

    def prepare(self, m: E.Market) -> None:
        # Indicators on fresh closes only (stale rows forward-filled afterwards): causal.
        C = pd.DataFrame(np.where(m.fresh, m.close, np.nan))
        self.ef = C.ewm(span=self.fast, adjust=False, min_periods=self.fast).mean().ffill().to_numpy()
        self.es = C.ewm(span=self.slow, adjust=False, min_periods=self.slow).mean().ffill().to_numpy()
        self.es_lag = pd.DataFrame(self.es).shift(self.slope_n).to_numpy()
        self.atr = E.atr(m.high, m.low, m.close, self.atr_n)
        natr = pd.DataFrame(np.where(m.fresh, self.atr / m.close, np.nan))
        self.atr_pct = natr.rolling(self.pct_n, min_periods=self.pct_n // 2).rank(pct=True).ffill().to_numpy()

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        if t < 1:
            return {}
        O, H, L, C = v.open[t], v.high[t], v.low[t], v.close[t]
        Cp = v.close[t - 1]
        out = {}
        for j, s in enumerate(v.symbols):
            if not v.fresh[t, j]:
                continue
            a, ef, es, esl = self.atr[t, j], self.ef[t, j], self.es[t, j], self.es_lag[t, j]
            if not (np.isfinite(a) and np.isfinite(ef) and np.isfinite(es) and np.isfinite(esl)) or a <= 0:
                continue
            up = ef > es and es > esl
            dn = ef < es and es < esl
            p = v.positions.get(s)
            if p is not None:
                # exit when the EMA alignment flips against the position
                if (p.side > 0 and ef < es) or (p.side < 0 and ef > es):
                    out[s] = E.Intent(0, tag="trend_flip")
                    continue
                trail = C[j] - p.side * self.trail_atr * a
                if (trail - p.stop) * p.side > 0:      # ratchet only
                    out[s] = E.Intent(p.side, stop=trail)
                continue
            pct = self.atr_pct[t, j]
            if not np.isfinite(pct) or pct > self.gate_hi:
                continue
            band = self.pb_atr * a
            if up and L[j] <= ef + band and C[j] > es and C[j] > Cp[j]:
                out[s] = E.Intent(+1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct, tag="pb_long")
            elif dn and H[j] >= ef - band and C[j] < es and C[j] < Cp[j]:
                out[s] = E.Intent(-1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct, tag="pb_short")
        return out


def base_risk() -> E.RiskConfig:
    r = 0.0025
    return E.RiskConfig(risk_per_trade=r, max_trade_risk=0.01, max_open_risk=0.015,
                        cluster_caps={"usd_fx": 2 * r, "jpy_cross": 2 * r, "metals": 2 * r,
                                      "oil": 2 * r, "equities": 1 * r})


# A-priori grid (12): horizon x stop width x vol gate. Trail 3 ATR, pullback band 0.5 ATR fixed.
GRID = [dict(fast=f, slow=s, stop_atr=st, gate_hi=g)
        for (f, s) in [(20, 80), (30, 120), (50, 200)]
        for st in (2.0, 3.0)
        for g in (0.75, 0.90)]


def main():
    mkt = E.load_market(end=IS_END)          # never touch post-2019 rows
    outdir = HERE / "out"
    outdir.mkdir(exist_ok=True)
    rows = []
    for p in GRID:
        res = E.run_backtest(TrendRegime(**p), mkt, start=IS_START, end=IS_END, risk=base_risk())
        s = M.summarize(res)
        rows.append(dict(**p, sharpe=round(s["sharpe"], 3), ann_ret=round(s["ann_return_simple"], 4),
                         maxdd=round(s["max_dd_pct_of_100k"], 4), trail5=s["trail5_events_intraday"],
                         pos_m=round(s["pct_positive_months"], 3), trades_y=round(s["trades_per_year"], 1),
                         br126=s.get("breach_rate_126d", s.get("sweep_breach_126", None))))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "trend_regime_is_grid.csv", index=False)
    print(df.to_string())


def run_chosen(params: dict):
    mkt = E.load_market(end=IS_END)
    mk = lambda: TrendRegime(**params)  # noqa: E731
    E.check_no_lookahead(mk, mkt, "2014-06-30", start="2010-01-01", risk=base_risk())
    print("lookahead check passed")
    res = E.run_backtest(mk(), mkt, start=IS_START, end=IS_END, risk=base_risk())
    s = M.summarize(res)
    txt = M.format_summary(s)
    print(txt)
    outdir = HERE / "out"
    (outdir / "trend_regime_is_summary.txt").write_text(f"params={params}\n" + txt)
    paths = E.export_velox(res, outdir / "trend_regime_is")
    print({k: str(v) for k, v in paths.items()})
    return res, s, paths


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "chosen":
        run_chosen(json.loads(sys.argv[2]))
    else:
        main()
