"""Donchian channel breakout trend-follower (turtle-like), in-sample research 2008-2019.

Design (identical for all 15 symbols, no per-symbol tuning):
  * Entry: today's CLOSE breaks the prior `entry_n`-day closing high (long) / low (short).
    Signals only on fresh bars. Horizons are multi-week to multi-month (research finding 1:
    no daily momentum edge, so no fast channel).
  * Initial stop: `stop_atr` x ATR(20) from the fill (ATR sizing - finding 2).
  * Exit: close beyond the opposite `exit_n`-day channel (exit_n = entry_n * exit_frac), or
    a chandelier trailing stop `trail_atr` x ATR from the close, ratcheted (never loosened).
  * Sizing: fixed fractional, 0.25% of $100k at the initial stop; engine caps total open
    risk (1.5%), clusters (equities = ONE position's risk, the rest = two positions'),
    and leverage.
  * Priority: when the risk budget is scarce, stronger breakouts (distance beyond the
    channel in ATR) fill first.

Run:  python momentum/strat_breakout.py        (grid + chosen run + VELOX export)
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
BASE_RISK = 0.0025


def risk_config() -> E.RiskConfig:
    caps = {c: 2 * BASE_RISK for c in E.CLUSTERS}
    caps["equities"] = 1 * BASE_RISK
    return E.RiskConfig(risk_per_trade=BASE_RISK, max_trade_risk=BASE_RISK,
                        max_open_risk=0.015, cluster_caps=caps)


class DonchianBreakout(E.Strategy):
    def __init__(self, entry_n=100, exit_frac=0.5, stop_atr=2.5, trail_atr=4.0, atr_n=20,
                 risk_pct=BASE_RISK):
        self.entry_n = int(entry_n)
        self.exit_n = max(5, int(round(entry_n * exit_frac)))
        self.exit_frac, self.stop_atr, self.trail_atr = exit_frac, stop_atr, trail_atr
        self.atr_n, self.risk_pct = atr_n, risk_pct
        self.name = f"donchian_{self.entry_n}_{self.exit_n}_s{stop_atr}_t{trail_atr}"

    def prepare(self, market: E.Market) -> None:
        # Channels from FRESH closes only (forward-filled rows are NaN, so stale days do not
        # create fake channel levels); trailing windows, shifted by one -> strictly causal.
        C = pd.DataFrame(np.where(market.fresh, market.close, np.nan))
        mp = lambda n: max(1, int(n * 0.8))  # noqa: E731
        self.hi_e = C.rolling(self.entry_n, min_periods=mp(self.entry_n)).max().shift(1).to_numpy()
        self.lo_e = C.rolling(self.entry_n, min_periods=mp(self.entry_n)).min().shift(1).to_numpy()
        self.hi_x = C.rolling(self.exit_n, min_periods=mp(self.exit_n)).max().shift(1).to_numpy()
        self.lo_x = C.rolling(self.exit_n, min_periods=mp(self.exit_n)).min().shift(1).to_numpy()
        self.atr = E.atr(market.high, market.low, market.close, self.atr_n)

    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        t = v.t
        c = v.close[t]
        fresh = v.fresh[t]
        out: dict[str, E.Intent] = {}
        for j, s in enumerate(v.symbols):
            a = self.atr[t, j]
            if not fresh[j] or not np.isfinite(a) or a <= 0:
                continue
            p = v.positions.get(s)
            if p is None:
                hi, lo = self.hi_e[t, j], self.lo_e[t, j]
                if not (np.isfinite(hi) and np.isfinite(lo)):
                    continue
                if c[j] > hi:
                    out[s] = E.Intent(+1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct,
                                      priority=(c[j] - hi) / a, tag="long_break")
                elif c[j] < lo:
                    out[s] = E.Intent(-1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct,
                                      priority=(lo - c[j]) / a, tag="short_break")
            else:
                hx, lx = self.hi_x[t, j], self.lo_x[t, j]
                if (p.side > 0 and np.isfinite(lx) and c[j] < lx) or \
                   (p.side < 0 and np.isfinite(hx) and c[j] > hx):
                    out[s] = E.Intent(0, tag="channel_exit")
                    continue
                trail = c[j] - p.side * self.trail_atr * a
                if (trail - p.stop) * p.side > 0:  # ratchet only
                    out[s] = E.Intent(p.side, stop=trail)
        return out


# A-priori grid (<= 12): entry horizon 1-7 months x trailing width, exit = half the entry
# channel, initial stop 2.5 ATR; plus two exit-channel variants as a robustness check.
GRID = [dict(entry_n=n, exit_frac=0.5, stop_atr=2.5, trail_atr=tr)
        for n in (20, 40, 60, 100, 150) for tr in (3.0, 4.5)]
GRID += [dict(entry_n=60, exit_frac=0.33, stop_atr=2.5, trail_atr=4.5),
         dict(entry_n=100, exit_frac=0.33, stop_atr=2.5, trail_atr=4.5)]


def label(p):
    return f"entry={p['entry_n']},exit={max(5, int(round(p['entry_n']*p['exit_frac'])))},stop={p['stop_atr']}ATR,trail={p['trail_atr']}ATR"


def main(chosen: dict | None = None):
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    mkt = E.load_market(end=IS_END)  # hard guard: in-sample research never sees the holdout
    assert mkt.dates.max() <= pd.Timestamp(IS_END)
    rc = risk_config()
    rows = []
    for p in GRID:
        res = E.run_backtest(DonchianBreakout(**p), mkt, start=IS_START, end=IS_END, risk=rc)
        s = M.summarize(res)
        row = dict(params=label(p), **{k: s[k] for k in (
            "sharpe", "ann_return_simple", "max_dd_pct_of_100k", "trail5_events_intraday",
            "pct_positive_months", "worst_month_return", "trades_per_year", "breach_rate_126d",
            "breach_rate_252d")})
        rows.append(row)
        print(row, flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "breakout_is_grid.csv", index=False)
    print(grid.to_string())
    return mkt, grid


def run_chosen(mkt, p):
    res = E.run_backtest(DonchianBreakout(**p), mkt, start=IS_START, end=IS_END, risk=risk_config())
    s = M.summarize(res)
    txt = M.format_summary(s)
    (HERE / "out" / "breakout_is_summary.txt").write_text(label(p) + "\n" + txt)
    paths = E.export_velox(res, HERE / "out" / "breakout_is")
    return res, s, txt, paths


if __name__ == "__main__":
    mkt, grid = main()
