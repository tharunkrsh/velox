"""Candidate 4, 'blend': equal-risk ensemble of the three frozen in-sample variants.

Construction (no parameter or logic change to any variant):
  * Each variant runs as its own SLEEVE through the engine with every risk limit of its
    own RiskConfig scaled by 1/N (N = 3): risk_per_trade, max_trade_risk, max_open_risk,
    every cluster cap and the margin budget (margin_utilisation = 1/N). The strategy is
    built with risk_pct = base/N. Summed over the three sleeves, the aggregate limits are
    exactly the single-strategy limits (1.5% open risk, equities 0.25%, other clusters
    0.5%, margin <= 100k), so the blend never takes more risk than one variant could.
    A sleeve cannot borrow budget another sleeve leaves unused (slightly conservative).
  * The sleeves' Results are merged: daily P&L / costs / open risk / margin are summed,
    segments and round trips are concatenated (trade ids offset per sleeve).
  * Sleeves may hold the same symbol at once (even opposite sides). On cTrader (hedging
    account) that is executable as separate positions; costs are therefore not netted,
    which slightly overstates costs versus a netted book.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import strat_breakout as SB  # noqa: E402
import strat_trend_regime as STR  # noqa: E402
import strat_tsmom as ST  # noqa: E402

BASE = 0.0025

# Frozen in-sample choices (from the variant authors; do not edit).
BREAKOUT_P = dict(entry_n=60, exit_frac=0.5, stop_atr=2.5, trail_atr=3.0)
TSMOM_P = dict(horizons=(42, 126, 252), stop_atr=5.0, entry_thr=0.25)
TREND_P = dict(fast=50, slow=200, stop_atr=3.0, gate_hi=0.75)


def candidates():
    """key -> (strategy factory taking risk_pct, RiskConfig at base risk)."""
    return {
        "breakout": (lambda r=BASE: SB.DonchianBreakout(**BREAKOUT_P, risk_pct=r), SB.risk_config()),
        "tsmom": (lambda r=BASE: ST.TSMOM(**TSMOM_P, risk_pct=r), ST.tsmom_risk()),
        "trend_regime": (lambda r=BASE: STR.TrendRegime(**TREND_P, risk_pct=r), STR.base_risk()),
    }


def scale_risk(rc: E.RiskConfig, f: float) -> E.RiskConfig:
    return replace(rc, risk_per_trade=rc.risk_per_trade * f, max_trade_risk=rc.max_trade_risk * f,
                   max_open_risk=rc.max_open_risk * f,
                   cluster_caps={k: v * f for k, v in rc.cluster_caps.items()},
                   margin_utilisation=rc.margin_utilisation * f)


def merge_results(parts: list[tuple[str, E.Results]], name="blend") -> E.Results:
    mk = parts[0][1].market
    segs, rts, evs, dailies = [], [], [], []
    for i, (key, r) in enumerate(parts):
        off = (i + 1) * 1_000_000
        s = r.segments.copy()
        if len(s):
            s["trade_id"] = s["trade_id"] + off
        segs.append(s)
        rt = r.roundtrips.copy()
        if len(rt):
            rt["trade_id"] = rt["trade_id"] + off
            rt["tag"] = key + ":" + rt["tag"].astype(str)
        rts.append(rt)
        e = r.events.copy()
        e["event"] = key + ":" + e["event"].astype(str)
        evs.append(e)
        dailies.append(r.daily)
    idx = dailies[0].index
    for d in dailies[1:]:
        assert d.index.equals(idx), "sleeves must share the daily calendar"
    daily = sum(d for d in dailies)
    seg = pd.concat(segs, ignore_index=True).sort_values(["date", "close_time"], kind="stable")
    rt = pd.concat(rts, ignore_index=True)
    risk = replace(parts[0][1].risk)
    return E.Results(mk, name, seg.reset_index(drop=True), rt, daily,
                     pd.concat(evs, ignore_index=True), risk, None)


def run_blend(mkt: E.Market, start, end, scale: float = 1.0) -> tuple[E.Results, dict]:
    """Run the 1/N ensemble. ``scale`` multiplies every limit (1.0 = base risk)."""
    c = candidates()
    n = len(c)
    parts = []
    for key, (mk, rc) in c.items():
        f = scale / n
        res = E.run_backtest(mk(BASE * f), mkt, start=start, end=end, risk=scale_risk(rc, f))
        parts.append((key, res))
    return merge_results(parts), dict(parts)


def run_single(key: str, mkt: E.Market, start, end) -> E.Results:
    mk, rc = candidates()[key]
    return E.run_backtest(mk(BASE), mkt, start=start, end=end, risk=rc)
