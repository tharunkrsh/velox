"""Pre-registered test of index mean reversion and the trend + reversion combination.

Rules and pass bars: out/preregistration_meanrev.md (committed before this ran).
  python momentum/run_meanrev.py is        # in-sample 2008-2019 + cost filter + pass bar
  python momentum/run_meanrev.py holdout   # ONE look: 2020-2026 and the cTrader feed
Results go to out/meanrev/.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ctrader as X  # noqa: E402
import engine as E  # noqa: E402
import metrics as M  # noqa: E402
import robustness as R  # noqa: E402
import strat_blend as B  # noqa: E402
import strat_meanrev as MR  # noqa: E402

OUT = HERE / "out" / "meanrev"
IS = ("2008-01-01", "2019-12-31")
HOLD = ("2020-01-01", "2026-12-07")
CT = ("2024-03-15", "2026-12-07")
YEARS_IS = 12.0
COST_LIMIT = 0.02


def legs():
    """key -> (factory(risk_pct, universe) -> strategy, RiskConfig at base risk)."""
    mk_ts, rc_ts = B.candidates()["tsmom"]
    return {
        "tsmom": (lambda r=B.BASE: mk_ts(r), rc_ts),
        "meanrev": (lambda r=B.BASE: MR.MeanReversion(risk_pct=r), MR.meanrev_risk()),
    }


def yearly_cost_by_symbol(res: E.Results, costs: dict, years: float) -> pd.DataFrame:
    """Yearly cost as a share of the average position notional, per symbol (the
    pre-registered filter: round trips/yr x round-trip cost + nights held x swap).
    Measured from the engine's own per-trade costs (spread, swap and stop slippage)."""
    rt = res.roundtrips
    rows = []
    for sym, g in rt.groupby("symbol"):
        notional = g["notional"].mean()
        total = g["costs"].sum() / years / notional
        rows.append(dict(symbol=sym, trades_per_year=round(len(g) / years, 1),
                         avg_days_held=round(g["bars"].mean(), 1),
                         cost_per_trade_pct=round(100 * (g["costs"] / g["notional"]).mean(), 3),
                         yearly_cost_pct=round(100 * total, 3),
                         keep=bool(total <= COST_LIMIT)))
    return pd.DataFrame(rows).sort_values("yearly_cost_pct", ascending=False)


class Only(E.Strategy):
    """Restrict a strategy's intents to a set of symbols (cost-filtered universe)."""

    def __init__(self, inner, keep):
        self.inner, self.keep = inner, set(keep)
        self.name = inner.name

    def prepare(self, m):
        self.inner.prepare(m)

    def on_bar(self, v):
        return {s: it for s, it in (self.inner.on_bar(v) or {}).items()
                if s in self.keep or s in v.positions}


def run_leg(key, mkt, start, end, keep, f=1.0, lag=False):
    mk, rc = legs()[key]
    s = Only(mk(B.BASE * f), keep)
    if lag:
        s = R.Lag(s)
    return E.run_backtest(s, mkt, start=start, end=end, risk=B.scale_risk(rc, f))


def brief(res):
    m = M.summarize(res)
    return {k: m.get(k) for k in ("total_pnl", "sharpe", "ann_vol", "max_dd_pct_of_100k",
                                  "max_dd_intraday_usd", "trail5_events_intraday", "trades",
                                  "win_rate", "worst_day_usd", "cost_drag_per_year")}


def phase_is():
    OUT.mkdir(parents=True, exist_ok=True)
    mkt = E.load_market()
    E.check_no_lookahead(lambda: MR.MeanReversion(), mkt, cut="2015-06-30",
                         start=IS[0], risk=MR.meanrev_risk())
    table = X.cost_table("london_median")
    out = {}
    with X.use_costs(table):
        filt = {}
        for key in legs():
            full = run_leg(key, mkt, *IS, keep=set(mkt.symbols))
            ct = yearly_cost_by_symbol(full, E.COSTS, YEARS_IS)
            filt[key] = ct
            keep = set(ct.loc[ct.keep, "symbol"])
            res = run_leg(key, mkt, *IS, keep=keep)
            lag = run_leg(key, mkt, *IS, keep=keep, lag=True)
            out[key] = dict(keep=sorted(keep), dropped=sorted(set(ct.symbol) - keep),
                            metrics=brief(res), lag1=brief(lag),
                            daily=res.daily["pnl"])
            print(f"\n== {key} cost filter (2008-2019) ==\n{ct.to_string(index=False)}")
    corr = float(out["meanrev"]["daily"].corr(out["tsmom"]["daily"]))
    mr = out["meanrev"]["metrics"]
    bar = {"net_pnl_positive": mr["total_pnl"] > 0, "sharpe_ge_0.30": mr["sharpe"] >= 0.30,
           "trades_ge_100": mr["trades"] >= 100, "corr_with_tsmom_lt_0.30": corr < 0.30}
    vols = {k: float(v["daily"].std()) for k, v in out.items()}
    inv = {k: 1 / v for k, v in vols.items()}
    weights = {k: inv[k] / sum(inv.values()) for k in inv}
    rep = {"in_sample": IS, "corr_meanrev_tsmom": round(corr, 3), "pass_bar": bar,
           "passes": all(bar.values()), "risk_parity_weights": weights,
           "legs": {k: {kk: vv for kk, vv in v.items() if kk != "daily"} for k, v in out.items()},
           "cost_filter": {k: v.to_dict("records") for k, v in filt.items()}}
    (OUT / "in_sample.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("corr_meanrev_tsmom", "pass_bar", "passes",
                                           "risk_parity_weights")}, indent=1))
    for k, v in rep["legs"].items():
        print(k, json.dumps(v, default=str))


def run_combo(mkt, start, end, rep):
    parts = []
    for key, w in rep["risk_parity_weights"].items():
        parts.append((key, run_leg(key, mkt, start, end, keep=set(rep["legs"][key]["keep"]), f=w)))
    return B.merge_results(parts, name="trend_plus_reversion"), dict(parts)


def phase_holdout():
    rep = json.loads((OUT / "in_sample.json").read_text())
    if not rep["passes"]:
        sys.exit("The reversion leg failed its pre-registered in-sample bar: no holdout run.")
    table = X.cost_table("london_median")
    res = {}
    with X.use_costs(table):
        mkt = E.load_market()
        combo, parts = run_combo(mkt, *HOLD, rep)
        res["yahoo_2020_2026"] = {"combined": brief(combo),
                                  **{k: brief(v) for k, v in parts.items()}}
        cmk = X.load_ctrader_market(X.SNAPSHOT, *CT)
        combo_ct, parts_ct = run_combo(cmk, *CT, rep)
        res["ctrader_2024_2026"] = {"combined": brief(combo_ct),
                                    **{k: brief(v) for k, v in parts_ct.items()}}
        paths = E.export_velox(combo_ct, OUT / "combined_ctrader")
    (OUT / "holdout.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    print({k: str(v) for k, v in paths.items()})


if __name__ == "__main__":
    {"is": phase_is, "holdout": phase_holdout}[sys.argv[1] if len(sys.argv) > 1 else "is"]()
