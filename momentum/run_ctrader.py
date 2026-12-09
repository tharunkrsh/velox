"""Rerun the four frozen candidates on the Samuel & Co cTrader feed (2026-12-08 snapshot)
with the broker's own costs and swaps. Nothing is retuned.

Rows:
* cTrader data x cost scenario (london_median = base, london_p95, fx_rollover_median,
  london_median without swap credits)
* Yahoo data over the same window, old cost model and cTrader costs, to separate the
  effect of the price feed from the effect of costs.

Writes out/ctrader/<key>_<scenario>_* exports, out/ctrader/results.md and results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ctrader as X  # noqa: E402
import engine as E  # noqa: E402
import metrics as M  # noqa: E402
import strat_blend as B  # noqa: E402

START, END = "2024-03-15", "2026-12-07"   # ~65 trading days of warm-up after 2023-12-11
OUT = HERE / "out" / "ctrader"
KEYS = ["breakout", "tsmom", "trend_regime", "blend"]


def run(key, mkt):
    if key == "blend":
        return B.run_blend(mkt, START, END)[0]
    return B.run_single(key, mkt, START, END)


def row(label, key, res):
    s = M.summarize(res)
    ls = res.daily if hasattr(res, "daily") else None
    return {"label": label, "key": key, "pnl": s.get("total_pnl"), "sharpe": s["sharpe"],
            "ann": s["ann_return_simple"], "maxdd": s["max_dd_pct_of_100k"],
            "trail5": s["trail5_events_intraday"], "posm": s["pct_positive_months"],
            "trades_yr": s.get("trades_per_year"), "cost_drag": s.get("cost_drag_per_year"), "worst_month": s.get("worst_month_return"), "intraday_dd": s.get("max_dd_intraday_usd"),
            "summary": s}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ct = X.load_ctrader_market(end=END)
    yh = E.load_market(end=END)
    rows = []
    scenarios = [("london_median", True), ("london_p95", True), ("fx_rollover_median", True),
                 ("london_median", False)]
    for sc, credits in scenarios:
        label = f"ctrader/{sc}" + ("" if credits else "/no_swap_credits")
        with X.use_costs(X.cost_table(sc, swap_credits=credits)):
            for key in KEYS:
                res = run(key, ct)
                rows.append(row(label, key, res))
                if sc == "london_median" and credits:
                    E.export_velox(res, OUT / f"{key}_ctrader")
                    (OUT / f"{key}_ctrader_summary.txt").write_text(
                        M.format_summary(rows[-1]["summary"]))
                print(label, key, f"pnl={rows[-1]['pnl']} sharpe={rows[-1]['sharpe']:.2f} "
                      f"dd={rows[-1]['maxdd']:.2%}", flush=True)
    for label, table in (("yahoo/old_costs", None), ("yahoo/ctrader_costs", X.cost_table())):
        for key in KEYS:
            if table is None:
                res = run(key, yh)
            else:
                with X.use_costs(table):
                    res = run(key, yh)
            rows.append(row(label, key, res))
            print(label, key, f"pnl={rows[-1]['pnl']} sharpe={rows[-1]['sharpe']:.2f}", flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
