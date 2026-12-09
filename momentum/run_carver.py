"""Test the Carver-style trend system: lookahead check, then
  1. in-sample 2008-2019 (Yahoo data, original cost model),
  2. holdout 2020-2026 (Yahoo data; original costs, and the broker's real costs),
  3. cTrader feed 2024-03 to 2026-12 with the broker's costs (London median and p95),
with the frozen 60/30 breakout alongside for comparison. Exports go to out/carver/.
Run: python momentum/run_carver.py"""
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
import strat_carver as SC  # noqa: E402

OUT = HERE / "out" / "carver"
WINDOWS = {"is": ("2008-01-01", "2019-12-31"), "oos": ("2020-01-01", "2026-12-04"),
           "ct": ("2024-03-15", "2026-12-07")}
COLS = ["total_pnl", "sharpe", "ann_return_simple", "ann_vol", "max_dd_pct_of_100k",
        "max_dd_intraday_usd", "trail5_events_intraday", "pct_positive_months",
        "worst_month_return", "trades_per_year", "cost_drag_per_year", "max_margin_pct"]


def run(key, mkt, win):
    s, e = WINDOWS[win]
    if key == "carver":
        return E.run_backtest(SC.CarverTrend(), mkt, start=s, end=e, risk=SC.carver_risk())
    return B.run_single(key, mkt, s, e)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yh = E.load_market(end=WINDOWS["oos"][1])
    ct = X.load_ctrader_market(end=WINDOWS["ct"][1])
    E.check_no_lookahead(lambda: SC.CarverTrend(), yh.slice(None, "2016-12-31"), "2014-06-30",
                         start="2010-01-01", risk=SC.carver_risk())
    print("lookahead check passed", flush=True)
    rows = {}
    plan = [("is/yahoo/model_costs", yh, "is", None),
            ("oos/yahoo/model_costs", yh, "oos", None),
            ("oos/yahoo/broker_costs", yh, "oos", "london_median"),
            ("ct/ctrader/broker_costs", ct, "ct", "london_median"),
            ("ct/ctrader/broker_costs_p95", ct, "ct", "london_p95")]
    for label, mkt, win, sc in plan:
        for key in ("carver", "breakout"):
            if sc is None:
                res = run(key, mkt, win)
            else:
                with X.use_costs(X.cost_table(sc)):
                    res = run(key, mkt, win)
            s = M.summarize(res)
            rows[f"{label}/{key}"] = {c: s.get(c) for c in COLS} | {
                "pnl_by_year": s.get("pnl_by_year"), "pnl_by_cluster": s.get("pnl_by_cluster")}
            if key == "carver" and label in ("oos/yahoo/broker_costs", "ct/ctrader/broker_costs"):
                E.export_velox(res, OUT / f"carver_{win}")
            print(f"{label:30s} {key:8s} pnl={s['total_pnl']:>9,.0f} sharpe={s['sharpe']:.2f} "
                  f"vol={s['ann_vol']:.1%} dd={s['max_dd_pct_of_100k']:.1%} "
                  f"trail5={s['trail5_events_intraday']} posm={s['pct_positive_months']:.0%} "
                  f"trades/yr={s['trades_per_year']:.0f} costs/yr={s['cost_drag_per_year']}",
                  flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
