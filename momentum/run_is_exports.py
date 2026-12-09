"""Regenerate the in-sample (2008-2019) summaries/exports of every candidate with the
current engine (after the review fixes), from data loaded with end=2019-12-31 only.
Also reports the in-sample effect of the daily open-risk enforcement (on vs off)."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import metrics as M  # noqa: E402
import strat_blend as B  # noqa: E402

OUT = HERE / "out"
mkt = E.load_market(end="2019-12-31")
allm = {}
for key in ["breakout", "tsmom", "trend_regime"]:
    mk, rc = B.candidates()[key]
    res = E.run_backtest(mk(B.BASE), mkt, start="2008-01-01", end="2019-12-31", risk=rc)
    s = M.summarize(res)
    allm[key] = s
    (OUT / f"{key}_is_summary.txt").write_text(M.format_summary(s))
    E.export_velox(res, OUT / f"{key}_is")
    off = M.summarize(E.run_backtest(mk(B.BASE), mkt, start="2008-01-01", end="2019-12-31",
                                     risk=dataclasses.replace(rc, enforce_open_risk=False)))
    allm[key + "_enforce_off"] = off
    print(key, f"on: pnl={s['total_pnl']:.0f} sh={s['sharpe']:.3f} dd={s['max_dd_pct_of_100k']:.2%} b252={s['breach_rate_252d']:.3f} b504={s['breach_rate_504d']:.3f}",
          f"| off: pnl={off['total_pnl']:.0f} sh={off['sharpe']:.3f} dd={off['max_dd_pct_of_100k']:.2%}", flush=True)
res, _ = B.run_blend(mkt, "2008-01-01", "2019-12-31")
allm["blend"] = M.summarize(res)
(OUT / "is_metrics.json").write_text(json.dumps(allm, indent=1, default=str))
