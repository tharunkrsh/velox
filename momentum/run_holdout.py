"""Step 3: holdout 2020-01-01 .. 2026-12-04 for all 4 frozen candidates (run AFTER
out/selection.md was written). Also the PRIMARY's full 2008-2026 run (includes in-sample).
Exports to out/<key>_oos_* and out/<primary>_full_2008_2026_*; metrics to out/holdout_metrics.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import metrics as M  # noqa: E402
import strat_blend as B  # noqa: E402

OOS_START, OOS_END = "2020-01-01", "2026-12-04"
OUT = HERE / "out"


def run(key, mkt, start, end):
    if key == "blend":
        return B.run_blend(mkt, start, end)[0]
    return B.run_single(key, mkt, start, end)


def main():
    sel = json.loads((OUT / "selection_is.json").read_text())
    primary = sel["primary"]
    assert (OUT / "selection.md").exists()
    mkt = E.load_market(end=OOS_END)
    allm = {}
    for key in ["breakout", "tsmom", "trend_regime", "blend"]:
        res = run(key, mkt, OOS_START, OOS_END)
        s = M.summarize(res)
        allm[key] = s
        (OUT / f"{key}_oos_summary.txt").write_text(M.format_summary(s))
        E.export_velox(res, OUT / f"{key}_oos")
        print(key, f"sharpe={s['sharpe']:.3f} ann={s['ann_return_simple']:.2%} dd={s['max_dd_pct_of_100k']:.2%}"
              f" trail5={s['trail5_events_intraday']} posm={s['pct_positive_months']:.1%}", flush=True)
    res = run(primary, mkt, "2008-01-01", OOS_END)
    s = M.summarize(res)
    allm[f"{primary}_full_2008_2026"] = s
    (OUT / f"{primary}_full_2008_2026_summary.txt").write_text(M.format_summary(s))
    E.export_velox(res, OUT / f"{primary}_full_2008_2026")
    (OUT / "holdout_metrics.json").write_text(json.dumps(allm, indent=1, default=str))


if __name__ == "__main__":
    main()
