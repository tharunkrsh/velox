"""Step 2: in-sample (2008-2019) selection of the PRIMARY candidate. Loads ONLY data up to
2019-12-31. Score = Sharpe - 0.5 * (5% trailing-DD breaches per year, intraday, base risk).
Writes momentum/out/selection.md before any holdout run exists."""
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

IS_START, IS_END = "2008-01-01", "2019-12-31"
OUT = HERE / "out"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    mkt = E.load_market(end=IS_END)
    assert mkt.dates.max() <= pd.Timestamp(IS_END)
    # lookahead check for the blend's sleeves at blend sizing
    for key, (mk, rc) in B.candidates().items():
        f = 1 / 3
        E.check_no_lookahead(lambda: mk(B.BASE * f), mkt, "2014-06-30", start="2010-01-01",
                             risk=B.scale_risk(rc, f))
        print(f"lookahead check passed: blend sleeve {key}", flush=True)
    rows, sums = [], {}
    for key in ["breakout", "tsmom", "trend_regime", "blend"]:
        if key == "blend":
            res, _ = B.run_blend(mkt, IS_START, IS_END)
            (OUT / "blend_is_summary.txt").write_text(M.format_summary(M.summarize(res)))
            E.export_velox(res, OUT / "blend_is")
        else:
            res = B.run_single(key, mkt, IS_START, IS_END)
        s = M.summarize(res)
        sums[key] = s
        bpy = s["trail5_events_intraday"] / s["years"]
        rows.append(dict(candidate=key, sharpe=round(s["sharpe"], 3),
                         ann_ret=f"{s['ann_return_simple']:.2%}", ann_vol=f"{s['ann_vol']:.2%}",
                         maxdd_close=f"{s['max_dd_pct_of_100k']:.2%}",
                         maxdd_intraday=f"{s['max_dd_intraday_usd']/1e5:.2%}",
                         trail5_breaches=s["trail5_events_intraday"], breaches_per_yr=round(bpy, 3),
                         pos_months=f"{s['pct_positive_months']:.1%}",
                         worst_month=f"{s['worst_month_return']:.2%}",
                         breach126=f"{s['breach_rate_126d']:.1%}",
                         score=round(s["sharpe"] - 0.5 * bpy, 4)))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    best = df.sort_values("score", ascending=False).iloc[0]["candidate"]
    md = ["# In-sample selection (2008-01-01 .. 2019-12-31), decided BEFORE any holdout run", "",
          "Rule (fixed in advance): score = Sharpe - 0.5 x (5% trailing-drawdown breaches per year,"
          " intraday equity, base risk 0.25%/trade). Highest score = PRIMARY.", "",
          "Data loaded with load_market(end='2019-12-31'). Blend = the three frozen variants as"
          " sleeves, each at 1/3 of base risk with every limit scaled by 1/3 (aggregate caps"
          " unchanged).", "",
          md_table(df), "",
          f"**PRIMARY: {best}**", ""]
    (OUT / "selection.md").write_text("\n".join(md))
    (OUT / "selection_is.json").write_text(json.dumps({"primary": best, "rows": rows}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
