"""Robustness add-ons requested by the review (no parameter is tuned here).

* Lag: execute a strategy's intents one bar later (signal at close t -> fill at open t+2),
  including stop updates. Reported next to the holdout table as a timing-fragility row.
* in_sample_cluster_correlations: daily-return correlations from 2008-2019 ONLY, to check
  that the cluster map (built from the 2-yr Miro sample inside the holdout) also holds
  on pre-holdout data.

Run: python momentum/robustness.py   (writes out/delay_sensitivity.json, out/is_correlations.md)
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
import strat_blend as B  # noqa: E402

OUT = HERE / "out"


class Lag(E.Strategy):
    """Intents computed at close t are released one bar later (fill at open t+2)."""

    def __init__(self, inner: E.Strategy):
        self.inner, self.prev = inner, {}
        self.name = getattr(inner, "name", "strategy") + "_lag1"

    def prepare(self, m):
        self.prev = {}
        self.inner.prepare(m)

    def on_bar(self, v):
        cur = self.inner.on_bar(v) or {}
        out, self.prev = self.prev, cur
        o = {}
        for s, it in out.items():
            p = v.positions.get(s)
            if p is None and it.side == 0:
                continue
            if p is not None and it.side == p.side and it.stop is None and it.stop_dist is None \
                    and not it.resize:
                continue
            o[s] = it
        return o


def run_lagged(key, mkt, start, end):
    if key == "blend":
        c = B.candidates()
        parts = []
        for k, (mk, rc) in c.items():
            f = 1 / len(c)
            parts.append((k, E.run_backtest(Lag(mk(B.BASE * f)), mkt, start=start, end=end,
                                            risk=B.scale_risk(rc, f))))
        return B.merge_results(parts)
    mk, rc = B.candidates()[key]
    return E.run_backtest(Lag(mk(B.BASE)), mkt, start=start, end=end, risk=rc)


def in_sample_cluster_correlations(end="2019-12-31", start="2008-01-01") -> str:
    m = E.load_market(end=end).slice(start, end)
    C = pd.DataFrame(np.where(m.fresh, m.close, np.nan), index=m.dates, columns=m.symbols)
    r = np.log(C.where(C > 0)).diff()
    # weekly returns avoid the Yahoo FX close-timing offset vs exchange closes
    w = np.log(C.where(C > 0).resample("W-FRI").last()).diff()
    corr = w.corr()
    pairs = [("SPX500", "NAS100"), ("SPX500", "GER40"), ("SPX500", "JPN225"), ("GER40", "JPN225"),
             ("EURUSD", "GBPUSD"), ("EURJPY", "GBPJPY"), ("XAUUSD", "XAGUSD"), ("AUDUSD", "USDCAD"),
             ("AUDJPY", "SPX500"), ("WTI", "SPX500"), ("XAUUSD", "SPX500")]
    ev = np.linalg.eigvalsh(corr.fillna(0).to_numpy())
    ev = ev[ev > 0]
    enb = float(ev.sum() ** 2 / (ev ** 2).sum())
    lines = ["# Cluster check on IN-SAMPLE data only (2008-2019, weekly log returns)", "",
             "| pair | corr 2008-2019 |", "|---|---|"]
    lines += [f"| {a}-{b} | {corr.loc[a, b]:.2f} |" for a, b in pairs]
    lines += ["", f"Effective number of bets (eigenvalue participation ratio): {enb:.1f} of {len(corr)}",
              "", f"(daily-return SPX-NAS corr {r['SPX500'].corr(r['NAS100']):.2f})"]
    return "\n".join(lines)


def main():
    rows = {}
    mk_is = E.load_market(end="2019-12-31")
    mk_oos = E.load_market(end="2026-12-04")
    for key in ["breakout", "tsmom", "trend_regime", "blend"]:
        for lab, mkt, a, b in (("is", mk_is, "2008-01-01", "2019-12-31"),
                               ("oos", mk_oos, "2020-01-01", "2026-12-04")):
            s = M.summarize(run_lagged(key, mkt, a, b))
            rows[f"{key}_{lab}_lag1"] = {k: s[k] for k in ("total_pnl", "sharpe", "ann_return_simple",
                                                         "max_dd_pct_of_100k", "trail5_events_intraday",
                                                         "pct_positive_months")}
            print(key, lab, rows[f"{key}_{lab}_lag1"], flush=True)
    (OUT / "delay_sensitivity.json").write_text(json.dumps(rows, indent=1))
    txt = in_sample_cluster_correlations()
    (OUT / "is_correlations.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
