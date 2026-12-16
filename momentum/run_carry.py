"""Pre-registered test of FX carry and the trend + carry combination.

Rules and pass bars: out/preregistration_carry.md (committed before this ran).
  python momentum/run_carry.py is        # in-sample 2008-2019 + pass bar
  python momentum/run_carry.py holdout   # ONE look: 2020-2026 and the cTrader feed
Results go to out/carry/.
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ctrader as X  # noqa: E402
import engine as E  # noqa: E402
import robustness as R  # noqa: E402
import run_meanrev as RM  # noqa: E402
import strat_blend as B  # noqa: E402
import strat_carry as SC  # noqa: E402

OUT = HERE / "out" / "carry"
IS, HOLD, CT = RM.IS, RM.HOLD, RM.CT
TSMOM_KEEP = ["AUDJPY", "AUDUSD", "EURJPY", "EURUSD", "GBPJPY", "GBPUSD", "GER40", "JPN225",
              "SPX500", "USDCAD", "USDJPY"]   # the earlier, pre-registered cost filter


@contextmanager
def broker_costs(history: bool = True):
    """Broker cost sheet; with ``history`` FX swaps follow the rate history."""
    table = X.cost_table("london_median")
    if history:
        for pair, ts in SC.historical_fx_financing(table, SC.load_rates()).items():
            table[pair] = {**table[pair], "financing_ts": ts}
    with X.use_costs(table):
        try:
            yield
        finally:
            for pair in SC.PAIRS:
                E.COSTS[pair].pop("financing_ts", None)


def legs():
    mk_ts, rc_ts = B.candidates()["tsmom"]
    return {"tsmom": (lambda r=B.BASE: mk_ts(r), rc_ts, TSMOM_KEEP),
            "carry": (lambda r=B.BASE: SC.Carry(risk_pct=r), SC.carry_risk(), list(SC.PAIRS))}


def run_leg(key, mkt, start, end, f=1.0, lag=False):
    mk, rc, keep = legs()[key]
    s = RM.Only(mk(B.BASE * f), keep)
    if lag:
        s = R.Lag(s)
    return E.run_backtest(s, mkt, start=start, end=end, risk=B.scale_risk(rc, f))


def phase_is():
    OUT.mkdir(parents=True, exist_ok=True)
    mkt = E.load_market()
    E.check_no_lookahead(lambda: SC.Carry(), mkt, cut="2015-06-30", start=IS[0],
                         risk=SC.carry_risk())
    out, daily = {}, {}
    with broker_costs(history=True):
        for key in legs():
            res = run_leg(key, mkt, *IS)
            daily[key] = res.daily["pnl"]
            out[key] = {"metrics": RM.brief(res), "lag1": RM.brief(run_leg(key, mkt, *IS, lag=True))}
    with broker_costs(history=False):
        out["carry"]["todays_swaps"] = RM.brief(run_leg("carry", mkt, *IS))
    corr = float(daily["carry"].corr(daily["tsmom"]))
    c = out["carry"]["metrics"]
    bar = {"net_pnl_positive": c["total_pnl"] > 0, "sharpe_ge_0.30": c["sharpe"] >= 0.30,
           "trades_ge_30": c["trades"] >= 30, "corr_with_tsmom_lt_0.30": corr < 0.30}
    inv = {k: 1 / float(v.std()) for k, v in daily.items()}
    w = {k: inv[k] / sum(inv.values()) for k in inv}
    rep = {"in_sample": IS, "corr_carry_tsmom": round(corr, 3), "pass_bar": bar,
           "passes": all(bar.values()), "risk_parity_weights": w, "legs": out}
    (OUT / "in_sample.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


def run_combo(mkt, start, end, w):
    parts = [(k, run_leg(k, mkt, start, end, f=wk)) for k, wk in w.items()]
    return B.merge_results(parts, name="trend_plus_carry"), dict(parts)


def phase_holdout():
    rep = json.loads((OUT / "in_sample.json").read_text())
    if not rep["passes"]:
        sys.exit("Carry failed its pre-registered in-sample bar: no holdout run.")
    w = rep["risk_parity_weights"]
    res = {}
    with broker_costs(history=True):
        mkt = E.load_market()
        combo, parts = run_combo(mkt, *HOLD, w)
        res["yahoo_2020_2026"] = {"combined": RM.brief(combo), **{k: RM.brief(v) for k, v in parts.items()}}
        cmk = X.load_ctrader_market(X.SNAPSHOT, *CT)
        combo_ct, parts_ct = run_combo(cmk, *CT, w)
        res["ctrader_2024_2026"] = {"combined": RM.brief(combo_ct),
                                    **{k: RM.brief(v) for k, v in parts_ct.items()}}
        paths = E.export_velox(combo_ct, OUT / "combined_ctrader")
    res["velox_files"] = {k: str(v) for k, v in paths.items()}
    (OUT / "holdout.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    {"is": phase_is, "holdout": phase_holdout}[sys.argv[1] if len(sys.argv) > 1 else "is"]()
