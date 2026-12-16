"""Engine checks. Run:  python -m pytest momentum/test_engine.py -q"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- helpers
def synth_market(symbols, ohlc: dict, usdjpy=100.0, eurusd=1.10, usdcad=1.25, fresh=None):
    """ohlc[sym] = list of (O,H,L,C) rows on consecutive weekdays from 2020-01-06."""
    n = len(next(iter(ohlc.values())))
    dates = pd.bdate_range("2020-01-06", periods=n)
    arr = {k: np.array([[ohlc[s][i][k] for s in symbols] for i in range(n)], float)
           for k in range(4)}
    usd_of = {"USD": 1.0, "JPY": 1 / usdjpy, "EUR": eurusd, "CAD": 1 / usdcad}
    usd = np.tile([usd_of[E.COSTS[s]["quote"]] for s in symbols], (n, 1)).astype(float)
    fr = np.ones((n, len(symbols)), bool) if fresh is None else np.asarray(fresh, bool)
    return E.Market(dates, list(symbols), arr[0], arr[1], arr[2], arr[3], fr, usd)


class Scripted(E.Strategy):
    """Emits pre-set intents: {t: {sym: Intent}}."""
    name = "scripted"

    def __init__(self, script):
        self.script = script

    def on_bar(self, v):
        return self.script.get(v.t, {})


def flat_bar(p, rng=0.5):
    return (p, p + rng, p - rng, p)


@pytest.fixture(scope="module")
def market():
    return E.load_market().slice("2009-01-01", "2012-12-31")


# ---------------------------------------------------------------- tests
def test_fill_at_next_open_not_signal_close():
    rows = [flat_bar(100), (100, 101, 99, 100), (103, 104, 102, 103.5), flat_bar(103.5)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=90.0)}}), m)
    rt = r.roundtrips.iloc[0]
    assert rt.entry_date == m.dates[2] and rt.entry_price == 103.0   # t+1 open, not 100 close


def test_stop_gap_fill_at_open():
    rows = [flat_bar(100), flat_bar(100), (100, 101, 99, 100), (90, 91, 88, 89), flat_bar(89)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=95.0, units=1.0)}}), m)
    rt = r.roundtrips.iloc[0]
    assert rt.exit_kind == "stop_gap" and rt.exit_price == 90.0
    sp, sl = E.COSTS["SPX500"]["spread"], E.COSTS["SPX500"]["stop_slip"]
    fin = E.COSTS["SPX500"]["financing"] / 365 * 100.0          # 1 day on entry day
    expected = (90 - 100) - sp / 2 - (sp / 2 + sl) - fin
    assert rt.pnl == pytest.approx(expected, abs=1e-9)


def test_stop_intraday_fill_at_stop():
    rows = [flat_bar(100), flat_bar(100), (100, 101, 99, 100), (98, 99, 94, 97), flat_bar(97)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=95.0, units=1.0)}}), m)
    rt = r.roundtrips.iloc[0]
    assert rt.exit_kind == "stop" and rt.exit_price == 95.0
    # short side: stop above, high touches it
    rows = [flat_bar(100), flat_bar(100), (100, 101, 99, 100), (101, 106, 100, 102), flat_bar(102)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(-1, stop=105.0, units=1.0)}}), m)
    assert r.roundtrips.iloc[0].exit_price == 105.0


def test_entry_skipped_if_open_gaps_through_stop():
    rows = [flat_bar(100), flat_bar(100), (94, 95, 93, 94), flat_bar(94)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=95.0, units=1.0)}}), m)
    assert r.roundtrips.empty
    assert "skip_gapped_through_stop" in set(r.events.event)


def test_usd_conversion_jpy_cross():
    usdjpy = 150.0
    rows = [flat_bar(160, 0.2), flat_bar(160, 0.2), (160, 160.5, 159.8, 161.0), flat_bar(161, 0.2)]
    m = synth_market(["EURJPY"], {"EURJPY": rows}, usdjpy=usdjpy)
    units = 10_000.0
    r = E.run_backtest(Scripted({1: {"EURJPY": E.Intent(+1, stop=150.0, units=units)},
                                 2: {"EURJPY": E.Intent(0)}}), m)
    seg = r.segments
    day2 = seg[seg.date == m.dates[2]].iloc[0]
    c = E.COSTS["EURJPY"]
    entry_cost = c["spread"] / 2 * units / usdjpy + c["commission"] * units * 160 / usdjpy
    fin = c["financing"] / 365 * units * 161 / usdjpy
    assert day2.gross == pytest.approx(units * 1.0 / usdjpy)           # 1 JPY move -> USD
    assert day2.pnl == pytest.approx(units / usdjpy - entry_cost - fin)
    assert day2.notional == pytest.approx(units * 160 / usdjpy)
    # GER40 is EUR-quoted
    rows = [flat_bar(15000, 10), flat_bar(15000, 10), (15000, 15100, 14990, 15100), flat_bar(15100, 10)]
    m = synth_market(["GER40"], {"GER40": rows}, eurusd=1.2)
    r = E.run_backtest(Scripted({1: {"GER40": E.Intent(+1, stop=14900, units=1.0)}}), m)
    assert r.segments.iloc[0].gross == pytest.approx(100 * 1.2)


def test_costs_charged_on_both_sides():
    rows = [flat_bar(1.1, 0.001)] * 2 + [(1.1, 1.101, 1.099, 1.1)] * 2 + [flat_bar(1.1, 0.001)]
    m = synth_market(["EURUSD"], {"EURUSD": rows})
    units = 100_000.0
    r = E.run_backtest(Scripted({1: {"EURUSD": E.Intent(+1, stop=1.095, units=units)},
                                 2: {"EURUSD": E.Intent(0)}}), m)
    c = E.COSTS["EURUSD"]
    one_side = c["spread"] / 2 * units + c["commission"] * units * 1.1
    fin = c["financing"] / 365 * units * 1.1          # held over one close
    rt = r.roundtrips.iloc[0]
    assert rt.exit_kind == "signal"
    assert rt.pnl == pytest.approx(-(2 * one_side + fin))
    assert rt.costs == pytest.approx(2 * one_side + fin)
    assert one_side == pytest.approx(2.5 + 3.3)       # 0.5 pip half-spread... + $3/100k


def test_risk_sizing_and_caps():
    rows = [flat_bar(100)] * 2 + [(100, 101, 99, 100)] * 3
    m = synth_market(["SPX500", "NAS100"], {"SPX500": rows, "NAS100": rows})
    risk = E.RiskConfig(risk_per_trade=0.005, max_trade_risk=0.01, cluster_caps={"equities": 0.0075})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=90.0, priority=1),
                                     "NAS100": E.Intent(+1, stop=90.0)}}), m, risk=risk)
    rt = r.roundtrips.set_index("symbol")
    assert rt.loc["SPX500", "risk"] == pytest.approx(500.0)           # 0.5% of 100k
    assert rt.loc["NAS100", "risk"] == pytest.approx(250.0)           # clipped by cluster cap
    # leverage cap: indices 10:1 -> <= $1m notional on $100k
    risk = E.RiskConfig(risk_per_trade=0.01, max_trade_risk=0.01, max_open_risk=1.0,
                        cluster_caps={})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=99.9)}}), m, risk=risk)
    assert r.roundtrips.iloc[0].notional <= 10 * 100_000 + 1e-6


def test_stale_bar_no_fill_and_no_stop():
    rows = [flat_bar(100), flat_bar(100), (100, 101, 80, 100), (100, 101, 99, 100), flat_bar(100)]
    fresh = [[1], [1], [0], [1], [1]]
    m = synth_market(["SPX500"], {"SPX500": rows}, fresh=fresh)
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=95.0, units=1.0)}}), m)
    rt = r.roundtrips.iloc[0]
    assert rt.entry_date == m.dates[3]              # waited for the next fresh bar
    assert rt.exit_kind == "open_at_end"            # stale bar's low (80) never triggered


def test_wti_no_entry_below_10():
    rows = [flat_bar(8, 0.1)] * 4
    m = synth_market(["WTI"], {"WTI": rows})
    r = E.run_backtest(Scripted({1: {"WTI": E.Intent(+1, stop=7.0, units=1.0)}}), m)
    assert r.roundtrips.empty and "skip_wti_low_price" in set(r.events.event)


def test_no_lookahead_reference(market):
    assert E.check_no_lookahead(lambda: E.BreakoutReference(), market, "2011-06-30",
                                start="2010-01-01")


def test_lookahead_checker_catches_cheater(market):
    class Cheater(E.Strategy):
        def prepare(self, m):
            self.fwd = np.vstack([m.close[1:], m.close[-1:]])   # tomorrow's close!

        def on_bar(self, v):
            j = 0
            side = 1 if self.fwd[v.t, j] > v.close[v.t, j] else -1
            return {v.symbols[j]: E.Intent(side, stop_dist=0.01)}
    with pytest.raises(AssertionError, match="lookahead"):
        E.check_no_lookahead(lambda: Cheater(), market, "2011-06-30", start="2010-01-01")
    # also caught when the peek is small (indicator computed with a centred window)
    class Centred(E.Strategy):
        def prepare(self, m):
            self.ma = pd.DataFrame(m.close).rolling(21, center=True).mean().to_numpy()

        def on_bar(self, v):
            j = 0
            if not np.isfinite(self.ma[v.t, j]):
                return {}
            side = 1 if v.close[v.t, j] > self.ma[v.t, j] else -1
            return {v.symbols[j]: E.Intent(side, stop_dist=0.01)}
    with pytest.raises(AssertionError, match="lookahead"):
        E.check_no_lookahead(lambda: Centred(), market, "2011-06-30", start="2010-01-01")


def test_past_decisions_unchanged_when_future_shifted(market):
    """Explicit form of the no-lookahead property on the trade log."""
    cut = pd.Timestamp("2011-12-30")
    r1 = E.run_backtest(E.BreakoutReference(), market, start="2010-01-01")
    m2 = market.slice()
    k = int(np.searchsorted(m2.dates.values, np.datetime64(cut), side="right"))
    for f in ("open", "high", "low", "close"):
        a = getattr(m2, f).copy(); a[k:] *= 1.3; setattr(m2, f, a)
    r2 = E.run_backtest(E.BreakoutReference(), m2, start="2010-01-01")
    s1 = r1.segments[r1.segments.date <= cut].reset_index(drop=True)
    s2 = r2.segments[r2.segments.date <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(s1, s2)


@pytest.fixture(scope="module")
def tiny_export(tmp_path_factory, market):
    r = E.run_backtest(E.BreakoutReference(), market, start="2011-01-01", end="2011-12-31")
    paths = E.export_velox(r, tmp_path_factory.mktemp("vx") / "tiny")
    return r, paths


def test_cash_rows_fill_flat_days(tiny_export):
    r, paths = tiny_export
    mtm = pd.read_csv(paths["mtm"])
    days = pd.to_datetime(mtm["close_time"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    assert set(days) == set(r.daily.index)                       # every trading day present
    cash = mtm[mtm.symbol == "CASH"]
    assert (cash.pnl == 0).all() and (cash.units == 1).all() and (cash.notional == 1).all()
    assert len(set(days[mtm.symbol == "CASH"]) & set(days[mtm.symbol != "CASH"])) == 0
    assert mtm.pnl.sum() == pytest.approx(r.daily.pnl.sum(), abs=1.0)
    assert (mtm.mae >= 0).all() and (mtm.units > 0).all() and (mtm.notional > 0).all()
    assert mtm.close_time.is_monotonic_increasing
    port = pd.read_csv(paths["portfolio"])
    assert len(port) == len(r.daily) and port.pnl.sum() == pytest.approx(r.daily.pnl.sum(), abs=1.0)


def _velox_cmd():
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not on PATH")
    env = dict(os.environ)
    env.setdefault("UV_PROJECT_ENVIRONMENT", str(Path(os.environ.get("LOCALAPPDATA", "")) / "velox-venv"))
    return uv, env


@pytest.mark.parametrize("which", ["mtm", "portfolio", "roundtrips"])
def test_velox_parses_export(tiny_export, which, tmp_path):
    _, paths = tiny_export
    uv, env = _velox_cmd()
    cmd = [uv, "run", "velox", "simulate", str(paths[which]), "--preset", "samuel-instant-100k",
           "--fee", "0", "--monthly-fee", "190", "--funded-days", "126", "--start-balance",
           "99953.90", "--paths", "200", "--k-min", "1", "--k-max", "1", "--k-step", "1",
           "--leverage", str(paths["leverage"]), "--json", str(tmp_path / "o.json")]
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert (tmp_path / "o.json").exists()


# ---------------------------------------------------------------- review fixes
def test_open_risk_enforced_daily_by_trimming():
    # entry at 100 with stop 90 at 0.25% -> 25 units; price runs to 120 with the stop left
    # at 90 -> risk-to-stop 750 > equities cap 250 -> trimmed to ~1/3 at the next open.
    rows = [flat_bar(100), flat_bar(100), flat_bar(100), flat_bar(120, 0.1), flat_bar(120, 0.1),
            flat_bar(120, 0.1)]
    m = synth_market(["SPX500"], {"SPX500": rows})
    rc = E.RiskConfig(risk_per_trade=0.0025, max_trade_risk=0.0025, max_open_risk=0.015,
                      cluster_caps={"equities": 0.0025})
    r = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=90.0)}}), m, risk=rc)
    assert (r.events.event == "trim_open_risk").sum() == 1
    units_after = r.events.loc[r.events.event == "trim_open_risk", "value"].iloc[0]
    assert units_after == pytest.approx(25 * 250 / 750, rel=1e-6)
    assert r.daily.open_risk.iloc[-1] <= 250 * 1.0001
    rc_off = E.RiskConfig(**{**rc.__dict__, "enforce_open_risk": False})
    r2 = E.run_backtest(Scripted({1: {"SPX500": E.Intent(+1, stop=90.0)}}), m, risk=rc_off)
    assert (r2.events.event == "trim_open_risk").sum() == 0 if len(r2.events) else True
    assert r2.daily.open_risk.iloc[-1] == pytest.approx(750, rel=1e-6)


def test_cleaning_drops_nonpositive_wti_and_fx_holidays():
    idx = pd.to_datetime(["2020-04-16", "2020-04-17", "2020-04-20", "2020-04-21", "2020-04-22"])
    wti = pd.DataFrame({"Open": [20, 20, 17.7, -14, 13], "High": [21, 20, 17.9, 13.9, 16],
                        "Low": [19, 17, -40, -16, 10], "Close": [19.9, 18.3, -37.6, 10, 13.8]}, index=idx)
    log = []
    out = E._clean_symbol("WTI", wti.astype(float), log)
    assert list(out.index) == [idx[0], idx[1], idx[4]]
    idx2 = pd.to_datetime(["2020-12-31", "2021-01-01", "2021-01-04"])
    fx = pd.DataFrame({"Open": [79.3, 73.3, 79.0], "High": [79.5, 81.4, 79.4], "Low": [79.0, 73.3, 78.8],
                       "Close": [79.3, 78.4, 79.1]}, index=idx2)
    out2 = E._clean_symbol("AUDJPY", fx.astype(float), [])
    assert pd.Timestamp("2021-01-01") not in out2.index


def test_confirmed_intervention_wick_is_kept():
    m = E.load_market(["USDJPY", "EURJPY", "GBPJPY", "AUDJPY"], end="2024-05-31")
    j = m.col("USDJPY")
    t = m.dates.get_loc(pd.Timestamp("2024-04-29"))
    assert m.low[t, j] < 155.0          # raw MoF/BoJ intervention low (~154.55) not clipped


def test_financing_history_overrides_fixed_rate_by_date():
    """COSTS[sym]["financing_ts"] charges the rate in force on each day; before its first
    row the fixed rate applies."""
    rows = [flat_bar(100)] * 6
    m = synth_market(["SPX500"], {"SPX500": rows})
    saved = dict(E.COSTS["SPX500"])
    try:
        # long: -10%/yr (a credit) from the 3rd day on; short side irrelevant here
        E.COSTS["SPX500"] = {**saved, "financing_ts": pd.DataFrame(
            {"long": [-0.10], "short": [0.10]}, index=[m.dates[2]])}
        r = E.run_backtest(Scripted({0: {"SPX500": E.Intent(+1, stop=50.0, units=1.0)}}), m)
    finally:
        E.COSTS["SPX500"] = saved
    seg = r.segments.groupby("date")["costs"].sum()
    sp = saved["spread"]
    fixed = saved["financing"] / 365 * 100.0
    assert seg.loc[m.dates[1]] == pytest.approx(sp / 2 + fixed, abs=1e-9)   # entry day, old rate
    days = int((m.dates[3] - m.dates[2]).days)
    assert seg.loc[m.dates[3]] == pytest.approx(-0.10 / 365 * days * 100.0, abs=1e-9)
