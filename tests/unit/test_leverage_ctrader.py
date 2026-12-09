"""Leverage (margin) caps and the cTrader History adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from velox.app.cli import app
from velox.app.intake import InputError, parse_leverage
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.leverage import (
    LeverageLimits,
    classify,
    leverage_caps,
    normalize_symbol,
    peak_concurrent,
)
from velox.domain.sizing import SizingModel
from velox.domain.trades import TradeLog, TradeLogError
from velox.ingest import detect_format, load_trades
from velox.presets import load_preset

FIX = Path(__file__).parent.parent / "fixtures"
CTRADER = FIX / "ctrader_history.csv"
ROHAN = LeverageLimits(classes={"fx": 50, "metals": 50, "indices": 10, "oil": 5, "crypto": 2})


# ─── cTrader adapter ─────────────────────────────────────────────────────────


def test_ctrader_export_reads_net_pnl_units_prices_and_utc_offset():
    log = load_trades(CTRADER, fmt="ctrader")
    assert len(log) == 4  # deposit row dropped
    assert list(log.symbol) == ["EURUSD", "XAUUSD", "US500", "BTCUSD"]
    np.testing.assert_allclose(log.pnl, [193.0, -273.5, 488.8, 470.0])
    np.testing.assert_allclose(log.units, [100_000, 100, 10, 1])
    np.testing.assert_allclose(log.price, [1.085, 2050.10, 5100.0, 65000.0])
    assert not log.units_in_lots
    # (UTC+1) header, day-first dates: 02/03 09:15 local is 2 March 08:15 UTC
    assert log.open_time[0] == pd.Timestamp("2026-03-02 08:15:00.120", tz="UTC")
    assert log.close_time[1] == pd.Timestamp("2026-03-02 23:20", tz="UTC")


def test_ctrader_is_detected_and_needs_no_timezone():
    assert detect_format(CTRADER) == "ctrader"


def _write(tmp_path, text):
    p = tmp_path / "h.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_ctrader_without_offset_needs_a_timezone(tmp_path):
    p = _write(tmp_path, "Symbol,Opening time,Closing time,Net USD\n"
                         "EURUSD,2026-03-02 09:00:00,2026-03-02 10:00:00,12.5\n")
    with pytest.raises(TradeLogError, match="--tz"):
        load_trades(p, fmt="ctrader")
    log = load_trades(p, fmt="ctrader", timezone="Europe/London")
    assert log.open_time[0] == pd.Timestamp("2026-03-02 09:00", tz="UTC")


def test_ctrader_gross_pnl_adds_commission_and_swap(tmp_path):
    p = _write(tmp_path, "Symbol,Opening time (UTC+0),Closing time (UTC+0),Gross EUR,"
                         "Commission,Swap\nEURUSD,2026-03-02 09:00,2026-03-02 10:00,100,-7,-1.5\n")
    np.testing.assert_allclose(load_trades(p, fmt="ctrader").pnl, [91.5])


def test_ctrader_lots_and_k_suffix(tmp_path):
    p = _write(tmp_path, "Symbol,Opening time (UTC+0),Closing time (UTC+0),Quantity,Net USD\n"
                         "EURUSD,2026-03-02 09:00,2026-03-02 10:00,1.50 Lots,10\n"
                         "GBPUSD,2026-03-02 11:00,2026-03-02 12:00,0.2 Lots,-4\n")
    log = load_trades(p, fmt="ctrader")
    assert log.units_in_lots
    np.testing.assert_allclose(log.units, [1.5, 0.2])
    p2 = _write(tmp_path, "Symbol,Opening time (UTC+0),Closing time (UTC+0),Volume,Net USD\n"
                          "EURUSD,2026-03-02 09:00,2026-03-02 10:00,150k,10\n")
    np.testing.assert_allclose(load_trades(p2, fmt="ctrader").units, [150_000])


def test_ctrader_ambiguous_dates_are_rejected_not_guessed(tmp_path):
    p = _write(tmp_path, "Symbol,Opening time (UTC+0),Closing time (UTC+0),Net USD\n"
                         "EURUSD,02/03/2026 09:00,02/03/2026 10:00,10\n")
    with pytest.raises(TradeLogError, match="day/month or month/day"):
        load_trades(p, fmt="ctrader")


def test_ctrader_month_first_dates(tmp_path):
    p = _write(tmp_path, "Symbol,Opening time (UTC+0),Closing time (UTC+0),Net USD\n"
                         "EURUSD,03/13/2026 09:00,03/13/2026 10:00,10\n")
    assert load_trades(p, fmt="ctrader").open_time[0] == pd.Timestamp("2026-03-13 09:00",
                                                                       tz="UTC")


def test_not_a_ctrader_export(tmp_path):
    p = _write(tmp_path, "a,b,c\n1,2,3\n")
    with pytest.raises(TradeLogError, match="cTrader"):
        load_trades(p, fmt="ctrader")


# ─── symbols ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("sym, cls, base, quote", [
    ("EURUSD", "fx", "EUR", "USD"), ("EUR/USD", "fx", "EUR", "USD"),
    ("USDJPY.r", "fx", "USD", "JPY"), ("XAUUSD", "metals", "XAU", "USD"),
    ("BTCUSDT", "crypto", "BTC", "USD"), ("US500.cash", "indices", None, "USD"),
    ("GER40", "indices", None, "EUR"), ("XTIUSD", "oil", None, "USD"),
    ("FOO", None, None, None)])
def test_classify(sym, cls, base, quote):
    i = classify(sym)
    assert (i.asset_class, i.base, i.quote) == (cls, base, quote)


def test_normalize_symbol():
    assert normalize_symbol(" eurusd.r ") == "EURUSD"
    assert normalize_symbol("XAUUSD_ecn") == "XAUUSD"


# ─── margin maths ────────────────────────────────────────────────────────────


def test_peak_concurrent_overlaps_and_same_instant_handover():
    t = lambda *v: np.array(v, dtype=np.int64)  # noqa: E731
    # A [0,10) B [5,20) C [10,12) handed over from A at 10, D zero-length at 30
    peak = peak_concurrent(t(0, 5, 10, 30), t(10, 20, 12, 30), np.array([1.0, 2.0, 4.0, 8.0]))
    np.testing.assert_allclose(peak, [3.0, 6.0, 6.0, 8.0])


def _log(symbols, prices, units, opens, closes, pnl=None, lots=False):
    n = len(symbols)
    return TradeLog.from_frame(pd.DataFrame({
        "open_time": pd.to_datetime(opens, utc=True),
        "close_time": pd.to_datetime(closes, utc=True),
        "symbol": symbols, "price": prices, "units": units,
        "pnl": pnl if pnl is not None else [10.0] * n}), units_in_lots=lots)


def test_caps_from_the_ctrader_fixture():
    log = load_trades(CTRADER, fmt="ctrader")
    caps = leverage_caps(log, ROHAN, 100_000)
    np.testing.assert_allclose(caps.notional, [108_500, 205_010, 51_000, 65_000])
    margin = caps.notional / np.array([50, 50, 10, 2])
    np.testing.assert_allclose(caps.k_cap, 100_000 / margin)   # no overlaps in the fixture
    assert caps.k_max == pytest.approx(100_000 / 32_500)        # BTC at 2:1
    np.testing.assert_allclose(caps.unit_caps, log.units * caps.k_cap)


def test_overlapping_trades_share_the_margin():
    log = _log(["EURUSD", "GBPUSD"], [1.0, 1.0], [1_000_000, 1_000_000],
               ["2026-03-02 09:00", "2026-03-02 10:00"], ["2026-03-02 12:00", "2026-03-02 11:00"])
    caps = leverage_caps(log, ROHAN, 100_000)
    # each needs 20,000 margin; together 40,000 -> x2.5 before either is cut
    np.testing.assert_allclose(caps.k_cap, [2.5, 2.5])


def test_usd_base_pairs_need_no_price_and_crosses_need_a_rate():
    log = _log(["USDJPY", "GER40"], [150.0, 18_000.0], [100_000, 1],
               ["2026-03-02 09:00", "2026-03-03 09:00"], ["2026-03-02 10:00", "2026-03-03 10:00"])
    with pytest.raises(ValueError, match="GER40: priced in EUR; add fx_rates EUR"):
        leverage_caps(log, ROHAN, 100_000)
    limits = ROHAN.model_copy(update={"fx_rates": {"EUR": 1.1}})
    np.testing.assert_allclose(leverage_caps(log, limits, 100_000).notional,
                               [100_000, 19_800])


def test_problems_are_reported_together():
    log = _log(["FOO", "WHEAT", "XNGUSD"], [1.0, 1.0, 1.0], [1, 1, 1],
               ["2026-03-02 09:00"] * 3, ["2026-03-02 10:00"] * 3)
    with pytest.raises(ValueError) as e:
        leverage_caps(log, ROHAN, 100_000)
    msg = str(e.value)
    assert "FOO: unknown instrument" in msg and "WHEAT: unknown" in msg
    assert "XNGUSD: no leverage given for asset class 'commodities'" in msg


def test_lots_need_a_lot_size_except_fx():
    log = _log(["EURUSD", "XAUUSD"], [1.1, 2000.0], [1.0, 1.0],
               ["2026-03-02 09:00", "2026-03-03 09:00"], ["2026-03-02 10:00", "2026-03-03 10:00"],
               lots=True)
    with pytest.raises(ValueError, match="XAUUSD: quantities are in lots"):
        leverage_caps(log, ROHAN, 100_000)
    limits = LeverageLimits.model_validate({**ROHAN.model_dump(),
                                            "symbols": {"xauusd": {"lot_size": 100}}})
    np.testing.assert_allclose(leverage_caps(log, limits, 100_000).notional, [110_000, 200_000])


def test_notional_column_wins_over_price():
    df = pd.DataFrame({"open_time": pd.to_datetime(["2026-03-02 09:00"], utc=True),
                       "close_time": pd.to_datetime(["2026-03-02 10:00"], utc=True),
                       "symbol": ["MYSTERY"], "pnl": [1.0], "notional": [50_000.0]})
    limits = LeverageLimits.model_validate({"classes": {"stocks": 5},
                                            "symbols": {"MYSTERY": {"asset_class": "stocks"}}})
    assert leverage_caps(TradeLog.from_frame(df), limits, 100_000).k_max == pytest.approx(10.0)


def test_sizing_applies_caps_after_rounding():
    s = SizingModel(unit_step=0.01, unit_caps=np.array([0.507, 10.0]))
    np.testing.assert_allclose(s.scale_units(np.array([0.2, 0.2]), 3.0), [0.5, 0.6])
    with pytest.raises(ValueError, match="unit_caps"):
        SizingModel(unit_caps=np.array([1.0])).scale_units(np.array([1.0, 2.0]), 1.0)


def test_inline_and_file_leverage(tmp_path):
    assert parse_leverage("fx=50, indices=10:1").classes == {"fx": 50, "indices": 10}
    f = tmp_path / "lev.yaml"
    f.write_text("classes: {fx: 50}\nfx_rates: {eur: 1.1}\n", encoding="utf-8")
    assert parse_leverage(f).fx_rates == {"EUR": 1.1}
    with pytest.raises(InputError, match="unknown asset class 'bonds'"):
        parse_leverage("bonds=5")
    with pytest.raises(InputError, match="leverage must be above 0"):
        parse_leverage("fx=0")


# ─── through the simulation ──────────────────────────────────────────────────


def _crypto_book():
    """30 days of 1 BTC trades at 60k: 2:1 crypto allows x3.33 on a 100k account."""
    days = pd.date_range("2026-01-05 10:00", periods=30, freq="B", tz="UTC")
    rng = np.random.default_rng(1)
    return _log(["BTCUSD"] * 30, [60_000.0] * 30, [1.0] * 30,
                days, days + pd.Timedelta(hours=2), pnl=list(rng.normal(150, 400, 30)))


def test_run_reports_where_leverage_binds_and_flattens_large_sizes():
    spec = load_preset("samuel-instant-100k")
    log = _crypto_book()
    base = dict(challenge_fee=0, n_paths=400, funded_days=21, k_min=1, k_max=6, k_step=1,
                haircuts=[])
    free = run_simulation(log, spec, SimulationRequest(**base))
    capped = run_simulation(log, spec, SimulationRequest(**base, leverage=ROHAN))
    assert capped.config.leverage_k_max == pytest.approx(100_000 / 30_000, abs=1e-3)
    assert any("Leverage limits bind above x3.33" in w for w in capped.warnings)
    ev = {g.k: g.ev for g in capped.grid}
    assert ev[4.0] == ev[5.0] == ev[6.0]                 # all cut to the same size
    assert {g.k: g.ev for g in free.grid}[1.0] == ev[1.0]  # below the cap: unchanged
    assert not any("Leverage" in w for w in free.warnings)


def test_cli_simulate_with_ctrader_and_leverage(tmp_path):
    out = tmp_path / "r.json"
    r = CliRunner().invoke(app, [
        "simulate", str(CTRADER), "--preset", "samuel-instant-100k", "--format", "ctrader",
        "--fee", "0", "--paths", "200", "--funded-days", "10", "--haircuts", "",
        "--leverage", "fx=50,metals=50,indices=10,crypto=2", "--json", str(out)])
    assert r.exit_code == 0, r.output
    assert '"leverage_k_max": 3.0769' in out.read_text(encoding="utf-8")


def test_cli_rejects_unvalued_symbols_before_running():
    r = CliRunner().invoke(app, [
        "simulate", str(CTRADER), "--preset", "samuel-instant-100k", "--format", "ctrader",
        "--fee", "0", "--paths", "200", "--funded-days", "10", "--leverage", "fx=50"])
    assert r.exit_code == 2
    assert "no leverage given for asset class 'metals'" in r.output
