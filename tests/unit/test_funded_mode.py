"""Funded-account mode end to end: the max-loss floor input, start-state flags, the
monthly fee, the funded outlook (P(breach before payout), time to payout, safe size)
and parity of the new floor options between the two engines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from velox.app import intake
from velox.app.api import create_app
from velox.app.cli import app
from velox.app.intake import InputError
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.daybook import DayBook
from velox.domain.rules.reference import run_funded_path, run_path
from velox.domain.rules.spec import DailyLossLimit, FundedStartState, RulesetSpec
from velox.domain.sizing import IntratradeModel, SizingModel
from velox.ingest import load_trades
from velox.presets import list_presets, load_preset
from velox.result import FundedSizeRisk, Prob
from velox.sim.engine import simulate
from velox.sim.funded import safe_sizes
from velox.sim.resample import stationary_bootstrap

FIX = Path(__file__).parent.parent / "fixtures"
JOURNAL = FIX / "futures_journal.csv"
SMALL = dict(challenge_fee=0, n_paths=300, seed=5, k_min=0.5, k_max=1.5, k_step=0.25,
             haircuts=[0.5], max_eval_days=30, funded_days=40, n_samples=2)
SAMUEL_IDS = {
    "samuel-instant-5k", "samuel-instant-10k", "samuel-instant-25k", "samuel-instant-50k",
    "samuel-instant-100k", "samuel-qualified-25k", "samuel-qualified-50k",
    "samuel-qualified-100k", "samuel-advanced-250k", "samuel-advanced-400k"}


@pytest.fixture(scope="module")
def log():
    return load_trades(JOURNAL, timezone="America/Chicago")


# ─── presets ──────────────────────────────────────────────────────────────────


def test_samuel_presets_bundled_with_provenance():
    by_id = {p.id: p for p in list_presets()}
    assert set(by_id) >= SAMUEL_IDS
    for pid in SAMUEL_IDS:
        spec = by_id[pid]
        assert str(spec.verified_at) == "2026-11-30"
        assert all("samuelandcotrading.com" in u for u in spec.source_urls)
        assert spec.needs_verification  # open questions are flagged, not hidden
        assert spec.calendar.timezone == "America/New_York"
        assert spec.funded is not None and spec.funded.payout.split == 0.8


@pytest.mark.parametrize("pid,size,cadence", [
    ("samuel-instant-5k", 5_000, 21), ("samuel-instant-50k", 50_000, 21),
    ("samuel-qualified-25k", 25_000, 10), ("samuel-qualified-100k", 100_000, 10)])
def test_samuel_instant_family_amounts(pid, size, cadence):
    spec = load_preset(pid)
    assert spec.instant_funded and spec.initial_balance == size
    dll, trail = spec.funded.floors
    assert dll.value(size) == pytest.approx(0.03 * size)
    assert trail.value(size) == pytest.approx(0.05 * size)
    assert (trail.lock_offset, trail.post_payout_lock_offset) == (0, 0)
    days = [c for c in spec.funded.payout.conditions if c.type == "min_days_since_payout"][0]
    assert (days.days, days.first_days) == (cadence, 0)


@pytest.mark.parametrize("pid,size", [("samuel-advanced-250k", 250_000),
                                      ("samuel-advanced-400k", 400_000)])
def test_samuel_advanced_amounts(pid, size):
    spec = load_preset(pid)
    (phase,) = spec.phases
    assert phase.profit_target.value(size) == pytest.approx(0.10 * size)
    assert [f.value(size) for f in phase.floors] == pytest.approx([0.05 * size, 0.06 * size])
    static = spec.funded.floors[1]
    assert static.type == "static_max_loss" and static.post_payout_lock_offset == 0
    assert any("VELOX assumption" in q for q in spec.needs_verification)


# ─── new floor options ────────────────────────────────────────────────────────


def test_daily_pct_of_day_start_needs_a_pct():
    with pytest.raises(ValidationError, match="pct_of: day_start"):
        DailyLossLimit(amount=500, pct_of="day_start")
    r = DailyLossLimit(pct=0.05, pct_of="day_start")
    a = load_preset("ftmo-2step").funded_account()
    a.day_start_balance = 120_000
    assert float(r.floor(a)) == pytest.approx(114_000)


def _floor_parity_spec(rng) -> RulesetSpec:
    def floors():
        out = [{"type": "static_max_loss", "amount": float(rng.choice([800, 1500])),
                "post_payout_lock_offset": float(rng.choice([0.0, 100.0]))
                if rng.random() < 0.7 else None,
                "includes_floating": bool(rng.random() < 0.8)}]
        if rng.random() < 0.8:
            out.append({"type": "daily_loss_limit", "pct": float(rng.choice([0.03, 0.05])),
                        "pct_of": str(rng.choice(["account_size", "day_start"])),
                        "effect": str(rng.choice(["fail", "halt_day"])),
                        "breach_on_touch": bool(rng.random() < 0.7)})
        return out

    return RulesetSpec.model_validate({
        "id": "r", "name": "r", "version": "t", "source_urls": [], "verified_at": "2026-01-01",
        "initial_balance": 10_000.0, "calendar": {"timezone": "UTC"},
        "phases": [{"name": "P", "floors": floors(),
                    "pass_conditions": [{"type": "profit_target", "amount": 800.0}]}],
        "funded": {"name": "F", "floors": floors(), "payout": {
            "split": 0.8, "conditions": [
                {"type": "profit_buffer", "amount": float(rng.choice([100, 300]))},
                {"type": "min_days_since_payout", "days": int(rng.integers(0, 4)),
                 "first_days": 0}]}},
    })


def _book(rng, n_days=40, scale=150.0):
    counts = rng.integers(1, 5, n_days)
    n = int(counts.sum())
    pnl = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5], n) * scale / 4
    adv = np.maximum(-pnl, 0) + rng.choice([0, 0, 1, 2], n) * scale / 4
    return DayBook(days=np.arange(n_days).astype("datetime64[D]"),
                   offsets=np.concatenate([[0], np.cumsum(counts)]), units=np.ones(n),
                   pnl_per_unit=pnl, adverse_per_unit=adv, intratrade=IntratradeModel.MAE)


@pytest.mark.parametrize("seed", range(6))
def test_parity_static_lock_and_day_start_daily_loss(seed):
    rng = np.random.default_rng(7000 + seed)
    spec, book = _floor_parity_spec(rng), _book(rng)
    ks = np.array([0.5, 1.0, 2.0])
    idx = stationary_bootstrap(book.n_days, 40, 45, block_len=3, rng=rng)
    res = simulate(spec, book, idx, ks, max_eval_days=25, funded_days=20)
    seen = set()
    for m, k in enumerate(ks):
        pnl, adv, units = book.scaled(k, SizingModel())
        for p in range(40):
            seq = [(pnl[book.day_slice(d)], adv[book.day_slice(d)], units[book.day_slice(d)])
                   for d in idx[p]]
            ref = run_path(spec, seq, max_days=25, funded_days=20)
            got = res.lane(m, p)
            assert got == pytest.approx({f: getattr(ref, f) for f in got}), f"k={k} p={p}"
            seen.add((got["funded_outcome"], got["n_payouts"] > 0))
    assert ("breached", True) in seen or ("survived", True) in seen  # payouts happen


@pytest.mark.parametrize("seed", range(4))
def test_parity_resumed_with_locked_static_floor(seed):
    rng = np.random.default_rng(7100 + seed)
    spec, book = _floor_parity_spec(rng), _book(rng)
    state = FundedStartState(balance=10_400.0, payouts_taken=1, days_since_payout=2,
                             withdrawn_total=500.0)
    idx = stationary_bootstrap(book.n_days, 40, 20, block_len=3, rng=rng)
    res = simulate(spec, book, idx, np.array([1.0, 1.5]), max_eval_days=0, funded_days=20,
                   start=state)
    for m, k in enumerate([1.0, 1.5]):
        pnl, adv, units = book.scaled(k, SizingModel())
        for p in range(40):
            seq = [(pnl[book.day_slice(d)], adv[book.day_slice(d)], units[book.day_slice(d)])
                   for d in idx[p]]
            ref = run_funded_path(spec, seq, state, funded_days=20)
            got = res.lane(m, p)
            assert got == pytest.approx({f: getattr(ref, f) for f in got}), f"k={k} p={p}"


# ─── the max-loss floor input ─────────────────────────────────────────────────


def test_max_loss_floor_sets_the_trailing_peak():
    spec = load_preset("samuel-instant-100k")
    a = spec.funded_account(FundedStartState(balance=101_000, max_loss_floor=96_500))
    assert a.equity_peak == 101_500  # 96,500 + 5% of 100,000
    trailing = spec.funded.floors[1]
    assert float(trailing.floor(a)) == 96_500
    # locked at the start once the peak is 5,000 above it
    a = spec.funded_account(FundedStartState(balance=106_000, max_loss_floor=100_000))
    assert float(trailing.floor(a)) == 100_000


def test_max_loss_floor_eod_trailing_topstep_xfa():
    spec = load_preset("topstep-50k")
    a = spec.funded_account(FundedStartState(balance=1_200, max_loss_floor=-500))
    assert a.eod_peak == 1_500


@pytest.mark.parametrize("pid,state,message", [
    ("samuel-instant-100k", dict(balance=101_000, max_loss_floor=94_000),
     "would be 96,000.00"),  # the peak cannot be below the start before any payout
    ("samuel-advanced-250k", dict(balance=251_000, max_loss_floor=240_000),
     "would be 235,000.00"),  # a static floor is where the rules put it
    ("samuel-advanced-250k", dict(balance=251_000, max_loss_floor=250_000, payouts_taken=1,
                                  withdrawn_total=3_000), None),  # locked after a payout: fits
    ("samuel-instant-100k", dict(balance=101_000, max_loss_floor=96_000, equity_peak=102_000),
     "would be 97,000.00"),  # a peak you enter wins, and must agree with the floor
])
def test_max_loss_floor_must_fit_the_rules(pid, state, message):
    spec = load_preset(pid)
    if message is None:
        spec.funded_account(FundedStartState(**state))
        return
    with pytest.raises(ValueError, match=message):
        spec.funded_account(FundedStartState(**state))


def test_max_loss_floor_at_or_above_balance_is_a_breach():
    with pytest.raises(ValidationError, match="already breached"):
        FundedStartState(balance=100_000, max_loss_floor=100_000)


# ─── start-state flags ────────────────────────────────────────────────────────


def test_start_state_overrides(tmp_path):
    assert intake.parse_start_state(None, {"balance": None}) is None
    s = intake.parse_start_state(None, {"balance": 101_000.0, "payouts_taken": 2,
                                        "withdrawn_total": 4_000.0, "eod_peak": None})
    assert (s.balance, s.payouts_taken, s.eod_peak) == (101_000.0, 2, None)
    f = tmp_path / "acct.yaml"
    f.write_text("balance: 100500\npayouts_taken: 1\nwithdrawn_total: 2000\n", "utf-8")
    s = intake.parse_start_state(f, {"balance": 102_000.0})
    assert (s.balance, s.payouts_taken) == (102_000.0, 1)
    with pytest.raises(InputError, match="current balance is required"):
        intake.parse_start_state(None, {"payouts_taken": 1})


# ─── funded outlook ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def instant(log):
    return run_simulation(log, load_preset("samuel-instant-100k"),
                          SimulationRequest(**SMALL, monthly_fee=150))


def test_outlook_is_consistent_with_the_grid(instant):
    o = instant.funded
    assert o is not None and o.payouts_taken_before == 0
    cur = next(g for g in instant.grid if g.k == instant.recommendation.k_current)
    assert o.k == cur.k
    assert o.p_next_payout.p == cur.p_payout.p
    assert o.p_breach.p == cur.p_funded_breach.p
    assert o.p_breach_before_payout.p <= o.p_breach.p
    assert o.p_breach.p + o.p_survive.p + o.p_retired.p == pytest.approx(1.0, abs=1e-5)
    by_day = np.array(o.p_paid_by_day)
    assert len(by_day) == SMALL["funded_days"]
    assert (np.diff(by_day) >= 0).all() and by_day[-1] == pytest.approx(o.p_next_payout.p)
    d = o.days_to_next_payout
    assert 1 <= d["p10"] <= d["p50"] <= d["p90"] <= SMALL["funded_days"]
    assert sum(o.breach_reasons.values()) == pytest.approx(o.p_breach.p, abs=1e-5)
    assert [r.k for r in o.by_size] == [g.k for g in instant.grid]
    ks = [s.k for s in o.safe_sizes]  # a looser risk level never allows a smaller size
    assert all(a is None or b is not None and a <= b for a, b in zip(ks, ks[1:], strict=False))


def test_monthly_fee_lowers_ev_by_the_expected_fees(log, instant):
    free = run_simulation(log, load_preset("samuel-instant-100k"), SimulationRequest(**SMALL))
    cur = {g.k: g for g in instant.grid}[1.0]
    cur0 = {g.k: g for g in free.grid}[1.0]
    assert free.funded.mean_monthly_fees == 0
    assert cur0.ev - cur.ev == pytest.approx(instant.funded.mean_monthly_fees, abs=0.02)
    assert instant.config.monthly_fee == 150
    # 40 funded days at 21 per month: at most one more month is billed
    assert 0 < instant.funded.mean_monthly_fees <= 150


def test_evaluation_runs_have_no_outlook(log):
    r = run_simulation(log, load_preset("samuel-advanced-250k"), SimulationRequest(**SMALL))
    assert r.funded is None
    assert r.schema_version == "1.4"


def test_resumed_outlook_counts_the_next_payout(log):
    state = FundedStartState(balance=104_000, max_loss_floor=100_000, payouts_taken=1,
                             withdrawn_total=2_000, best_day=900, days_since_payout=15)
    r = run_simulation(log, load_preset("samuel-instant-100k"),
                       SimulationRequest(**SMALL, start=state))
    o = r.funded
    assert o.payouts_taken_before == 1
    assert r.fans[0].quantiles["p50"][0] == 104_000
    # 15 of the 21 days are already done: the next payout can come within the first week
    assert o.days_to_next_payout["p10"] <= 7


def test_safe_sizes_use_the_upper_interval():
    def risk(k, hi):
        pr = Prob(p=hi / 2, lo=0.0, hi=hi, n=1000)
        return FundedSizeRisk(k=k, p_breach_before_payout=pr, p_payout=pr, ev=0.0)

    out = safe_sizes([risk(0.5, 0.03), risk(1.0, 0.08), risk(1.5, 0.15), risk(2.0, 0.3)], 200.0)
    assert [(s.max_breach_risk, s.k, s.risk_per_trade) for s in out] == [
        (0.05, 0.5, 100.0), (0.10, 1.0, 200.0), (0.20, 1.5, 300.0)]
    assert not any(s.at_grid_edge for s in out)
    out = safe_sizes([risk(1.0, 0.5)], None)
    assert all(s.k is None and s.risk_per_trade is None for s in out)


# ─── surfaces ─────────────────────────────────────────────────────────────────


def test_cli_funded_flags(tmp_path):
    common = ["simulate", str(JOURNAL), "-p", "samuel-instant-100k", "--tz", "America/Chicago",
              "--fee", "0", "--paths", "200", "--k-min", "0.5", "--k-max", "1.5", "--k-step",
              "0.5", "--funded-days", "20", "--haircuts", "0.5"]
    out = tmp_path / "r.json"
    r = CliRunner().invoke(app, [*common, "--start-balance", "102000", "--start-floor",
                                 "97500", "--monthly-fee", "150", "--json", str(out)])
    assert r.exit_code == 0, r.output
    assert "funded outlook" in r.output and "breach before it" in r.output
    res = json.loads(out.read_text("utf-8"))
    assert res["config"]["start"]["max_loss_floor"] == 97500
    assert res["funded"]["p_next_payout"]["n"] == 200
    bad = CliRunner().invoke(app, [*common, "--start-balance", "102000", "--start-floor",
                                   "95000"])
    assert bad.exit_code == 2 and "does not fit the rules" in bad.output


def test_api_funded_start_and_errors():
    client = TestClient(create_app())

    def post(req):
        return client.post("/api/simulate", files={"file": (
            JOURNAL.name, JOURNAL.read_bytes(), "text/csv")}, data={
            "preset": "samuel-instant-25k", "tz": "America/Chicago",
            "request": json.dumps(req)})

    base = {**SMALL, "n_paths": 200, "funded_days": 20}
    ok = post({**base, "monthly_fee": 120, "start": {"balance": 25_400,
                                                     "max_loss_floor": 24_150}})
    assert ok.status_code == 200, ok.text
    assert ok.json()["funded"]["k"] == 1.0
    for start, message in [({"balance": 25_400, "max_loss_floor": 25_500}, "already breached"),
                           ({"balance": 25_400, "max_loss_floor": 23_000}, "does not fit"),
                           ({"balance": 23_700}, "already at or below")]:
        r = post({**base, "start": start})
        assert r.status_code == 422 and message in r.json()["detail"], r.text
