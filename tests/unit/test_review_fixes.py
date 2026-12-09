"""Regression tests for defects found in review (2026-11-30): payouts in whole cents,
since-payout consistency on a resumed account, sunk fees in funded mode, non-finite
inputs, mixed-offset timestamps, row numbers in ingest errors and the safe-size scan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from velox.app import intake
from velox.app.cli import app
from velox.app.intake import InputError
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.rules.reference import run_funded_path
from velox.domain.rules.spec import FundedStartState
from velox.domain.trades import TradeLogError
from velox.ingest import load_trades
from velox.presets import load_preset
from velox.result import FundedSizeRisk, Prob
from velox.sim.funded import safe_sizes

FIX = Path(__file__).parent.parent / "fixtures"
JOURNAL = FIX / "futures_journal.csv"
runner = CliRunner()
SMALL = dict(n_paths=300, seed=5, k_min=0.5, k_max=1.5, k_step=0.5, haircuts=[],
             funded_days=30, n_samples=0)


def day(*pnls):
    p = np.array(pnls, float)
    return p, np.maximum(-p, 0.0), np.ones_like(p)


def _cli(*args):
    return runner.invoke(app, [str(a) for a in args])


# ─── payouts are whole cents ──────────────────────────────────────────────────


def test_sub_cent_profit_above_the_buffer_is_no_payout():
    s = load_preset("samuel-instant-5k")
    r = run_funded_path(s, [day(37.501)] * 4 + [day(-80.0)] * 2, funded_days=6)
    assert r.n_payouts == 0 and r.gross_payouts == 0.0
    assert r.funded_outcome.value == "survived"


def test_payout_is_rounded_down_to_cents():
    s = load_preset("samuel-instant-5k")
    # profit 150.0149 (no day over 25% of it): 0.0149 above the 150 buffer pays 0.01,
    # never 0.0149 or 0.02
    r = run_funded_path(s, [day(30.0)] * 4 + [day(30.0149)], funded_days=5)
    assert r.n_payouts == 1 and r.gross_payouts == pytest.approx(0.01)


def test_payout_minimum_is_compared_in_cents():
    a = load_preset("samuel-advanced-250k")
    # 3,333.33 + 3,333.33 + 3,333.34 is 9,999.99999999997 as float: 10,000.00 in cents
    r = run_funded_path(a, [day(3333.33, 3333.33, 3333.34)], funded_days=1)
    assert r.n_payouts == 1


# ─── resumed account: best day since payout ─────────────────────────────────


def test_resumed_account_before_any_payout_uses_best_day_for_since_payout_rules():
    ap = load_preset("apex-eod-50k")
    # best day 2,000 of 2,610 profit is over Apex's strict 50% since-payout rule
    st = FundedStartState(balance=52_600, best_day=2_000, wins_since_payout=5,
                          days_since_payout=5)
    assert run_funded_path(ap, [day(10.0)], st, funded_days=1).n_payouts == 0
    # an explicit since-payout best day still wins over the default
    st2 = st.model_copy(update={"best_day_since_payout": 600.0})
    assert run_funded_path(ap, [day(10.0)], st2, funded_days=1).n_payouts == 1


def test_best_day_since_payout_after_a_payout_is_not_the_lifetime_best():
    st = FundedStartState(balance=52_600, best_day=2_000, payouts_taken=1,
                          withdrawn_total=1_000)
    assert st.account(50_000, 50_000).best_since_payout == -np.inf


def test_cli_start_best_day_since_payout_flag(tmp_path):
    out = tmp_path / "r.json"
    res = _cli("simulate", JOURNAL, "-p", "apex-eod-50k", "--tz", "America/Chicago",
               "--fee", "0", "--paths", "100", "--k-min", "1", "--k-max", "1",
               "--haircuts", "", "--funded-days", "5", "--start-balance", "52600",
               "--start-best-day", "2000", "--start-best-day-since-payout", "600",
               "--json", out)
    assert res.exit_code == 0, res.output
    start = json.loads(out.read_text(encoding="utf-8"))["config"]["start"]
    assert start["best_day_since_payout"] == 600


# ─── funded mode: challenge and activation fees are sunk ───────────────────


@pytest.fixture(scope="module")
def journal():
    return load_trades(JOURNAL, timezone="America/Chicago")


def test_resumed_account_does_not_charge_sunk_fees(journal):
    spec = load_preset("ftmo-2step")
    start = {"balance": spec.funded_start, "payouts_taken": 1, "withdrawn_total": 500}
    r = run_simulation(journal, spec, SimulationRequest(challenge_fee=540, activation_fee=99,
                                                        start=start, **SMALL))
    assert r.config.activation_fee == 0 and not r.config.fee_refund_on_first_payout
    for g in r.grid:  # EV is what comes next: payouts only, no fee, no refund
        assert g.ev == pytest.approx(g.mean_net_payout, abs=0.01)


def test_resumed_account_before_first_payout_still_counts_the_refund(journal):
    spec = load_preset("ftmo-2step")
    assert spec.funded.payout.refund_challenge_fee
    req = dict(start={"balance": spec.funded_start}, **SMALL)
    paid = run_simulation(journal, spec, SimulationRequest(challenge_fee=540, **req))
    free = run_simulation(journal, spec, SimulationRequest(challenge_fee=0, **req))
    assert paid.config.fee_refund_on_first_payout
    for g, g0 in zip(paid.grid, free.grid, strict=True):
        # same lanes; the refund adds 540 x P(at least one payout), never subtracts
        assert g.ev >= g0.ev
        assert g.ev == pytest.approx(g.mean_net_payout, abs=0.01)


# ─── non-finite and out-of-range inputs ─────────────────────────────────────


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_start_state_rejects_non_finite_money(bad):
    with pytest.raises(ValidationError):
        FundedStartState(balance=bad)
    with pytest.raises(InputError):
        intake.parse_start_state(None, {"balance": bad})
    with pytest.raises(InputError):
        intake.parse_start_state(None, {"balance": 1000, "best_day": bad})


@pytest.mark.parametrize("change", [
    {"seed": -1}, {"seed": 2**63}, {"challenge_fee": float("inf")},
    {"k_max": float("inf")}, {"k_max": 1e308, "k_step": 1e-10},
    {"block_len": float("nan")}, {"payout_cap": float("inf")},
    {"activation_fee": float("nan")},
])
def test_request_rejects_bad_numbers(change):
    with pytest.raises(InputError):
        intake.parse_request({"challenge_fee": 1, **change})
    with pytest.raises(InputError):  # the JSON form the API receives ("Infinity", "NaN")
        intake.parse_request(json.dumps({"challenge_fee": 1, **change}))


@pytest.mark.parametrize("bal", [float("nan"), float("inf"), 2e9])
def test_resolve_ruleset_rejects_non_finite_or_huge_balance(bal):
    with pytest.raises(InputError, match="balance"):
        intake.resolve_ruleset("topstep-50k", bal, allow_paths=True)


@pytest.mark.parametrize("extra", [
    ["--seed", "-3"], ["--k-max", "inf"], ["--start-balance", "nan"], ["--balance", "inf"],
    ["--fee", "inf"],
])
def test_cli_simulate_bad_numbers_exit_2(extra):
    base = ["simulate", JOURNAL, "-p", "topstep-50k", "--tz", "America/Chicago",
            "--paths", "100"]
    if "--fee" not in extra:
        base += ["--fee", "1"]
    res = _cli(*base, *extra)
    assert res.exit_code == 2, res.output
    assert "Traceback" not in res.output


# ─── ingest ───────────────────────────────────────────────────────────────────


def test_offsets_that_change_across_dst_are_read_as_exact_instants():
    csv = (b"open_time,close_time,pnl\n"
           b"2024-03-01T10:00:00+01:00,2024-03-01T11:00:00+01:00,10\n"
           b"2024-04-01T10:00:00+02:00,2024-04-01T11:00:00+02:00,-5\n")
    log = load_trades(csv, "generic")
    assert list(log.close_time) == [pd.Timestamp("2024-03-01 10:00", tz="UTC"),
                                    pd.Timestamp("2024-04-01 09:00", tz="UTC")]


def test_mixing_offset_and_naive_timestamps_is_rejected_by_row():
    csv = (b"open_time,close_time,pnl\n"
           b"2024-03-01T10:00:00+01:00,2024-03-01T11:00:00+01:00,10\n"
           b"2024-04-01T10:00:00,2024-04-01T11:00:00+02:00,-5\n")
    with pytest.raises(TradeLogError, match=r"open_time.*data row 2.*no UTC offset"):
        load_trades(csv, "generic", "Europe/Prague")


def test_error_row_counts_blank_rows_in_the_file():
    csv = (b"open_time,close_time,pnl\n"
           b",,\n"
           b"2024-03-01T10:00:00Z,2024-03-01T11:00:00Z,10\n"
           b"2024-03-02T10:00:00Z,2024-03-02T11:00:00Z,oops\n")
    with pytest.raises(TradeLogError, match="data row 3"):
        load_trades(csv, "generic")


def test_header_only_file_says_there_are_no_trades():
    with pytest.raises(TradeLogError, match="no trades"):
        load_trades(b"open_time,close_time,pnl\n", "generic")


# ─── safe size ─────────────────────────────────────────────────────────────────


def test_safe_size_stops_at_the_first_size_that_fails():
    def risk(k, hi):
        pr = Prob(p=hi / 2, lo=0.0, hi=hi, n=1000)
        return FundedSizeRisk(k=k, p_breach_before_payout=pr, p_payout=pr, ev=0.0)

    # x1.0 fails the 5% level, so x1.5 (which passes it) must not be called safe
    out = safe_sizes([risk(1.5, 0.04), risk(0.5, 0.03), risk(1.0, 0.12)], 100.0)
    by_level = {s.max_breach_risk: s.k for s in out}
    assert by_level[0.05] == 0.5
    assert by_level[0.20] == 1.5
