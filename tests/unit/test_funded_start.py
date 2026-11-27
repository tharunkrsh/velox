"""Resuming an existing funded account: hand-computed Topstep XFA scenarios, run
through both engines, and validation of the start state.

Topstep XFA (topstep-50k preset): starts at a $0 balance; $1,000 daily loss limit
that halts the day; $2,000 EOD trailing max loss that stops trailing at $0 and is
fixed at $0 after the first payout; payout after 5 winning days of $150+, of 50%
of the profit up to $5,000, 90% split.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from velox.domain.daybook import DayBook
from velox.domain.rules.reference import run_funded_path
from velox.domain.rules.spec import FundedStartState
from velox.domain.sizing import IntratradeModel
from velox.presets import load_preset
from velox.sim.engine import simulate

XFA = load_preset("topstep-50k")


def _days(*daily_pnl: float):
    """One trade per day; the floating loss equals the realised loss."""
    return [(np.array([p]), np.array([max(0.0, -p)]), np.ones(1)) for p in daily_pnl]


def _both(state, days, funded_days):
    """Run the scenario through the reference and the vectorised engine."""
    ref = run_funded_path(XFA, days, state, funded_days=funded_days)
    book = DayBook(days=np.arange(len(days)).astype("datetime64[D]"),
                   offsets=np.arange(len(days) + 1), units=np.ones(len(days)),
                   pnl_per_unit=np.array([d[0][0] for d in days]),
                   adverse_per_unit=np.array([d[1][0] for d in days]),
                   intratrade=IntratradeModel.MAE)
    idx = np.arange(funded_days)[None, :]
    vec = simulate(XFA, book, idx, np.array([1.0]), max_eval_days=0, funded_days=funded_days,
                   start=state).lane(0, 0)
    assert vec == pytest.approx({f: getattr(ref, f) for f in vec})
    return ref


def test_trailing_floor_resumes_from_the_recorded_peak():
    # peak 1,500 -> trailing floor min(1,500 - 2,000, 0) = -500
    state = FundedStartState(balance=1500, eod_peak=1500)
    r = _both(state, _days(-900, -1200, -200), funded_days=3)
    # day 1: 1,500 -> 600 (DLL floor 500 not reached)
    # day 2: trough -600 hits the DLL floor 600 - 1,000 = -400 first: halted at -400
    # day 3: trough -600 is below the trailing floor -500: breach
    assert r.outcome == "passed" and r.days_used == 0
    assert (r.funded_outcome, r.funded_fail_rule, r.funded_days_used) == \
        ("breached", "eod_trailing_max_loss", 3)


def test_drawdown_from_the_peak_leaves_less_room_than_a_fresh_account():
    days = _days(-600, -600)
    # 1,000 below a 1,500 peak: floor -500, so 1,000 of room
    # day 1: 500 -> -100; day 2: trough -700 is below -500 (the DLL floor is -1,100)
    r = _both(FundedStartState(balance=500, eod_peak=1500), days, funded_days=2)
    assert (r.funded_outcome, r.funded_days_used) == ("breached", 2)
    # a fresh $0 account has its floor at -2,000: the same two days end at -1,200
    r = _both(FundedStartState(balance=XFA.funded_start), days, funded_days=2)
    assert r.funded_outcome == "survived"


def test_after_a_payout_the_floor_is_locked_at_zero():
    state = FundedStartState(balance=800, eod_peak=2000, payouts_taken=1)
    r = _both(state, _days(-900), funded_days=5)
    # trough -100 is below the locked $0 floor (the DLL floor, -200, is lower)
    assert (r.funded_outcome, r.funded_fail_rule, r.funded_days_used) == \
        ("breached", "eod_trailing_max_loss", 1)
    assert r.n_payouts == 0  # the earlier payout is not counted as one of this run's


def test_payout_progress_carries_over():
    # 4 qualifying winning days already banked: one more $150+ day triggers a payout
    state = FundedStartState(balance=3000, eod_peak=3000, days_since_payout=4,
                             wins_since_payout=4)
    r = _both(state, _days(200), funded_days=1)
    # profit 3,200 -> gross request min(50% x 3,200, 5,000) = 1,600; trader gets 90%
    assert (r.funded_outcome, r.n_payouts) == ("survived", 1)
    assert (r.gross_payouts, r.trader_payouts) == (1600.0, pytest.approx(1440.0))


def test_default_state_is_a_fresh_funded_account():
    assert XFA.funded_account(FundedStartState(balance=XFA.funded_start)) == XFA.funded_account()


@pytest.mark.parametrize(("state", "message"), [
    (FundedStartState(balance=-2000, eod_peak=0), "already at or below"),          # touches -2,000
    (FundedStartState(balance=-10, eod_peak=0, payouts_taken=1), "already at or below"),
])
def test_breached_states_are_rejected(state, message):
    with pytest.raises(ValueError, match=message):
        XFA.funded_account(state)
    with pytest.raises(ValueError, match=message):
        run_funded_path(XFA, _days(100), state, funded_days=1)


@pytest.mark.parametrize(("fields", "message"), [
    (dict(balance=1000, eod_peak=900), "eod_peak is below"),
    (dict(balance=1000, eod_peak=1200, equity_peak=1100), "equity_peak"),
    (dict(balance=1000, days_since_payout=2, wins_since_payout=3), "wins_since_payout"),
    (dict(balance=1000, payouts_taken=-1), "payouts_taken"),
])
def test_inconsistent_states_are_rejected(fields, message):
    with pytest.raises(ValidationError, match=message):
        FundedStartState(**fields)


def test_engines_refuse_a_start_state_without_a_funded_horizon():
    book = DayBook(days=np.arange(1).astype("datetime64[D]"), offsets=np.array([0, 1]),
                   units=np.ones(1), pnl_per_unit=np.ones(1), adverse_per_unit=np.zeros(1),
                   intratrade=IntratradeModel.MAE)
    state = FundedStartState(balance=0)
    idx = np.zeros((1, 5), dtype=np.int64)
    with pytest.raises(ValueError, match="funded stage"):
        simulate(XFA, book, idx, np.array([1.0]), max_eval_days=0, funded_days=0, start=state)
    with pytest.raises(ValueError, match="max_eval_days"):
        simulate(XFA, book, idx, np.array([1.0]), max_eval_days=2, funded_days=3, start=state)
    with pytest.raises(ValueError, match="funded_days"):
        run_funded_path(XFA, _days(1), state, funded_days=0)
    no_funded = XFA.model_copy(update={"funded": None})
    with pytest.raises(ValueError, match="no funded stage"):
        no_funded.funded_account(state)
