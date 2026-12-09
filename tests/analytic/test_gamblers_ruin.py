"""Analytic validation: the engines against the gambler's-ruin closed form.

One trade per day, +U with probability p and -U otherwise (no floating loss
beyond the realised one), a static max loss ``a`` steps below the start
(breach on touch) and a profit target ``b`` steps above. That is a simple
random walk absorbed at 0 and a+b, starting from a, so

    P(pass) = (1 - (q/p)^a) / (1 - (q/p)^(a+b))         (p != q)
            = a / (a + b)                                (p == q)
    E[T]    = a/(q-p) - (a+b)/(q-p) * P(pass)            (p != q)
            = a * b                                      (p == q)

The simulated estimates must contain the exact values within their sampling
error (4 standard errors: seeded, so this is deterministic, not flaky).
"""

from __future__ import annotations

import numpy as np
import pytest

from velox.domain.daybook import DayBook
from velox.domain.outcomes import OUTCOME_CODE, Outcome
from velox.domain.rules.reference import run_path
from velox.domain.rules.spec import RulesetSpec
from velox.domain.sizing import IntratradeModel
from velox.sim.engine import simulate
from velox.sim.optimizer import wilson

U = 100.0          # money per step
START = 10_000.0


def ruin_probability(p: float, a: int, b: int) -> float:
    q = 1 - p
    if np.isclose(p, q):
        return a / (a + b)
    r = q / p
    return (1 - r**a) / (1 - r ** (a + b))


def expected_duration(p: float, a: int, b: int) -> float:
    q = 1 - p
    if np.isclose(p, q):
        return float(a * b)
    return a / (q - p) - (a + b) / (q - p) * ruin_probability(p, a, b)


def _walk_spec(a: int, b: int, floor: dict | None = None) -> RulesetSpec:
    floor = floor or {"type": "static_max_loss", "amount": a * U}
    return RulesetSpec.model_validate({
        "id": "walk", "name": "random walk", "version": "t", "source_urls": [],
        "verified_at": "2026-01-01", "initial_balance": START,
        "calendar": {"timezone": "UTC"},
        "phases": [{"name": "P1", "floors": [floor],
                    "pass_conditions": [{"type": "profit_target", "amount": b * U}]}],
    })


# day 0: one losing trade, day 1: one winning trade
BOOK = DayBook(days=np.arange(2).astype("datetime64[D]"), offsets=np.array([0, 1, 2]),
               units=np.ones(2), pnl_per_unit=np.array([-U, U]),
               adverse_per_unit=np.array([U, 0.0]), intratrade=IntratradeModel.REALIZED)


def _paths(p: float, n_paths: int, horizon: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((n_paths, horizon)) < p).astype(np.int64)


CASES = [(0.5, 5, 5), (0.55, 4, 6), (0.45, 6, 3), (0.6, 3, 8), (0.5, 2, 7)]


@pytest.mark.parametrize(("p", "a", "b"), CASES)
def test_pass_probability_and_duration_match_closed_form(p, a, b):
    n, horizon = 40_000, 1_500  # P(still running after 1,500 steps) is astronomically small
    idx = _paths(p, n, horizon, seed=int(p * 1000) + 10 * a + b)
    res = simulate(_walk_spec(a, b), BOOK, idx, np.array([1.0]), max_eval_days=horizon)
    outcome = res.outcome[0]
    assert not np.any(outcome == OUTCOME_CODE[Outcome.TIMEOUT])

    passed = int(np.sum(outcome == OUTCOME_CODE[Outcome.PASSED]))
    exact = ruin_probability(p, a, b)
    se = np.sqrt(exact * (1 - exact) / n)
    assert abs(passed / n - exact) < 4 * se, (passed / n, exact)
    ci = wilson(passed, n, z=4.0)
    assert ci.lo <= exact <= ci.hi

    days = res.days_used[0].astype(float)
    assert abs(days.mean() - expected_duration(p, a, b)) < 4 * days.std(ddof=1) / np.sqrt(n)


def test_scaling_the_walk_leaves_the_answer_unchanged():
    """A step of U against limits of a*U, b*U equals a step of 7U against 7a*U, 7b*U."""
    idx = _paths(0.52, 5_000, 600, seed=3)
    base = simulate(_walk_spec(4, 5), BOOK, idx, np.array([1.0]), max_eval_days=600)
    scaled = simulate(_walk_spec(4, 5), BOOK, idx, np.array([7.0]), max_eval_days=600)
    scaled_spec = RulesetSpec.model_validate({
        **_walk_spec(4, 5).model_dump(),
        "phases": [{"name": "P1",
                    "floors": [{"type": "static_max_loss", "amount": 7 * 4 * U}],
                    "pass_conditions": [{"type": "profit_target", "amount": 7 * 5 * U}]}]})
    rescaled = simulate(scaled_spec, BOOK, idx, np.array([7.0]), max_eval_days=600)
    np.testing.assert_array_equal(base.outcome, rescaled.outcome)
    np.testing.assert_array_equal(base.days_used, rescaled.days_used)
    # bigger steps against the same limits: ruin after fewer steps on average
    assert scaled.days_used.mean() < base.days_used.mean()


def test_reference_engine_matches_on_the_walk():
    """The scalar reference engine reproduces the vectorised walk path for path."""
    a, b, horizon = 4, 6, 400
    idx = _paths(0.55, 400, horizon, seed=99)
    spec = _walk_spec(a, b)
    res = simulate(spec, BOOK, idx, np.array([1.0]), max_eval_days=horizon)
    for path in range(len(idx)):
        days = [(BOOK.pnl_per_unit[d:d + 1], BOOK.adverse_per_unit[d:d + 1], np.ones(1))
                for d in idx[path]]
        ref = run_path(spec, days, max_days=horizon)
        lane = res.lane(0, path)
        assert (lane["outcome"], lane["days_used"]) == (ref.outcome, ref.days_used), path


def test_no_touch_barrier_shifts_ruin_by_one_step():
    """With ``breach_on_touch: false`` the walk must go one step *below* the limit, so
    ruin sits at a+1 steps: P(pass) is the closed form with a+1."""
    p, a, b, n, horizon = 0.5, 3, 4, 40_000, 1_500
    idx = _paths(p, n, horizon, seed=5)
    spec = _walk_spec(a, b, {"type": "static_max_loss", "amount": a * U,
                             "breach_on_touch": False})
    res = simulate(spec, BOOK, idx, np.array([1.0]), max_eval_days=horizon)
    passed = np.mean(res.outcome[0] == OUTCOME_CODE[Outcome.PASSED])
    exact = ruin_probability(p, a + 1, b)
    assert abs(passed - exact) < 4 * np.sqrt(exact * (1 - exact) / n)
