"""Property-based tests (Hypothesis) of the rule engines.

Trade amounts are arbitrary cents (not a coarse grid), so these also exercise
floating-point sums that land on or next to a limit. Hypothesis runs
derandomised with no example database: every run checks the same examples.
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from velox.domain.daybook import DayBook
from velox.domain.outcomes import Outcome
from velox.domain.rules.reference import run_path
from velox.domain.rules.spec import RulesetSpec
from velox.domain.sizing import IntratradeModel
from velox.sim.engine import simulate

SETTINGS = settings(max_examples=300, deadline=None, database=None, derandomize=True,
                    suppress_health_check=[HealthCheck.too_slow])
START = 10_000.0

cents = st.integers(min_value=-100_000, max_value=160_000).map(lambda c: c / 100)
extra_dip = st.integers(min_value=0, max_value=30_000).map(lambda c: c / 100)
trade = st.tuples(cents, extra_dip)
day = st.lists(trade, min_size=0, max_size=4)       # empty = a day without trades
history = st.lists(day, min_size=1, max_size=16)
limit = st.integers(min_value=100_00, max_value=1_500_00).map(lambda c: c / 100)


@st.composite
def floors(draw, kinds=("static", "daily", "eod", "intraday")):
    out = []
    for kind in draw(st.lists(st.sampled_from(kinds), min_size=1, max_size=3)):
        common = {"amount": draw(limit), "breach_on_touch": draw(st.booleans()),
                  "includes_floating": draw(st.booleans())}
        if kind == "static":
            out.append({"type": "static_max_loss", **common})
        elif kind == "daily":
            out.append({"type": "daily_loss_limit", **common,
                        "effect": draw(st.sampled_from(["fail", "halt_day"]))})
        else:
            lock = draw(st.sampled_from([None, 0.0, 100.0]))
            out.append({"type": f"{kind}_trailing_max_loss", **common, "lock_offset": lock})
    return out


@st.composite
def rulesets(draw, kinds=("static", "daily", "eod", "intraday"), consistency=True,
             max_phases=2):
    phases = []
    for i in range(draw(st.integers(1, max_phases))):
        conds = [{"type": "profit_target", "amount": draw(limit)}]
        if draw(st.booleans()):
            conds.append({"type": "min_trading_days", "days": draw(st.integers(1, 4))})
        if consistency and draw(st.booleans()):
            conds.append({"type": "best_day_consistency",
                          "max_share": draw(st.sampled_from([0.3, 0.5])),
                          "denominator": draw(st.sampled_from(["total_profit",
                                                               "positive_days_profit"]))})
        phases.append({"name": f"P{i}", "floors": draw(floors(kinds)), "pass_conditions": conds,
                       "stop_on_target": draw(st.booleans())})
    return {"id": "prop", "name": "prop", "version": "t", "source_urls": [],
            "verified_at": "2026-01-01", "initial_balance": START,
            "calendar": {"timezone": "UTC"}, "phases": phases}


def _days(raw, scale: float = 1.0):
    """(pnl, adverse, units) per day; adverse = realised loss + extra floating dip."""
    out = []
    for d in raw:
        pnl = np.array([t[0] for t in d], dtype=float) * scale
        adv = np.array([max(0.0, -t[0]) + t[1] for t in d], dtype=float) * scale
        out.append((pnl, adv, np.ones(len(d))))
    return out


def _book(days) -> DayBook:
    counts = np.array([len(d[0]) for d in days])
    return DayBook(days=np.arange(len(days)).astype("datetime64[D]"),
                   offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                   units=np.ones(int(counts.sum())),
                   pnl_per_unit=np.concatenate([d[0] for d in days] + [np.zeros(0)]),
                   adverse_per_unit=np.concatenate([d[1] for d in days] + [np.zeros(0)]),
                   intratrade=IntratradeModel.MAE)


def _scale(spec: dict, k: float) -> dict:
    out = {**spec, "initial_balance": spec["initial_balance"] * k, "phases": []}
    for ph in spec["phases"]:
        fl = [{**f, "amount": f["amount"] * k,
               **({"lock_offset": None if f["lock_offset"] is None else f["lock_offset"] * k}
                  if "lock_offset" in f else {})} for f in ph["floors"]]
        pc = [{**c, "amount": c["amount"] * k} if c["type"] == "profit_target" else c
              for c in ph["pass_conditions"]]
        out["phases"].append({**ph, "floors": fl, "pass_conditions": pc})
    return out


# ─── differential: reference engine == vectorised engine ─────────────────────


@SETTINGS
@given(spec=rulesets(), raw=history)
def test_vectorised_engine_matches_reference(spec, raw):
    rs = RulesetSpec.model_validate(spec)
    days = _days(raw)
    horizon = len(days)
    ref = run_path(rs, days, max_days=horizon)
    res = simulate(rs, _book(days), np.arange(horizon)[None, :], np.array([1.0]),
                   max_eval_days=horizon)
    lane = res.lane(0, 0)
    # running out of history is a timeout in the simulator, "incomplete" in a replay
    want_outcome = Outcome.TIMEOUT if ref.outcome is Outcome.INCOMPLETE else ref.outcome
    assert lane["outcome"] == want_outcome
    for f in ("fail_rule", "phase_reached", "days_used", "consistency_delay_days",
              "halted_days"):
        assert lane[f] == getattr(ref, f), f


# ─── invariants of the reference engine ──────────────────────────────────────


@SETTINGS
@given(spec=rulesets(kinds=("static",), max_phases=1), raw=history)
def test_never_below_a_static_floor_without_a_breach(spec, raw):
    """Every end-of-day balance of a path that did not fail is on the right side of the
    static floor, so a breach can never go unreported."""
    rs = RulesetSpec.model_validate(spec)
    r = run_path(rs, _days(raw))
    if r.outcome in (Outcome.FAIL_MAX_LOSS, Outcome.FAIL_DAILY_LOSS):
        return
    for f in spec["phases"][0]["floors"]:
        floor_c = round((START - f["amount"]) * 100)
        for bal in r.eod_balances:
            bal_c = round(bal * 100)
            assert bal_c > floor_c if f["breach_on_touch"] else bal_c >= floor_c


@SETTINGS
@given(spec=rulesets(max_phases=1), raw=history)
def test_a_pass_respects_min_trading_days(spec, raw):
    rs = RulesetSpec.model_validate(spec)
    days = _days(raw)
    r = run_path(rs, days)
    if r.outcome is not Outcome.PASSED:
        return
    traded = sum(len(d[0]) > 0 for d in days[:r.days_used])
    need = [c["days"] for c in spec["phases"][0]["pass_conditions"]
            if c["type"] == "min_trading_days"]
    assert traded >= max(need, default=1)


@SETTINGS
@given(spec=rulesets(), raw=history, k=st.integers(2, 9))
def test_scaling_money_by_k_leaves_outcomes_unchanged(spec, raw, k):
    """Scaling every trade and every money threshold by the same factor is a change of
    currency unit; nothing about the outcome may change."""
    a = run_path(RulesetSpec.model_validate(spec), _days(raw))
    b = run_path(RulesetSpec.model_validate(_scale(spec, k)), _days(raw, scale=k))
    for f in ("outcome", "fail_rule", "phase_reached", "days_used", "phase_pass_days",
              "consistency_delay_days", "halted_days"):
        assert getattr(a, f) == getattr(b, f), f
    np.testing.assert_allclose(np.array(b.eod_balances), np.array(a.eod_balances) * k)


@SETTINGS
@given(spec=rulesets(kinds=("static", "daily"), consistency=False, max_phases=1),
       raw=history, edge=st.integers(0, 20_000).map(lambda c: c / 100))
def test_more_edge_never_hurts_under_static_and_daily_rules(spec, raw, edge):
    """Adding the same non-negative amount to every trade (realised losses only, no extra
    dip) dominates the original path: a pass stays a pass, no later than before."""
    for ph in spec["phases"]:
        for f in ph["floors"]:
            f["effect"] = "fail"  # a halt can end a day early, which breaks dominance
    rs = RulesetSpec.model_validate(spec)
    base_raw = [[(t[0], 0.0) for t in d] for d in raw]
    better_raw = [[(t[0] + edge, 0.0) for t in d] for d in raw]
    base, better = run_path(rs, _days(base_raw)), run_path(rs, _days(better_raw))
    if base.outcome is Outcome.PASSED:
        assert better.outcome is Outcome.PASSED
        assert better.days_used <= base.days_used
    if better.outcome in (Outcome.FAIL_MAX_LOSS, Outcome.FAIL_DAILY_LOSS):
        assert base.outcome in (Outcome.FAIL_MAX_LOSS, Outcome.FAIL_DAILY_LOSS)
        assert base.days_used <= better.days_used
