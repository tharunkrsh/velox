"""Property-based tests (Hypothesis) of payout conditions.

The payout step (``PayoutPolicy.settle_day``) is driven day by day on a scalar
account, so every payout can be checked against the state just before it.
Derandomised with no example database, as in ``test_rule_properties``.
"""

from __future__ import annotations

import copy

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from velox.domain.rules.spec import Account, PayoutPolicy, cents

SETTINGS = settings(max_examples=300, deadline=None, database=None, derandomize=True,
                    suppress_health_check=[HealthCheck.too_slow])
START = 10_000.0

day_pnl = st.integers(min_value=-80_000, max_value=150_000).map(lambda c: c / 100)
history = st.lists(day_pnl, min_size=1, max_size=40)


def _days(policy: PayoutPolicy, pnls):
    """Yield (account before the payout step, gross paid, account after) per day."""
    a = Account.fresh(START, START)
    for pnl in pnls:
        a.day_start_balance = a.balance
        a.balance += pnl
        a.day_pnl, a.traded_today = pnl, True
        traded = a.close_day()
        before = copy.deepcopy(a)
        gross = float(policy.settle_day(a, traded))
        yield before, gross, a


@SETTINGS
@given(pnls=history, buffer_pct=st.sampled_from([0.01, 0.03, 0.05]),
       first=st.sampled_from([None, 0, 2]), days=st.integers(0, 5))
def test_buffer_always_stays_in_the_account(pnls, buffer_pct, first, days):
    policy = PayoutPolicy(split=0.8, conditions=[
        {"type": "profit_buffer", "pct": buffer_pct},
        {"type": "min_days_since_payout", "days": days, "first_days": first}])
    for _, gross, after in _days(policy, pnls):
        if gross > 0:
            assert cents(after.balance) >= cents(START * (1 + buffer_pct))


@SETTINGS
@given(pnls=history, share=st.sampled_from([0.25, 0.4, 0.5]),
       window=st.sampled_from(["lifetime", "since_payout"]),
       denominator=st.sampled_from(["total_profit", "positive_days_profit"]))
def test_no_payout_while_consistency_fails(pnls, share, window, denominator):
    policy = PayoutPolicy(split=0.8, conditions=[
        {"type": "payout_consistency", "max_share": share, "window": window,
         "denominator": denominator}])
    for before, gross, after in _days(policy, pnls):
        if gross <= 0:
            continue
        if window == "lifetime":
            best = before.best_closed
            denom = (before.balance - START + before.withdrawn_total
                     if denominator == "total_profit" else before.pos_closed)
        else:
            best = before.best_since_payout
            denom = (before.balance - before.payout_base if denominator == "total_profit"
                     else before.pos_since_payout)
        assert best <= 0 or cents(best) <= cents(share * denom)
        # the payout restarts the since-payout window and adds to the lifetime total
        assert after.best_since_payout == -np.inf and after.payout_base == after.balance
        assert after.withdrawn_total == before.withdrawn_total + gross


@SETTINGS
@given(pnls=history, sched=st.lists(st.integers(50, 3000).map(float), min_size=1, max_size=4))
def test_each_payout_respects_its_cap_in_the_ladder(pnls, sched):
    policy = PayoutPolicy(split=0.5, conditions=[
        {"type": "amount_limits", "max_amount_schedule": sched}])
    for before, gross, _ in _days(policy, pnls):
        if gross > 0:
            assert gross <= sched[min(before.payouts, len(sched) - 1)]
            # never more than the profit, at cent resolution (payouts are whole cents)
            assert cents(gross) <= cents(before.balance - START)
            assert abs(gross * 100 - round(gross * 100)) < 1e-6  # whole cents
