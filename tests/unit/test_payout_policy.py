"""Payout policies as data: the condition list, and the older flat fields that
compile into it (existing presets and users' custom presets must keep loading,
with unchanged results)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from velox.domain.outcomes import FUNDED_OUTCOMES, FundedOutcome
from velox.domain.rules.spec import (
    AmountLimits,
    FundedStartState,
    MinDaysSincePayout,
    MinWinningDays,
    PayoutPolicy,
    RulesetSpec,
)
from velox.presets import list_presets, load_preset


def test_flat_fields_compile_to_conditions():
    flat = PayoutPolicy(split=0.9, min_winning_days=5, winning_day_threshold=150,
                        max_share=0.5, max_amount=5000)
    assert flat.conditions == [
        MinWinningDays(days=5, threshold=150),
        AmountLimits(max_share=0.5, max_amount=5000),
    ]
    assert PayoutPolicy(split=0.8, min_days_between=10).conditions == [
        MinDaysSincePayout(days=10)]
    assert PayoutPolicy(split=0.8).conditions == []


def test_flat_and_condition_forms_are_the_same_rule_set():
    topstep = load_preset("topstep-50k")
    doc = topstep.model_dump(mode="json")
    rewritten = RulesetSpec.model_validate(doc)  # the dump is already in condition form
    assert "conditions" in doc["funded"]["payout"]
    assert rewritten == topstep and rewritten.content_hash() == topstep.content_hash()


def test_every_bundled_preset_round_trips():
    for spec in list_presets():
        assert RulesetSpec.model_validate(spec.model_dump(mode="json")) == spec


def test_one_winning_day_rule_per_policy():
    with pytest.raises(ValidationError, match="min_winning_days"):
        PayoutPolicy(split=0.8, conditions=[{"type": "min_winning_days", "days": 2},
                                            {"type": "min_winning_days", "days": 3}])


def test_unknown_condition_is_rejected():
    with pytest.raises(ValidationError):
        PayoutPolicy(split=0.8, conditions=[{"type": "lucky_day"}])


def test_winning_day_threshold_as_pct_of_account_size():
    c = MinWinningDays(days=3, threshold_pct=0.002)
    assert c.threshold_value(50_000) == pytest.approx(100.0)


def test_retired_is_appended_so_existing_codes_do_not_move():
    assert FUNDED_OUTCOMES[:3] == (FundedOutcome.BREACHED, FundedOutcome.SURVIVED,
                                   FundedOutcome.INCOMPLETE)
    assert FUNDED_OUTCOMES[-1] is FundedOutcome.RETIRED


def test_start_state_carries_payout_progress():
    spec = load_preset("topstep-50k")
    state = FundedStartState(balance=1500, payouts_taken=1, withdrawn_total=800,
                             best_day=600, best_day_since_payout=400,
                             balance_after_last_payout=900)
    a = spec.funded_account(state)
    assert (a.withdrawn_total, a.best_closed, a.best_since_payout, a.payout_base) == \
        (800, 600, 400, 900)
    assert a.lifetime_profit == 1500 - spec.funded_start + 800
    fresh = spec.funded_account(FundedStartState(balance=500))
    assert fresh.payout_base == spec.funded_start and fresh.best_closed == -np.inf


@pytest.mark.parametrize(("fields", "message"), [
    (dict(balance=100, best_day=200, best_day_since_payout=300), "best_day_since_payout"),
    (dict(balance=100, withdrawn_total=50), "payouts_taken is 0"),
])
def test_inconsistent_payout_progress_is_rejected(fields, message):
    with pytest.raises(ValidationError, match=message):
        FundedStartState(**fields)


def test_a_retired_account_cannot_be_resumed():
    spec = load_preset("topstep-50k")
    capped = spec.model_copy(update={"funded": spec.funded.model_copy(update={
        "payout": spec.funded.payout.model_copy(update={"max_payouts": 2})})})
    with pytest.raises(ValueError, match="retired"):
        capped.funded_account(FundedStartState(balance=100, payouts_taken=2,
                                               withdrawn_total=1000))
