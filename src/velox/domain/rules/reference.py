"""Reference (single-path, plain Python) rule engine.

This is the readable source of truth for rule semantics. ``velox replay`` uses
it, and it is the oracle that the vectorised Monte Carlo engine must match
outcome-for-outcome (see ``tests/unit/test_engine_parity.py``).

Per trade, equity is modelled as falling from the pre-trade balance to a trough
(``balance - adverse``) and then settling at ``balance + pnl``. Floor rules that
include floating P&L are checked against the trough; the first floor hit as
equity falls is the one with the highest level. A position that hits a floor is
assumed liquidated exactly at that floor.

Per day: reset the daily-loss reference, run trades, then update the EOD
trailing peak. Evaluation pass conditions are checked after every trade (when
the phase has ``stop_on_target``) and at the end of each day. Passing a phase
starts the next one on a fresh account the following trading day. After the
last evaluation phase, the optional funded stage runs for ``funded_days``
trading days, taking payouts at day ends under its payout policy.
``run_funded_path`` runs that funded stage alone, optionally resuming an
existing account from a :class:`FundedStartState`.

The day-end lifecycle (``Account.close_day``, then
:func:`velox.domain.rules.lifecycle.day_end`: phase passes, timeouts, funded
breaches, payouts) is shared with the vectorised engine, run here on a single
lane; only the per-trade loop below is implemented separately in each engine.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from velox.domain.outcomes import (
    FUNDED_OUTCOMES,
    NONE,
    OUTCOMES,
    FailReason,
    FundedOutcome,
    Outcome,
)
from velox.domain.rules.lifecycle import DayFlags, StagePlan, day_end
from velox.domain.rules.spec import (
    FLOOR_TYPES,
    Account,
    FundedStartState,
    PhaseSpec,
    RulesetSpec,
)


@dataclass
class PathResult:
    outcome: Outcome
    phase_reached: int                 # index of the evaluation phase the path ended in
    days_used: int                     # evaluation trading days consumed (all phases)
    phase_pass_days: list[int]         # cumulative day count at which each phase passed
    consistency_delay_days: int        # days between first hitting the target and passing
    fail_rule: str | None = None
    halted_days: int = 0               # evaluation days cut short by a halt_day rule
    # EOD balance per day of the evaluation (all phases), or of the funded stage when the
    # path starts funded (instant funding or a resumed account)
    eod_balances: list[float] = field(default_factory=list)
    # funded stage (only when the evaluation passed and a funded spec + horizon are given)
    funded_outcome: FundedOutcome | None = None
    funded_days_used: int = 0
    funded_fail_rule: str | None = None
    n_payouts: int = 0
    gross_payouts: float = 0.0
    trader_payouts: float = 0.0        # split x gross (fee refunds are added by the caller)
    first_payout_day: int | None = None  # funded day of the first payout in this run
    first_payout_gross: float = 0.0      # gross amount of that payout


DayTrades = tuple[np.ndarray, np.ndarray, np.ndarray]  # (pnl, adverse, units) for one day


@dataclass
class _DayEnd:
    fail_rule: str | None = None
    fail_reason: FailReason | None = None
    halted: bool = False
    passed_intraday: bool = False


def _run_day(floors, phase: PhaseSpec | None, acct: Account, day: DayTrades) -> _DayEnd:
    pnl, adverse, units = day
    acct.day_start_balance = acct.balance
    acct.day_pnl = 0.0
    acct.traded_today = False

    for p, adv, u in zip(pnl, adverse, units, strict=True):
        if u <= 0:  # sizing rounded this trade away
            continue
        acct.traded_today = True
        start = acct.balance
        trough = start - adv
        settle = start + p

        hit = None  # (rule, liquidation balance)
        floating = [r for r in floors if r.includes_floating and r.breached(trough, acct)]
        if floating:
            rule = max(floating, key=lambda r: r.floor(acct))
            hit = (rule, float(rule.floor(acct)))
        else:
            closing = [r for r in floors if not r.includes_floating and r.breached(settle, acct)]
            if closing:
                hit = (max(closing, key=lambda r: r.floor(acct)), settle)

        halted = False
        if hit is None:
            acct.balance = settle
        else:
            rule, liquidated_at = hit
            acct.balance = liquidated_at
            if rule.effect == "fail":
                acct.day_pnl = acct.balance - acct.day_start_balance
                return _DayEnd(rule.type, rule.reason)
            halted = True  # halt_day: liquidated at the floor, locked out for the day

        acct.day_pnl = acct.balance - acct.day_start_balance
        acct.equity_peak = max(acct.equity_peak, acct.balance)

        if halted:
            # liquidation can still breach a deeper floor (e.g. max loss below DLL)
            fails = [r for r in floors if r.effect == "fail" and r.breached(acct.balance, acct)]
            if fails:
                rule = max(fails, key=lambda r: r.floor(acct))
                return _DayEnd(rule.type, rule.reason)
            return _DayEnd(halted=True)

        if phase is not None and phase.stop_on_target and phase.pass_ok(acct):
            return _DayEnd(passed_intraday=True)
    return _DayEnd()


def run_path(
    ruleset: RulesetSpec,
    days: Iterable[DayTrades],
    *,
    max_days: int | None = None,
    funded_days: int | None = None,
    payout_cap: float | None = None,
) -> PathResult:
    """Run one path. ``days`` is consumed lazily; a caller can keep iterating it
    afterwards to start a new attempt on the following day."""
    plan = StagePlan.from_spec(ruleset, max_eval_days=max_days, funded_days=funded_days or 0,
                               payout_cap=payout_cap)
    return _run(plan, iter(days))


def run_funded_path(
    ruleset: RulesetSpec,
    days: Iterable[DayTrades],
    start: FundedStartState | None = None,
    *,
    funded_days: int,
    payout_cap: float | None = None,
) -> PathResult:
    """Run only the funded stage, from ``start`` (an existing account) or fresh.

    The evaluation counts as already passed: ``outcome`` is PASSED with no
    evaluation days. ``n_payouts`` and the payout amounts count only payouts taken
    during this run, not ``start.payouts_taken``."""
    if funded_days < 1:
        raise ValueError("funded_days must be at least 1")
    if ruleset.funded is None:
        raise ValueError(f"'{ruleset.id}' has no funded stage to start from")
    plan = StagePlan.from_spec(ruleset, max_eval_days=0, funded_days=funded_days,
                               payout_cap=payout_cap,
                               start=start if start is not None
                               else FundedStartState(balance=ruleset.funded_start))
    return _run(plan, iter(days))


_LANE = np.zeros(1, dtype=np.int64)  # the single lane's index


def _run(plan: StagePlan, it: Iterator[DayTrades]) -> PathResult:
    """Run one lane through the shared stage lifecycle, one day at a time, stopping
    as soon as the path ends (so ``it`` is not read past its last used day)."""
    lanes = plan.start_lanes(1)
    phase_pass_days: list[int] = []
    eod_balances: list[float] = []
    stage = int(lanes.stage[0])
    starts_funded = plan.first_stage == plan.FUNDED
    if stage != plan.DONE:
        for day in it:
            acct = lanes.acct.scalar(0)
            end = _run_day(plan.floors(stage), plan.phase(stage), acct, day)
            failed = end.fail_rule is not None
            traded = bool(acct.close_day()) if not failed else False
            lanes.acct.put(_LANE, acct)
            if (stage == plan.FUNDED) == starts_funded:  # the stage the run started in
                eod_balances.append(float(acct.balance))
            passed = day_end(plan, lanes, _LANE, np.array([stage]), DayFlags.one(
                failed=failed, halted=end.halted, passed=end.passed_intraday,
                fail_reason=end.fail_reason, fail_rule=end.fail_rule, traded=traded))
            if len(passed):
                phase_pass_days.append(int(lanes.days_used[0]))
            stage = int(lanes.stage[0])
            if stage == plan.DONE:
                break
    return _decode(plan, lanes, phase_pass_days, eod_balances)


def _decode(plan: StagePlan, lanes, phase_pass_days: list[int],
            eod_balances: list[float]) -> PathResult:
    outcome = OUTCOMES[int(lanes.outcome[0])]
    stage = int(lanes.stage[0])
    phase_reached = (stage if outcome is Outcome.INCOMPLETE else int(lanes.phase_reached[0]))
    fo = int(lanes.f_outcome[0])
    gross = float(lanes.gross[0])
    return PathResult(
        outcome=outcome, phase_reached=phase_reached, days_used=int(lanes.days_used[0]),
        phase_pass_days=phase_pass_days, consistency_delay_days=int(lanes.delay[0]),
        fail_rule=_floor(lanes.fail_rule[0]), halted_days=int(lanes.halted_days[0]),
        eod_balances=eod_balances,
        funded_outcome=None if fo == NONE else FUNDED_OUTCOMES[fo],
        funded_days_used=int(lanes.f_days[0]), funded_fail_rule=_floor(lanes.f_fail_rule[0]),
        n_payouts=int(lanes.acct.payouts[0] - lanes.payouts_before[0]),
        gross_payouts=gross,
        trader_payouts=gross * plan.funded.payout.split if plan.funded is not None else 0.0,
        first_payout_day=(None if int(lanes.first_pay_day[0]) == NONE
                          else int(lanes.first_pay_day[0])),
        first_payout_gross=float(lanes.first_pay_gross[0]),
    )


def _floor(code) -> str | None:
    return None if int(code) == NONE else FLOOR_TYPES[int(code)]
