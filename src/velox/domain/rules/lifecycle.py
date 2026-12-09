"""Stage lifecycle: which stage each simulated account is in, and how it moves on.

Both rule engines use this one module for everything that happens at a day end
after the trades have run: a failed evaluation ends the path, a passed phase
starts the next phase (or the funded stage) on a fresh account, an evaluation
that runs out of days times out, and a funded account breaches, takes payouts
or reaches the end of its horizon. Only the per-trade loop is written twice
(``reference._run_day`` and ``engine._run_day_group``).

Everything works on *lanes*: one array element per simulated account. The
vectorised engine runs many lanes; the reference engine runs one.

Stages are numbered: ``0 .. n_phases - 1`` are the evaluation phases,
``plan.FUNDED`` (= ``n_phases``) is the funded stage and ``plan.DONE``
(= ``n_phases + 1``) means the path has ended. Stage moves follow the explicit
:data:`TRANSITIONS` table; a move it does not list raises
:class:`IllegalTransition`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from velox.domain.outcomes import (
    FAIL_OUTCOME,
    FUNDED_CODE,
    NONE,
    OUTCOME_CODE,
    FundedOutcome,
    Outcome,
)
from velox.domain.rules.spec import (
    FLOOR_CODE,
    Account,
    FundedSpec,
    FundedStartState,
    PhaseSpec,
    RulesetSpec,
)

_O, _FO = OUTCOME_CODE, FUNDED_CODE
FAIL_CODE = {reason: _O[o] for reason, o in FAIL_OUTCOME.items()}  # FailReason -> outcome code

# ─── Transition table ─────────────────────────────────────────────────────────
# (kind of stage, event) -> where the account goes. "next" is the next evaluation
# phase, else the funded stage (when one is simulated), else the end.
EVALUATION, FUNDED_STAGE, ENDED = "evaluation", "funded", "ended"
TRANSITIONS: dict[tuple[str, str], str] = {
    (EVALUATION, "failed"): ENDED,
    (EVALUATION, "timed_out"): ENDED,
    (EVALUATION, "passed"): "next",
    (FUNDED_STAGE, "breached"): ENDED,
    (FUNDED_STAGE, "survived"): ENDED,
    (FUNDED_STAGE, "retired"): ENDED,
}


class IllegalTransition(RuntimeError):
    """A stage move that :data:`TRANSITIONS` does not allow (a lifecycle bug)."""


@dataclass(frozen=True)
class StagePlan:
    """The stages one run goes through, and the limits that end them."""

    phases: tuple[PhaseSpec, ...]
    funded: FundedSpec | None        # None when no funded stage is simulated
    max_eval_days: int | None        # evaluation trading days over all phases; None = no cap
    funded_days: int                 # funded horizon in trading days
    payout_cap: float | None
    basis: float                     # account size (pct amounts refer to it)
    funded_start: float              # funded stage starting balance
    first_account: Account           # scalar account the first stage starts on
    first_stage: int

    @classmethod
    def from_spec(cls, spec: RulesetSpec, *, max_eval_days: int | None, funded_days: int,
                  payout_cap: float | None = None,
                  start: FundedStartState | None = None) -> StagePlan:
        """Raises ``ValueError`` when ``start`` is given but no funded stage is simulated,
        or when ``start`` is already beyond a funded fail floor."""
        funded = spec.funded if funded_days else None
        n = len(spec.phases)
        if not n and funded is None:
            raise ValueError(f"'{spec.id}' is funded from day 1 (no evaluation phases), so "
                             "it needs funded_days >= 1")
        if start is not None:
            if funded is None:
                raise ValueError("starting from a funded state needs a funded stage and "
                                 "funded_days >= 1")
            if max_eval_days:
                raise ValueError("max_eval_days must be 0 when starting from a funded state")
            first, acct = n, spec.funded_account(start)
        elif not n:  # instant funding: the evaluation is skipped, not failed
            first, acct = n, spec.funded_account()
        else:
            basis = spec.initial_balance
            first, acct = 0, Account.fresh(basis, basis)
        return cls(tuple(spec.phases), funded, max_eval_days, funded_days, payout_cap,
                   spec.initial_balance, spec.funded_start, acct, first)

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    @property
    def FUNDED(self) -> int:  # noqa: N802 - a stage number, read like a constant
        return self.n_phases

    @property
    def DONE(self) -> int:  # noqa: N802
        return self.n_phases + 1

    def kind(self, stage: int) -> str:
        if stage < self.n_phases:
            return EVALUATION
        return FUNDED_STAGE if stage == self.FUNDED else ENDED

    def floors(self, stage: int):
        return self.funded.floors if stage == self.FUNDED else self.phases[stage].floors

    def phase(self, stage: int) -> PhaseSpec | None:
        return self.phases[stage] if stage < self.n_phases else None

    def target(self, stage: int, event: str) -> int:
        """The stage a lane in ``stage`` moves to on ``event`` (see :data:`TRANSITIONS`)."""
        to = TRANSITIONS.get((self.kind(stage), event))
        if to is None:
            raise IllegalTransition(f"no transition from {self.kind(stage)} stage {stage} "
                                    f"on '{event}'")
        if to == ENDED:
            return self.DONE
        if stage + 1 < self.n_phases:
            return stage + 1
        return self.FUNDED if self.funded is not None else self.DONE

    def start_lanes(self, n: int) -> Lanes:
        """``n`` lanes at the start of the run."""
        resumed = self.first_stage == self.FUNDED
        lanes = Lanes(
            acct=self.first_account.repeat(n),
            stage=np.full(n, self.first_stage, dtype=np.int64),
            outcome=np.full(n, _O[Outcome.PASSED if resumed else Outcome.INCOMPLETE]),
            fail_rule=np.full(n, NONE),
            phase_reached=np.full(n, max(self.n_phases - 1, 0) if resumed else 0,
                                  dtype=np.int64),
            days_used=np.zeros(n, dtype=np.int64),
            delay=np.zeros(n, dtype=np.int64),
            halted_days=np.zeros(n, dtype=np.int64),
            f_outcome=np.full(n, _FO[FundedOutcome.INCOMPLETE] if resumed else NONE),
            f_fail_rule=np.full(n, NONE),
            f_days=np.zeros(n, dtype=np.int64),
            gross=np.zeros(n),
            payouts_before=np.zeros(n, dtype=np.int64),
            first_pay_day=np.full(n, NONE, dtype=np.int64),
            first_pay_gross=np.zeros(n),
        )
        lanes.payouts_before[:] = lanes.acct.payouts
        return lanes


@dataclass
class Lanes:
    """Per-lane state of a run: the account, its stage and the result tallies."""

    acct: Account
    stage: np.ndarray
    outcome: np.ndarray         # OUTCOME_CODE
    fail_rule: np.ndarray       # FLOOR_CODE, NONE = none
    phase_reached: np.ndarray
    days_used: np.ndarray       # evaluation trading days, all phases
    delay: np.ndarray           # consistency delay days
    halted_days: np.ndarray
    f_outcome: np.ndarray       # FUNDED_CODE, NONE = never funded
    f_fail_rule: np.ndarray
    f_days: np.ndarray
    gross: np.ndarray           # gross payouts taken in this run
    payouts_before: np.ndarray  # payouts already taken when the funded stage started
    first_pay_day: np.ndarray   # funded day of the run's first payout, NONE = none yet
    first_pay_gross: np.ndarray  # gross amount of that payout


@dataclass
class DayFlags:
    """Per-lane results of one simulated day (the per-trade loop's output)."""

    failed: np.ndarray     # a fail rule was hit
    halted: np.ndarray     # a halt_day rule stopped trading for the day
    passed: np.ndarray     # all pass conditions held intraday (stop_on_target)
    fail_code: np.ndarray  # OUTCOME_CODE of the failure, NONE otherwise
    fail_rule: np.ndarray  # FLOOR_CODE of the failing rule, NONE otherwise
    traded: np.ndarray     # completed the day with >= 1 executed trade (and did not fail)

    @classmethod
    def empty(cls, n: int) -> DayFlags:
        return cls(*(np.zeros(n, dtype=bool) for _ in range(3)), np.full(n, NONE),
                   np.full(n, NONE), np.zeros(n, dtype=bool))

    @classmethod
    def one(cls, *, failed=False, halted=False, passed=False, fail_reason=None,
            fail_rule: str | None = None, traded=False) -> DayFlags:
        """Flags for a single lane, from the reference engine's day result."""
        return cls(np.array([failed]), np.array([halted]), np.array([passed]),
                   np.array([FAIL_CODE[fail_reason] if fail_reason is not None else NONE]),
                   np.array([FLOOR_CODE[fail_rule] if fail_rule is not None else NONE]),
                   np.array([bool(traded)]))

    def put(self, idx: np.ndarray, other: DayFlags) -> None:
        for f in fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)


def day_end(plan: StagePlan, lanes: Lanes, active: np.ndarray, open_stage: np.ndarray,
            today: DayFlags) -> np.ndarray:
    """Apply the day-end lifecycle to the ``active`` lanes, which were in ``open_stage``
    when the day opened and whose accounts are already closed for the day
    (:meth:`Account.close_day`). Updates ``lanes`` in place.

    Returns the lanes that passed an evaluation phase today."""
    st, stage, n = lanes.acct, lanes.stage, plan.n_phases
    failed = today.failed

    # ── evaluation lanes ──
    ev = active[open_stage < n]
    lanes.days_used[ev] += 1
    ev_fail = ev[failed[ev]]
    lanes.outcome[ev_fail] = today.fail_code[ev_fail]
    lanes.fail_rule[ev_fail] = today.fail_rule[ev_fail]
    lanes.phase_reached[ev_fail] = stage[ev_fail]
    _move(plan, stage, ev_fail, "failed")
    ev = ev[~failed[ev]]
    lanes.halted_days[ev] += today.halted[ev]

    passed_any = []
    ev_stage = stage[ev].copy()  # snapshot: a lane passes at most one phase per day
    for s in range(n):
        ls = ev[ev_stage == s]
        if not len(ls):
            continue
        a = st.take(ls)
        ok, d = plan.phases[s].end_day(a, lanes.days_used[ls], today.passed[ls],
                                       today.traded[ls])
        st.target_day[ls] = a.target_day  # the only fields end_day writes
        st.profitable_days[ls] = a.profitable_days
        lanes.delay[ls] += d
        pl = ls[ok]
        if not len(pl):
            continue
        passed_any.append(pl)
        to = plan.target(s, "passed")
        if s == n - 1:
            lanes.outcome[pl] = _O[Outcome.PASSED]
            lanes.phase_reached[pl] = s
        stage[pl] = to
        if to == plan.FUNDED:
            st.reset(pl, plan.funded_start)
            lanes.f_outcome[pl] = _FO[FundedOutcome.INCOMPLETE]
            lanes.payouts_before[pl] = 0
        elif to < n:
            st.reset(pl, plan.basis)

    still = ev[stage[ev] < n]
    over = (lanes.days_used[still] >= plan.max_eval_days if plan.max_eval_days is not None
            else np.zeros(len(still), dtype=bool))
    for s, phase in enumerate(plan.phases):
        if phase.max_trading_days is not None:
            over |= (stage[still] == s) & (st.days_in_phase[still] >= phase.max_trading_days)
    if over.any():
        to = still[over]
        lanes.outcome[to] = _O[Outcome.TIMEOUT]
        lanes.phase_reached[to] = stage[to]
        _move(plan, stage, to, "timed_out")

    # ── funded lanes (those that were funded when the day opened) ──
    fl = active[open_stage == plan.FUNDED]
    if len(fl):
        lanes.f_days[fl] += 1
        br = fl[failed[fl]]
        lanes.f_outcome[br] = _FO[FundedOutcome.BREACHED]
        lanes.f_fail_rule[br] = today.fail_rule[br]
        _move(plan, stage, br, "breached")
        fl = fl[~failed[fl]]
        a = st.take(fl)
        paid = plan.funded.payout.settle_day(a, today.traded[fl], plan.payout_cap)
        lanes.gross[fl] += paid
        first = fl[(paid > 0) & (lanes.first_pay_day[fl] == NONE)]
        lanes.first_pay_day[first] = lanes.f_days[first]
        lanes.first_pay_gross[first] = lanes.gross[first]
        st.put(fl, a)
        ret = fl[plan.funded.payout.retired(a)]
        lanes.f_outcome[ret] = _FO[FundedOutcome.RETIRED]
        _move(plan, stage, ret, "retired")
        fl = fl[stage[fl] == plan.FUNDED]
        fin = fl[lanes.f_days[fl] >= plan.funded_days]
        lanes.f_outcome[fin] = _FO[FundedOutcome.SURVIVED]
        _move(plan, stage, fin, "survived")

    return np.concatenate(passed_any) if passed_any else np.zeros(0, dtype=np.int64)


def _move(plan: StagePlan, stage: np.ndarray, idx: np.ndarray, event: str) -> None:
    """Move the lanes at ``idx`` on ``event``, one table lookup per distinct stage."""
    if not len(idx):
        return
    for s in np.unique(stage[idx]):
        sel = idx[stage[idx] == s]
        stage[sel] = plan.target(int(s), event)
