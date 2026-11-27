"""Declarative prop-firm rule specifications.

Rules are data: a preset YAML file compiles to a :class:`RulesetSpec`. Each rule
is a *pure function of the account state*, written with NumPy operations so the
same method works on a scalar :class:`Account` (reference engine) and on an
array-valued lane view (vectorised Monte Carlo engine). One implementation of
the rule maths serves both engines.

Rule families:

* **Floor rules**: a balance/equity level that must not be breached
  (static max loss, EOD trailing, intraday trailing, daily loss).
* **Pass conditions**: must all hold for an evaluation phase to pass
  (profit target, minimum trading days, best-day consistency).
* **Funded stage**: an optional final stage with its own floors and a payout
  policy, simulated for a fixed horizon to value a passed evaluation.

Amounts are absolute (``amount``) or a fraction of the account size (``pct``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, fields
from typing import Annotated, ClassVar, Literal, get_args

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from velox.domain.calendar import SessionCalendar
from velox.domain.outcomes import NONE, FailReason

# ─── Account state (read by rules, mutated only by the engines) ───────────────


@dataclass
class Account:
    """Account state for one stage: scalars for one path (reference engine), or
    one NumPy array per field across lanes (vectorised engine, see :meth:`lanes`).
    """

    initial: float             # stage starting balance (Topstep XFA starts at 0)
    basis: float               # account size that pct amounts refer to
    balance: float
    day_start_balance: float
    eod_peak: float            # max(initial, completed days' closing balances)
    equity_peak: float         # max(initial, balances after each trade close)
    day_pnl: float = 0.0
    traded_today: bool = False
    trading_days: int = 0      # completed days with >= 1 executed trade
    best_closed: float = -np.inf   # best completed day P&L
    pos_closed: float = 0.0        # sum of positive completed days
    payouts: int = 0               # funded stage: payouts taken so far
    days_since_payout: int = 0     # funded stage: trading days since stage start / last payout
    wins_since_payout: int = 0     # funded stage: winning days since stage start / last payout
    target_day: int = NONE         # evaluation: day count when the profit target was first met

    @classmethod
    def fresh(cls, initial: float, basis: float) -> Account:
        return cls(initial, basis, initial, initial, initial, initial)

    # ── lane form: every field is an array over lanes ──

    @classmethod
    def lanes(cls, n: int, initial: float, basis: float) -> Account:
        """``n`` fresh accounts as one array-valued Account."""
        return cls.fresh(initial, basis).repeat(n)

    def repeat(self, n: int) -> Account:
        """``n`` copies of this scalar account as one array-valued Account."""
        return Account(**{f: np.full(n, getattr(self, f)) for f in _ACCOUNT_FIELDS})

    def take(self, idx: np.ndarray, **override) -> Account:
        """Copy of the lanes at ``idx``; ``override`` supplies already-sliced fields."""
        return Account(**{f: getattr(self, f)[idx] for f in _ACCOUNT_FIELDS if f not in override},
                       **override)

    def put(self, idx: np.ndarray, other: Account) -> None:
        """Write ``other`` (lanes or a scalar account) into the lanes at ``idx``."""
        for f in _ACCOUNT_FIELDS:
            getattr(self, f)[idx] = getattr(other, f)

    def reset(self, idx: np.ndarray, initial: float) -> None:
        """Start the lanes at ``idx`` on a fresh account (new stage)."""
        self.put(idx, Account.fresh(initial, self.basis[idx]))

    def close_day(self, keep=True):
        """End-of-day bookkeeping, for lanes where ``keep`` (failed lanes are frozen).

        Returns whether each kept account traded today."""
        traded = self.traded_today & keep
        self.best_closed = np.where(traded, np.maximum(self.best_closed, self.day_pnl),
                                    self.best_closed)
        self.pos_closed = np.where(traded, self.pos_closed + np.maximum(self.day_pnl, 0.0),
                                   self.pos_closed)
        self.trading_days = self.trading_days + traded
        self.traded_today = np.zeros_like(self.traded_today)
        self.eod_peak = np.where(keep, np.maximum(self.eod_peak, self.balance), self.eod_peak)
        return traded

    @property
    def profit(self):
        return self.balance - self.initial

    @property
    def best_day_incl_today(self):
        return np.where(self.traded_today, np.maximum(self.best_closed, self.day_pnl),
                        self.best_closed)

    @property
    def positive_days_profit_incl_today(self):
        return self.pos_closed + np.where(self.traded_today, np.maximum(self.day_pnl, 0.0), 0.0)

    @property
    def trading_days_incl_today(self):
        return self.trading_days + np.asarray(self.traded_today, dtype=int)


_ACCOUNT_FIELDS = tuple(f.name for f in fields(Account))


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Amount(_Base):
    amount: float | None = Field(default=None, gt=0)
    pct: float | None = Field(default=None, gt=0, lt=1)

    @model_validator(mode="after")
    def _one_of(self) -> _Amount:
        if (self.amount is None) == (self.pct is None):
            raise ValueError("give exactly one of 'amount' or 'pct'")
        return self

    def value(self, basis):
        return self.amount if self.amount is not None else self.pct * basis


# ─── Floor rules ──────────────────────────────────────────────────────────────


class _Floor(_Amount):
    # the floor level can change between trades of one day (not just at day boundaries)
    moves_intraday: ClassVar[bool] = False

    includes_floating: bool = True  # check equity while trades are open, not just balance
    breach_on_touch: bool = True    # equity == floor counts as a breach

    reason: FailReason = FailReason.MAX_LOSS
    effect: Literal["fail", "halt_day"] = "fail"

    def floor(self, a):
        raise NotImplementedError

    def breached(self, value, a):
        f = self.floor(a)
        return value <= f if self.breach_on_touch else value < f


class StaticMaxLoss(_Floor):
    type: Literal["static_max_loss"] = "static_max_loss"

    def floor(self, a):
        return a.initial - self.value(a.basis)


class _Trailing(_Floor):
    """``lock_offset``: the floor stops trailing at ``initial + lock_offset``
    (Topstep locks at the starting balance: 0). None = never locks.
    ``post_payout_lock_offset``: after the first payout the floor is fixed at
    ``initial + offset`` (Topstep XFA: MLL resets to $0 permanently)."""

    lock_offset: float | None = 0.0
    post_payout_lock_offset: float | None = None

    def _peak(self, a):
        raise NotImplementedError

    def floor(self, a):
        f = self._peak(a) - self.value(a.basis)
        if self.lock_offset is not None:
            f = np.minimum(f, a.initial + self.lock_offset)
        if self.post_payout_lock_offset is not None:
            f = np.where(np.asarray(a.payouts) > 0, a.initial + self.post_payout_lock_offset, f)
        return f


class EodTrailingMaxLoss(_Trailing):
    """Floor trails the highest end-of-day balance."""

    type: Literal["eod_trailing_max_loss"] = "eod_trailing_max_loss"

    def _peak(self, a):
        return a.eod_peak


class IntradayTrailingMaxLoss(_Trailing):
    """Floor trails the highest balance seen after any trade close.

    Without MFE data the true intraday equity peak is unknown; using closed
    balances is optimistic (it under-estimates the peak, so the floor is lower).
    """

    type: Literal["intraday_trailing_max_loss"] = "intraday_trailing_max_loss"
    moves_intraday: ClassVar[bool] = True

    def _peak(self, a):
        return a.equity_peak


class DailyLossLimit(_Floor):
    """Floor = start-of-day balance minus the limit. Resets every trading day.

    ``effect="halt_day"`` models firms that liquidate and lock the account for
    the rest of the day instead of failing the evaluation.
    """

    type: Literal["daily_loss_limit"] = "daily_loss_limit"
    reason: FailReason = FailReason.DAILY_LOSS

    def floor(self, a):
        return a.day_start_balance - self.value(a.basis)


# ─── Pass conditions ──────────────────────────────────────────────────────────


class ProfitTarget(_Amount):
    type: Literal["profit_target"] = "profit_target"

    def met(self, a):
        return a.profit >= self.value(a.basis) - 1e-9


class MinTradingDays(_Base):
    type: Literal["min_trading_days"] = "min_trading_days"
    days: int = Field(ge=1)

    def met(self, a):
        return a.trading_days_incl_today >= self.days


class BestDayConsistency(_Base):
    """Best single day must not exceed ``max_share`` of the denominator.

    denominator  total_profit          current balance - stage start, losing days
                                       included (Topstep; FTMO 1-Step Consistency rule)
    positive_days_profit  sum of winning days only (FTMO legacy Best Day Rule)
    Failing this never fails the account; it delays the pass until satisfied.
    """

    type: Literal["best_day_consistency"] = "best_day_consistency"
    max_share: float = Field(gt=0, le=1)
    denominator: Literal["total_profit", "positive_days_profit"] = "total_profit"
    strict: bool = False

    def met(self, a):
        best = a.best_day_incl_today
        denom = a.profit if self.denominator == "total_profit" else \
            a.positive_days_profit_incl_today
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(denom > 0, best / np.where(denom > 0, denom, 1.0), np.inf)
        ok = share < self.max_share if self.strict else share <= self.max_share + 1e-12
        return (best <= 0) | ok


FloorRule = Annotated[
    StaticMaxLoss | EodTrailingMaxLoss | IntradayTrailingMaxLoss | DailyLossLimit,
    Field(discriminator="type"),
]
# floor ``type`` values in union order; the vectorised engine stores fail rules as indices
FLOOR_TYPES: tuple[str, ...] = tuple(
    cls.model_fields["type"].default for cls in get_args(get_args(FloorRule)[0]))
FLOOR_CODE = {t: i for i, t in enumerate(FLOOR_TYPES)}

PassRule = Annotated[
    ProfitTarget | MinTradingDays | BestDayConsistency, Field(discriminator="type")
]


class PhaseSpec(_Base):
    name: str
    floors: list[FloorRule]
    pass_conditions: list[PassRule]
    stop_on_target: bool = True  # trader stops for the day once all pass conditions hold

    @model_validator(mode="after")
    def _has_target(self) -> PhaseSpec:
        if not any(isinstance(r, ProfitTarget) for r in self.pass_conditions):
            raise ValueError(f"phase '{self.name}' has no profit_target")
        return self

    @property
    def profit_target(self) -> ProfitTarget:
        return next(r for r in self.pass_conditions if isinstance(r, ProfitTarget))

    def pass_ok(self, a):
        ok = True
        for r in self.pass_conditions:
            ok = ok & r.met(a)
        return ok

    def target_met(self, a):
        return self.profit_target.met(a)

    def end_day(self, a: Account, day, passed_intraday=False):
        """Day-end check after :meth:`Account.close_day`. Records the first day the profit
        target is met in ``a.target_day`` (the only field it writes); returns (passed,
        consistency delay in days where passed)."""
        a.target_day = np.where(self.target_met(a) & (a.target_day == NONE), day, a.target_day)
        passed = passed_intraday | self.pass_ok(a)
        delay = np.where(passed & (a.target_day != NONE), day - a.target_day, 0)
        return passed, delay


# ─── Funded stage ─────────────────────────────────────────────────────────────


class PayoutPolicy(_Base):
    """When and how much a funded trader can withdraw (checked at each day end).

    Eligible when, since the stage start or the last payout, at least
    ``min_days_between`` trading days and ``min_winning_days`` days with
    P&L >= ``winning_day_threshold`` have passed. The gross request is
    ``max_share`` of the profit above the stage start balance, capped by
    ``max_amount`` (and the run's payout cap); the trader receives ``split`` of it.
    """

    split: float = Field(gt=0, le=1)
    min_days_between: int = Field(default=0, ge=0)
    min_winning_days: int = Field(default=0, ge=0)
    winning_day_threshold: float = 0.0
    max_share: float = Field(default=1.0, gt=0, le=1)
    max_amount: float | None = Field(default=None, gt=0)
    min_amount: float = Field(default=0.0, ge=0)
    refund_challenge_fee: bool = False  # fee refunded with the first payout (FTMO 2-Step)
    reset_peaks_on_payout: bool = True  # trailing peaks restart from the post-payout balance

    def gross_request(self, profit, cap: float | None = None):
        amount = self.max_share * np.maximum(profit, 0.0)
        limit = min(x for x in (self.max_amount, cap, np.inf) if x is not None)
        return np.minimum(amount, limit)

    def settle_day(self, a: Account, traded, cap: float | None = None):
        """Day-end payout step for a funded account, after :meth:`Account.close_day`:
        advance the counters since the last payout and pay where eligible.

        Returns the gross amount paid (0 where nothing was paid)."""
        a.days_since_payout = a.days_since_payout + traded
        a.wins_since_payout = a.wins_since_payout + (
            traded & (a.day_pnl >= self.winning_day_threshold))
        eligible = ((a.days_since_payout >= self.min_days_between)
                    & (a.wins_since_payout >= self.min_winning_days))
        gross = np.where(eligible, self.gross_request(a.profit, cap), 0.0)
        gross = np.where((gross > 0) & (gross >= self.min_amount), gross, 0.0)
        paid = gross > 0
        a.balance = a.balance - gross
        a.payouts = a.payouts + paid
        a.days_since_payout = np.where(paid, 0, a.days_since_payout)
        a.wins_since_payout = np.where(paid, 0, a.wins_since_payout)
        if self.reset_peaks_on_payout:
            a.eod_peak = np.where(paid, a.balance, a.eod_peak)
            a.equity_peak = np.where(paid, a.balance, a.equity_peak)
        return gross


class FundedSpec(_Base):
    name: str
    initial_balance: float | None = None  # None = the evaluation account size
    floors: list[FloorRule]
    payout: PayoutPolicy
    activation_fee: float = Field(default=0.0, ge=0)


class FundedStartState(_Base):
    """Where an existing funded account stands today, so a run can start from it
    instead of from a fresh evaluation.

    Amounts are in the funded stage's own units: Topstep's XFA starts at a $0
    balance, so +$1,200 of profit there is ``balance: 1200``.

    ``eod_peak`` is the highest end-of-day balance the trailing drawdown has seen
    (since the last payout, when the firm resets peaks on payout) and
    ``equity_peak`` the highest balance after any closed trade. Left out, each
    defaults to ``max(stage start, balance)``, the peak of an account that has not
    yet been above its current balance.
    """

    balance: float
    eod_peak: float | None = None
    equity_peak: float | None = None
    payouts_taken: int = Field(default=0, ge=0)
    days_since_payout: int = Field(default=0, ge=0)   # trading days since start / last payout
    wins_since_payout: int = Field(default=0, ge=0)   # qualifying winning days since then

    @model_validator(mode="after")
    def _consistent(self) -> FundedStartState:
        if self.eod_peak is not None and self.eod_peak < self.balance:
            raise ValueError("eod_peak is below the current balance; the current balance "
                             "is itself an end-of-day balance, so the peak is at least that")
        if self.equity_peak is not None and self.equity_peak < max(self.balance,
                                                                   self.eod_peak or -np.inf):
            raise ValueError("equity_peak must be at least the balance and the eod_peak")
        if self.wins_since_payout > self.days_since_payout:
            raise ValueError("wins_since_payout cannot exceed days_since_payout")
        return self

    def account(self, initial: float, basis: float) -> Account:
        """The funded-stage :class:`Account` this state describes."""
        eod = self.eod_peak if self.eod_peak is not None else max(initial, self.balance)
        eq = self.equity_peak if self.equity_peak is not None else max(eod, self.balance)
        return Account(initial=initial, basis=basis, balance=self.balance,
                       day_start_balance=self.balance, eod_peak=eod, equity_peak=eq,
                       payouts=self.payouts_taken, days_since_payout=self.days_since_payout,
                       wins_since_payout=self.wins_since_payout)


class RulesetSpec(_Base):
    id: str
    name: str
    version: str
    source_urls: list[str]
    verified_at: dt.date
    needs_verification: list[str] = Field(default_factory=list)  # open questions on the rules
    notes: list[str] = Field(default_factory=list)

    initial_balance: float = Field(gt=0)
    calendar: SessionCalendar
    phases: list[PhaseSpec] = Field(min_length=1)
    funded: FundedSpec | None = None

    def with_balance(self, initial_balance: float) -> RulesetSpec:
        """Same rules at a different account size (pct amounts rescale; absolute don't)."""
        return self.model_copy(update={"initial_balance": initial_balance})

    @property
    def funded_start(self) -> float:
        if self.funded is None or self.funded.initial_balance is None:
            return self.initial_balance
        return self.funded.initial_balance

    def funded_account(self, state: FundedStartState | None = None) -> Account:
        """The account a funded stage starts on: fresh, or resumed from ``state``.

        Raises ``ValueError`` when the rule set has no funded stage, or when ``state``
        is already at or beyond one of the stage's fail floors."""
        if self.funded is None:
            raise ValueError(f"'{self.id}' has no funded stage to start from")
        if state is None:
            return Account.fresh(self.funded_start, self.initial_balance)
        a = state.account(self.funded_start, self.initial_balance)
        for r in self.funded.floors:
            if r.effect == "fail" and r.breached(a.balance, a):
                raise ValueError(
                    f"balance {a.balance:,.2f} is already at or below the {r.type} floor "
                    f"({float(r.floor(a)):,.2f}) for this state: the account has breached")
        return a
