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
import hashlib
import json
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
    days_in_phase: int = 0         # simulated trading days completed in this stage
    # funded stage, for payout conditions (all reset at the stage start)
    withdrawn_total: float = 0.0          # gross payouts taken from this account so far
    payout_base: float = 0.0              # balance at the stage start / after the last payout
    best_since_payout: float = -np.inf    # best completed day P&L since then
    pos_since_payout: float = 0.0         # sum of winning completed days since then
    # evaluation: completed days whose P&L reached the phase's profitable-day threshold
    # (MinProfitableDays); counted by PhaseSpec.end_day, reset at each stage start
    profitable_days: int = 0

    @classmethod
    def fresh(cls, initial: float, basis: float) -> Account:
        return cls(initial, basis, initial, initial, initial, initial, payout_base=initial)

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

    def scalar(self, i: int) -> Account:
        """Lane ``i`` as a scalar account (plain Python numbers)."""
        return Account(**{f: getattr(self, f)[i].item() for f in _ACCOUNT_FIELDS})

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
        self.best_since_payout = np.where(traded, np.maximum(self.best_since_payout, self.day_pnl),
                                          self.best_since_payout)
        self.pos_since_payout = np.where(
            traded, self.pos_since_payout + np.maximum(self.day_pnl, 0.0), self.pos_since_payout)
        self.trading_days = self.trading_days + traded
        self.days_in_phase = self.days_in_phase + np.asarray(keep, dtype=int)
        self.traded_today = np.zeros_like(self.traded_today)
        self.eod_peak = np.where(keep, np.maximum(self.eod_peak, self.balance), self.eod_peak)
        return traded

    @property
    def profit(self):
        return self.balance - self.initial

    @property
    def lifetime_profit(self):
        """Profit over the account's life: withdrawn payouts count as profit made."""
        return self.balance - self.initial + self.withdrawn_total

    @property
    def profit_since_payout(self):
        return self.balance - self.payout_base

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


# ─── Money comparisons ────────────────────────────────────────────────────────
# Rule boundaries compare money in whole cents. A run of trades that totals exactly
# the limit (10,000 - 746.07 - 82.72 - 171.21) sums to 9000.000000000002 in floating
# point; comparing raw floats would miss that touch breach (or, with
# ``breach_on_touch: false``, flag a false one). Rounding both sides to cents makes
# "exactly at the limit" mean what it means on a broker statement.


def cents(x):
    """Money amount(s) as whole cents (float array/scalar, rounded half to even)."""
    return np.rint(np.asarray(x, dtype=float) * 100.0)


def money_le(a, b):
    """``a <= b`` at cent resolution."""
    return cents(a) <= cents(b)


def money_lt(a, b):
    """``a < b`` at cent resolution."""
    return cents(a) < cents(b)


class _Base(BaseModel):
    # NaN/inf money would make every rule comparison False (a NaN balance never
    # breaches), so non-finite numbers are rejected at validation
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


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

    def hits(self, value, f):
        """Whether ``value`` breaches floor level ``f`` (compared in cents)."""
        return money_le(value, f) if self.breach_on_touch else money_lt(value, f)

    def breached(self, value, a):
        return self.hits(value, self.floor(a))


class StaticMaxLoss(_Floor):
    """Floor fixed at ``initial - amount``.

    ``post_payout_lock_offset``: after the first payout the floor moves up to
    ``initial + offset`` permanently (Samuel & Co Advanced "Lock Upon Payout": the
    maximum-drawdown level becomes the starting balance at the first payout
    request). None = the floor never moves."""

    type: Literal["static_max_loss"] = "static_max_loss"
    post_payout_lock_offset: float | None = None

    def floor(self, a):
        f = a.initial - self.value(a.basis)
        if self.post_payout_lock_offset is not None:
            f = np.where(np.asarray(a.payouts) > 0, a.initial + self.post_payout_lock_offset, f)
        return f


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

    ``pct_of``: what a ``pct`` limit is a percentage of.
        account_size  the account size (FTMO, Samuel & Co's published dollar figures)
        day_start     the day's starting balance (the limit grows and shrinks with
                      the account; Samuel & Co's agreement example reads this way)

    ``effect="halt_day"`` models firms that liquidate and lock the account for
    the rest of the day instead of failing the evaluation.
    """

    type: Literal["daily_loss_limit"] = "daily_loss_limit"
    reason: FailReason = FailReason.DAILY_LOSS
    pct_of: Literal["account_size", "day_start"] = "account_size"

    @model_validator(mode="after")
    def _pct_of_needs_pct(self) -> DailyLossLimit:
        if self.pct_of == "day_start" and self.pct is None:
            raise ValueError("pct_of: day_start needs a 'pct' limit, not an 'amount'")
        return self

    def floor(self, a):
        if self.pct_of == "day_start":
            return a.day_start_balance * (1.0 - self.pct)
        return a.day_start_balance - self.value(a.basis)


# ─── Pass conditions ──────────────────────────────────────────────────────────


class ProfitTarget(_Amount):
    type: Literal["profit_target"] = "profit_target"

    def met(self, a):
        return cents(a.profit) >= cents(self.value(a.basis))


class MinTradingDays(_Base):
    type: Literal["min_trading_days"] = "min_trading_days"
    days: int = Field(ge=1)

    def met(self, a):
        return a.trading_days_incl_today >= self.days


class MinProfitableDays(_Base):
    """At least ``days`` profitable days in the phase: completed days whose net P&L
    reaches ``threshold`` (an amount, or a pct of the account size). The5ers High
    Stakes: 3 profitable days of >= 0.5% of the starting balance per step.

    Like :class:`MinTradingDays` it never fails the account; it delays the pass."""

    type: Literal["min_profitable_days"] = "min_profitable_days"
    days: int = Field(ge=1)
    threshold: _Amount

    def counts(self, day_pnl, basis):
        """Whether a day with this P&L is a profitable day (compared in cents)."""
        return cents(day_pnl) >= cents(self.threshold.value(basis))

    def met(self, a):
        today = np.asarray(a.traded_today, dtype=bool) & self.counts(a.day_pnl, a.basis)
        return a.profitable_days + today.astype(int) >= self.days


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
    ProfitTarget | MinTradingDays | MinProfitableDays | BestDayConsistency,
    Field(discriminator="type"),
]


class PhaseSpec(_Base):
    name: str
    floors: list[FloorRule]
    pass_conditions: list[PassRule]
    stop_on_target: bool = True  # trader stops for the day once all pass conditions hold
    # this phase times out after this many trading days in it (None = only the run's
    # overall evaluation cap applies)
    max_trading_days: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _has_target(self) -> PhaseSpec:
        if not any(isinstance(r, ProfitTarget) for r in self.pass_conditions):
            raise ValueError(f"phase '{self.name}' has no profit_target")
        if sum(isinstance(r, MinProfitableDays) for r in self.pass_conditions) > 1:
            raise ValueError(f"phase '{self.name}': at most one min_profitable_days condition "
                             "(it sets the threshold the profitable-day counter uses)")
        return self

    @property
    def _profitable_rule(self) -> MinProfitableDays | None:
        return next((r for r in self.pass_conditions if isinstance(r, MinProfitableDays)), None)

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

    def end_day(self, a: Account, day, passed_intraday=False, traded=False):
        """Day-end check after :meth:`Account.close_day`. Counts today in
        ``a.profitable_days`` (when ``traded`` and the phase has a MinProfitableDays rule)
        and records the first day the profit target is met in ``a.target_day``; those are
        the only fields it writes. Returns (passed, consistency delay in days where passed)."""
        rule = self._profitable_rule
        if rule is not None:
            good = np.asarray(traded, dtype=bool) & rule.counts(a.day_pnl, a.basis)
            a.profitable_days = a.profitable_days + good.astype(int)
        a.target_day = np.where(self.target_met(a) & (a.target_day == NONE), day, a.target_day)
        passed = passed_intraday | self.pass_ok(a)
        delay = np.where(passed & (a.target_day != NONE), day - a.target_day, 0)
        return passed, delay


# ─── Funded stage ─────────────────────────────────────────────────────────────


class _PayoutCondition(_Base):
    """One condition of a payout policy, checked at a day end after the day is closed.

    ``eligible(a)``: whether a payout may be requested today. ``limit(a)``: the most
    the request may be (gross, before the split); ``np.inf`` = no limit."""

    def eligible(self, a):
        return True

    def limit(self, a):
        return np.inf


class MinDaysSincePayout(_PayoutCondition):
    """At least ``days`` trading days since the last payout (or the stage start).
    ``first_days`` sets a different wait before the first payout: 0 = "first payout
    on demand, then every ``days`` days". Counts trading days, not calendar days."""

    type: Literal["min_days_since_payout"] = "min_days_since_payout"
    days: int = Field(ge=0)
    first_days: int | None = Field(default=None, ge=0)

    def eligible(self, a):
        need = self.days if self.first_days is None else \
            np.where(np.asarray(a.payouts) > 0, self.days, self.first_days)
        return a.days_since_payout >= need


class MinWinningDays(_PayoutCondition):
    """At least ``days`` winning days (day P&L >= the threshold) since the last payout.
    The threshold is ``threshold`` (an amount) or ``threshold_pct`` of the account size.
    ``first_days`` sets a different count before the first payout (E8 Signature: 5
    profitable days between payouts, none before the first); None = ``days``."""

    type: Literal["min_winning_days"] = "min_winning_days"
    days: int = Field(ge=0)
    threshold: float = 0.0
    threshold_pct: float | None = Field(default=None, gt=0, lt=1)
    first_days: int | None = Field(default=None, ge=0)

    def threshold_value(self, basis):
        return self.threshold_pct * basis if self.threshold_pct is not None else self.threshold

    def eligible(self, a):
        need = self.days if self.first_days is None else \
            np.where(np.asarray(a.payouts) > 0, self.days, self.first_days)
        return a.wins_since_payout >= need


class ProfitBuffer(_Amount, _PayoutCondition):
    """Profit above the stage start must reach the buffer before any payout, and the
    buffer stays in the account: only profit above it can be withdrawn."""

    type: Literal["profit_buffer"] = "profit_buffer"

    def eligible(self, a):
        return cents(a.profit) >= cents(self.value(a.basis))

    def limit(self, a):
        return np.maximum(a.profit - self.value(a.basis), 0.0)


class PayoutConsistency(_PayoutCondition):
    """Best single day must be at most ``max_share`` of the profit, or no payout.

    window       lifetime      over the account's life; withdrawn payouts count as
                               profit (Samuel & Co: "total profit over the life of the
                               account")
                 since_payout  since the last payout (or the stage start)
    denominator  total_profit  net profit in the window, losing days included
                 positive_days_profit  sum of the winning days in the window
    strict       best day must be strictly below the share (Apex: "no single day may
                 account for 50% or more"); default: at most the share.
    Failing it never breaches the account; the payout waits until it holds."""

    type: Literal["payout_consistency"] = "payout_consistency"
    max_share: float = Field(gt=0, le=1)
    window: Literal["lifetime", "since_payout"] = "lifetime"
    denominator: Literal["total_profit", "positive_days_profit"] = "total_profit"
    strict: bool = False

    def eligible(self, a):
        if self.window == "lifetime":
            best = a.best_closed
            denom = a.lifetime_profit if self.denominator == "total_profit" else a.pos_closed
        else:
            best = a.best_since_payout
            denom = (a.profit_since_payout if self.denominator == "total_profit"
                     else a.pos_since_payout)
        # best <= max_share x denom (< when strict), compared in cents (both are money)
        within = (money_lt if self.strict else money_le)(best, self.max_share * denom)
        return (best <= 0) | ((denom > 0) & within)


class AmountLimits(_PayoutCondition):
    """How much one payout can be: ``max_share`` of the profit above the stage start,
    at most ``max_amount``; ``max_amount_schedule[i]`` caps the (i+1)-th payout of the
    account (the last entry repeats). A request below ``min_amount`` (or below
    ``min_amount_pct`` of the account size, whichever is larger) is not made."""

    type: Literal["amount_limits"] = "amount_limits"
    max_share: float = Field(default=1.0, gt=0, le=1)
    max_amount: float | None = Field(default=None, gt=0)
    max_amount_schedule: list[float] | None = Field(default=None, min_length=1)
    min_amount: float = Field(default=0.0, ge=0)
    min_amount_pct: float | None = Field(default=None, gt=0, lt=1)

    def min_value(self, basis):
        if self.min_amount_pct is None:
            return self.min_amount
        return np.maximum(self.min_amount, self.min_amount_pct * basis)

    @model_validator(mode="after")
    def _positive_schedule(self) -> AmountLimits:
        if self.max_amount_schedule and min(self.max_amount_schedule) <= 0:
            raise ValueError("max_amount_schedule amounts must be > 0")
        return self

    def limit(self, a):
        out = self.max_share * np.maximum(a.profit, 0.0)
        if self.max_amount is not None:
            out = np.minimum(out, self.max_amount)
        if self.max_amount_schedule:
            sched = np.asarray(self.max_amount_schedule, dtype=float)
            out = np.minimum(out, sched[np.minimum(np.asarray(a.payouts), len(sched) - 1)])
        return out


PayoutCondition = Annotated[
    MinDaysSincePayout | MinWinningDays | ProfitBuffer | PayoutConsistency | AmountLimits,
    Field(discriminator="type"),
]

# flat PayoutPolicy fields still accepted for compatibility (compiled into ``conditions``)
_LEGACY_PAYOUT_FIELDS = ("min_days_between", "min_winning_days", "winning_day_threshold",
                         "max_share", "max_amount", "min_amount")


class PayoutPolicy(_Base):
    """When and how much a funded trader can withdraw (checked at each day end).

    A payout is requested at a day end when every condition is ``eligible``; its gross
    amount is the profit above the stage start, cut to the smallest condition
    ``limit`` and to the run's payout cap. The trader receives ``split`` of it.
    ``max_payouts``: the account is retired (it ends, intact) after that many payouts.

    The older flat fields (``min_days_between``, ``min_winning_days``,
    ``winning_day_threshold``, ``max_share``, ``max_amount``, ``min_amount``) are still
    accepted and compiled into the equivalent conditions.
    """

    split: float = Field(gt=0, le=1)
    conditions: list[PayoutCondition] = Field(default_factory=list)
    max_payouts: int | None = Field(default=None, ge=1)
    refund_challenge_fee: bool = False  # fee refunded with the first payout (FTMO 2-Step)
    reset_peaks_on_payout: bool = True  # trailing peaks restart from the post-payout balance

    @model_validator(mode="before")
    @classmethod
    def _compile_flat_fields(cls, data):
        if not isinstance(data, dict) or not any(k in data for k in _LEGACY_PAYOUT_FIELDS):
            return data
        data = dict(data)
        flat = {k: data.pop(k) for k in _LEGACY_PAYOUT_FIELDS if k in data}
        conds = list(data.get("conditions") or [])
        if flat.get("min_days_between"):
            conds.append({"type": "min_days_since_payout", "days": flat["min_days_between"]})
        if flat.get("min_winning_days"):
            conds.append({"type": "min_winning_days", "days": flat["min_winning_days"],
                          "threshold": flat.get("winning_day_threshold", 0.0)})
        limits = {k: flat[k] for k in ("max_share", "max_amount", "min_amount")
                  if flat.get(k) is not None}
        if limits:
            conds.append({"type": "amount_limits", **limits})
        data["conditions"] = conds
        return data

    @model_validator(mode="after")
    def _one_winning_day_rule(self) -> PayoutPolicy:
        if sum(isinstance(c, MinWinningDays) for c in self.conditions) > 1:
            raise ValueError("at most one min_winning_days condition (it sets the "
                             "winning-day threshold the counter uses)")
        return self

    def _min_amount(self, basis):
        out = 0.0
        for c in self.conditions:
            if isinstance(c, AmountLimits):
                out = np.maximum(out, c.min_value(basis))
        return out

    def _win_threshold(self, basis):
        wins = [c for c in self.conditions if isinstance(c, MinWinningDays)]
        return wins[0].threshold_value(basis) if wins else 0.0

    def settle_day(self, a: Account, traded, cap: float | None = None):
        """Day-end payout step for a funded account, after :meth:`Account.close_day`:
        advance the counters since the last payout and pay where eligible.

        Returns the gross amount paid (0 where nothing was paid)."""
        a.days_since_payout = a.days_since_payout + traded
        # the winning-day threshold is money: compare in cents, like MinProfitableDays
        a.wins_since_payout = a.wins_since_payout + (
            traded & (cents(a.day_pnl) >= cents(self._win_threshold(a.basis))))
        eligible = True
        gross = np.maximum(a.profit, 0.0)
        for c in self.conditions:
            eligible = eligible & c.eligible(a)
            gross = np.minimum(gross, c.limit(a))
        if cap is not None:
            gross = np.minimum(gross, cap)
        if self.max_payouts is not None:
            eligible = eligible & (np.asarray(a.payouts) < self.max_payouts)
        gross = np.where(eligible, gross, 0.0)
        # A payout is whole cents: round down (a firm never pays a fraction of a cent
        # more than the rules allow), so float dust such as 0.004 above a buffer is no
        # payout, and the minimum is compared in cents (9,999.99999999997 is 10,000.00).
        gross = np.floor(np.asarray(gross, dtype=float) * 100.0 + 1e-4) / 100.0
        gross = np.where((gross >= 0.01) & money_le(self._min_amount(a.basis), gross),
                         gross, 0.0)
        paid = gross > 0
        a.balance = a.balance - gross
        a.payouts = a.payouts + paid
        a.withdrawn_total = a.withdrawn_total + gross
        a.days_since_payout = np.where(paid, 0, a.days_since_payout)
        a.wins_since_payout = np.where(paid, 0, a.wins_since_payout)
        a.payout_base = np.where(paid, a.balance, a.payout_base)
        a.best_since_payout = np.where(paid, -np.inf, a.best_since_payout)
        a.pos_since_payout = np.where(paid, 0.0, a.pos_since_payout)
        if self.reset_peaks_on_payout:
            a.eod_peak = np.where(paid, a.balance, a.eod_peak)
            a.equity_peak = np.where(paid, a.balance, a.equity_peak)
        return gross

    def retired(self, a: Account):
        """Lanes whose account has taken its last allowed payout."""
        if self.max_payouts is None:
            return np.zeros(np.shape(a.payouts), dtype=bool)
        return np.asarray(a.payouts) >= self.max_payouts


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

    The payout-condition fields matter only for presets whose payout policy uses
    them: ``withdrawn_total`` (gross payouts taken so far; lifetime consistency
    counts them as profit), ``best_day`` (best day P&L over the account's life),
    ``best_day_since_payout`` and ``balance_after_last_payout``. Left out, the best
    days default to "no winning day yet" and ``balance_after_last_payout`` to the
    stage start (no payout yet) or else the current balance (no profit since).

    ``max_loss_floor`` is the maximum-loss (drawdown) level the firm's dashboard
    shows today. It is the easiest number to read off a dashboard: given it (and no
    peaks), the trailing peaks are set so the preset's floor sits exactly there, and
    a floor the preset's rules cannot produce from this state is rejected.
    """

    balance: float
    eod_peak: float | None = None
    equity_peak: float | None = None
    payouts_taken: int = Field(default=0, ge=0)
    days_since_payout: int = Field(default=0, ge=0)   # trading days since start / last payout
    wins_since_payout: int = Field(default=0, ge=0)   # qualifying winning days since then
    withdrawn_total: float = Field(default=0.0, ge=0)
    best_day: float | None = None
    best_day_since_payout: float | None = None
    balance_after_last_payout: float | None = None
    max_loss_floor: float | None = None

    @model_validator(mode="after")
    def _consistent(self) -> FundedStartState:
        if self.max_loss_floor is not None and self.max_loss_floor >= self.balance:
            raise ValueError(f"max_loss_floor ({self.max_loss_floor:,.2f}) is at or above the "
                             f"balance ({self.balance:,.2f}): the account has already breached")
        if (self.best_day is not None and self.best_day_since_payout is not None
                and self.best_day_since_payout > self.best_day):
            raise ValueError("best_day_since_payout cannot exceed the lifetime best_day")
        if self.payouts_taken == 0 and self.withdrawn_total > 0:
            raise ValueError("withdrawn_total is above 0 but payouts_taken is 0")
        if self.eod_peak is not None and self.eod_peak < self.balance:
            raise ValueError("eod_peak is below the current balance; the current balance "
                             "is itself an end-of-day balance, so the peak is at least that")
        eod = self.eod_peak if self.eod_peak is not None else -np.inf
        if self.equity_peak is not None and self.equity_peak < max(self.balance, eod):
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
                       wins_since_payout=self.wins_since_payout,
                       best_closed=_or(self.best_day, -np.inf),
                       withdrawn_total=self.withdrawn_total,
                       payout_base=_or(self.balance_after_last_payout,
                                       initial if self.payouts_taken == 0 else self.balance),
                       best_since_payout=self._best_since_payout())

    def _best_since_payout(self) -> float:
        # Before any payout, "since the last payout" is the account's whole life, so
        # the lifetime best day is also the best day since the last payout.
        if self.best_day_since_payout is not None:
            return self.best_day_since_payout
        if self.payouts_taken == 0 and self.best_day is not None:
            return self.best_day
        return -np.inf


def _or(value, default):
    return default if value is None else value


class RulesetSpec(_Base):
    id: str
    name: str
    # the prop firm that runs the programme (groups presets in the CLI, API and UI)
    firm: str | None = None
    version: str
    source_urls: list[str]
    verified_at: dt.date
    needs_verification: list[str] = Field(default_factory=list)  # open questions on the rules
    notes: list[str] = Field(default_factory=list)

    initial_balance: float = Field(gt=0)
    calendar: SessionCalendar
    # evaluation phases in order; empty for an instant-funded account (funded from day 1)
    phases: list[PhaseSpec] = Field(default_factory=list)
    funded: FundedSpec | None = None

    @model_validator(mode="after")
    def _has_a_stage(self) -> RulesetSpec:
        if not self.phases and self.funded is None:
            raise ValueError("a rule set with no evaluation phases must have a funded stage "
                             "(an instant-funded account)")
        return self

    @property
    def instant_funded(self) -> bool:
        """No evaluation: the account is funded from day 1."""
        return not self.phases

    def with_balance(self, initial_balance: float) -> RulesetSpec:
        """Same rules at a different account size (pct amounts rescale; absolute don't).

        Re-validated, so a zero or negative balance raises ``ValueError``."""
        return RulesetSpec.model_validate(
            {**self.model_dump(), "initial_balance": initial_balance})

    def content_hash(self) -> str:
        """SHA-256 of the rule set's canonical JSON: identifies exactly which rules
        (including any balance override or custom edits) produced a result."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                               separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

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
        if state.max_loss_floor is not None:
            _fit_max_loss_floor(a, self.funded.floors, state)
        for r in self.funded.floors:
            if r.effect == "fail" and r.breached(a.balance, a):
                raise ValueError(
                    f"balance {a.balance:,.2f} is already at or below the {r.type} floor "
                    f"({float(r.floor(a)):,.2f}) for this state: the account has breached")
        if self.funded.payout.retired(a):
            raise ValueError(f"payouts_taken {a.payouts} has reached the policy's "
                             f"max_payouts ({self.funded.payout.max_payouts}): the account is "
                             "retired")
        return a


def _fit_max_loss_floor(a: Account, floors, state: FundedStartState) -> None:
    """Set the trailing peaks the user left out so the max-loss floor sits at
    ``state.max_loss_floor``, then check that the rules really put it there."""
    target = float(state.max_loss_floor)
    rules = [r for r in floors if r.effect == "fail" and not isinstance(r, DailyLossLimit)]
    if not rules:
        raise ValueError("this rule set has no maximum-loss floor, so max_loss_floor "
                         "cannot be matched; leave it out")
    for r in rules:
        # a peak is never below the balance, nor (before any payout resets it) below
        # the stage start; a floor that would need such a peak is rejected below
        low = a.balance if state.payouts_taken else max(a.balance, a.initial)
        peak = max(low, target + r.value(a.basis))
        if isinstance(r, EodTrailingMaxLoss) and state.eod_peak is None:
            a.eod_peak = peak
        if isinstance(r, IntradayTrailingMaxLoss) and state.equity_peak is None:
            a.equity_peak = peak
    a.equity_peak = max(a.equity_peak, a.eod_peak)
    level = max(float(r.floor(a)) for r in rules)
    if cents(level) != cents(target):
        raise ValueError(
            f"max_loss_floor {target:,.2f} does not fit the rules: from this state the "
            f"maximum-loss floor would be {level:,.2f}. Check the preset, the account size, "
            "payouts_taken and any peaks you entered")
