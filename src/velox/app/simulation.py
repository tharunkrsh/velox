"""Run a full simulation and assemble the canonical :class:`SimulationResult`.

This is the one orchestration entry point: the CLI calls it today and the
Phase 3 API will call it unchanged. Rendering lives in :mod:`velox.report`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

import velox
from velox.domain.daybook import DayBook, build_daybook
from velox.domain.leverage import LeverageCaps, LeverageLimits, leverage_caps
from velox.domain.rules.spec import FundedStartState, RulesetSpec
from velox.domain.sizing import IntratradeModel, SizingModel
from velox.domain.stats import summarize
from velox.domain.trades import TradeLog
from velox.ingest.quality import assess
from velox.result import (
    FanChart,
    FundedOutlook,
    InputSummary,
    MultiplierStats,
    Recommendation,
    RulesetInfo,
    RunConfig,
    SimulationResult,
    StressCase,
)
from velox.sim.engine import LaneResults, simulate
from velox.sim.funded import funded_outlook, size_risks
from velox.sim.optimizer import best_index, grid_stats, monthly_fees, stress_point
from velox.sim.regime import InsufficientData, fit_regimes
from velox.sim.resample import regime_bootstrap, stationary_bootstrap

DISCLAIMERS = [
    "Not affiliated with, endorsed by or sponsored by any prop firm. Firm names identify the "
    "public rule sets that were modelled.",
    "Not financial advice. Results resample YOUR past trades; past performance does not "
    "guarantee future results, and edges decay.",
    "Firm rules change frequently. Check the preset's verification date and open questions "
    "against your own account terms.",
]


class SimulationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    challenge_fee: float = Field(ge=0)
    activation_fee: float | None = Field(default=None, ge=0)  # None = preset value
    # subscription charged for every full trading_days_per_month trading days the account
    # stays open (the first month is taken to be in challenge_fee)
    monthly_fee: float = Field(default=0.0, ge=0)
    trading_days_per_month: int = Field(default=21, ge=1, le=31)
    n_paths: int = Field(default=10_000, ge=100)
    seed: int = Field(default=7, ge=0, lt=2**63)  # numpy seeds are non-negative
    k_min: float = Field(default=0.25, gt=0)
    k_max: float = Field(default=2.0, gt=0)
    k_step: float = Field(default=0.05, gt=0)
    resampler: Literal["stationary", "regime"] = "stationary"
    block_len: float = Field(default=4.0, ge=1)
    max_eval_days: int = Field(default=60, ge=1)
    funded_days: int = Field(default=60, ge=0)
    payout_cap: float | None = Field(default=None, gt=0)
    haircuts: list[float] = Field(default_factory=lambda: [0.25, 0.5])
    stress_step: float = Field(default=0.25, gt=0)
    unit_step: float | None = Field(default=None, gt=0)
    max_units: float | None = Field(default=None, gt=0)
    intratrade: IntratradeModel = IntratradeModel.AUTO
    n_samples: int = Field(default=8, ge=0)
    # resume an existing funded account instead of starting a fresh evaluation: only the
    # funded stage runs (max_eval_days is ignored) and the evaluation counts as passed.
    # The challenge and activation fees are then sunk costs and are not charged; the
    # challenge_fee still sets the refund owed with the first payout when the firm
    # refunds it and no payout has been taken yet.
    start: FundedStartState | None = None
    # broker leverage per asset class: each trade is cut to the size the margin allows
    # (velox.domain.leverage); None = no margin limit
    leverage: LeverageLimits | None = None

    # hard ceiling on any surface; the HTTP API applies a tighter limit
    MAX_GRID: ClassVar[int] = 1_000

    @model_validator(mode="after")
    def _grid_is_ordered(self) -> SimulationRequest:
        if self.k_max < self.k_min:
            raise ValueError(f"k_max ({self.k_max:g}) is below k_min ({self.k_min:g})")
        # count before building: a tiny k_step would otherwise allocate gigabytes (and a
        # span that overflows float, e.g. 1e308 / 1e-10, cannot be counted at all)
        span = (self.k_max - self.k_min) / self.k_step
        n = self.n_multipliers() if np.isfinite(span) else None
        if n is None or n > self.MAX_GRID:
            raise ValueError(
                f"the size grid would have {'too many' if n is None else f'{n:,}'} "
                f"multipliers; the cap is {self.MAX_GRID:,} (raise k_step or narrow "
                "k_min..k_max)")
        bad = [h for h in self.haircuts if not 0 <= h <= 1]
        if bad:
            raise ValueError(f"each edge haircut must be a fraction in [0, 1]; got {bad}")
        return self

    def n_multipliers(self) -> int:
        """Size of the multiplier grid (excluding the always-added 1.0), without building it."""
        return int(round((self.k_max - self.k_min) / self.k_step)) + 1

    def multipliers(self) -> np.ndarray:
        n = self.n_multipliers()
        ks = np.round(self.k_min + self.k_step * np.arange(n), 6)
        return np.unique(np.append(ks, 1.0))  # always include the current size


def _day_index(book: DayBook, req: SimulationRequest, horizon: int,
               rng: np.random.Generator, warnings: list[str]) -> tuple[np.ndarray, str]:
    if req.resampler == "regime":
        try:
            model = fit_regimes(book.daily_pnl(), seed=req.seed)
            return regime_bootstrap(model, req.n_paths, horizon, rng=rng), "regime"
        except (InsufficientData, ImportError) as e:
            warnings.append(f"Regime-aware resampling unavailable ({e}); used the stationary "
                            "block bootstrap instead.")
    return (stationary_bootstrap(book.n_days, req.n_paths, horizon, block_len=req.block_len,
                                 rng=rng), "stationary")


def _fan(balances: np.ndarray, initial: float, k: float, label: str, n_samples: int) -> FanChart:
    filled = pd.DataFrame(balances).ffill(axis=1).to_numpy()
    filled = np.column_stack([np.full(len(filled), initial), filled])
    qs = {f"p{q}": [round(float(v), 2) for v in np.quantile(filled, q / 100, axis=0)]
          for q in (5, 25, 50, 75, 95)}
    return FanChart(
        k=k, label=label, days=list(range(filled.shape[1])), quantiles=qs,
        samples=[[round(float(v), 2) for v in row] for row in filled[:n_samples]],
    )


def _ruleset_info(spec: RulesetSpec) -> RulesetInfo:
    f = spec.funded
    return RulesetInfo(
        id=spec.id, name=spec.name, version=spec.version, verified_at=str(spec.verified_at),
        source_urls=spec.source_urls, needs_verification=spec.needs_verification,
        notes=spec.notes, initial_balance=spec.initial_balance,
        phases=[p.name for p in spec.phases],
        phase_targets=[float(p.profit_target.value(spec.initial_balance)) for p in spec.phases],
        funded=f.name if f else None,
        funded_start_balance=spec.funded_start if f else None,
        profit_split=f.payout.split if f else None,
    )


def _economics(spec: RulesetSpec, req: SimulationRequest) -> tuple[float, bool]:
    """(activation fee, challenge fee refunded with the first payout?)"""
    f = spec.funded
    activation_fee = (req.activation_fee if req.activation_fee is not None
                      else (f.activation_fee if f else 0.0))
    return activation_fee, bool(f and f.payout.refund_challenge_fee)


Simulate = Callable[..., LaneResults]  # (book, multipliers, **simulate_kw) -> LaneResults


def _stress(sim: Simulate, book: DayBook, ks: np.ndarray, cur: MultiplierStats,
            rec: MultiplierStats, req: SimulationRequest, econ: dict) -> list[StressCase]:
    """Edge-haircut stress on a coarser grid (always including current + recommended)."""
    stride = max(1, int(round(req.stress_step / req.k_step)))
    coarse = np.unique(np.concatenate([ks[::stride], [cur.k, rec.k]]))
    stress = []
    for h in req.haircuts:
        sgrid = grid_stats(sim(book.haircut(h), coarse), **econ)
        by_k = {g.k: g for g in sgrid}
        stress.append(StressCase(
            haircut=h, grid=[stress_point(g) for g in sgrid],
            recommended_k=sgrid[best_index(sgrid)].k,
            at_base_recommendation=stress_point(by_k[rec.k]),
            at_current=stress_point(by_k[cur.k]),
        ))
    return stress


def _fans(sim: Simulate, book: DayBook, spec: RulesetSpec, cur: MultiplierStats,
          rec: MultiplierStats, n_samples: int,
          start: FundedStartState | None = None) -> list[FanChart]:
    """Replay the same paths at current and recommended size, recording EOD balances
    (of the evaluation, or of the funded stage when the run starts funded)."""
    fan_ks = np.array([cur.k] if rec.k == cur.k else [cur.k, rec.k])
    fres = sim(book, fan_ks, record_multipliers=list(range(len(fan_ks))))
    if start is not None:
        first = start.balance
    else:
        first = spec.funded_start if spec.instant_funded else spec.initial_balance
    return [_fan(fres.stage_balances[j], first, float(k),
                 "current size" if j == 0 else "recommended size", n_samples)
            for j, k in enumerate(fan_ks)]


def _rationale(cur: MultiplierStats, rec: MultiplierStats, stress: list[StressCase],
               outlook: FundedOutlook | None = None) -> list[str]:
    if outlook is not None:
        return _funded_rationale(cur, rec, stress, outlook)
    lines = [
        f"x{rec.k:g} maximises expected value per attempt: {rec.ev:+,.0f} "
        f"(95% CI {rec.ev_lo:+,.0f} to {rec.ev_hi:+,.0f}) vs {cur.ev:+,.0f} at your current size.",
        f"Pass probability {rec.p_pass.p:.1%} (95% CI {rec.p_pass.lo:.1%}-{rec.p_pass.hi:.1%}) "
        f"vs {cur.p_pass.p:.1%} now.",
    ]
    for s in stress:
        lines.append(
            f"If {s.haircut:.0%} of your edge disappears, x{rec.k:g} gives EV "
            f"{s.at_base_recommendation.ev:+,.0f} and pass {s.at_base_recommendation.p_pass.p:.1%};"
            f" the best size would be x{s.recommended_k:g}.")
    return lines


def _funded_rationale(cur: MultiplierStats, rec: MultiplierStats, stress: list[StressCase],
                      o: FundedOutlook) -> list[str]:
    nxt = "first" if o.payouts_taken_before == 0 else "next"
    lines = [
        f"At your size: {o.p_next_payout.p:.1%} chance to reach your {nxt} payout "
        f"(95% CI {o.p_next_payout.lo:.1%}-{o.p_next_payout.hi:.1%}) and "
        f"{o.p_breach_before_payout.p:.1%} chance to breach before it.",
        f"x{rec.k:g} maximises expected value: {rec.ev:+,.0f} (95% CI {rec.ev_lo:+,.0f} to "
        f"{rec.ev_hi:+,.0f}) vs {cur.ev:+,.0f} at your current size. Expected value counts "
        "payouts after the split, minus fees; profit left in the account is not counted.",
    ]
    for s in o.safe_sizes:
        if s.k is None:
            lines.append(f"No simulated size keeps the breach-before-payout risk confidently "
                         f"under {s.max_breach_risk:.0%}.")
        else:
            risk = f" (about {s.risk_per_trade:,.0f} risk per trade)" if s.risk_per_trade else ""
            lines.append(f"Largest size with breach-before-payout risk under "
                         f"{s.max_breach_risk:.0%}: x{s.k:g}{risk}.")
    for s in stress:
        lines.append(f"If {s.haircut:.0%} of your edge disappears, the best size would be "
                     f"x{s.recommended_k:g}.")
    return lines


def margin_base(spec: RulesetSpec, req: SimulationRequest) -> float:
    """The balance the run starts from, which the leverage caps measure margin against."""
    if req.start is not None:
        return req.start.balance
    return spec.funded_start if spec.instant_funded else spec.initial_balance


def leverage_caps_for(log: TradeLog, spec: RulesetSpec,
                      req: SimulationRequest) -> LeverageCaps | None:
    """Per-trade size caps from ``req.leverage``; raises ``ValueError`` naming every
    symbol that cannot be valued."""
    if req.leverage is None:
        return None
    return leverage_caps(log, req.leverage, margin_base(spec, req))


def _leverage_warnings(caps: LeverageCaps | None, ks: np.ndarray) -> list[str]:
    if caps is None or caps.k_max >= float(ks.max()):
        return []
    worst = float(np.mean(caps.k_cap < 1.0))
    lines = [f"Leverage limits bind above x{caps.k_max:.2f}: at larger sizes the positions "
             f"that need the most margin are cut to what a {caps.margin_base:,.0f} balance "
             "allows, so those sizes earn less than a straight multiple."]
    if worst > 0:
        lines.append(f"{worst:.0%} of your trades are already above the leverage limits at "
                     "your current size (x1); they are simulated at the size the margin "
                     "allows, not the size you traded.")
    return lines


def run_simulation(log: TradeLog, spec: RulesetSpec, req: SimulationRequest) -> SimulationResult:
    warnings: list[str] = []
    quality = assess(log, spec.calendar, req.intratrade)
    book = build_daybook(log, spec.calendar, req.intratrade)
    funded_days = req.funded_days if spec.funded is not None else 0
    if req.start is not None and not funded_days:
        raise ValueError("starting from a funded account needs a preset with a funded stage "
                         "and funded_days >= 1")
    if spec.instant_funded and not funded_days:
        raise ValueError(f"'{spec.id}' is funded from day 1 (no evaluation), so funded_days "
                         "must be at least 1")
    if spec.funded is None and req.funded_days:
        warnings.append("This preset has no funded stage; EV counts no payouts.")
    activation_fee, refund = _economics(spec, req)
    econ = dict(fee=req.challenge_fee, activation_fee=activation_fee, refund=refund,
                monthly_fee=req.monthly_fee, days_per_month=req.trading_days_per_month)
    if req.start is not None:
        # resuming a funded account: the challenge and activation fees were paid long
        # ago (sunk), so EV values only what comes next. A fee refund is still owed
        # with the first payout only if no payout has been taken yet.
        econ.update(fee=0.0, activation_fee=0.0,
                    refund=refund and req.start.payouts_taken == 0,
                    refund_amount=req.challenge_fee)

    max_eval_days = 0 if req.start is not None else req.max_eval_days
    rng = np.random.default_rng(req.seed)
    day_idx, resampler = _day_index(book, req, max_eval_days + funded_days, rng, warnings)
    caps = leverage_caps_for(log, spec, req)
    sizing = SizingModel(unit_step=req.unit_step, max_units=req.max_units,
                         unit_caps=None if caps is None else caps.unit_caps)

    def sim(b: DayBook, ks: np.ndarray, **kw) -> LaneResults:
        return simulate(spec, b, day_idx, ks, sizing=sizing, max_eval_days=max_eval_days,
                        funded_days=funded_days, payout_cap=req.payout_cap, start=req.start,
                        **kw)

    ks = req.multipliers()
    warnings.extend(_leverage_warnings(caps, ks))
    lanes = sim(book, ks)
    grid = grid_stats(lanes, **econ)
    i_cur = int(np.flatnonzero(ks == 1.0)[0])
    cur = grid[i_cur]
    rec = grid[best_index(grid)]
    stress = _stress(sim, book, ks, cur, rec, req, econ)
    fans = _fans(sim, book, spec, cur, rec, req.n_samples, req.start)
    risk_cur = float(np.median(log.risk)) if log.has_risk else None
    outlook = None
    if req.start is not None or spec.instant_funded:  # the run starts funded
        outlook = funded_outlook(
            lanes, i_cur, horizon=funded_days, risks=size_risks(lanes, [g.ev for g in grid]),
            payouts_taken=req.start.payouts_taken if req.start is not None else 0,
            risk_per_trade=risk_cur,
            monthly_fees=monthly_fees(lanes, i_cur, req.monthly_fee,
                                      req.trading_days_per_month))

    return SimulationResult(
        velox_version=velox.__version__,
        ruleset=_ruleset_info(spec),
        config=RunConfig(
            n_paths=req.n_paths, seed=req.seed, preset_sha256=spec.content_hash(),
            trades_sha256=log.content_hash(), multipliers=[float(k) for k in ks],
            resampler=resampler, block_len=req.block_len, max_eval_days=max_eval_days,
            funded_days=funded_days, payout_cap=req.payout_cap,
            challenge_fee=req.challenge_fee, activation_fee=econ["activation_fee"],
            fee_refund_on_first_payout=econ["refund"], haircuts=list(req.haircuts),
            unit_step=req.unit_step, max_units=req.max_units,
            intratrade=str(book.intratrade), monthly_fee=req.monthly_fee,
            trading_days_per_month=req.trading_days_per_month, start=req.start,
            leverage=req.leverage,
            leverage_k_max=None if caps is None else round(caps.k_max, 4),
        ),
        inputs=InputSummary(quality=quality, trades=summarize(log.pnl),
                            days=summarize(book.daily_pnl())),
        grid=grid,
        recommendation=Recommendation(
            k=rec.k, k_current=cur.k, ev=rec.ev, ev_current=cur.ev,
            p_pass=rec.p_pass, p_pass_current=cur.p_pass,
            risk_per_trade_current=risk_cur,
            risk_per_trade_recommended=round(risk_cur * rec.k, 2) if risk_cur else None,
            rationale=_rationale(cur, rec, stress, outlook),
        ),
        stress=stress,
        fans=fans,
        funded=outlook,
        warnings=[*quality.warnings, *warnings],
        disclaimers=DISCLAIMERS,
    )
