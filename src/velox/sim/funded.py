"""Funded-account outlook: what happens next to an account that is already funded.

For a run that starts in the funded stage (an instant-funded preset, or an
existing account resumed from a :class:`FundedStartState`), the questions that
matter are no longer "do I pass?" but:

* will I reach my next payout before I breach?
* how long until that payout, and how big is it likely to be?
* which rule breaches me, and how large can I trade before that risk is too high?

Everything here is computed from the simulated lanes (:class:`LaneResults`);
probabilities carry 95% Wilson intervals. "Next payout" is the first payout taken
during the simulated horizon (the account's first payout when none is taken yet).
"""

from __future__ import annotations

import numpy as np

from velox.domain.outcomes import FUNDED_CODE, NONE, FundedOutcome
from velox.domain.rules.spec import FLOOR_TYPES
from velox.result import FundedOutlook, FundedSizeRisk, SafeSize
from velox.sim.engine import LaneResults
from velox.sim.optimizer import wilson

_BREACH = FUNDED_CODE[FundedOutcome.BREACHED]
_SURVIVED = FUNDED_CODE[FundedOutcome.SURVIVED]
_RETIRED = FUNDED_CODE[FundedOutcome.RETIRED]

#: breach-before-payout risk levels the sizing readout answers
RISK_LEVELS = (0.05, 0.10, 0.20)


def _breach_before_payout(res: LaneResults, m: int) -> np.ndarray:
    return (res.funded_outcome[m] == _BREACH) & (res.first_payout_day[m] == NONE)


def size_risks(res: LaneResults, evs: list[float]) -> list[FundedSizeRisk]:
    """Breach-before-payout and payout probabilities at every simulated size."""
    out = []
    for m, k in enumerate(res.multipliers):
        n = res.funded_outcome.shape[1]
        out.append(FundedSizeRisk(
            k=float(k),
            p_breach_before_payout=wilson(int(_breach_before_payout(res, m).sum()), n),
            p_payout=wilson(int((res.first_payout_day[m] != NONE).sum()), n),
            ev=evs[m]))
    return out


def safe_sizes(risks: list[FundedSizeRisk], risk_per_trade: float | None) -> list[SafeSize]:
    """For each risk level: the largest size k such that every simulated size up to and
    including k has a breach-before-payout probability of at most that level, judged on
    the upper end of its 95% interval (so a size only counts as safe when the simulation
    is confident it is).

    Breach-before-payout need not rise with size (a bigger size can reach the payout
    sooner) and sampling noise can make it zig-zag, so the scan stops at the first size
    that fails: "up to x1.5" must not include an x1.0 that failed."""
    out = []
    ordered = sorted(risks, key=lambda r: r.k)
    top = ordered[-1].k if ordered else None
    for level in RISK_LEVELS:
        k = None
        for r in ordered:
            if r.p_breach_before_payout.hi > level:
                break
            k = r.k
        out.append(SafeSize(
            max_breach_risk=level, k=k, at_grid_edge=k is not None and k == top,
            risk_per_trade=(round(risk_per_trade * k, 2)
                            if k is not None and risk_per_trade else None)))
    return out


def funded_outlook(res: LaneResults, m: int, *, horizon: int, risks: list[FundedSizeRisk],
                   payouts_taken: int, risk_per_trade: float | None,
                   monthly_fees: np.ndarray | None = None) -> FundedOutlook:
    """The funded outlook at multiplier index ``m`` (usually the trader's current size)."""
    fo = res.funded_outcome[m]
    n = len(fo)
    first_day = res.first_payout_day[m]
    paid = first_day != NONE
    days = first_day[paid]
    # P(first payout by day d), d = 1..horizon
    by_day = (np.searchsorted(np.sort(days), np.arange(1, horizon + 1), side="right") / n
              if n else np.zeros(0))
    reasons = {}
    for i, name in enumerate(FLOOR_TYPES):
        share = float(np.mean((fo == _BREACH) & (res.funded_fail_rule[m] == i)))
        if share > 0:
            reasons[name] = round(share, 6)
    return FundedOutlook(
        k=float(res.multipliers[m]),
        payouts_taken_before=payouts_taken,
        p_next_payout=wilson(int(paid.sum()), n),
        p_breach_before_payout=wilson(int(_breach_before_payout(res, m).sum()), n),
        p_breach=wilson(int((fo == _BREACH).sum()), n),
        p_survive=wilson(int((fo == _SURVIVED).sum()), n),
        p_retired=wilson(int((fo == _RETIRED).sum()), n),
        mean_payouts=round(float(res.n_payouts[m].mean()), 4) if n else 0.0,
        mean_gross_payouts=round(float(res.gross_payouts[m].mean()), 2) if n else 0.0,
        mean_trader_payouts=round(float(res.trader_payouts[m].mean()), 2) if n else 0.0,
        mean_monthly_fees=(round(float(monthly_fees.mean()), 2)
                           if monthly_fees is not None and n else 0.0),
        next_payout_gross_p50=(round(float(np.median(res.first_payout_gross[m][paid])), 2)
                               if paid.any() else None),
        days_to_next_payout={f"p{q}": float(np.quantile(days, q / 100))
                             for q in (10, 25, 50, 75, 90)} if paid.any() else None,
        p_paid_by_day=[round(float(v), 6) for v in by_day],
        breach_reasons=reasons,
        by_size=risks,
        safe_sizes=safe_sizes(risks, risk_per_trade),
    )
