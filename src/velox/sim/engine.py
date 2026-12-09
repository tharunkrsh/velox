"""Vectorised Monte Carlo rule engine.

Runs every (multiplier, path) pair as one *lane*. The loop is time-major (over
simulated days, then over the j-th trade of the day) and every operation is
vectorised across lanes. Rule maths (:mod:`velox.domain.rules.spec`) and the
day-end stage lifecycle (:mod:`velox.domain.rules.lifecycle`: phase passes,
timeouts, funded breaches, payouts) are shared with the reference engine; they
accept an :class:`Account` whose fields are NumPy arrays, so both engines
evaluate identical code. Only the per-trade loop is
written twice; parity with the reference engine
(:mod:`velox.domain.rules.reference`) is enforced by
``tests/unit/test_engine_parity.py`` and both engines run the hand-computed
golden scenarios.

Common random numbers: every multiplier replays the same resampled day
sequences, so differences between multipliers come from sizing alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velox.domain.daybook import DayBook
from velox.domain.outcomes import FUNDED_OUTCOMES, NONE, OUTCOMES
from velox.domain.rules.lifecycle import FAIL_CODE, DayFlags, StagePlan, day_end
from velox.domain.rules.spec import (
    FLOOR_CODE,
    FLOOR_TYPES,
    Account,
    FundedStartState,
    RulesetSpec,
    money_le,
)
from velox.domain.sizing import SizingModel

_R, _NONE = FLOOR_CODE, NONE
_FAIL_CODE = FAIL_CODE


@dataclass(frozen=True)
class LaneResults:
    """Per-lane results, shape (n_multipliers, n_paths) unless noted."""

    multipliers: np.ndarray
    outcome: np.ndarray            # index into OUTCOMES
    fail_rule: np.ndarray          # index into RULE_TYPES, -1 = none
    phase_reached: np.ndarray
    days_used: np.ndarray
    consistency_delay_days: np.ndarray
    halted_days: np.ndarray
    funded_outcome: np.ndarray     # index into FUNDED_OUTCOMES, -1 = not funded
    funded_fail_rule: np.ndarray
    funded_days_used: np.ndarray
    n_payouts: np.ndarray
    gross_payouts: np.ndarray
    trader_payouts: np.ndarray
    first_payout_day: np.ndarray   # funded day of the run's first payout, -1 = none
    first_payout_gross: np.ndarray  # gross amount of that payout, 0 = none
    # (n_recorded, n_paths, n_days) EOD balance per recorded multiplier, NaN after the stage
    # ends: of the evaluation (n_days = max_eval_days), or of the funded stage when the run
    # starts funded (instant funding or a resumed account; n_days = funded_days)
    stage_balances: np.ndarray | None

    def lane(self, m: int, p: int) -> dict[str, object]:
        """Decoded result of one lane, keyed like the reference engine's ``PathResult``."""
        def dec(table, code):
            return None if code == _NONE else table[code]

        return {
            "outcome": OUTCOMES[self.outcome[m, p]],
            "fail_rule": dec(FLOOR_TYPES, self.fail_rule[m, p]),
            "phase_reached": int(self.phase_reached[m, p]),
            "days_used": int(self.days_used[m, p]),
            "consistency_delay_days": int(self.consistency_delay_days[m, p]),
            "halted_days": int(self.halted_days[m, p]),
            "funded_outcome": dec(FUNDED_OUTCOMES, self.funded_outcome[m, p]),
            "funded_fail_rule": dec(FLOOR_TYPES, self.funded_fail_rule[m, p]),
            "funded_days_used": int(self.funded_days_used[m, p]),
            "n_payouts": int(self.n_payouts[m, p]),
            "gross_payouts": float(self.gross_payouts[m, p]),
            "trader_payouts": float(self.trader_payouts[m, p]),
            "first_payout_day": (None if self.first_payout_day[m, p] == _NONE
                                 else int(self.first_payout_day[m, p])),
            "first_payout_gross": float(self.first_payout_gross[m, p]),
        }


def _first_max_hit(floors, values, a: Account, mask_rule):
    """For each lane: index of the breached floor with the highest level (first on ties),
    or -1. ``mask_rule(r)`` selects which rules are eligible."""
    n = len(values)
    best = np.full(n, -np.inf)
    choice = np.full(n, _NONE)
    for i, r in enumerate(floors):
        if not mask_rule(r):
            continue
        f = np.broadcast_to(np.asarray(r.floor(a), dtype=float), (n,))
        hit = r.hits(values, f) & (f > best)
        best = np.where(hit, f, best)
        choice = np.where(hit, i, choice)
    return choice, best


def _run_day_group(floors, phase, a: Account, base, ntr, pnl_f, adv_f, live_f) -> DayFlags:
    """One trading day for a group of lanes in the same stage; updates ``a`` in place.

    Mirrors ``reference._run_day``; lanes stop for the day on fail, halt or an
    intraday pass (``stopped``).
    """
    n = len(base)
    a.day_start_balance = a.balance.copy()
    a.day_pnl = np.zeros(n)
    a.traded_today = np.zeros(n, dtype=bool)
    stopped = np.zeros(n, dtype=bool)
    failed = np.zeros(n, dtype=bool)
    halted = np.zeros(n, dtype=bool)
    passed = np.zeros(n, dtype=bool)
    code = np.full(n, _NONE)
    rule_ix = np.full(n, _NONE)
    # lookup by hit index + 1 (index 0 = no hit)
    is_fail_tab = np.array([False] + [r.effect == "fail" for r in floors])
    is_halt_tab = np.array([False] + [r.effect != "fail" for r in floors])
    code_tab = np.array([_NONE] + [_FAIL_CODE[r.reason] if r.effect == "fail" else _NONE
                                   for r in floors])
    rule_tab = np.array([_NONE] + [_R[r.type] if r.effect == "fail" else _NONE for r in floors])

    def record_fail(lanes, hit):  # lanes have not failed yet today, so NONE stays NONE
        code[lanes] = code_tab[hit + 1]
        rule_ix[lanes] = rule_tab[hit + 1]
    check_pass = phase is not None and phase.stop_on_target

    # Floors that cannot move intraday (static, daily, EOD trailing) are computed once per
    # day; intraday trailing floors depend on equity_peak and are recomputed per trade.
    # A cheap "any lane near a floor?" test lets most trade steps skip exact hit selection.
    def _max_floor(sel):
        m = np.full(n, -np.inf)
        for r in floors:
            if sel(r):
                m = np.maximum(m, r.floor(a))
        return m

    has_close = any(not r.includes_floating for r in floors)
    const_float = _max_floor(lambda r: r.includes_floating and not r.moves_intraday)
    const_close = (_max_floor(lambda r: not r.includes_floating and not r.moves_intraday)
                   if has_close else None)
    moving_float = [r for r in floors if r.moves_intraday and r.includes_floating]
    moving_close = [r for r in floors if r.moves_intraday and not r.includes_floating]

    for j in range(int(ntr.max()) if n else 0):
        act = (j < ntr) & ~stopped
        if not act.any():
            break
        tr = np.where(act, base + j, 0)
        live = act & live_f[tr]
        if not live.any():
            continue
        a.traded_today |= live
        bal = a.balance
        trough = bal - np.where(live, adv_f[tr], 0.0)
        settle = bal + np.where(live, pnl_f[tr], 0.0)

        mf = const_float
        for r in moving_float:
            mf = np.maximum(mf, r.floor(a))
        near = money_le(trough, mf)  # superset of every rule's hits() test
        if has_close:
            mc = const_close
            for r in moving_close:
                mc = np.maximum(mc, r.floor(a))
            near |= money_le(settle, mc)
        near &= live

        eq_pre = a.equity_peak
        # default: every live trade settles normally
        a.balance = settle
        a.day_pnl = settle - a.day_start_balance
        a.equity_peak = np.maximum(eq_pre, settle)
        ok = live

        if near.any():
            # exact hit selection only for the (few) lanes at or below some floor,
            # evaluated on the pre-trade state as in the reference engine
            ix = np.flatnonzero(near)
            sub = a.take(ix, balance=bal[ix], equity_peak=eq_pre[ix])
            tr_ix, st_ix = trough[ix], settle[ix]
            hit, level = _first_max_hit(floors, tr_ix, sub, lambda r: r.includes_floating)
            liq = level
            if has_close:
                hit2, _ = _first_max_hit(floors, st_ix, sub, lambda r: not r.includes_floating)
                use2 = (hit < 0) & (hit2 >= 0)
                hit = np.where(use2, hit2, hit)
                liq = np.where(use2, st_ix, liq)
            new_bal = np.where(hit >= 0, liq, st_ix)
            is_fail = is_fail_tab[hit + 1]
            is_halt = is_halt_tab[hit + 1]
            record_fail(ix, hit)
            a.balance[ix] = new_bal
            a.day_pnl[ix] = new_bal - a.day_start_balance[ix]
            a.equity_peak[ix] = np.where(is_fail, eq_pre[ix], np.maximum(eq_pre[ix], new_bal))
            failed[ix[is_fail]] = True
            stopped[ix[is_fail]] = True
            ok = ok.copy()
            ok[ix[is_fail]] = False

            if is_halt.any():
                hx = ix[is_halt]
                deep, _ = _first_max_hit(floors, a.balance[hx], a.take(hx),
                                         lambda r: r.effect == "fail")
                record_fail(hx, deep)
                failed[hx[deep >= 0]] = True
                halted[hx[deep < 0]] = True
                stopped[hx] = True
                ok[hx] = False

        if check_pass:
            # cheap gate on all lanes, exact pass conditions only where the target is met
            cand = ok & np.asarray(phase.target_met(a), dtype=bool)
            if cand.any():
                cx = np.flatnonzero(cand)
                done = np.asarray(phase.pass_ok(a.take(cx)), dtype=bool)
                passed[cx[done]] = True
                stopped[cx[done]] = True
    traded = a.close_day(keep=~failed)
    return DayFlags(failed, halted, passed, code, rule_ix, traded)


def simulate(
    ruleset: RulesetSpec,
    book: DayBook,
    day_idx: np.ndarray,
    multipliers: np.ndarray,
    *,
    sizing: SizingModel | None = None,
    max_eval_days: int,
    funded_days: int = 0,
    payout_cap: float | None = None,
    record_multipliers: list[int] | None = None,
    chunk_lanes: int = 24_000,
    start: FundedStartState | None = None,
) -> LaneResults:
    """Simulate all lanes. ``day_idx[p, t]`` is the historical day replayed by path p
    on simulated day t; it needs at least ``max_eval_days + funded_days`` columns.

    With ``start``, every lane resumes an existing funded account in that state and
    only the funded stage runs (``max_eval_days`` must be 0); lanes report the
    evaluation as passed, and ``n_payouts`` counts only payouts taken in the run.

    Lanes are independent, so paths are processed in blocks of about ``chunk_lanes``
    lanes to keep the working set cache-sized; results are identical for any block size.
    """
    M = len(multipliers)
    per = max(1, chunk_lanes // max(M, 1))
    parts = [
        _simulate_block(ruleset, book, day_idx[i:i + per], multipliers, sizing=sizing,
                        max_eval_days=max_eval_days, funded_days=funded_days,
                        payout_cap=payout_cap, record_multipliers=record_multipliers,
                        start=start)
        for i in range(0, len(day_idx), per)
    ]
    if len(parts) == 1:
        return parts[0]

    def cat(name):  # every per-lane field has the path axis at position 1
        arrays = [getattr(r, name) for r in parts]
        return None if arrays[0] is None else np.concatenate(arrays, axis=1)

    fields = {f: cat(f) for f in LaneResults.__dataclass_fields__ if f != "multipliers"}
    return LaneResults(multipliers=parts[0].multipliers, **fields)


def _simulate_block(
    ruleset: RulesetSpec,
    book: DayBook,
    day_idx: np.ndarray,
    multipliers: np.ndarray,
    *,
    sizing: SizingModel | None,
    max_eval_days: int,
    funded_days: int,
    payout_cap: float | None,
    record_multipliers: list[int] | None,
    start: FundedStartState | None = None,
) -> LaneResults:
    sizing = sizing or SizingModel()
    multipliers = np.asarray(multipliers, dtype=float)
    M, (P, n_cols) = len(multipliers), day_idx.shape
    horizon = max_eval_days + (funded_days if ruleset.funded is not None else 0)
    if n_cols < horizon:
        raise ValueError(f"day_idx has {n_cols} columns, need {horizon}")
    L, T = M * P, book.n_trades

    # per-multiplier scaled trades, flattened [m * T + trade]
    scaled = [book.scaled(k, sizing) for k in multipliers]
    pnl_f = np.concatenate([s[0] for s in scaled])
    adv_f = np.concatenate([s[1] for s in scaled])
    live_f = np.concatenate([s[2] > 0 for s in scaled])
    counts = np.diff(book.offsets)
    lane_m = np.repeat(np.arange(M), P)
    lane_p = np.tile(np.arange(P), M)
    trade_base = lane_m * T

    plan = StagePlan.from_spec(ruleset, max_eval_days=max_eval_days, funded_days=funded_days,
                               payout_cap=payout_cap, start=start)
    lanes = plan.start_lanes(L)
    st, stage, n_phases = lanes.acct, lanes.stage, plan.n_phases

    rec_lanes = (np.concatenate([np.arange(m * P, (m + 1) * P) for m in record_multipliers])
                 if record_multipliers else np.zeros(0, dtype=np.int64))
    starts_funded = plan.first_stage == plan.FUNDED
    rec_stage = plan.FUNDED if starts_funded else None  # None = any evaluation phase
    rec_days = plan.funded_days if starts_funded else max_eval_days
    rec_count = lanes.f_days if starts_funded else lanes.days_used
    rec = np.full((len(rec_lanes), rec_days), np.nan) if record_multipliers else None

    for t in range(horizon):
        active = np.flatnonzero(stage != plan.DONE)
        if not len(active):
            break
        day = day_idx[lane_p[active], t]
        first = book.offsets[day]
        ntr = counts[day]

        today = DayFlags.empty(L)
        open_stage = stage[active]  # stage of each active lane at the start of the day
        for s in np.unique(open_stage):
            gsel = open_stage == s
            g = active[gsel]
            whole = len(g) == L  # every lane in one group: work on the accounts in place
            loc = st if whole else st.take(g)
            today.put(g, _run_day_group(
                plan.floors(int(s)), plan.phase(int(s)),
                loc, trade_base[g] + first[gsel], ntr[gsel], pnl_f, adv_f, live_f))
            if whole:
                lanes.acct = st = loc
            else:
                st.put(g, loc)

        if rec is not None:  # EOD balances, before a passed phase resets them
            ev = active[open_stage < n_phases if rec_stage is None else open_stage == rec_stage]
            in_rec = np.isin(rec_lanes, ev)
            col = rec_count[rec_lanes[in_rec]]
            rec[np.flatnonzero(in_rec), col] = st.balance[rec_lanes[in_rec]]
        day_end(plan, lanes, active, open_stage, today)

    funded = plan.funded
    split = funded.payout.split if funded is not None else 0.0

    def sh(x):
        return x.reshape(M, P)

    return LaneResults(
        multipliers=multipliers, outcome=sh(lanes.outcome), fail_rule=sh(lanes.fail_rule),
        phase_reached=sh(lanes.phase_reached), days_used=sh(lanes.days_used),
        consistency_delay_days=sh(lanes.delay), halted_days=sh(lanes.halted_days),
        funded_outcome=sh(lanes.f_outcome), funded_fail_rule=sh(lanes.f_fail_rule),
        funded_days_used=sh(lanes.f_days), n_payouts=sh(st.payouts - lanes.payouts_before),
        gross_payouts=sh(lanes.gross),
        trader_payouts=sh(lanes.gross * split),
        first_payout_day=sh(lanes.first_pay_day), first_payout_gross=sh(lanes.first_pay_gross),
        stage_balances=None if rec is None else rec.reshape(-1, P, rec_days),
    )
