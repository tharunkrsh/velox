"""Statistical regression: a fixed-seed run must reproduce stored outcome counts.

The run is deterministic (seeded PCG64, no global RNG), so the counts below are
exact. A failure means simulation behaviour changed: if the change is
intended (a rule fix, a new resampler), re-derive the numbers, explain the
difference in the commit, and update them. It is never "flaky".

Stored 2026-11-30 after rule boundaries moved to cent comparisons. Topstep EVs at k=1.0/1.5
re-derived 2026-11-30: the XFA payout cap per request on the 50K was corrected from $5,000
to $2,000 (Topstep Payout Policy); pass/fail counts are unchanged. Topstep EVs at k=0.5/1.0
moved by one cent (2026-11-30) when payouts became whole cents (rounded down).
Samuel & Co Instant 10K and a resumed funded account added 2026-11-30.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from velox.app.simulation import SimulationRequest, run_simulation
from velox.ingest import load_trades
from velox.presets import load_preset

JOURNAL = Path(__file__).parents[1] / "fixtures" / "futures_journal.csv"
N = 2000
REQ = SimulationRequest(challenge_fee=49, n_paths=N, seed=20261130, k_min=0.5, k_max=1.5,
                        k_step=0.5, haircuts=[0.5], max_eval_days=60, funded_days=40,
                        n_samples=0)

# preset -> k -> (passed, daily-loss fails, max-loss fails, timeouts, EV)
STORED = {
    "topstep-50k": {0.5: (1675, 0, 51, 274, 1232.09), 1.0: (1599, 0, 401, 0, 2255.62),
                    1.5: (1391, 0, 609, 0, 2306.72)},
    "ftmo-2step": {0.5: (0, 0, 0, 2000, -49.00), 1.0: (124, 0, 0, 1876, 247.75),
                   1.5: (901, 0, 0, 1099, 3218.48)},
    # instant funded: every lane "passes" (no evaluation); EV is the funded payouts
    "samuel-instant-10k": {0.5: (2000, 0, 0, 0, 391.67), 1.0: (2000, 0, 0, 0, -24.94),
                           1.5: (2000, 0, 0, 0, -37.76)},
}


@pytest.fixture(scope="module")
def journal():
    return load_trades(JOURNAL, timezone="America/Chicago")


@pytest.mark.parametrize("preset", sorted(STORED))
def test_fixed_seed_reproduces_stored_counts(journal, preset):
    r = run_simulation(journal, load_preset(preset), REQ)
    got = {g.k: (round(g.p_pass.p * N), round(g.p_fail_daily_loss.p * N),
                 round(g.p_fail_max_loss.p * N), round(g.p_timeout.p * N), g.ev)
           for g in r.grid}
    for k, (passed, daily, maxloss, timeout, ev) in STORED[preset].items():
        assert got[k][:4] == (passed, daily, maxloss, timeout), f"k={k}"
        assert got[k][4] == pytest.approx(ev, abs=0.01), f"k={k}"


def test_fixed_seed_reproduces_a_resumed_funded_account(journal):
    """The funded-resume path (the user's main use): a Samuel & Co Instant 10K at
    10,250 with the dashboard floor at 9,750. Fees are sunk, so EV is payouts only."""
    req = SimulationRequest(**{**REQ.model_dump(), "challenge_fee": 0,
                               "start": {"balance": 10_250, "max_loss_floor": 9_750}})
    r = run_simulation(journal, load_preset("samuel-instant-10k"), req)
    f = r.funded
    assert (round(f.p_breach.p * N), round(f.p_next_payout.p * N)) == (2000, 39)
    assert f.mean_trader_payouts == pytest.approx(33.45, abs=0.01)
    assert {g.k: g.ev for g in r.grid} == pytest.approx(
        {0.5: 538.97, 1.0: 33.45, 1.5: 16.28}, abs=0.01)
