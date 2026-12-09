"""Every bundled preset: provenance, structure, and a tiny end-to-end simulation.

A preset that fails here would fail for a user the first time they pick it, so each
one is loaded, rescaled and run through ``run_simulation`` on the fixture journal.
Also covers grouping presets by firm (CLI, API) and the rule kinds added for the
multi-firm presets (min_profitable_days, min_amount_pct, strict payout consistency,
winning days only after the first payout)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from velox.app.cli import app
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.rules.spec import Account, AmountLimits, PayoutPolicy, PhaseSpec, RulesetSpec
from velox.ingest import load_trades
from velox.presets import OTHER_FIRM, firm_of, list_presets, presets_by_firm

PRESET_DIR = Path(__file__).parents[2] / "src" / "velox" / "presets"
JOURNAL = Path(__file__).parents[1] / "fixtures" / "futures_journal.csv"
PRESETS = list_presets()
IDS = [p.id for p in PRESETS]
TINY = dict(challenge_fee=100, n_paths=200, seed=3, k_min=0.5, k_max=1.0, k_step=0.5,
            haircuts=[0.5], max_eval_days=30, funded_days=20, n_samples=0)


@pytest.fixture(scope="module")
def journal():
    return load_trades(JOURNAL, timezone="America/Chicago")


# ── provenance: every rule value must be traceable to a source ────────────────

@pytest.mark.parametrize("spec", PRESETS, ids=IDS)
def test_preset_has_provenance(spec):
    assert spec.firm, f"{spec.id}: set 'firm' so the preset is grouped by firm"
    assert spec.source_urls, f"{spec.id}: no source_urls"
    assert all(u.startswith("https://") for u in spec.source_urls)
    assert dt.date(2026, 1, 1) <= spec.verified_at <= dt.date.today()
    assert any("Not affiliated" in n for n in spec.notes), f"{spec.id}: missing disclaimer"


@pytest.mark.parametrize("spec", PRESETS, ids=IDS)
def test_preset_file_name_matches_id(spec):
    assert (PRESET_DIR / f"{spec.id.replace('-', '_')}.yaml").is_file()


@pytest.mark.parametrize("spec", PRESETS, ids=IDS)
def test_preset_rescales(spec):
    half = spec.with_balance(spec.initial_balance / 2)
    assert half.initial_balance == spec.initial_balance / 2
    assert half.content_hash() != spec.content_hash()


# ── every preset runs end to end on the fixture ───────────────────────────────

@pytest.mark.parametrize("spec", PRESETS, ids=IDS)
def test_preset_runs_a_tiny_simulation(journal, spec):
    r = run_simulation(journal, spec, SimulationRequest(**TINY))
    assert [g.k for g in r.grid] == [0.5, 1.0]
    for g in r.grid:
        ended = g.p_pass.p + g.p_fail_daily_loss.p + g.p_fail_max_loss.p + g.p_timeout.p
        assert ended <= 1 + 1e-9
        assert 0 <= g.p_payout.p <= g.p_pass.p + 1e-9
        assert math.isfinite(g.ev) and math.isfinite(g.mean_net_payout)
    if spec.instant_funded:
        assert r.funded is not None
        assert all(g.p_pass.p == 1 for g in r.grid)
    else:
        assert r.funded is None


# ── grouping by firm ──────────────────────────────────────────────────────────

def test_presets_grouped_by_firm():
    groups = presets_by_firm()
    assert list(groups) == sorted(groups, key=str.lower)
    assert sum(len(v) for v in groups.values()) == len(PRESETS)
    for firm, specs in groups.items():
        assert all(firm_of(s) == firm for s in specs)
    assert [s.id for s in groups["Topstep"]] == ["topstep-50k", "topstep-100k", "topstep-150k"]
    assert {"FTMO", "Samuel & Co Trading", "Topstep", "Apex Trader Funding", "FundingPips",
            "FundedNext", "The5ers", "Alpha Capital Group", "E8 Markets"} <= set(groups)


def test_preset_without_firm_goes_last_as_other():
    spec = next(p for p in PRESETS if p.id == "ftmo-2step")
    anon = RulesetSpec.model_validate({**spec.model_dump(), "id": "custom", "firm": None})
    groups = presets_by_firm([anon, spec])
    assert list(groups) == ["FTMO", OTHER_FIRM]


def test_cli_presets_lists_firm_headings():
    out = CliRunner().invoke(app, ["presets"]).output
    lines = out.splitlines()
    assert "Samuel & Co Trading" in lines and "FTMO" in lines
    assert any(line.strip().startswith("topstep-50k") for line in lines)
    assert lines.index("Topstep") < next(i for i, x in enumerate(lines) if "topstep-150k" in x)


def test_api_meta_reports_firm_in_group_order():
    from fastapi.testclient import TestClient

    from velox.app.api import create_app
    meta = TestClient(create_app()).get("/api/meta").json()
    firms = [p["firm"] for p in meta["presets"]]
    # one contiguous run per firm, in the grouped order
    runs = [f for i, f in enumerate(firms) if i == 0 or firms[i - 1] != f]
    assert runs == list(presets_by_firm())


# ── new rule kinds: validation and units ──────────────────────────────────────

def _phase(conds):
    return {"name": "P", "floors": [{"type": "static_max_loss", "amount": 1000}],
            "pass_conditions": [{"type": "profit_target", "amount": 500}, *conds]}


def test_one_min_profitable_days_per_phase():
    rule = {"type": "min_profitable_days", "days": 2, "threshold": {"amount": 100}}
    PhaseSpec.model_validate(_phase([rule]))
    with pytest.raises(ValidationError, match="at most one min_profitable_days"):
        PhaseSpec.model_validate(_phase([rule, rule]))
    with pytest.raises(ValidationError):
        PhaseSpec.model_validate(_phase([{**rule, "threshold": {}}]))


def test_min_amount_pct_scales_with_the_account():
    lim = AmountLimits(min_amount=100, min_amount_pct=0.01)
    assert lim.min_value(5_000) == 100       # the absolute floor wins on a small account
    assert lim.min_value(100_000) == 1_000
    policy = PayoutPolicy(split=1.0, conditions=[lim])
    a = Account.fresh(100_000, 100_000).repeat(2)
    a.balance = np.array([100_900.0, 101_000.0])
    paid = policy.settle_day(a, np.array([True, True]))
    assert paid.tolist() == [0.0, 1_000.0]


def test_apex_payout_policy_keeps_the_locked_threshold():
    """Apex PA: a payout must not restart the trailing peak (the threshold is locked
    at start + 100 once the safety net is reached)."""
    spec = next(p for p in PRESETS if p.id == "apex-eod-50k")
    assert spec.funded.payout.reset_peaks_on_payout is False
    floor = spec.funded.floors[0]
    a = Account.fresh(50_000, 50_000)
    a.eod_peak, a.balance = 53_000.0, 51_100.0
    assert float(floor.floor(a)) == 50_100.0
