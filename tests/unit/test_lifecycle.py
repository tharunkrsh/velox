"""The stage lifecycle shared by both engines: the transition table itself, the
stage plan, and instant-funded rule sets (no evaluation phases).

The engine parity tests cannot catch a lifecycle bug (both engines call the same
``day_end``), so the transitions are tested here directly and through the golden
scenarios, which have hand-computed expectations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from velox.app.cli import app
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.rules.lifecycle import TRANSITIONS, IllegalTransition, StagePlan
from velox.domain.rules.spec import FundedStartState, RulesetSpec
from velox.ingest import load_trades
from velox.presets import load_preset

GOLDEN = yaml.safe_load(
    (Path(__file__).parents[1] / "golden" / "rules" / "scenarios.yaml").read_text("utf-8"))
INSTANT = RulesetSpec.model_validate(GOLDEN["rulesets"]["instant"])
TWO_STEP = load_preset("ftmo-2step")
JOURNAL = Path(__file__).parents[1] / "fixtures" / "futures_journal.csv"


def _plan(spec, **kw):
    kw.setdefault("max_eval_days", 30)
    kw.setdefault("funded_days", 10)
    return StagePlan.from_spec(spec, **kw)


def test_transition_table_moves_through_every_stage():
    plan = _plan(TWO_STEP)
    assert (plan.n_phases, plan.FUNDED, plan.DONE) == (2, 2, 3)
    assert plan.target(0, "passed") == 1                 # phase 1 -> phase 2
    assert plan.target(1, "passed") == plan.FUNDED       # last phase -> funded
    for event in ("failed", "timed_out"):
        assert plan.target(0, event) == plan.DONE
    for event in ("breached", "survived"):
        assert plan.target(plan.FUNDED, event) == plan.DONE


def test_last_phase_pass_ends_the_path_without_a_funded_horizon():
    plan = _plan(TWO_STEP, funded_days=0)
    assert plan.funded is None
    assert plan.target(1, "passed") == plan.DONE


@pytest.mark.parametrize(("stage", "event"), [
    (0, "breached"),        # evaluation phases do not breach, they fail
    (0, "survived"),
    (2, "passed"),          # the funded stage is not passed
    (2, "failed"),
    (3, "survived"),        # nothing leaves the end state
])
def test_illegal_transitions_raise(stage, event):
    with pytest.raises(IllegalTransition):
        _plan(TWO_STEP).target(stage, event)


def test_every_table_entry_has_a_known_target():
    assert set(TRANSITIONS.values()) <= {"next", "ended"}


def test_plan_starts_fresh_or_resumed():
    assert _plan(TWO_STEP).first_stage == 0
    xfa = load_preset("topstep-50k")
    resumed = _plan(xfa, max_eval_days=0, start=FundedStartState(balance=500))
    assert resumed.first_stage == resumed.FUNDED
    lanes = resumed.start_lanes(3)
    assert list(lanes.acct.balance) == [500, 500, 500]
    assert list(lanes.outcome) == [0, 0, 0]  # PASSED: the evaluation is behind it


def test_instant_funded_plan_starts_in_the_funded_stage():
    plan = _plan(INSTANT)
    assert (plan.n_phases, plan.first_stage, plan.FUNDED) == (0, 0, 0)
    with pytest.raises(ValueError, match="funded_days"):
        _plan(INSTANT, funded_days=0)


def test_rule_set_needs_a_phase_or_a_funded_stage():
    doc = {**GOLDEN["rulesets"]["instant"], "funded": None}
    with pytest.raises(ValidationError, match="no evaluation phases"):
        RulesetSpec.model_validate(doc)
    assert INSTANT.instant_funded and not TWO_STEP.instant_funded


def test_instant_funded_simulation_end_to_end():
    log = load_trades(JOURNAL, timezone="America/Chicago")
    spec = INSTANT.with_balance(50_000)
    req = SimulationRequest(challenge_fee=100, n_paths=200, k_min=0.5, k_max=1.0, k_step=0.5,
                            haircuts=[0.5], funded_days=20, n_samples=2)
    res = run_simulation(log, spec, req)
    assert all(g.p_pass.p == 1.0 for g in res.grid)  # no evaluation to fail
    assert res.ruleset.phases == [] and res.ruleset.phase_targets == []
    fan = res.fans[0]
    assert len(fan.days) == 21 and fan.quantiles["p50"][0] == spec.funded_start
    assert all(np.isfinite(fan.quantiles["p50"]))
    with pytest.raises(ValueError, match="funded_days"):
        run_simulation(log, spec, req.model_copy(update={"funded_days": 0}))


def test_cli_replay_of_an_instant_funded_preset(tmp_path):
    preset = tmp_path / "instant.yaml"
    preset.write_text(yaml.safe_dump({**GOLDEN["rulesets"]["instant"],
                                      "initial_balance": 50_000}), encoding="utf-8")
    r = CliRunner().invoke(app, ["replay", str(JOURNAL), "-p", str(preset),
                                 "--tz", "America/Chicago"])
    assert r.exit_code == 0, r.output
    assert "attempt 1" in r.output and ("BREACHED" in r.output or "NOT BREACHED" in r.output)
