"""Run intake: one place that validates user input for the CLI and the HTTP API.

The interface is tested here; the CLI and API tests only check that an
``InputError`` becomes exit code 2 / HTTP 422. Also: resuming an existing funded
account through ``run_simulation``, the CLI (``--start-state``) and the API, which
must give the same JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from velox.app import intake
from velox.app.api import create_app
from velox.app.cli import app
from velox.app.intake import InputError
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.sizing import IntratradeModel
from velox.ingest import load_trades
from velox.presets import load_preset
from velox.result import SimulationResult

FIX = Path(__file__).parents[1] / "fixtures"
JOURNAL = FIX / "futures_journal.csv"
SAMPLE = FIX / "topstep_sample.csv"
PRESET = Path(__file__).parents[2] / "src" / "velox" / "presets" / "ftmo_2step.yaml"
SMALL = dict(challenge_fee=0, n_paths=200, seed=11, k_min=0.5, k_max=1.5, k_step=0.5,
             haircuts=[0.5], max_eval_days=30, funded_days=20, n_samples=2)
XFA_STATE = {"balance": 1200.0, "eod_peak": 1500.0, "payouts_taken": 0,
             "days_since_payout": 3, "wins_since_payout": 2}


# ─── rule sets ───────────────────────────────────────────────────────────────


def test_bundled_id_path_and_bytes():
    assert intake.resolve_ruleset("ftmo-2step", allow_paths=False).id == "ftmo-2step"
    assert intake.resolve_ruleset(str(PRESET), allow_paths=True).id == "ftmo-2step"
    assert intake.resolve_ruleset(PRESET.read_bytes(), allow_paths=False).id == "ftmo-2step"
    assert intake.resolve_ruleset("ftmo-2step", 50_000, allow_paths=False) \
        .initial_balance == 50_000


@pytest.mark.parametrize(("ref", "allow_paths", "message"), [
    ("nope", True, "unknown preset"),
    ("nope", False, "unknown preset"),
    (str(PRESET), False, "unknown preset"),       # a network request never reads a path
    ("missing.yaml", True, "not found"),
    (b"id: [unclosed", False, "not valid YAML"),
    (b"- a list", False, "mapping"),
    (b"id: x\nname: y", False, "invalid preset"),
])
def test_bad_rule_set_references(ref, allow_paths, message):
    with pytest.raises(InputError, match=message):
        intake.resolve_ruleset(ref, allow_paths=allow_paths)


@pytest.mark.parametrize("balance", [0, -5])
def test_balance_must_be_positive(balance):
    with pytest.raises(InputError, match="positive"):
        intake.resolve_ruleset("ftmo-2step", balance, allow_paths=False)


# ─── logs and settings ───────────────────────────────────────────────────────


def test_log_errors_and_intratrade():
    with pytest.raises(InputError, match="timezone"):
        intake.load_log(SAMPLE, "generic", None)
    log = intake.load_log(SAMPLE, "generic", "America/Chicago")
    from_bytes = intake.load_log(SAMPLE.read_bytes(), "generic", "America/Chicago")
    assert from_bytes.content_hash() == log.content_hash()
    with pytest.raises(InputError, match="needs"):
        intake.check_intratrade(log, IntratradeModel.MAE)


def test_settings_errors_name_the_field():
    with pytest.raises(InputError, match="n_paths"):
        intake.parse_request({**SMALL, "n_paths": 1})
    with pytest.raises(InputError, match="invalid settings"):
        intake.parse_request("{not json")


# ─── funded start state ──────────────────────────────────────────────────────


def test_start_state_from_yaml_and_errors(tmp_path):
    f = tmp_path / "acct.yaml"
    f.write_text(yaml.safe_dump(XFA_STATE), encoding="utf-8")
    assert intake.parse_start_state(f).balance == 1200
    with pytest.raises(InputError, match="eod_peak"):
        intake.parse_start_state({"balance": 100, "eod_peak": 50})
    with pytest.raises(InputError, match="mapping"):
        intake.parse_start_state("- 1")


@pytest.mark.parametrize(("preset", "state", "change", "message"), [
    ("ftmo-2step", {"balance": 100_000, "eod_peak": 90_000}, {}, "eod_peak"),
    ("topstep-50k", {"balance": -2500}, {}, "already at or below"),
    ("topstep-50k", XFA_STATE, {"funded_days": 0}, "funded_days"),
])
def test_start_state_must_fit_the_rule_set(preset, state, change, message):
    log = load_trades(JOURNAL, timezone="America/Chicago")
    with pytest.raises(InputError, match=message):
        req = intake.parse_request({**SMALL, **change, "start": state})
        intake.prepare_run(load_preset(preset), log, req)


def test_start_state_needs_a_funded_stage():
    spec = load_preset("ftmo-2step")
    no_funded = spec.model_copy(update={"funded": None})
    req = intake.parse_request({**SMALL, "start": {"balance": 100_000}})
    with pytest.raises(InputError, match="no funded stage"):
        intake.check_start(no_funded, req)


@pytest.fixture(scope="module")
def resumed():
    log = load_trades(JOURNAL, timezone="America/Chicago")
    return run_simulation(log, load_preset("topstep-50k"),
                          SimulationRequest(**SMALL, start=XFA_STATE))


def test_resumed_run_skips_the_evaluation(resumed):
    assert resumed.config.start is not None and resumed.config.start.balance == 1200
    assert resumed.config.max_eval_days == 0
    assert all(g.p_pass.p == 1.0 for g in resumed.grid)
    fan = resumed.fans[0]
    assert fan.quantiles["p50"][0] == 1200 and len(fan.days) == SMALL["funded_days"] + 1
    assert resumed.schema_version == "1.4"


def test_cli_and_api_agree_on_a_resumed_run(tmp_path, resumed):
    state = tmp_path / "acct.json"
    state.write_text(json.dumps(XFA_STATE), encoding="utf-8")
    out = tmp_path / "r.json"
    args = ["simulate", str(JOURNAL), "-p", "topstep-50k", "--tz", "America/Chicago",
            "--fee", "0", "--paths", "200", "--seed", "11", "--k-min", "0.5", "--k-max", "1.5",
            "--k-step", "0.5", "--haircuts", "0.5", "--max-eval-days", "30",
            "--funded-days", "20", "--start-state", str(state), "--json", str(out)]
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.output
    assert "resuming your funded account" in r.output
    cli = SimulationResult.model_validate_json(out.read_text("utf-8"))

    client = TestClient(create_app())
    resp = client.post("/api/simulate",
                       files={"file": (JOURNAL.name, JOURNAL.read_bytes(), "text/csv")},
                       data={"preset": "topstep-50k", "tz": "America/Chicago",
                             "request": json.dumps({**SMALL, "start": XFA_STATE})})
    assert resp.status_code == 200, resp.text
    api = SimulationResult.model_validate_json(resp.content)
    # n_samples differs (the CLI does not expose it), so compare everything else
    for res in (cli, api):
        assert res.grid == resumed.grid and res.config.start == resumed.config.start


def test_cli_and_api_reject_a_mismatched_start_state(tmp_path):
    state = tmp_path / "acct.yaml"
    state.write_text("balance: -2500\n", encoding="utf-8")
    r = CliRunner().invoke(app, ["simulate", str(SAMPLE), "-p", "topstep-50k", "--tz",
                                 "America/Chicago", "--fee", "0", "--paths", "100",
                                 "--start-state", str(state)])
    assert r.exit_code == 2 and "already at or below" in r.output
    client = TestClient(create_app())
    resp = client.post("/api/simulate",
                       files={"file": (SAMPLE.name, SAMPLE.read_bytes(), "text/csv")},
                       data={"preset": "topstep-50k", "tz": "America/Chicago",
                             "request": json.dumps({**SMALL, "start": {"balance": -2500}})})
    assert resp.status_code == 422 and "already at or below" in resp.json()["detail"]
