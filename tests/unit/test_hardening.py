"""Hardening: input parsing, validation and error messages on every surface.

Each test pins a bug found in the baseline audit (wrong numbers, tracebacks,
HTTP 500s or a hang) so it cannot come back.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from velox.app.api import create_app
from velox.app.cli import app
from velox.app.simulation import SimulationRequest, run_simulation
from velox.domain.trades import TradeLogError
from velox.ingest import load_trades
from velox.ingest.generic import _to_number
from velox.presets import _index_by_id, load_preset

FIX = Path(__file__).parent.parent / "fixtures"
JOURNAL = FIX / "futures_journal.csv"   # has units, risk and mae
SAMPLE = FIX / "topstep_sample.csv"     # no risk, no mae
PRESET_DIR = Path(__file__).parents[2] / "src" / "velox" / "presets"
runner = CliRunner()

SMALL = dict(challenge_fee=49, n_paths=200, seed=11, k_min=0.5, k_max=1.5, k_step=0.5,
             haircuts=[0.5], max_eval_days=30, funded_days=20, n_samples=2)


# ─── number parsing ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(("raw", "expected"), [
    (["1,250.75", "-25.50", "$(25.00)"], [1250.75, -25.5, -25.0]),   # US
    (["1.250,75", "-25,50", "3,5"], [1250.75, -25.5, 3.5]),          # European
    (["-25,50", "12"], [-25.5, 12.0]),                               # decimal comma only
    (["0,10", "1,00"], [0.1, 1.0]),                                  # lots
    (["1,250", "-2,000", "75"], [1250.0, -2000.0, 75.0]),            # whole-dollar thousands
    (["1 250,75", "€-3,10"], [1250.75, -3.1]),                  # space grouping + euro
    (["1.250.000", "2.000"], [1250000.0, 2000.0]),                   # dot thousands
    (["", "5"], [np.nan, 5.0]),
])
def test_to_number_reads_us_and_european_formats(raw, expected):
    np.testing.assert_allclose(_to_number(pd.Series(raw, dtype=object)), expected)


def test_to_number_rejects_mixed_decimal_conventions():
    with pytest.raises(ValueError, match="decimal"):
        _to_number(pd.Series(["1,250.75", "1.250,75"], dtype=object))


def test_semicolon_file_with_decimal_commas(tmp_path):
    f = tmp_path / "eu.csv"
    f.write_text("open_time;close_time;pnl\n"
                 "2026-03-02 09:00;2026-03-02 09:05;-25,50\n"
                 "2026-03-03 09:00;2026-03-03 09:05;1.250,75\n", encoding="utf-8")
    log = load_trades(f, timezone="Europe/Prague")
    np.testing.assert_allclose(log.pnl, [-25.5, 1250.75])


def test_bad_row_is_reported_with_its_row_number(tmp_path):
    f = tmp_path / "footer.csv"
    f.write_text("open_time,close_time,pnl\n"
                 "2026-03-02 09:00,2026-03-02 09:05,10\n"
                 "2026-03-03 09:00,2026-03-03 09:05,oops\n", encoding="utf-8")
    with pytest.raises(TradeLogError, match=r"row 2.*'oops'"):
        load_trades(f, timezone="UTC")


def test_rows_with_every_cell_empty_are_skipped(tmp_path):
    f = tmp_path / "blank.csv"
    f.write_text("open_time;close_time;pnl\n"
                 "2026-03-02 09:00;2026-03-02 09:05;10\n"
                 ";;\n"
                 "2026-03-03 09:00;2026-03-03 09:05;-5\n", encoding="utf-8")
    assert len(load_trades(f, timezone="UTC")) == 2


def test_cp1252_file_is_decoded_not_corrupted(tmp_path):
    f = tmp_path / "cp1252.csv"
    f.write_bytes("open_time,close_time,symbol,pnl\n"
                  "2026-03-02 09:00,2026-03-02 09:05,DAXé,€25.00\n".encode("cp1252"))
    log = load_trades(f, timezone="UTC")
    assert log.pnl[0] == 25.0 and log.symbol[0] == "DAXé"


def test_ambiguous_dst_timestamp_names_the_value(tmp_path):
    # 2025-10-26 02:30 happens twice in Europe/Prague (clocks go back at 03:00)
    f = tmp_path / "dst.csv"
    f.write_text("open_time,close_time,pnl\n"
                 "2025-10-26 02:10,2025-10-26 02:30,10\n", encoding="utf-8")
    with pytest.raises(TradeLogError, match=r"2025-10-26 02:\d0.*(ambiguous|twice)"):
        load_trades(f, timezone="Europe/Prague")


# ─── request validation ─────────────────────────────────────────────────────


@pytest.mark.parametrize("haircuts", [[2.0], [-0.1]])
def test_haircuts_must_be_fractions(haircuts):
    with pytest.raises(ValidationError, match="haircut"):
        SimulationRequest(challenge_fee=1, haircuts=haircuts)


def test_tiny_k_step_is_rejected_without_building_the_grid(monkeypatch):
    def no_grid(self):
        raise AssertionError("the grid was built")
    monkeypatch.setattr(SimulationRequest, "multipliers", no_grid)
    with pytest.raises(ValidationError, match="size grid"):
        SimulationRequest(challenge_fee=1, k_step=1e-9)
    with pytest.raises(ValidationError, match="size grid"):  # span overflows float
        SimulationRequest(challenge_fee=1, k_max=1e308, k_step=1e-10)


def test_with_balance_validates():
    spec = load_preset("ftmo-2step")
    for bad in (0, -5):
        with pytest.raises(ValueError):
            spec.with_balance(bad)
    assert spec.with_balance(50_000).initial_balance == 50_000


def test_duplicate_preset_ids_are_an_error():
    spec = load_preset("ftmo-2step")
    with pytest.raises(ValueError, match="duplicate preset id"):
        _index_by_id([("a.yaml", spec), ("b.yaml", spec)])


def test_missing_preset_file_says_file_not_found():
    with pytest.raises(KeyError, match="not found"):
        load_preset("does/not/exist.yaml")


# ─── reproducibility manifest ───────────────────────────────────────────────


def test_result_records_preset_and_trade_hashes():
    log = load_trades(JOURNAL, timezone="America/Chicago")
    spec = load_preset("topstep-50k")
    req = SimulationRequest(**SMALL)
    r = run_simulation(log, spec, req)
    assert r.config.preset_sha256 == spec.content_hash()
    assert len(r.config.trades_sha256) == 64
    other = spec.with_balance(100_000)
    assert other.content_hash() != spec.content_hash()
    assert run_simulation(log, other, req).config.preset_sha256 == other.content_hash()


# ─── CLI ────────────────────────────────────────────────────────────────────


def _cli(*args):
    return runner.invoke(app, [str(a) for a in args])


def _err(res) -> str:
    return res.output  # click's runner mixes stderr into output


@pytest.mark.parametrize("cmd", [
    ["inspect", SAMPLE, "-p", "topstep-50k", "--tz", "America/Chicago", "--intratrade", "mae"],
    ["replay", SAMPLE, "-p", "topstep-50k", "--tz", "America/Chicago", "--intratrade",
     "stop_bound"],
    ["simulate", SAMPLE, "-p", "topstep-50k", "--tz", "America/Chicago", "--fee", "1",
     "--paths", "100", "--intratrade", "mae"],
])
def test_cli_intratrade_without_data_is_a_clean_error(cmd):
    res = _cli(*cmd)
    assert res.exit_code == 2, _err(res)
    assert "needs" in _err(res)


@pytest.mark.parametrize(("extra", "message"), [
    (["--balance", "-5"], "balance"),
    (["--balance", "0"], "balance"),
    (["--k", "-1"], "--k"),
    (["--k", "0"], "--k"),
])
def test_cli_replay_rejects_nonsense_sizes(extra, message):
    res = _cli("replay", SAMPLE, "-p", "topstep-50k", "--tz", "America/Chicago", *extra)
    assert res.exit_code == 2, _err(res)
    assert message in _err(res)


def test_cli_simulate_rejects_haircut_above_one():
    res = _cli("simulate", SAMPLE, "-p", "topstep-50k", "--tz", "America/Chicago", "--fee", "1",
               "--paths", "100", "--haircuts", "2")
    assert res.exit_code == 2 and "haircut" in _err(res)


def test_cli_simulate_checks_output_folders_before_running(tmp_path, monkeypatch):
    import velox.app.simulation as simulation

    def must_not_run(*a, **k):
        raise AssertionError("simulated before checking the output folder")
    monkeypatch.setattr(simulation, "run_simulation", must_not_run)
    missing = tmp_path / "nope" / "r.json"
    res = _cli("simulate", JOURNAL, "-p", "topstep-50k", "--tz", "America/Chicago", "--fee", "1",
               "--json", missing)
    assert res.exit_code == 2 and "folder" in _err(res)


def test_cli_invalid_custom_preset(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\nname: y\n", encoding="utf-8")
    res = _cli("inspect", SAMPLE, "-p", bad, "--tz", "America/Chicago")
    assert res.exit_code == 2 and "invalid preset" in _err(res)
    res = _cli("inspect", SAMPLE, "-p", tmp_path / "missing.yaml", "--tz", "America/Chicago")
    assert res.exit_code == 2 and "not found" in _err(res)


# ─── API ────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(), raise_server_exceptions=False)


def _files(path: Path):
    return {"file": (path.name, path.read_bytes(), "text/csv")}


def test_api_inspect_intratrade_without_data_is_422(client):
    r = client.post("/api/inspect", files=_files(SAMPLE),
                    data={"preset": "topstep-50k", "tz": "America/Chicago", "intratrade": "mae"})
    assert r.status_code == 422 and "needs" in r.json()["detail"]


@pytest.mark.parametrize(("change", "message"), [
    (dict(intratrade="stop_bound"), "needs"),
    (dict(haircuts=[2]), "haircut"),
    (dict(k_step=1e-9), "size grid"),
    (dict(seed=-1), "seed"),
    (dict(seed=2**63), "seed"),
    (dict(challenge_fee=float("inf")), "challenge_fee"),
    (dict(k_max=float("inf")), "k_max"),
    (dict(block_len=float("nan")), "block_len"),
    (dict(start={"balance": float("nan")}), "balance"),
])
def test_api_simulate_bad_settings_are_422(client, change, message, monkeypatch):
    import velox.app.api as api

    def must_not_run(*a, **k):
        raise AssertionError("simulated a request that should have been rejected")
    monkeypatch.setattr(api, "run_simulation", must_not_run)
    r = client.post("/api/simulate", files=_files(SAMPLE),
                    data={"preset": "topstep-50k", "tz": "America/Chicago",
                          "request": json.dumps({**SMALL, **change})})
    assert r.status_code == 422, r.text
    assert message in r.json()["detail"]
