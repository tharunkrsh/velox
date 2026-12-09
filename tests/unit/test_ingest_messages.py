"""Messages a trader sees when the wrong file or format is uploaded."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from velox.app import intake
from velox.app.api import create_app
from velox.ingest import detect_format

FIX = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize(("name", "fmt"), [
    ("futures_journal.csv", "generic"),
    ("mt5_positions.csv", "mt5"),
    ("mt5_positions_utf16.tsv", "mt5"),
    ("tradovate_performance.csv", "tradovate"),
    ("README.md", None),
])
def test_detect_format(name, fmt):
    assert detect_format((FIX / name).read_bytes()) == fmt


def test_detect_format_unreadable_is_none():
    assert detect_format(b"") is None
    assert detect_format(FIX / "does-not-exist.csv") is None


def test_wrong_format_names_the_right_one():
    with pytest.raises(intake.InputError, match=r"looks like a MetaTrader 5 positions export: "
                                                r"choose that format \(mt5\)"):
        intake.load_log((FIX / "mt5_positions.csv").read_bytes(), "generic", "UTC")
    with pytest.raises(intake.InputError, match=r"choose that format \(generic\)"):
        intake.load_log((FIX / "futures_journal.csv").read_bytes(), "tradovate", "UTC")


def test_right_format_gets_no_hint():
    with pytest.raises(intake.InputError) as e:
        intake.load_log((FIX / "futures_journal.csv").read_bytes(), "generic", None)
    assert "no UTC offset" in str(e.value) and "looks like" not in str(e.value)


def test_text_that_is_not_a_table():
    with pytest.raises(intake.InputError, match="could not read this file as a table"):
        intake.load_log((FIX / "README.md").read_bytes(), "generic", None)


def test_binary_file():
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
    with pytest.raises(intake.InputError, match="looks binary"):
        intake.load_log(png, "generic", None)


def test_api_rejects_absurd_account_size():
    client = TestClient(create_app())
    with (FIX / "futures_journal.csv").open("rb") as f:
        r = client.post("/api/inspect", files={"file": f},
                        data={"tz": "America/Chicago", "balance": "1e30"})
    assert r.status_code == 422
    assert "limit" in r.json()["detail"]
    assert client.get("/api/meta").json()["limits"]["max_balance"] == 1e9
