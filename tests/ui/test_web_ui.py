"""End-to-end checks of the web simulator in headless Chromium (Playwright).

Starts ``velox serve``'s app in-process on a free port, then drives the page the
way a trader would: pick a firm's preset, upload each fixture export, run an
evaluation and a funded-account simulation, download the results, and feed it
bad input. Skipped when Playwright or its Chromium build is not installed:

    uv add --dev playwright && uv run playwright install chromium

Set ``VELOX_UI_SHOTS=<dir>`` to save screenshots (light, dark, phone width).
"""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from velox.app.api import ApiLimits, create_app  # noqa: E402

FIX = Path(__file__).resolve().parents[1] / "fixtures"
JOURNAL = FIX / "futures_journal.csv"
SHOTS = os.environ.get("VELOX_UI_SHOTS")
RUN_TIMEOUT = 180_000  # ms; a 500-path run takes a few seconds


@pytest.fixture(scope="module")
def base_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(ApiLimits()), host="127.0.0.1",
                                           port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the VELOX server did not start")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(headless=True)
        except Exception as e:  # browser binary not downloaded
            pytest.skip(f"Chromium for Playwright is not installed ({e})")
        yield b
        b.close()


class Page:
    """A page plus the console errors and uncaught exceptions it produced."""

    def __init__(self, browser, base_url, **ctx):
        # bypass_csp: Playwright's waits evaluate strings, which the app's CSP forbids
        self.ctx = browser.new_context(bypass_csp=True, accept_downloads=True, **ctx)
        self.page = self.ctx.new_page()
        self.problems: list[str] = []
        self.page.on("pageerror", lambda e: self.problems.append(f"exception: {e}"))
        self.page.on("console", lambda m: m.type == "error" and self.problems.append(m.text))
        self.page.goto(base_url)
        self.page.wait_for_load_state("networkidle")
        self.page.wait_for_selector("#preset option", state="attached")

    def text(self, sel: str) -> str:
        return self.page.text_content(sel) or ""

    def run_and_wait(self) -> None:
        self.page.click("#run")
        self.page.wait_for_function(
            "!document.getElementById('run').disabled && "
            "(/^Done in/.test(document.getElementById('status').textContent) || "
            "!document.getElementById('error').hidden)", timeout=RUN_TIMEOUT)

    def inspected(self, pattern: str = "read OK") -> str:
        """Wait for the data-quality box to show text matching ``pattern`` (a JS
        regex), so a previous file's result is never mistaken for this one's."""
        self.page.wait_for_function(
            "(pat) => { const b = document.getElementById('inspect');"
            " return !b.hidden && new RegExp(pat).test(b.textContent); }",
            arg=pattern, timeout=30_000)
        return self.text("#inspect")

    def unexpected_problems(self) -> list[str]:
        # deliberate bad-input checks produce HTTP 422 responses
        return [p for p in self.problems if "status of 422" not in p]

    def shot(self, name: str) -> None:
        if SHOTS:
            Path(SHOTS).mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(Path(SHOTS) / name), full_page=True)


@pytest.fixture
def ui(browser, base_url):
    page = Page(browser, base_url, viewport={"width": 1280, "height": 900})
    yield page
    page.ctx.close()


def _load_journal(ui: Page, preset: str) -> None:
    p = ui.page
    p.select_option("#preset", preset)
    p.fill("#tz", "America/Chicago")
    p.set_input_files("#file", str(JOURNAL))
    ui.inspected()


def _small_run(ui: Page) -> None:
    p = ui.page
    p.click("summary:has-text('Advanced settings')")
    p.fill("input[name=n_paths]", "500")


def test_presets_grouped_by_firm_with_defaults(ui):
    p = ui.page
    groups = p.eval_on_selector_all("#preset optgroup", "gs => gs.map((g) => g.label)")
    assert "Samuel & Co Trading" in groups and "FTMO" in groups and "Topstep" in groups
    assert groups == sorted(groups, key=lambda g: (g == "Other", g.lower()))
    samuel = p.eval_on_selector_all(
        "#preset optgroup[label='Samuel & Co Trading'] option", "os => os.map((o) => o.value)")
    assert len(samuel) == 10 and all(v.startswith("samuel-") for v in samuel)
    # the firm is the group label, so the option text does not repeat it
    label = p.text_content("#preset option[value='samuel-instant-100k']")
    assert not label.startswith("Samuel & Co") and "$100,000" in label
    assert p.input_value("input[name=n_paths]") == "10000"
    assert p.input_value("input[name=haircuts]") == "0.25, 0.5"
    assert p.locator("#intratrade option").count() >= 4
    assert ui.unexpected_problems() == []


def test_every_samuel_preset_describes_itself(ui):
    p = ui.page
    ids = p.eval_on_selector_all("#preset option", "os => os.map((o) => o.value)")
    for pid in [i for i in ids if i.startswith("samuel-")]:
        p.select_option("#preset", pid)
        assert "17:00 America/New_York" in ui.text("#preset-hint"), pid
        assert "open rule question" in ui.text("#preset-questions summary"), pid
        if "advanced" not in pid:  # instant funding: the funded section is the main input
            assert p.eval_on_selector("#funded-start", "d => d.open"), pid
            assert "funded account from day one" in ui.text("#funded-start-hint"), pid


@pytest.mark.parametrize(("name", "fmt", "tz", "trades"), [
    ("futures_journal.csv", "generic", "America/Chicago", 268),
    ("topstep_sample.csv", "generic", "America/Chicago", 8),
    ("mt5_positions.csv", "mt5", "Europe/Athens", 3),
    ("mt5_positions_comma.csv", "mt5", "Europe/Athens", 4),
    ("mt5_positions_utf16.tsv", "mt5", "Europe/Athens", 4),
    ("tradovate_performance.csv", "tradovate", "America/Chicago", 4),
])
def test_each_fixture_previews(ui, name, fmt, tz, trades):
    p = ui.page
    p.select_option("#format", fmt)
    p.fill("#tz", tz)
    p.set_input_files("#file", str(FIX / name))
    ui.inspected()
    facts = p.eval_on_selector_all(
        "#inspect dl > div",
        "ds => ds.map((d) => [d.firstChild.textContent, d.lastChild.textContent])")
    assert dict(facts)["Trades"] == str(trades)
    assert p.is_hidden("#commission-field") is (fmt != "tradovate")


def test_bad_files_explain_themselves(ui):
    p = ui.page
    p.set_input_files("#file", str(FIX / "README.md"))
    ui.inspected("could not read this file as a table")
    # a broker export with the wrong format chosen offers the right one
    p.fill("#tz", "Europe/Athens")
    p.set_input_files("#file", str(FIX / "mt5_positions.csv"))
    ui.inspected("looks like a MetaTrader 5 positions export")
    p.click("#inspect button")
    assert p.input_value("#format") == "mt5"
    ui.inspected()
    # naive timestamps without a timezone flag the timezone field
    p.select_option("#format", "generic")
    p.fill("#tz", "")
    p.set_input_files("#file", str(JOURNAL))
    ui.inspected("no UTC offset")
    assert p.get_attribute("#tz", "aria-invalid") == "true"
    p.fill("#tz", "Mars/Olympus")
    p.dispatch_event("#tz", "change")
    ui.inspected("unknown timezone")
    assert ui.unexpected_problems() == []


def test_inline_validation_blocks_bad_runs(ui):
    p = ui.page
    p.click("#run")
    assert "Choose a trade log file" in ui.text("#error")
    _load_journal(ui, "ftmo-2step")
    assert p.is_hidden("#error")  # choosing a file clears the stale message

    p.click("#run")  # no fee
    assert "fee" in ui.text("#error").lower()
    assert p.get_attribute("#fee", "aria-invalid") == "true"
    p.fill("#fee", "-3")
    p.click("#run")
    assert "at least 0" in ui.text("#error")
    p.fill("#fee", "100")
    assert p.get_attribute("#fee", "aria-invalid") is None

    for sel, value, message in [
        ("#balance", "1e30", "at most 1,000,000,000"),
        ("input[name=n_paths]", "99999999", "at most 50,000"),
        ("input[name=n_paths]", "1500.5", "whole number"),
    ]:
        if "n_paths" in sel:
            p.eval_on_selector("details.advanced:not(#funded-start)", "d => d.open = true")
        p.fill(sel, value)
        p.click("#run")
        assert message in ui.text("#error"), (sel, ui.text("#error"))
        assert p.get_attribute(sel, "aria-invalid") == "true"
        p.fill(sel, "")
    p.fill("input[name=k_min]", "3")
    p.fill("input[name=k_max]", "1")
    p.click("#run")
    assert "at least the smallest size" in ui.text("#error")
    # the funded section's balance check runs before anything is sent
    p.fill("input[name=k_min]", "0.25")
    p.fill("input[name=k_max]", "2")
    p.eval_on_selector("#funded-start", "d => d.open = true")
    p.fill("input[name=start_max_loss_floor]", "95000")
    p.click("#run")
    assert "current balance" in ui.text("#error")
    p.fill("input[name=start_balance]", "94000")
    p.click("#run")
    assert "already be breached" in ui.text("#error")
    assert p.is_hidden("#results")
    assert ui.unexpected_problems() == []


def test_evaluation_run_downloads_and_staleness(ui):
    p = ui.page
    _load_journal(ui, "topstep-50k")
    _small_run(ui)
    p.fill("#fee", "49")
    ui.run_and_wait()
    assert ui.text("#status").startswith("Done in"), ui.text("#error")
    assert p.is_hidden("#error") and p.is_visible("#results") and p.is_hidden("#stale")
    tiles = p.eval_on_selector_all("#velox-root .tile-label", "ts => ts.map((t) => t.textContent)")
    assert tiles[0] == "Pass probability at your size"
    assert "Recommended size" in tiles and "Main way attempts fail at your size" in tiles
    assert "95% CI" in p.text_content("#velox-root .tile .tile-note")
    assert p.locator("#velox-root svg.chart").count() >= 3

    with p.expect_download() as d:
        p.click("#dl-html")
    assert d.value.suggested_filename == "velox-topstep-50k-tearsheet.html"
    html = Path(d.value.path()).read_text("utf-8")
    assert "<html" in html and "Topstep" in html
    with p.expect_download() as d:
        p.click("#dl-json")
    assert d.value.suggested_filename == "velox-topstep-50k-result.json"
    assert '"ruleset"' in Path(d.value.path()).read_text("utf-8")

    # changing an input marks the shown result as out of date
    p.fill("#fee", "59")
    assert p.is_visible("#stale")
    ui.shot("ui_eval_light.png")
    assert ui.unexpected_problems() == []


def test_samuel_funded_account_run(ui):
    p = ui.page
    _load_journal(ui, "samuel-instant-100k")
    _small_run(ui)
    assert p.eval_on_selector("#funded-start", "d => d.open")
    p.fill("#fee", "0")
    p.fill("input[name=monthly_fee]", "150")
    p.fill("input[name=start_balance]", "102000")
    p.fill("input[name=start_max_loss_floor]", "95000")
    ui.run_and_wait()  # a floor the rules cannot produce: the server explains
    assert "does not fit the rules" in ui.text("#error"), ui.text("#error")
    p.fill("input[name=start_max_loss_floor]", "97500")
    ui.run_and_wait()
    assert ui.text("#status").startswith("Done in"), ui.text("#error")
    root = ui.text("#velox-root")
    for want in ("Reach your first payout", "Breach before that payout",
                 "Main breach cause at your size", "When your first payout arrives"):
        assert want in root
    assert "Pass probability by position size" not in root
    assert "Starting balance$102,000" in root and "$150 a month" in root
    ui.shot("ui_funded_light.png")
    assert ui.unexpected_problems() == []


def test_form_is_remembered_between_visits(browser, base_url):
    first = Page(browser, base_url)
    first.page.select_option("#preset", "samuel-qualified-50k")
    first.page.fill("#fee", "193.18")
    first.page.set_input_files("#file", str(JOURNAL))
    first.page.fill("#tz", "America/Chicago")
    first.page.click("summary:has-text('Advanced settings')")
    first.page.fill("input[name=n_paths]", "100")
    first.page.click("#run")
    first.page.wait_for_function("!document.getElementById('run').disabled", timeout=RUN_TIMEOUT)
    first.page.reload()
    first.page.wait_for_load_state("networkidle")
    first.page.wait_for_selector("#preset option", state="attached")
    assert first.page.input_value("#preset") == "samuel-qualified-50k"
    assert first.page.input_value("#fee") == "193.18"
    assert first.page.input_value("#tz") == "America/Chicago"
    assert first.page.input_value("input[name=n_paths]") == "10000"  # advanced: not kept
    first.ctx.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_phone_width_has_no_horizontal_scroll(browser, base_url, scheme):
    ui = Page(browser, base_url, viewport={"width": 390, "height": 844}, color_scheme=scheme,
              is_mobile=True)
    p = ui.page
    _load_journal(ui, "samuel-instant-25k")
    _small_run(ui)
    p.fill("#fee", "0")
    ui.run_and_wait()
    assert ui.text("#status").startswith("Done in"), ui.text("#error")
    width, inner = p.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
    assert width <= inner + 1
    bg = p.evaluate("getComputedStyle(document.body).backgroundColor")
    dark = sum(int(x) for x in bg[bg.index("(") + 1:bg.index(")")].split(",")[:3]) < 200
    assert dark is (scheme == "dark"), bg
    ui.shot(f"ui_phone_{scheme}.png")
    assert ui.unexpected_problems() == []
    ui.ctx.close()
