"""`velox` command-line interface.

Commands:
    velox presets                                 list bundled rule presets
    velox inspect  LOG --preset P --tz TZ         parse a trade log, report data quality
    velox replay   LOG --preset P --tz TZ         run the actual history through the rules
    velox simulate LOG --preset P --tz TZ --fee F Monte Carlo sizes, write the tearsheet
    velox serve                                   local web simulator + HTTP API
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from velox.app import intake
from velox.app.intake import InputError
from velox.domain.daybook import DayBook, build_daybook
from velox.domain.outcomes import FundedOutcome, Outcome
from velox.domain.rules.reference import PathResult, run_path
from velox.domain.rules.spec import RulesetSpec
from velox.domain.sizing import IntratradeModel, SizingModel
from velox.domain.stats import summarize
from velox.domain.trades import TradeLog
from velox.ingest.quality import assess
from velox.presets import presets_by_firm

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Prop-firm challenge survival & position-sizing simulator.")

LogArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Trade log CSV")]
PresetOpt = Annotated[str, typer.Option("--preset", "-p", help="Preset id or YAML path")]
TzOpt = Annotated[str | None, typer.Option("--tz", help="Source timezone of naive timestamps")]
FmtOpt = Annotated[str, typer.Option("--format", "-f",
                                     help="generic | mt5 | tradovate | ctrader")]
CommOpt = Annotated[float, typer.Option(
    "--commission-per-unit", help="Round-turn commission per contract to deduct. Tradovate "
    "only (it reports gross P&L); other formats are already net and reject it")]
BalanceOpt = Annotated[float | None, typer.Option("--balance", help="Override account size")]
IntraOpt = Annotated[IntratradeModel, typer.Option("--intratrade", help="Floating-loss model")]


def _fail(message: str) -> typer.Exit:
    """Print ``message`` as an error; the caller raises the returned Exit (code 2)."""
    typer.secho(f"error: {message}", fg="red", err=True)
    return typer.Exit(2)


def _user_errors(command):
    """Report :class:`InputError` (bad user input) as a clean error with exit code 2."""
    @functools.wraps(command)
    def run(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except InputError as e:
            raise _fail(str(e)) from e
    return run


def _inputs(log: Path, preset: str, tz: str | None, fmt: str, commission: float,
            balance: float | None, intratrade: IntratradeModel
            ) -> tuple[TradeLog, RulesetSpec, DayBook]:
    """The trade log, the rule set and the log's day book (or an InputError)."""
    if balance is not None and not balance > 0:
        raise InputError(f"--balance must be a positive account size, got {balance:g}")
    trades = intake.load_log(log, fmt, tz, commission)
    spec = intake.resolve_ruleset(preset, balance, allow_paths=True)
    intake.check_intratrade(trades, intratrade)
    return trades, spec, build_daybook(trades, spec.calendar, intratrade)


def _check_writable(path: Path | None, flag: str) -> None:
    """Fail before a long run, not after it, when an output cannot be written."""
    if path is None:
        return
    if path.is_dir():
        raise _fail(f"{flag} {path} is a folder; give a file name")
    if not path.parent.is_dir():
        raise _fail(f"{flag}: folder {path.parent} does not exist")


@app.command()
def presets() -> None:
    """List bundled rule presets, grouped by prop firm."""
    groups = presets_by_firm()
    width = max(len(s.id) for specs in groups.values() for s in specs) + 2
    for i, (firm, specs) in enumerate(groups.items()):
        typer.echo(("\n" if i else "") + firm)
        for s in specs:
            typer.echo(f"  {s.id:<{width}} {s.name}  (balance {s.initial_balance:,.0f}, "
                       f"verified {s.verified_at}, {len(s.needs_verification)} open questions)")


@app.command()
@_user_errors
def inspect(log: LogArg, preset: PresetOpt, tz: TzOpt = None, fmt: FmtOpt = "generic",
            intratrade: IntraOpt = IntratradeModel.AUTO, commission: CommOpt = 0.0) -> None:
    """Parse a trade log and report data quality under a preset's trading-day calendar."""
    trades, spec, book = _inputs(log, preset, tz, fmt, commission, None, intratrade)
    q = assess(trades, spec.calendar, intratrade)
    t, d = summarize(trades.pnl), summarize(book.daily_pnl())
    typer.echo(f"{q.n_trades} trades over {q.n_trading_days} trading days "
               f"({q.first_trade:%Y-%m-%d} to {q.last_trade:%Y-%m-%d}, {spec.calendar.timezone} "
               f"days rolling at {spec.calendar.rollover:%H:%M})")
    typer.echo(f"trades: total {t.total:,.2f}  win rate {t.win_rate:.1%}  "
               f"PF {_pf(t.profit_factor)}  avg win {t.avg_win:,.2f}  avg loss {t.avg_loss:,.2f}  "
               f"worst losing streak {t.longest_losing_streak}")
    typer.echo(f"days:   mean {d.mean:,.2f}  best {d.best:,.2f}  worst {d.worst:,.2f}  "
               f"VaR95 {d.var_95:,.2f}")
    typer.echo(f"intra-trade model: {q.intratrade_model}")
    for w in q.warnings:
        typer.secho(f"warning: {w}", fg="yellow")


def _pf(v: float | None) -> str:
    return "n/a (no losses)" if v is None else f"{v:.2f}"


def _describe(r: PathResult, spec: RulesetSpec) -> str:
    if spec.instant_funded:
        paid = (f"{r.n_payouts} payouts, {r.gross_payouts:,.2f} gross "
                f"({r.trader_payouts:,.2f} to you)")
        match r.funded_outcome:
            case FundedOutcome.BREACHED:
                return (f"BREACHED: {r.funded_fail_rule} on funded day {r.funded_days_used}; "
                        f"{paid}")
            case _:
                return (f"NOT BREACHED: history ran out after {r.funded_days_used} funded "
                        f"days; {paid}")
    phase = spec.phases[min(r.phase_reached, len(spec.phases) - 1)].name
    match r.outcome:
        case Outcome.PASSED:
            return f"PASSED all phases in {r.days_used} trading days"
        case Outcome.FAIL_DAILY_LOSS | Outcome.FAIL_MAX_LOSS:
            return f"FAILED in {phase}: {r.fail_rule} on trading day {r.days_used}"
        case _:
            return f"NOT FINISHED: history ran out during {phase} after {r.days_used} days"


@app.command()
@_user_errors
def replay(log: LogArg, preset: PresetOpt, tz: TzOpt = None, fmt: FmtOpt = "generic",
           balance: BalanceOpt = None, intratrade: IntraOpt = IntratradeModel.AUTO,
           k: Annotated[float, typer.Option("--k", help="Size multiplier")] = 1.0,
           unit_step: Annotated[float | None, typer.Option(help="Round units to step")] = None,
           max_units: Annotated[float | None, typer.Option(help="Cap units per trade")] = None,
           attempts: Annotated[bool, typer.Option(
               help="After a fail/pass, start a new attempt on the next day")] = True,
           commission: CommOpt = 0.0) -> None:
    """Replay the actual trade history, in order, through the challenge rules."""
    if not k > 0:
        raise _fail(f"--k must be a positive size multiplier, got {k:g}")
    for flag, v in (("--unit-step", unit_step), ("--max-units", max_units)):
        if v is not None and not v > 0:
            raise _fail(f"{flag} must be > 0, got {v:g}")
    _, spec, book = _inputs(log, preset, tz, fmt, commission, balance, intratrade)
    pnl, adv, units = book.scaled(k, SizingModel(unit_step=unit_step, max_units=max_units))
    if not np.any(units > 0):
        raise _fail(f"at x{k:g} with unit step {unit_step:g} every trade rounds to 0 units"
                    if unit_step else f"at x{k:g} no trade has a positive size")
    day_iter = iter([(pnl[book.day_slice(d)], adv[book.day_slice(d)], units[book.day_slice(d)])
                     for d in range(book.n_days)])

    typer.echo(f"{spec.name} @ {spec.initial_balance:,.0f}, size x{k:g}, "
               f"intra-trade model: {book.intratrade}")
    n, day0 = 0, 0
    while True:
        # an instant-funded account has no evaluation: replay its funded stage to the end
        # of the history (or a breach)
        r = run_path(spec, day_iter, funded_days=book.n_days if spec.instant_funded else None)
        used = r.funded_days_used if spec.instant_funded else r.days_used
        if used == 0:
            break
        n += 1
        start = str(book.days[day0])
        typer.echo(f"  attempt {n} (from {start}): {_describe(r, spec)}")
        day0 += used
        unfinished = (r.funded_outcome is not FundedOutcome.BREACHED if spec.instant_funded
                      else r.outcome is Outcome.INCOMPLETE)
        if unfinished or not attempts:
            break
    for note in spec.needs_verification:
        typer.secho(f"rule caveat: {note}", fg="yellow")


@app.command()
@_user_errors
def simulate(
    log: LogArg, preset: PresetOpt,
    fee: Annotated[float, typer.Option("--fee", help="Challenge fee you pay per attempt")],
    tz: TzOpt = None, fmt: FmtOpt = "generic", balance: BalanceOpt = None,
    intratrade: IntraOpt = IntratradeModel.AUTO, commission: CommOpt = 0.0,
    activation_fee: Annotated[float | None, typer.Option(
        help="Funded activation fee (default: preset value)")] = None,
    paths: Annotated[int, typer.Option("--paths", help="Simulated attempts per size")] = 10_000,
    seed: Annotated[int, typer.Option(help="Random seed (same seed -> identical JSON)")] = 7,
    k_min: Annotated[float, typer.Option(help="Smallest size multiplier")] = 0.25,
    k_max: Annotated[float, typer.Option(help="Largest size multiplier")] = 2.0,
    k_step: Annotated[float, typer.Option(help="Multiplier grid step")] = 0.05,
    resampler: Annotated[str, typer.Option(help="stationary | regime")] = "stationary",
    block_len: Annotated[float, typer.Option(help="Mean bootstrap block length (days)")] = 4.0,
    max_eval_days: Annotated[int, typer.Option(help="Evaluation cap (trading days)")] = 60,
    funded_days: Annotated[int, typer.Option(help="Funded horizon (trading days)")] = 60,
    payout_cap: Annotated[float | None, typer.Option(help="Max gross amount per payout")] = None,
    haircuts: Annotated[str, typer.Option(help="Comma-separated edge haircuts")] = "0.25,0.5",
    unit_step: Annotated[float | None, typer.Option(help="Round units to step")] = None,
    max_units: Annotated[float | None, typer.Option(help="Cap units per trade")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="HTML tearsheet path")] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="SimulationResult JSON path")]
    = None,
    monthly_fee: Annotated[float, typer.Option(
        "--monthly-fee", help="Subscription charged per month the account stays open "
                              "(the first month is taken to be in --fee)")] = 0.0,
    days_per_month: Annotated[int, typer.Option(
        "--days-per-month", help="Trading days per billing month")] = 21,
    start_state: Annotated[Path | None, typer.Option(
        "--start-state", exists=True, dir_okay=False,
        help="YAML/JSON file describing your existing funded account (balance, eod_peak, "
             "payouts_taken, days_since_payout, ...): simulate only what comes next")] = None,
    start_balance: Annotated[float | None, typer.Option(
        "--start-balance", help="Funded mode: your account's current balance")] = None,
    start_floor: Annotated[float | None, typer.Option(
        "--start-floor", help="Funded mode: the max-loss (drawdown) level your dashboard "
                              "shows now")] = None,
    start_peak: Annotated[float | None, typer.Option(
        "--start-peak", help="Funded mode: highest end-of-day balance (high-water mark)")] = None,
    start_payouts: Annotated[int | None, typer.Option(
        "--start-payouts", help="Funded mode: payouts taken so far")] = None,
    start_days: Annotated[int | None, typer.Option(
        "--start-days", help="Funded mode: trading days since the last payout (or since "
                             "funding)")] = None,
    start_withdrawn: Annotated[float | None, typer.Option(
        "--start-withdrawn", help="Funded mode: total gross amount withdrawn so far")] = None,
    start_best_day: Annotated[float | None, typer.Option(
        "--start-best-day", help="Funded mode: best day P&L ever (consistency rules)")] = None,
    start_best_day_since_payout: Annotated[float | None, typer.Option(
        "--start-best-day-since-payout",
        help="Funded mode: best day P&L since the last payout (defaults to --start-best-day "
             "before the first payout)")] = None,
    start_after_payout: Annotated[float | None, typer.Option(
        "--start-after-payout", help="Funded mode: balance right after the last payout")]
    = None,
    leverage: Annotated[str | None, typer.Option(
        "--leverage", help="Broker leverage limits: inline 'fx=50,metals=50,indices=10,"
        "oil=5,crypto=2', or a YAML file with classes, symbols and fx_rates. Each trade is "
        "cut to the size the margin allows")] = None,
) -> None:
    """Monte Carlo the challenge across position sizes and write the tearsheet."""
    import time

    from velox.app.simulation import run_simulation
    from velox.report.html import render_html

    _check_writable(json_out, "--json")
    _check_writable(out, "--out")
    trades, spec, _ = _inputs(log, preset, tz, fmt, commission, balance, intratrade)
    try:
        cuts = [float(h) for h in haircuts.split(",") if h.strip()]
    except ValueError as e:  # a --haircuts entry that is not a number
        raise InputError(f"invalid settings: {e}") from e
    req = intake.parse_request(dict(
        challenge_fee=fee, activation_fee=activation_fee, n_paths=paths, seed=seed,
        k_min=k_min, k_max=k_max, k_step=k_step, resampler=resampler, block_len=block_len,
        max_eval_days=max_eval_days, funded_days=funded_days, payout_cap=payout_cap,
        haircuts=cuts, unit_step=unit_step, max_units=max_units, intratrade=intratrade,
        monthly_fee=monthly_fee, trading_days_per_month=days_per_month,
        start=intake.parse_start_state(start_state, dict(
            balance=start_balance, max_loss_floor=start_floor, eod_peak=start_peak,
            payouts_taken=start_payouts, days_since_payout=start_days,
            withdrawn_total=start_withdrawn, best_day=start_best_day,
            best_day_since_payout=start_best_day_since_payout,
            balance_after_last_payout=start_after_payout)),
        leverage=intake.parse_leverage(leverage),
    ))
    intake.prepare_run(spec, trades, req)

    t0 = time.perf_counter()
    result = run_simulation(trades, spec, req)
    elapsed = time.perf_counter() - t0
    rec = result.recommendation
    by_k = {g.k: g for g in result.grid}
    cur, best = by_k[rec.k_current], by_k[rec.k]
    typer.echo(f"{spec.name}: {len(result.grid)} sizes x {paths:,} paths in {elapsed:.1f}s")
    if req.start is not None:
        typer.echo(f"  resuming your funded account at balance {req.start.balance:,.2f}, "
                   f"{req.start.payouts_taken} payouts taken; evaluation skipped")
    if result.funded is not None:
        typer.echo(f"  at your size x{cur.k:g}: EV {cur.ev:+,.0f} [{cur.ev_lo:+,.0f}, "
                   f"{cur.ev_hi:+,.0f}]")
        typer.echo(f"  best EV      x{best.k:g}: EV {best.ev:+,.0f} [{best.ev_lo:+,.0f}, "
                   f"{best.ev_hi:+,.0f}]")
        _echo_outlook(result.funded)
    else:
        _echo_eval(cur, best)
    for s in result.stress:
        passed = ("" if result.funded is not None
                  else f"pass {s.at_base_recommendation.p_pass.p:.1%}, ")
        typer.echo(f"  {s.haircut:.0%} edge haircut: best x{s.recommended_k:g}; "
                   f"x{best.k:g} -> {passed}EV {s.at_base_recommendation.ev:+,.0f}")
    for w in result.warnings:
        typer.secho(f"warning: {w}", fg="yellow")
    for path, text in ((json_out, lambda: result.model_dump_json(indent=2)),
                       (out, lambda: render_html(result))):
        if path is None:
            continue
        try:
            path.write_text(text(), encoding="utf-8")
        except OSError as e:
            raise _fail(f"could not write {path}: {e}") from e
        typer.echo(f"wrote {path}")


def _echo_eval(cur, best) -> None:
    typer.echo(f"  at your size x{cur.k:g}: pass {cur.p_pass.p:.1%} "
               f"[{cur.p_pass.lo:.1%}, {cur.p_pass.hi:.1%}]  "
               f"daily-loss {cur.p_fail_daily_loss.p:.1%}"
               f"  max-loss {cur.p_fail_max_loss.p:.1%}  delayed {cur.p_consistency_delay.p:.1%}"
               f"  EV {cur.ev:+,.0f}  break-even payout {_money(cur.breakeven_funded_payout)}")
    typer.echo(f"  recommended  x{best.k:g}: pass {best.p_pass.p:.1%} "
               f"[{best.p_pass.lo:.1%}, {best.p_pass.hi:.1%}]  EV {best.ev:+,.0f} "
               f"[{best.ev_lo:+,.0f}, {best.ev_hi:+,.0f}]")


def _echo_outlook(o) -> None:
    nxt = "first" if o.payouts_taken_before == 0 else "next"
    typer.echo(f"  funded outlook at x{o.k:g}: reach {nxt} payout {o.p_next_payout.p:.1%} "
               f"[{o.p_next_payout.lo:.1%}, {o.p_next_payout.hi:.1%}]  breach before it "
               f"{o.p_breach_before_payout.p:.1%} [{o.p_breach_before_payout.lo:.1%}, "
               f"{o.p_breach_before_payout.hi:.1%}]  breach in horizon {o.p_breach.p:.1%}")
    if o.days_to_next_payout:
        d = o.days_to_next_payout
        typer.echo(f"  days to {nxt} payout (when paid): median {d['p50']:g}, 80% between "
                   f"{d['p10']:g} and {d['p90']:g}; median size {_money(o.next_payout_gross_p50)}"
                   f" gross")
    typer.echo(f"  expected in horizon: {o.mean_payouts:.2f} payouts, "
               f"{o.mean_trader_payouts:,.0f} to you, {o.mean_monthly_fees:,.0f} monthly fees")
    if o.breach_reasons:
        typer.echo("  breaches by rule: " + ", ".join(
            f"{k} {v:.1%}" for k, v in o.breach_reasons.items()))
    for s in o.safe_sizes:
        size = "none of the simulated sizes" if s.k is None else f"up to x{s.k:g}" + (
            f" (~{s.risk_per_trade:,.0f} risk/trade)" if s.risk_per_trade else "") + (
            " (the largest size simulated; raise --k-max to look further)"
            if s.at_grid_edge else "")
        typer.echo(f"  breach-before-payout risk <= {s.max_breach_risk:.0%}: {size}")


def _money(v: float | None) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port")] = 8765,
    open_browser: Annotated[bool, typer.Option("--open/--no-open",
                                               help="Open the UI in a browser")] = True,
) -> None:
    """Start the local web simulator and its HTTP API (docs at /api/docs)."""
    import threading
    import webbrowser

    import uvicorn

    from velox.app.api import create_app

    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.secho(f"warning: binding {host}; the API has no authentication, so anyone who "
                    "can reach this port can run simulations.", fg="yellow")
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    typer.echo(f"VELOX simulator on {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
