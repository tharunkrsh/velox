"""Run intake: turn what a user supplied (a preset reference, a trade log, settings)
into validated inputs for a run, with one set of user-facing error messages.

The CLI and the HTTP API both go through this module, so a bad preset, log,
balance, intra-trade model or funded start state is rejected the same way on
every surface. Every rejection is an :class:`InputError` carrying a message meant
for the user; the CLI maps it to exit code 2 and the API to HTTP 422.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import ValidationError

from velox.domain.leverage import LeverageLimits
from velox.domain.rules.spec import FundedStartState, RulesetSpec
from velox.domain.sizing import IntratradeModel, resolve_intratrade
from velox.domain.trades import TradeLog
from velox.ingest import FORMAT_LABELS, detect_format, load_trades
from velox.presets import list_presets, load_preset, parse_preset

if TYPE_CHECKING:  # simulation pulls in pandas; inspect/replay do not need it
    from velox.app.simulation import SimulationRequest


# account sizes past this are typos, and lose cent precision in the floor checks
# (the HTTP API applies the same cap, with its own message)
MAX_BALANCE = 1e9


class InputError(ValueError):
    """Input the user can fix; ``str(e)`` is the message to show them."""


def format_validation(e: ValidationError) -> str:
    """Pydantic errors as one line: ``field.path: message; ...``."""
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "; ".join(parts)


def resolve_ruleset(ref: str | bytes, balance: float | None = None, *,
                    allow_paths: bool) -> RulesetSpec:
    """A rule set from a bundled preset id, a preset YAML path (only when
    ``allow_paths``: never for a request from the network) or uploaded YAML bytes,
    optionally resized to ``balance``."""
    if balance is not None and not (math.isfinite(balance) and 0 < balance <= MAX_BALANCE):
        raise InputError(f"the balance must be a positive account size up to "
                         f"{MAX_BALANCE:,.0f}, got {balance:g}")
    label = "invalid preset" if isinstance(ref, bytes) else f"invalid preset {ref}"
    try:
        if isinstance(ref, bytes):
            spec = parse_preset(ref)
        elif allow_paths:
            spec = load_preset(ref)
        else:
            bundled = {s.id: s for s in list_presets()}
            if ref not in bundled:
                raise InputError(f"unknown preset '{ref}' (bundled: "
                                 f"{', '.join(sorted(bundled))})")
            spec = bundled[ref]
    except KeyError as e:
        raise InputError(e.args[0]) from e
    except ValidationError as e:
        raise InputError(f"{label}: {format_validation(e)}") from e
    except (ValueError, OSError) as e:
        if isinstance(e, InputError):
            raise
        raise InputError(f"{label}: {e}") from e
    return spec.with_balance(balance) if balance is not None else spec


def load_log(source: Path | bytes, fmt: str, tz: str | None,
             commission: float = 0.0) -> TradeLog:
    """Parse a trade log file or uploaded bytes."""
    try:
        return load_trades(source, fmt, tz or None,  # type: ignore[arg-type]
                           commission_per_unit=commission)
    except ValueError as e:  # TradeLogError included
        message = str(e)
        detected = detect_format(source)
        if detected is not None and detected != fmt:
            message += (f". This file looks like a {FORMAT_LABELS[detected]} export: "
                        f"choose that format ({detected})")
        raise InputError(message) from e


def check_intratrade(log: TradeLog, model: IntratradeModel) -> None:
    """'mae' and 'stop_bound' need a column the log may not have."""
    try:
        resolve_intratrade(log, model)
    except ValueError as e:
        raise InputError(f"{e}; choose 'auto' or 'realized'") from e


def parse_start_state(source: Path | str | bytes | dict | None,
                      overrides: dict | None = None) -> FundedStartState | None:
    """A funded start state from a YAML/JSON file, text, or a mapping, with
    ``overrides`` (e.g. individual CLI flags; None values ignored) applied on top.
    None when neither gives anything."""
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    if source is None:
        if not overrides:
            return None
        source = {}
    try:
        if isinstance(source, Path):
            source = source.read_text(encoding="utf-8")
        data = yaml.safe_load(source) if isinstance(source, str | bytes) else source
    except (OSError, yaml.YAMLError) as e:
        raise InputError(f"could not read the start state: {e}") from e
    if not isinstance(data, dict):
        raise InputError("the start state must be a mapping of FundedStartState fields "
                         "(balance, eod_peak, payouts_taken, ...)")
    data = {**data, **overrides}
    if "balance" not in data:
        raise InputError("the funded account's current balance is required to start from it")
    try:
        return FundedStartState.model_validate(data)
    except ValidationError as e:
        raise InputError(f"invalid start state: {format_validation(e)}") from e


def parse_request(data: str | dict) -> SimulationRequest:
    from velox.app.simulation import SimulationRequest

    try:
        if isinstance(data, str):
            return SimulationRequest.model_validate_json(data)
        return SimulationRequest.model_validate(data)
    except ValidationError as e:
        raise InputError(f"invalid settings: {format_validation(e)}") from e


def check_start(spec: RulesetSpec, req: SimulationRequest) -> None:
    """A funded start state has to fit the rule set: a funded stage, a funded horizon,
    and a state that has not already breached or retired."""
    if req.start is None:
        return
    if spec.funded is None:
        raise InputError(f"preset '{spec.id}' has no funded stage, so a run cannot start "
                         "from a funded account state")
    if not req.funded_days:
        raise InputError("starting from a funded account needs funded_days >= 1")
    try:
        spec.funded_account(req.start)
    except ValueError as e:
        raise InputError(f"start state: {e}") from e


def check_leverage(spec: RulesetSpec, log: TradeLog, req: SimulationRequest) -> None:
    """Every trade has to be valued and have a leverage before a run starts."""
    from velox.app.simulation import leverage_caps_for
    try:
        leverage_caps_for(log, spec, req)
    except ValueError as e:
        raise InputError(str(e)) from e


def parse_leverage(source: Path | str | dict | None) -> LeverageLimits | None:
    """Leverage limits from inline ``fx=50,indices=10`` text, a YAML/JSON file, or a
    mapping of :class:`LeverageLimits` fields."""
    if source is None or source == "":
        return None
    try:
        if isinstance(source, dict):
            return LeverageLimits.model_validate(source)
        path = Path(source)
        if path.suffix.lower() in (".yaml", ".yml", ".json"):
            if not path.is_file():
                raise InputError(f"leverage file not found: {path}")
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise InputError("the leverage file must be a mapping of LeverageLimits fields")
            return LeverageLimits.model_validate(data)
        return LeverageLimits.parse_inline(str(source))
    except ValidationError as e:
        raise InputError(f"invalid leverage limits: {format_validation(e)}") from e
    except ValueError as e:
        if isinstance(e, InputError):
            raise
        raise InputError(f"invalid leverage limits: {e}") from e


@dataclass(frozen=True)
class PreparedRun:
    spec: RulesetSpec
    log: TradeLog
    req: SimulationRequest


def prepare_run(spec: RulesetSpec, log: TradeLog, req: SimulationRequest) -> PreparedRun:
    """Cross-checks between the rule set, the log and the settings, before any work."""
    check_intratrade(log, req.intratrade)
    check_start(spec, req)
    check_leverage(spec, log, req)
    if spec.instant_funded and not req.funded_days:
        raise InputError(f"'{spec.id}' is funded from day 1 (no evaluation), so funded_days "
                         "must be at least 1")
    return PreparedRun(spec, log, req)
