"""Trade-log ingestion adapters. Each returns a canonical TradeLog."""

from __future__ import annotations

from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from velox.domain.trades import TradeLog
from velox.ingest import ctrader, mt5, tradovate
from velox.ingest.generic import ColumnMapping, Source, read_csv, read_table

Format = Literal["generic", "mt5", "tradovate", "ctrader"]
FORMATS: tuple[str, ...] = ("generic", "mt5", "tradovate", "ctrader")

# formats whose P&L column is gross of commissions; every other format is already net
GROSS_PNL_FORMATS: tuple[str, ...] = ("tradovate",)

# canonical CSV: open_time, close_time, pnl [, symbol, units, risk, mae, price, notional]
CANONICAL = ColumnMapping(open_time="open_time", close_time="close_time", pnl="pnl")


def load_trades(
    source: Source,
    fmt: Format = "generic",
    timezone: str | None = None,
    mapping: ColumnMapping | None = None,
    commission_per_unit: float = 0.0,
) -> TradeLog:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format '{fmt}' (choose from {', '.join(FORMATS)})")
    if commission_per_unit < 0:
        raise ValueError("commission per unit must be >= 0")
    if commission_per_unit and fmt not in GROSS_PNL_FORMATS:
        raise ValueError(
            f"a commission per unit only applies to {', '.join(GROSS_PNL_FORMATS)} exports, "
            f"which report gross P&L; '{fmt}' P&L is already net of commission")
    if timezone is not None:
        _check_timezone(timezone)
    if fmt in ("mt5", "tradovate") and timezone is None:
        raise ValueError(f"{fmt} exports have no UTC offset; set the export's timezone "
                         "(the broker server's or report's zone; CLI --tz)")
    if fmt == "mt5":
        return mt5.read(source, timezone)
    if fmt == "tradovate":
        return tradovate.read(source, timezone, commission_per_unit)
    if fmt == "ctrader":
        # the time headers usually carry "(UTC+X)"; the adapter asks for a timezone if not
        return ctrader.read(source, timezone)
    m = mapping or _infer_canonical(source)
    if timezone is not None:
        m = m.model_copy(update={"timezone": timezone})
    return read_csv(source, m)


FORMAT_LABELS: dict[str, str] = {
    "generic": "Generic CSV", "mt5": "MetaTrader 5 positions", "tradovate": "Tradovate performance",
    "ctrader": "cTrader history"}


def detect_format(source: Source) -> str | None:
    """The format whose columns the file's header has, or None (unreadable, or no
    known layout). A hint for error messages; never used to override a choice."""
    try:
        cols = set(read_table(source).columns)
    except (ValueError, OSError):
        return None
    if set(tradovate.REQUIRED) <= cols:
        return "tradovate"
    if {"Time", "Time.1", "Symbol", "Profit"} <= cols:
        return "mt5"
    if {"open_time", "close_time", "pnl"} <= cols:
        return "generic"
    if ctrader.looks_like(list(cols)):
        return "ctrader"
    return None


def _check_timezone(name: str) -> None:
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ValueError(f"unknown timezone '{name}'; use an IANA name such as "
                         "Europe/Prague or America/Chicago") from e


def _infer_canonical(source: Source) -> ColumnMapping:
    header = list(read_table(source).columns)
    optional = {c: c for c in ("symbol", "units", "risk", "mae", "price", "notional")
                if c in header}
    return CANONICAL.model_copy(update=optional)
