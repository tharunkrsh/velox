"""cTrader History export -> TradeLog.

cTrader (desktop, Web and Mac) exports closed positions from the History tab. The
headers differ by platform and version, so columns are matched by name rather than
position:

    open time   "Opening time", "Opening time (UTC+1)", "Open time"
    close time  "Closing time", "Closing time (UTC+0)", "Close time"
    symbol      "Symbol"
    quantity    "Closing quantity", "Quantity", "Closing volume", "Volume", ...
    P&L         "Net USD" / "Net" (net of commission and swap); else "Gross USD" plus
                "Commission" and "Swap"
    price       "Entry price" / "Opening price" (used only for leverage caps)

* A "(UTC+1)" suffix on the time headers gives the timestamps' offset, and wins over
  any timezone the caller passes; without one the caller must supply the timezone
  (CLI --tz).
* Quantities read either as units ("100,000", "100k EUR", "1.5M") or as lots
  ("1.00 Lots"). Lots are kept as units for sizing; leverage caps then need each
  symbol's lot size (FX defaults to 100,000), or a re-export with volume in units.
* Dates follow the computer's locale. Day/month order is read from the data (a
  first field above 12 means day first); a log where every date is ambiguous is
  rejected rather than guessed.
* Rows without a symbol or close time (deposits, withdrawals, totals) are dropped.

The layout was assembled from cTrader's help pages and journal importers, not from
one canonical file: check the first run against your own export.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from velox.domain.trades import TradeLog, TradeLogError
from velox.ingest.generic import ColumnMapping, Source, _to_number, frame_to_tradelog, read_table

OPEN = ("opening time", "open time", "opening date", "open date", "entry time")
CLOSE = ("closing time", "close time", "closing date", "close date", "exit time")
SYMBOL = ("symbol", "instrument")
QUANTITY = ("closing quantity", "quantity", "closing volume", "volume", "filled volume",
            "opening quantity", "opening volume", "lots", "amount")
NET = ("net", "net profit", "net p&l", "net pnl")
GROSS = ("gross", "gross profit", "gross p&l", "gross pnl", "profit")
COMMISSION = ("commission", "commissions")
SWAP = ("swap", "swaps")
PRICE = ("entry price", "opening price", "open price", "entry")

_OFFSET = re.compile(r"\(\s*(?:utc|gmt)\s*(?:([+-])\s*(\d{1,2})(?::?(\d{2}))?)?\s*\)",
                     re.IGNORECASE)
_CCY_TAIL = re.compile(r"\s+(?:[a-z]{3}|[$€£¥])$")
_QTY = re.compile(r"^\s*([+-]?[\d\s.,']*\d)\s*([kKmM])?\b\s*(.*)$")


def _base(header: str) -> str:
    """Header without its "(UTC+1)" suffix or trailing currency: "Net USD" -> "net"."""
    h = _OFFSET.sub("", header).strip().lower()
    h = re.sub(r"\s*\((?:[a-z]{3}|[$€£¥]|lots?|units?)\)$", "", h)
    return _CCY_TAIL.sub("", h).strip() if not h.endswith(" price") else h


def _find(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    by_base: dict[str, str] = {}
    for c in columns:
        by_base.setdefault(_base(c), c)
    for a in aliases:
        if a in by_base:
            return by_base[a]
    return None


def _offset(header: str) -> str | None:
    """"Opening time (UTC+5:30)" -> "+05:30"; "(UTC)" -> "+00:00"; none -> None."""
    m = _OFFSET.search(header)
    if m is None:
        return None
    sign, hours, minutes = m.group(1) or "+", int(m.group(2) or 0), int(m.group(3) or 0)
    if hours > 14 or minutes >= 60:
        raise TradeLogError(f"column '{header}': {m.group(0)} is not a valid UTC offset")
    return f"{sign}{hours:02d}:{minutes:02d}"


def _dayfirst(*cols: pd.Series) -> bool:
    """Read day/month order from dates written as 04/12/2026 or 04.12.2026."""
    first, second = [], []
    for s in cols:
        parts = s.astype("string").str.extract(r"^\s*(\d{1,2})[./-](\d{1,2})[./-]\d{2,4}")
        first.append(pd.to_numeric(parts[0], errors="coerce"))
        second.append(pd.to_numeric(parts[1], errors="coerce"))
    a, b = pd.concat(first).dropna(), pd.concat(second).dropna()
    if a.empty:
        return False             # year-first (ISO) dates: no ambiguity
    day_first, month_first = bool((a > 12).any()), bool((b > 12).any())
    if day_first and month_first:
        raise TradeLogError("the dates mix day/month and month/day order")
    if not (day_first or month_first):
        raise TradeLogError(
            "cannot tell whether the dates are day/month or month/day: no day in the log is "
            "above 12. Export a longer history, or convert the file to the generic format "
            "with ISO dates (2026-12-04 10:30:00)")
    return day_first


def _quantity(s: pd.Series, header: str) -> tuple[pd.Series, bool]:
    """Quantities as numbers, and whether they are lots."""
    text = s.astype("string").fillna("").str.strip()
    parts = text.str.extract(_QTY)
    bad = parts[0].isna() & (text != "")
    if bad.any():
        pos = int(np.flatnonzero(bad.to_numpy())[0])
        raise TradeLogError(f"column '{header}', data row {pos + 1}: '{text.iloc[pos]}' is not "
                            "a quantity")
    value = _to_number(parts[0].fillna(""), header)
    scale = parts[1].fillna("").str.lower().map({"k": 1e3, "m": 1e6, "": 1.0})
    value = value * scale.to_numpy(dtype=float)
    unit = parts[2].fillna("").str.lower()
    lots = unit.str.startswith("lot") | bool(re.search(r"\blots?\b", header, re.IGNORECASE))
    if lots.any() and not lots.all():
        raise TradeLogError(f"column '{header}' mixes lots and units; export every volume "
                            "the same way")
    return value.abs(), bool(lots.all()) if len(lots) else False


def looks_like(columns: list[str]) -> bool:
    """Has the opening/closing time and symbol columns of a cTrader export."""
    return all(_find(columns, a) is not None for a in (OPEN, CLOSE, SYMBOL))


def read(source: Source, timezone: str | None) -> TradeLog:
    raw = read_table(source)
    cols = list(raw.columns)
    found = {name: _find(cols, aliases) for name, aliases in (
        ("open", OPEN), ("close", CLOSE), ("symbol", SYMBOL), ("quantity", QUANTITY),
        ("net", NET), ("gross", GROSS), ("commission", COMMISSION), ("swap", SWAP),
        ("price", PRICE))}
    pnl = found["net"] or found["gross"]
    missing = [n for n, c in (("opening time", found["open"]), ("closing time", found["close"]),
                              ("symbol", found["symbol"]), ("net or gross P&L", pnl)) if c is None]
    if missing:
        raise TradeLogError(f"this does not look like a cTrader History export: no "
                            f"{', '.join(missing)} column; available: {cols}")
    open_c, close_c, sym_c = found["open"], found["close"], found["symbol"]
    raw = raw.dropna(subset=[close_c, sym_c])
    raw = raw[raw[sym_c].astype("string").str.strip() != ""]
    if raw.empty:
        raise TradeLogError("the cTrader export has no closed positions")

    offsets = {_offset(open_c), _offset(close_c)} - {None}
    if len(offsets) > 1:
        raise TradeLogError(f"the opening and closing times use different UTC offsets "
                            f"({', '.join(sorted(offsets))})")
    offset = offsets.pop() if offsets else None
    if offset is None and timezone is None:
        raise TradeLogError("the cTrader time columns carry no (UTC+X) suffix; set the "
                            "timezone the export was made in (CLI --tz)")

    frame = pd.DataFrame(index=raw.index)
    dayfirst = _dayfirst(raw[open_c], raw[close_c])
    for name, c in (("open_time", open_c), ("close_time", close_c)):
        text = raw[c].astype("string").str.strip()
        # an explicit offset on every value makes each one an exact instant
        frame[name] = text + f" {offset}" if offset is not None else text
    frame["symbol"] = raw[sym_c].astype("string").str.strip()
    frame["pnl"] = raw[pnl]
    extra = []
    if found["net"] is None:   # gross P&L: add the costs back in
        for name in ("commission", "swap"):
            if found[name] is not None:
                frame[name] = raw[found[name]]
                extra.append(name)
    lots = False
    if found["quantity"] is not None:
        frame["units"], lots = _quantity(raw[found["quantity"]], found["quantity"])
    if found["price"] is not None:
        frame["price"] = raw[found["price"]]

    mapping = ColumnMapping(
        open_time="open_time", close_time="close_time", pnl="pnl", symbol="symbol",
        units="units" if "units" in frame else None,
        price="price" if "price" in frame else None,
        extra_pnl=extra, timezone=None if offset is not None else timezone,
        dayfirst=dayfirst, units_in_lots=lots)
    return frame_to_tradelog(frame, mapping)

