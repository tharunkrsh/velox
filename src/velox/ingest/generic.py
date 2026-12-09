"""Generic column-mapped CSV ingestion -> TradeLog.

Every broker/journal export is reduced to a :class:`ColumnMapping`. The source
timezone is mandatory unless the timestamps carry an explicit UTC offset:
broker server time (e.g. MT5) is rarely UTC, and getting it wrong shifts trades
across daily-loss boundaries.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from velox.domain.trades import TradeLog, TradeLogError

# a file on disk, or the raw bytes of an upload (the web API never writes uploads to disk)
Source = str | Path | bytes


class ColumnMapping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    open_time: str
    close_time: str
    pnl: str
    symbol: str | None = None
    units: str | None = None
    risk: str | None = None
    mae: str | None = None
    price: str | None = None           # entry price (leverage caps)
    notional: str | None = None        # position value in account currency (leverage caps)
    units_in_lots: bool = False        # units are broker lots, not base units
    extra_pnl: list[str] = Field(default_factory=list)  # e.g. commission, swap: added to pnl
    timezone: str | None = None        # IANA zone of naive timestamps, e.g. "Europe/Prague"
    datetime_format: str | None = None  # strftime format; None = let pandas infer
    dayfirst: bool = False


_JUNK = r"[\s  '$€£]"   # whitespace, apostrophe grouping, currency signs
_GROUPED_COMMA = r"^[+-]?\d{1,3}(,\d{3})+$"      # 1,250 / -12,000,000
_GROUPED_DOT = r"^[+-]?\d{1,3}(\.\d{3})+$"       # 1.250 / 1.250.000
_MIXED = ("column '{}' mixes decimal conventions (decimal commas and decimal points, e.g. "
          "'1,250.75' and '1.250,75'); export it with one decimal mark")


def _decimal_mark(text: pd.Series, name: str) -> str:
    """Decide, for one column of non-empty cleaned values, whether ``,`` or ``.`` is
    the decimal mark.

    * A value with both marks settles it: the later one is the decimal mark
      (``1,250.75`` US, ``1.250,75`` European); mixed conventions raise.
    * Otherwise a comma that is not thousands grouping (``-25,50``, ``0,10``) means a
      decimal comma. Commas that all look like grouping (``1,250``) stay thousands
      separators: whole-dollar amounts are far more common than three-decimal money.
    """
    has_c = text.str.contains(",", regex=False)
    has_d = text.str.contains(".", regex=False)
    marks = {"," if v.rfind(",") > v.rfind(".") else "." for v in text[has_c & has_d]}
    if len(marks) > 1:
        raise ValueError(_MIXED.format(name))
    if marks == {","}:
        # European: other dot-only values must be thousands grouping ("1.250")
        if (~text[has_d & ~has_c].str.match(_GROUPED_DOT)).any():
            raise ValueError(_MIXED.format(name))
        return ","
    if marks == {"."}:
        return "."
    if has_c.any() and not text[has_c].str.match(_GROUPED_COMMA).all():
        if has_d.any() and not text[has_d].str.match(_GROUPED_DOT).all():
            raise ValueError(_MIXED.format(name))
        return ","
    return "."


def _to_number(s: pd.Series, name: str = "value") -> pd.Series:
    """Parse money-ish text in US or European notation: ``$1,250.00``, ``1 250.00``,
    ``1.250,75``, ``-25,50``, ``$(25.00)`` (accounting negative), ``€-3,10``.

    Empty cells become NaN. Raises ``ValueError`` naming the first data row (1-based)
    that is not a number."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    orig = s.astype("string").fillna("")
    text = orig.str.replace(_JUNK, "", regex=True)
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    empty = text.isin(["", "nan", "None", "NaN"])
    filled = text[~empty]
    mark = _decimal_mark(filled, name)
    if mark == ",":
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        has_c = filled.str.contains(",", regex=False)
        multi_dot = filled.str.count(r"\.") > 1
        if multi_dot.any() and not has_c.any() and filled[multi_dot].str.match(_GROUPED_DOT).all():
            text = text.str.replace(".", "", regex=False)  # "1.250.000": dot thousands
        text = text.str.replace(",", "", regex=False)
    out = pd.to_numeric(text.mask(empty, None), errors="coerce").astype(float)
    bad = out.isna() & ~empty
    if bad.any():
        pos = int(np.flatnonzero(bad.to_numpy())[0])
        raise ValueError(f"column '{name}', data row {_row(s, pos)}: '{orig.iloc[pos]}' is "
                         "not a number")
    return out


def read_table(source: Source) -> pd.DataFrame:
    """Read a delimited export regardless of encoding (UTF-8/UTF-16 with BOM, as MT5
    desktop writes) and delimiter (comma, tab or semicolon). All cells as text."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            # Windows tools often save ANSI (cp1252); decoding that as UTF-8 with
            # "replace" silently turned the euro sign and accented symbols into U+FFFD.
            text = raw.decode("cp1252", errors="replace")
    header = text.splitlines()[0] if text else ""
    sep = "\t" if "\t" in header else (";" if header.count(";") > header.count(",") else ",")
    if not header.strip():
        raise TradeLogError("the trade log is empty")
    if "\x00" in text or text.count("\ufffd") > max(8, len(text) // 100):
        raise TradeLogError("this is not a text CSV/TSV file (it looks binary); upload the "
                            "trade history exported from your platform or journal")
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, skipinitialspace=True,
                         keep_default_na=False, na_values=[""])
    except pd.errors.ParserError as e:
        detail = str(e).strip().removeprefix("Error tokenizing data. C error: ")
        raise TradeLogError(
            f"could not read this file as a table ({detail}); upload the trade history "
            "exported from your platform or journal as CSV/TSV, with one header row") from e
    df.columns = [str(c).strip() for c in df.columns]
    # rows of bare separators (";;;") or whitespace carry no trade
    blank = df.apply(lambda c: c.isna() | (c.astype("string").str.strip() == "")).all(axis=1)
    # keep the original row labels (0-based data rows) so error messages name the row
    # the user sees in the file, not its position after blank rows were dropped
    return df[~blank]


def _row(s: pd.Series, pos: int) -> int:
    """1-based data row in the file for position ``pos`` of ``s``."""
    label = s.index[pos]
    return int(label) + 1 if isinstance(label, (int, np.integer)) else pos + 1


# a clock time followed by a UTC offset or Z: "10:00:00+02:00", "10:00 -0500", "10:00Z"
_HAS_OFFSET = r"\d:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})$"


def _to_utc(s: pd.Series, m: ColumnMapping, name: str) -> pd.Series:
    text = s.astype("string").str.strip()
    aware = text.str.contains(_HAS_OFFSET, regex=True, case=False, na=False).to_numpy()
    filled = (text.fillna("") != "").to_numpy()
    if aware.any() and not aware[filled].all():
        pos = int(np.flatnonzero(filled & ~aware)[0])
        raise TradeLogError(
            f"column '{name}', data row {_row(s, pos)}: '{s.iloc[pos]}' has no UTC offset but "
            "other rows do; export every timestamp the same way (all with an offset, or all "
            "without one and set the source timezone)")
    kw = dict(format=m.datetime_format, dayfirst=m.dayfirst, errors="coerce")
    try:
        ts = pd.to_datetime(s, **kw)
    except (ValueError, TypeError) as e:
        if not aware.any():
            raise TradeLogError(f"could not read column '{name}' as date/times: {e}") from e
        # every value carries its own offset, and the offsets differ (a daylight-saving
        # change in a local-time export): each one is an exact instant, so go via UTC
        try:
            ts = pd.to_datetime(s, utc=True, **kw)
        except (ValueError, TypeError) as e2:
            raise TradeLogError(f"could not read column '{name}' as date/times: {e2}") from e2
    bad = ts.isna()
    if bad.any():
        pos = int(np.flatnonzero(bad.to_numpy())[0])
        fmt = f" (expected format {m.datetime_format})" if m.datetime_format else ""
        raise TradeLogError(
            f"column '{name}', data row {_row(s, pos)}: '{s.iloc[pos]}' is not a "
            f"date/time{fmt}")
    if ts.dt.tz is None:
        if m.timezone is None:
            raise TradeLogError(
                f"column '{name}' has no UTC offset; set the source timezone "
                "(e.g. Europe/Prague; CLI --tz). Broker server time is usually not UTC."
            )
        # locate any clock time that is not exactly one instant, so the message can name it
        unplaced = ts.dt.tz_localize(m.timezone, ambiguous="NaT", nonexistent="NaT").isna()
        if unplaced.any():
            pos = int(np.flatnonzero(unplaced.to_numpy())[0])
            raise TradeLogError(
                f"column '{name}', data row {_row(s, pos)}: {ts.iloc[pos]} is ambiguous or does "
                f"not exist in {m.timezone} (a daylight-saving change makes that clock time happen "
                "twice or not at all). Export timestamps with a UTC offset to place it exactly.")
        ts = ts.dt.tz_localize(m.timezone)
    return ts.dt.tz_convert("UTC")


def frame_to_tradelog(raw: pd.DataFrame, m: ColumnMapping) -> TradeLog:
    cols = {"open_time": m.open_time, "close_time": m.close_time, "pnl": m.pnl,
            "symbol": m.symbol, "units": m.units, "risk": m.risk, "mae": m.mae,
            "price": m.price, "notional": m.notional}
    wanted = [c for c in [*cols.values(), *m.extra_pnl] if c is not None]
    missing = [c for c in wanted if c not in raw.columns]
    if missing:
        raise TradeLogError(f"columns not found in file: {missing}; available: {list(raw.columns)}")

    if raw.empty:
        raise TradeLogError("the trade log has no trades (only a header row)")
    df = pd.DataFrame(index=raw.index)
    try:
        df["open_time"] = _to_utc(raw[m.open_time], m, m.open_time)
        df["close_time"] = _to_utc(raw[m.close_time], m, m.close_time)
        df["pnl"] = _to_number(raw[m.pnl], m.pnl)
        no_pnl = df["pnl"].isna()
        if no_pnl.any():
            pos = int(np.flatnonzero(no_pnl.to_numpy())[0])
            raise TradeLogError(f"column '{m.pnl}', data row {_row(raw, pos)}: the P&L is "
                                "empty")
        for extra in m.extra_pnl:
            df["pnl"] += _to_number(raw[extra], extra).fillna(0.0)
        for canon in ("units", "risk", "mae", "price", "notional"):
            if cols[canon] is not None:
                df[canon] = _to_number(raw[cols[canon]], cols[canon])
    except (ValueError, TypeError) as e:
        if isinstance(e, TradeLogError):
            raise
        raise TradeLogError(f"could not parse trade log: {e}") from e
    if m.symbol is not None:
        df["symbol"] = raw[m.symbol].astype(str).str.strip()
    return TradeLog.from_frame(df, units_in_lots=m.units_in_lots)


def read_csv(source: Source, m: ColumnMapping) -> TradeLog:
    return frame_to_tradelog(read_table(source), m)
