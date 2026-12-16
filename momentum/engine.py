"""Shared daily-bar portfolio backtester for the Samuel & Co Instant 100K research.

Pipeline:  load_market() -> run_backtest(strategy, market, start, end) -> export_velox()

Design rules (see README.md for the strategy-author contract):
* A strategy sees data up to and including the CLOSE of day t and returns intents.
* Intents fill at the OPEN of the symbol's next *fresh* bar (never at the signal close).
* Protective stops are checked against each fresh bar's High/Low from the fill bar on;
  a gap through the stop fills at the open, otherwise at the stop (plus slippage).
* Sizing is fixed-fractional on a CONSTANT $100,000 base (no compounding) so VELOX can
  scale every trade linearly with its size multiplier k.
* Forward-filled prices are used for valuation only; no fill and no stop check ever
  happens on a stale (forward-filled) bar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_EQUITY = 100_000.0

# --------------------------------------------------------------------------------------
# Instrument metadata and cost model (cTrader-style CFD account, USD)
# --------------------------------------------------------------------------------------
# spread: typical FULL bid/ask spread in price units at the daily open (conservative for
#         an entry near the session open; half is charged on every fill).
# stop_slip: extra adverse slippage (price units) on stop fills, on top of half-spread.
# commission: USD per side per USD 1 of notional (3 USD per 100k = 3e-5) - FX & metals only;
#             index/oil CFDs are spread-only.
# financing: annual rate charged on USD notional per CALENDAR day held, both directions
#            (we ignore positive carry - conservative).
# asset_class: leverage bucket (fx 50, metals 50, indices 10, oil 5).
# cluster: risk-budget bucket (research finding 4: the four indices are ONE bet).
# quote: quote currency of the price (P&L currency before USD conversion).
COSTS: dict[str, dict] = {
    #            spread     stop_slip  commission financing class      cluster      quote
    "EURUSD": dict(spread=0.00005, stop_slip=0.00005, commission=3e-5, financing=0.010, asset_class="fx", cluster="usd_fx", quote="USD"),
    "GBPUSD": dict(spread=0.00008, stop_slip=0.00008, commission=3e-5, financing=0.010, asset_class="fx", cluster="usd_fx", quote="USD"),
    "AUDUSD": dict(spread=0.00006, stop_slip=0.00006, commission=3e-5, financing=0.010, asset_class="fx", cluster="usd_fx", quote="USD"),
    "USDCAD": dict(spread=0.00009, stop_slip=0.00009, commission=3e-5, financing=0.010, asset_class="fx", cluster="usd_fx", quote="CAD"),
    "USDJPY": dict(spread=0.006,   stop_slip=0.006,   commission=3e-5, financing=0.010, asset_class="fx", cluster="usd_fx", quote="JPY"),
    "EURJPY": dict(spread=0.010,   stop_slip=0.010,   commission=3e-5, financing=0.010, asset_class="fx", cluster="jpy_cross", quote="JPY"),
    "GBPJPY": dict(spread=0.018,   stop_slip=0.018,   commission=3e-5, financing=0.010, asset_class="fx", cluster="jpy_cross", quote="JPY"),
    "AUDJPY": dict(spread=0.012,   stop_slip=0.012,   commission=3e-5, financing=0.010, asset_class="fx", cluster="jpy_cross", quote="JPY"),
    "XAUUSD": dict(spread=0.30,    stop_slip=0.30,    commission=3e-5, financing=0.010, asset_class="metals", cluster="metals", quote="USD"),
    "XAGUSD": dict(spread=0.030,   stop_slip=0.030,   commission=3e-5, financing=0.010, asset_class="metals", cluster="metals", quote="USD"),
    "WTI":    dict(spread=0.04,    stop_slip=0.04,    commission=0.0,  financing=0.025, asset_class="oil", cluster="oil", quote="USD"),
    "GER40":  dict(spread=2.0,     stop_slip=2.0,     commission=0.0,  financing=0.025, asset_class="indices", cluster="equities", quote="EUR"),
    "SPX500": dict(spread=0.6,     stop_slip=0.6,     commission=0.0,  financing=0.025, asset_class="indices", cluster="equities", quote="USD"),
    "NAS100": dict(spread=2.0,     stop_slip=2.0,     commission=0.0,  financing=0.025, asset_class="indices", cluster="equities", quote="USD"),
    "JPN225": dict(spread=12.0,    stop_slip=12.0,    commission=0.0,  financing=0.025, asset_class="indices", cluster="equities", quote="JPY"),
}
SYMBOLS: list[str] = list(COSTS)
LEVERAGE: dict[str, float] = {"fx": 50.0, "metals": 50.0, "indices": 10.0, "oil": 5.0, "crypto": 2.0}
CLUSTERS: dict[str, list[str]] = {}
for _s, _m in COSTS.items():
    CLUSTERS.setdefault(_m["cluster"], []).append(_s)

WTI_MIN_ENTRY_PRICE = 10.0  # no new WTI entries while price < 10 (Apr-2020 negative prices)


# --------------------------------------------------------------------------------------
# Data loading / cleaning
# --------------------------------------------------------------------------------------
@dataclass
class Market:
    """Aligned daily panel. Arrays are (T, N), rows = calendar dates, cols = symbols.

    open/high/low/close are forward-filled (valuation only). ``fresh[t, j]`` is True when
    symbol j printed a real bar on date t; only fresh bars fill orders or trigger stops.
    ``usd[t, j]`` = USD value of 1 unit of symbol j's quote currency at date t's close.
    """
    dates: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    fresh: np.ndarray
    usd: np.ndarray
    clean_log: list[str] = field(default_factory=list)

    def col(self, sym: str) -> int:
        return self.symbols.index(sym)

    def frame(self, fld: str) -> pd.DataFrame:
        return pd.DataFrame(getattr(self, fld), index=self.dates, columns=self.symbols)

    def slice(self, start=None, end=None) -> "Market":
        m = np.ones(len(self.dates), bool)
        if start is not None:
            m &= self.dates >= pd.Timestamp(start)
        if end is not None:
            m &= self.dates <= pd.Timestamp(end)
        return Market(self.dates[m], list(self.symbols), self.open[m], self.high[m], self.low[m],
                      self.close[m], self.fresh[m], self.usd[m], list(self.clean_log))


def _clean_symbol(sym: str, d: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    d = d.copy()
    n0 = len(d)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[d.index.weekday < 5]
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    # Non-positive prints are dropped for EVERY symbol, WTI included: a cTrader oil CFD
    # tracks a rolled contract and never printed the expiring May-2020 future's -37.63
    # (2020-04-20) or the -14.00 open / -16.74 low of 2020-04-21. Those bars become stale
    # (valuation carried from the last valid close, no fills/stops on them).
    bad = (d[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    if bad.any():
        log.append(f"{sym}: dropped {int(bad.sum())} bars with a non-positive price: "
                   + ", ".join(str(x.date()) for x in d.index[bad][:6]))
    d = d[~bad]
    is_fx = COSTS[sym]["asset_class"] == "fx"
    if is_fx:
        # 1 Jan / 25 Dec FX bars are holiday prints with near-zero liquidity; Yahoo's are
        # frequently garbage (e.g. AUDJPY 2021-01-01 open -7.6%, USDJPY 2024-12-25 low).
        hol = (d.index.month == 1) & (d.index.day == 1) | (d.index.month == 12) & (d.index.day == 25)
        if hol.any():
            log.append(f"{sym}: dropped {int(hol.sum())} 1-Jan/25-Dec holiday bars")
        d = d[~hol]
    if len(d) != n0:
        log.append(f"{sym}: {n0 - len(d)} rows dropped in total (duplicate/weekend/NaN/non-positive/holiday)")

    # 1) isolated spike bars (bad ticks): a big move that fully reverses next bar.
    c = d["Close"].to_numpy(float)
    if sym == "WTI":
        r = np.diff(c) / np.maximum(np.abs(c[:-1]), 1.0)
    else:
        r = np.diff(np.log(c))
    med = pd.Series(np.abs(r)).rolling(60, min_periods=20).median().bfill().to_numpy()
    # FX trades 24h and Yahoo FX has known bad ticks -> moderate threshold. Exchange
    # products (indices/futures) have genuine crash-and-rebound days (Oct-2008, Mar-2020,
    # 5-Aug-2024, Apr-2025), so only near-perfect, extreme reversals are treated as ticks.
    k_med, floor_abs, rev = (8, 0.03, 0.35) if is_fx else (15, 0.10, 0.10)
    o = d["Open"].to_numpy(float)
    gap_open = np.r_[0.0, (o[1:] - c[:-1]) / np.maximum(np.abs(c[:-1]), 1e-9)]
    spikes = []
    for i in range(len(r) - 1):
        a, b = r[i], r[i + 1]
        if (abs(a) > max(k_med * med[i], floor_abs) and abs(b) > max(k_med * med[i], floor_abs)
                and np.sign(a) != np.sign(b) and abs(a + b) < rev * abs(a)
                and abs(gap_open[i + 1]) > 0.7 * abs(a)):   # whole bar displaced, not a crash day
            spikes.append(d.index[i + 1])
    if spikes:
        d.loc[spikes, ["Open", "High", "Low", "Close"]] = np.nan
        d = d.dropna()
        log.append(f"{sym}: removed {len(spikes)} reversing spike bars (bad ticks): "
                   + ", ".join(str(x.date()) for x in spikes[:8]) + (" ..." if len(spikes) > 8 else ""))

    # 2) FX opens far from the prior close: Yahoo FX sometimes prints a stale close, so
    #    the real move shows up as an open gap. Left AS IS (gap fills at the open are the
    #    conservative choice for stops) and only logged.
    #    Exception (bad-tick open): if the open is >3 median ranges from the prior close
    #    but the SAME day's close is back inside the prior bar's High-Low range, the open is
    #    a bad print -> replaced by the prior close; High/Low are
    #    left raw. Uses only bars t-1 and t.
    if is_fx:
        pc = d["Close"].shift(1)
        ph, pl = d["High"].shift(1), d["Low"].shift(1)
        rng = (d["High"] - d["Low"]).rolling(20, min_periods=5).median()
        odd = ((d["Open"] - pc).abs() > 3 * rng) & pc.notna()
        badopen = odd & (d["Close"] <= ph) & (d["Close"] >= pl)
        if badopen.any():
            idx = d.index[badopen]
            # High/Low stay RAW (the bad print can still trigger a stop and counts in MAE -
            # conservative); only the fill price at the open is repaired.
            d.loc[idx, "Open"] = pc[idx]
            log.append(f"{sym}: {len(idx)} bad-tick opens (>3x median range from prior close, close back "
                       "inside prior range) replaced by the prior close: "
                       + ", ".join(str(x.date()) for x in idx[:6]) + (" ..." if len(idx) > 6 else ""))
        odd = odd & ~badopen
        if odd.any():
            log.append(f"{sym}: {int(odd.sum())} opens >3x median range from prior close "
                       "(stale Yahoo closes; kept, gap-fill is conservative)")

    # 3) OHLC consistency: High >= max(O,C), Low <= min(O,C)
    hi = d[["Open", "High", "Close"]].max(axis=1)
    lo = d[["Open", "Low", "Close"]].min(axis=1)
    nfix = int(((hi != d["High"]) | (lo != d["Low"])).sum())
    d["High"], d["Low"] = hi, lo
    if nfix:
        log.append(f"{sym}: {nfix} bars with High<max(O,C) or Low>min(O,C) widened to contain O/C")

    # 4) wick outliers are NOT clipped here (raw High/Low kept for stops and MAE - the
    #    conservative choice; genuine BoJ/MoF intervention wicks must hit stops). FX wicks
    #    are cross-checked against the other FX pairs in load_market() (_clip_fx_wicks).
    body_hi = d[["Open", "Close"]].max(axis=1)
    body_lo = d[["Open", "Close"]].min(axis=1)

    # 5) flat bars (High == Low, typical of thin Yahoo futures history): synthesize a
    #    range so stops can still be hit; conservative (adds a median-sized range).
    flat = (d["High"] - d["Low"]) <= 1e-12
    if flat.any():
        nonflat_rng = (d["High"] - d["Low"]).where(~flat)
        mr = nonflat_rng.rolling(40, min_periods=5).median().ffill().bfill()
        pad = (mr - (body_hi - body_lo)).clip(lower=0) / 2
        d.loc[flat, "High"] = body_hi[flat] + pad[flat]
        d.loc[flat, "Low"] = body_lo[flat] - pad[flat]
        log.append(f"{sym}: {int(flat.sum())} flat bars (H==L) given a synthetic median range")
    return d


WICK_X = 6.0        # a wick beyond the body > 6 median ranges is "wild"
WICK_CONFIRM = 3.0  # ... and is kept if a pair sharing a currency has a same-day wick > 3
WICK_ABSURD = 25.0  # ... unless it is > 25 median ranges (largest genuine in-sample FX wick:
                    #     GBPUSD Brexit 2016-06-24 ~10x, USDJPY 2015-08-24 ~10x)


def _wick_ratios(d: pd.DataFrame) -> pd.DataFrame:
    body_hi = d[["Open", "Close"]].max(axis=1)
    body_lo = d[["Open", "Close"]].min(axis=1)
    rng = d["High"] - d["Low"]
    m = rng.where(rng > 0).rolling(20, min_periods=5).median().ffill().bfill()
    return pd.DataFrame({"wh": (d["High"] - body_hi) / m, "wl": (body_lo - d["Low"]) / m,
                         "m": m, "bh": body_hi, "bl": body_lo})


def _clip_fx_wicks(frames: dict[str, pd.DataFrame], log: list[str]) -> None:
    """Clip an FX wick only when it is NOT confirmed by any other FX pair sharing a
    currency leg on the same date (a real USD/JPY event shows up in EURJPY/GBPJPY too), or
    when it is absurd (> WICK_ABSURD median ranges). Clipped wicks go to 1 median range."""
    fx = [s for s in frames if COSTS[s]["asset_class"] == "fx"]
    W = {s: _wick_ratios(frames[s]) for s in fx}
    legs = {s: {s[:3], s[3:]} for s in fx}
    for s in fx:
        w, d = W[s], frames[s]
        for side, col, base in (("wh", "High", "bh"), ("wl", "Low", "bl")):
            wild = w.index[w[side] > WICK_X]
            clipped = []
            for dt in wild:
                absurd = w.at[dt, side] > WICK_ABSURD
                conf = any(dt in W[o].index and max(W[o].at[dt, "wh"], W[o].at[dt, "wl"]) > WICK_CONFIRM
                           for o in fx if o != s and legs[o] & legs[s])
                if absurd or not conf:
                    sgn = 1 if side == "wh" else -1
                    d.at[dt, col] = w.at[dt, base] + sgn * w.at[dt, "m"]
                    clipped.append(str(dt.date()))
            if clipped:
                log.append(f"{s}: {len(clipped)} unconfirmed/absurd {col} wicks clipped to 1 median range: "
                           + ", ".join(clipped))
            kept = len(wild) - len(clipped)
            if kept:
                log.append(f"{s}: {kept} wild {col} wicks KEPT (confirmed by a pair sharing a currency)")


def load_market(symbols: Iterable[str] | None = None, data_dir: Path | str = DATA_DIR,
                start: str | None = None, end: str | None = None) -> Market:
    """Load, clean and align all symbols onto the union weekday calendar."""
    symbols = list(symbols or SYMBOLS)
    data_dir = Path(data_dir)
    log: list[str] = []
    frames = {}
    for s in symbols:
        raw = pd.read_csv(data_dir / f"{s}.csv", parse_dates=["date"]).set_index("date")
        raw.index = raw.index.tz_localize(None).normalize()
        frames[s] = _clean_symbol(s, raw[["Open", "High", "Low", "Close"]].astype(float), log)
    _clip_fx_wicks({s: frames[s] for s in symbols}, log)
    # FX needed for conversion even if not traded
    for need in ("EURUSD", "USDJPY", "USDCAD"):
        if need not in frames:
            raw = pd.read_csv(data_dir / f"{need}.csv", parse_dates=["date"]).set_index("date")
            raw.index = raw.index.tz_localize(None).normalize()
            frames[need] = _clean_symbol(need, raw[["Open", "High", "Low", "Close"]].astype(float), [])
    idx = sorted(set().union(*[f.index for k, f in frames.items() if k in symbols]))
    dates = pd.DatetimeIndex(idx)
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]

    def panel(fld, syms):
        return pd.concat({s: frames[s][fld] for s in syms}, axis=1).reindex(dates)

    C = panel("Close", symbols)
    fresh = C.notna().to_numpy()
    C = C.ffill()
    O = panel("Open", symbols).ffill()
    H = panel("High", symbols).ffill()
    L = panel("Low", symbols).ffill()
    # stale bars: valuation only -> O=H=L=C=last close
    for arr in (O, H, L):
        arr.values[~fresh] = C.values[~fresh]
    fxc = pd.concat({k: frames[k]["Close"] for k in ("EURUSD", "USDJPY", "USDCAD")}, axis=1)
    fxc = fxc.reindex(fxc.index.union(dates)).ffill().bfill().reindex(dates)
    quote_usd = {"USD": np.ones(len(dates)), "EUR": fxc["EURUSD"].to_numpy(),
                 "JPY": 1.0 / fxc["USDJPY"].to_numpy(), "CAD": 1.0 / fxc["USDCAD"].to_numpy()}
    usd = np.column_stack([quote_usd[COSTS[s]["quote"]] for s in symbols])
    for j, s in enumerate(symbols):
        first = np.argmax(fresh[:, j]) if fresh[:, j].any() else len(dates)
        if first > 0:
            log.append(f"{s}: no data before {dates[min(first, len(dates)-1)].date()} "
                       f"({first} leading rows unusable)")
    return Market(dates, symbols, O.to_numpy(), H.to_numpy(), L.to_numpy(), C.to_numpy(),
                  fresh, usd, log)


# --------------------------------------------------------------------------------------
# Strategy contract
# --------------------------------------------------------------------------------------
@dataclass
class Intent:
    """What the strategy wants for ONE symbol, to be executed at the next fresh open.

    side:      +1 long, -1 short, 0 flat (close any position).
    stop:      absolute protective stop price, OR
    stop_dist: stop distance in price units measured from the actual fill price.
               One of them is required for a new entry. For an existing position with the
               same side, a new stop/stop_dist updates the stop (effective next bar).
    risk_pct:  fraction of the $100k base to lose at the initial stop (default from
               RiskConfig.risk_per_trade); capped by RiskConfig.max_trade_risk.
    units:     explicit unit count instead of risk-based sizing (still subject to caps).
    resize:    for an existing same-side position, re-size it to the newly computed units
               (risk_pct/units, measured with the current stop) if the change exceeds
               RiskConfig.resize_threshold. Lets vol-targeted strategies rebalance.
    priority:  higher fills first when the risk budget is scarce (default 0).
    """
    side: int
    stop: float | None = None
    stop_dist: float | None = None
    risk_pct: float | None = None
    units: float | None = None
    resize: bool = False
    priority: float = 0.0
    tag: str = ""
    trim_units: float | None = None   # engine-internal: reduce to this many units (no dead-band)


@dataclass
class PositionInfo:
    symbol: str
    side: int
    units: float
    entry_price: float
    entry_date: pd.Timestamp
    stop: float
    initial_stop: float
    bars_held: int
    trade_id: int
    tag: str


class View:
    """Read-only, causal window on the market at the close of day t (index ``t``).

    Arrays returned by ``open/high/low/close/fresh/usd`` are numpy views of rows [0..t];
    never index beyond them. ``positions`` maps symbol -> PositionInfo for open trades.
    """

    def __init__(self, market: Market, t: int, positions: dict[str, PositionInfo]):
        self._m = market
        self.t = t
        self.date = market.dates[t]
        self.symbols = market.symbols
        self.positions = positions

    @property
    def dates(self):
        return self._m.dates[: self.t + 1]

    def _a(self, name):
        return getattr(self._m, name)[: self.t + 1]

    open = property(lambda self: self._a("open"))
    high = property(lambda self: self._a("high"))
    low = property(lambda self: self._a("low"))
    close = property(lambda self: self._a("close"))
    fresh = property(lambda self: self._a("fresh"))
    usd = property(lambda self: self._a("usd"))

    def col(self, sym: str) -> int:
        return self._m.symbols.index(sym)

    def frame(self, fld: str) -> pd.DataFrame:
        """DataFrame of rows [0..t] (no copy). Convenient but slower than the arrays."""
        return pd.DataFrame(self._a(fld), index=self.dates, columns=self.symbols)

    def usd_per_point(self, sym: str) -> float:
        """USD P&L of 1 unit for a 1.0 price move, at today's close FX."""
        return float(self._m.usd[self.t, self.col(sym)])


class Strategy:
    """Base class. Subclass and implement ``on_bar``; ``prepare`` is optional.

    prepare(market) is called once with the market slice being backtested. You may
    precompute indicators there, but ONLY with causal (trailing) operations - use
    ``check_no_lookahead`` to prove it.
    on_bar(view) is called after the close of every calendar row t and returns
    {symbol: Intent} (symbols omitted = no change).
    """
    name = "strategy"

    def prepare(self, market: Market) -> None:  # pragma: no cover - optional
        pass

    def on_bar(self, view: View) -> dict[str, Intent]:
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Risk configuration
# --------------------------------------------------------------------------------------
@dataclass
class RiskConfig:
    base_equity: float = BASE_EQUITY
    risk_per_trade: float = 0.0025     # default risk at stop per new trade (fraction of base)
    max_trade_risk: float = 0.0100     # hard cap per trade
    max_open_risk: float = 0.0200      # sum over open positions of loss-to-stop from mark
    cluster_caps: dict[str, float] = field(default_factory=lambda: {
        "usd_fx": 0.0100, "jpy_cross": 0.0075, "metals": 0.0075, "oil": 0.0050,
        "equities": 0.0075})
    leverage: dict[str, float] = field(default_factory=lambda: dict(LEVERAGE))
    margin_utilisation: float = 1.0    # sum(notional/leverage) <= this * base_equity
    min_fill_fraction: float = 0.25    # skip an entry if caps cut it below this share
    resize_threshold: float = 0.20     # min relative change for Intent.resize to trade
    require_fresh_signal: bool = True  # ignore new entries whose signal bar was stale
    # Enforce max_open_risk AND cluster_caps on the open book every day, not only at entry:
    # after the close (stops as updated by today's intents), risk-to-stop from the close is
    # summed per cluster and in total; where a cap is exceeded every position in the bucket
    # is scaled down proportionally to the cap at the next open (trim only, never adds).
    # Trims smaller than trim_tolerance of a position are skipped (no micro-trades).
    enforce_open_risk: bool = True
    trim_tolerance: float = 0.05


# --------------------------------------------------------------------------------------
# Backtest engine
# --------------------------------------------------------------------------------------
@dataclass
class _Pos:
    sym: str
    j: int
    side: int
    units: float
    entry_price: float     # VWAP of entries
    entry_t: int
    stop: float
    initial_stop: float
    initial_risk_usd: float
    trade_id: int
    tag: str
    mark: float            # last price the position was valued at (segment start)
    bars: int = 0
    realized: float = 0.0
    costs: float = 0.0
    max_units: float = 0.0


@dataclass
class Results:
    market: Market
    strategy_name: str
    segments: pd.DataFrame      # one row per open position per day (+ intra-day exits)
    roundtrips: pd.DataFrame
    daily: pd.DataFrame         # date, pnl, costs, gross, n_open, open_risk, margin
    events: pd.DataFrame        # skipped / clipped orders
    risk: RiskConfig
    intents_log: list | None = None


def _seg_time(date: pd.Timestamp, kind: str) -> pd.Timestamp:
    """UTC timestamps that VELOX's America/New_York 17:00 calendar assigns to ``date``.
    session start = previous calendar day 22:00 UTC (17:00/18:00 NY), stop = 12:00 UTC,
    close = 20:00 UTC (15:00/16:00 NY; 21:00 UTC would be 17:00 EDT = next day)."""
    d = pd.Timestamp(date).tz_localize("UTC") if pd.Timestamp(date).tzinfo is None else date
    if kind == "start":
        return d - pd.Timedelta(hours=2)
    if kind == "open_exit":
        return d - pd.Timedelta(hours=2) + pd.Timedelta(minutes=1)
    if kind == "stop":
        return d + pd.Timedelta(hours=12)
    return d + pd.Timedelta(hours=20)


def run_backtest(strategy: Strategy, market: Market, start=None, end=None,
                 risk: RiskConfig | None = None, record_intents: bool = False) -> Results:
    """Run ``strategy`` on ``market`` between ``start`` and ``end`` (inclusive).

    The strategy's prepare() receives the market sliced to [.., end] plus warm-up history
    before ``start`` (signals before ``start`` are computed but not traded)."""
    risk = risk or RiskConfig()
    mk = market.slice(None, end)
    T, N = mk.close.shape
    t0 = 0 if start is None else int(np.searchsorted(mk.dates.values, np.datetime64(pd.Timestamp(start))))
    strategy.prepare(mk)
    meta = [COSTS[s] for s in mk.symbols]
    spread = np.array([m["spread"] for m in meta])
    slip = np.array([m["stop_slip"] for m in meta])
    comm = np.array([m["commission"] for m in meta])
    fin = np.array([m["financing"] for m in meta])
    fin_dir = [(m["financing_long"], m["financing_short"]) if "financing_long" in m else None
               for m in meta]
    # optional swap history: COSTS[sym]["financing_ts"] is a DataFrame (date index, columns
    # long/short, annual rates as above), carried forward onto the calendar; dates before
    # its first row fall back to the fixed rates
    fin_ts = []
    for m in meta:
        ts = m.get("financing_ts")
        if ts is None:
            fin_ts.append(None)
            continue
        a = ts.sort_index().reindex(mk.dates, method="ffill")
        fin_ts.append((a["long"].to_numpy(float), a["short"].to_numpy(float)))
    lev =np.array([risk.leverage[m["asset_class"]] for m in meta])
    clus = [m["cluster"] for m in meta]
    O, H, L, C, F, U = mk.open, mk.high, mk.low, mk.close, mk.fresh, mk.usd
    cal_days = np.r_[1, np.diff(mk.dates.values).astype("timedelta64[D]").astype(int)]

    positions: dict[str, _Pos] = {}
    pending: dict[str, tuple[int, Intent]] = {}
    segs: list[tuple] = []
    trips: list[dict] = []
    events: list[tuple] = []
    daily_rows: list[tuple] = []
    intents_log: list = [] if record_intents else None
    next_id = 0

    def fill_cost(j, units, price, t, slip_extra=0.0):
        """USD cost of trading ``units`` at ``price`` (half spread + extra slip + commission)."""
        px_cost = (spread[j] / 2 + slip_extra) * units * U[t, j]
        notional = abs(units * price) * U[t, j]
        return px_cost + comm[j] * notional

    def open_risk_usd(t, px_row, exclude=None):
        tot, by_c = 0.0, {}
        for s, p in positions.items():
            if s == exclude:
                continue
            r = max(0.0, (px_row[p.j] - p.stop) * p.side * p.units * U[t, p.j])
            tot += r
            by_c[clus[p.j]] = by_c.get(clus[p.j], 0.0) + r
        return tot, by_c

    def margin_used(t, px_row, exclude=None):
        return sum(abs(p.units * px_row[p.j]) * U[t, p.j] / lev[p.j]
                   for s, p in positions.items() if s != exclude)

    def close_pos(p: _Pos, t, price, kind, extra_slip):
        """Close ``p`` at ``price`` on bar t; returns the segment P&L components."""
        cost = fill_cost(p.j, p.units, price, t, extra_slip)
        gross = (price - p.mark) * p.side * p.units * U[t, p.j]
        p.realized += gross - cost
        p.costs += cost
        trips.append(dict(trade_id=p.trade_id, symbol=p.sym, side=p.side, tag=p.tag,
                          entry_date=mk.dates[p.entry_t], exit_date=mk.dates[t],
                          entry_price=p.entry_price, exit_price=price,
                          initial_stop=p.initial_stop, units=p.max_units,
                          risk=p.initial_risk_usd, pnl=p.realized, costs=p.costs,
                          bars=p.bars, exit_kind=kind,
                          notional=abs(p.max_units * p.entry_price) * U[p.entry_t, p.j]))
        return gross, cost

    for t in range(T):
        date = mk.dates[t]
        trading = t >= t0
        px_open = O[t]
        day_gross = day_cost = 0.0
        # positions valued today: segment start mark/units recorded before any change
        seg_acc: dict[int, dict] = {}

        def seg(p: _Pos):
            if p.trade_id not in seg_acc:
                seg_acc[p.trade_id] = dict(sym=p.sym, j=p.j, side=p.side, units=p.units,
                                           start=p.mark, gross=0.0, cost=0.0, adverse=0.0,
                                           entry_price=p.entry_price, open_kind="start",
                                           close_kind="close", trade_id=p.trade_id)
            return seg_acc[p.trade_id]

        # ---------------- 1. execute pending orders at today's open ----------------
        if trading and pending:
            ready = {s: v for s, v in pending.items() if F[t, mk.col(s)]}
            for s in ready:
                pending.pop(s)
            # exits / flips first
            for s, (ts, it) in ready.items():
                p = positions.get(s)
                if p is not None and it.side != p.side:
                    sg = seg(p)
                    gross, cost = close_pos(p, t, px_open[p.j], "signal", 0.0)
                    sg["gross"] += gross; sg["cost"] += cost
                    sg["adverse"] = max(sg["adverse"], (p.mark - px_open[p.j]) * p.side * p.units * U[t, p.j])
                    sg["close_kind"] = "open_exit"; sg["units"] = p.units
                    day_gross += gross; day_cost += cost
                    del positions[s]
            # stop updates / resizes / entries, by priority
            order = sorted(ready.items(), key=lambda kv: -kv[1][1].priority)
            for s, (ts, it) in order:
                if it.side == 0:
                    continue
                j = mk.col(s)
                fill = px_open[j]
                p = positions.get(s)
                if p is not None:  # same side: stop update and/or resize
                    if it.stop is not None:
                        p.stop = float(it.stop)
                    elif it.stop_dist is not None:
                        p.stop = float(C[ts, j] - it.side * it.stop_dist)
                    if it.trim_units is not None and it.trim_units < p.units:
                        delta = it.trim_units - p.units          # < 0: reduce only
                        sg = seg(p)
                        g = (fill - p.mark) * p.side * p.units * U[t, j]
                        cost = fill_cost(j, abs(delta), fill, t)
                        sg["gross"] += g; sg["cost"] += cost
                        sg["adverse"] = max(sg["adverse"], (p.mark - fill) * p.side * p.units * U[t, j])
                        p.realized += g - cost; p.costs += cost
                        day_gross += g; day_cost += cost
                        p.units += delta
                        p.mark = fill
                        sg["start"] = fill; sg["units"] = p.units
                        events.append((date, s, "trim_open_risk", p.units))
                        continue
                    if not it.resize:
                        continue
                    dist = abs(fill - p.stop)
                    if dist <= 0 or (fill - p.stop) * p.side <= 0:
                        continue
                    want = it.units if it.units is not None else \
                        risk.base_equity * min(it.risk_pct or risk.risk_per_trade, risk.max_trade_risk) / (dist * U[ts, j])
                    delta = want - p.units
                    if abs(delta) < risk.resize_threshold * p.units:
                        continue
                    if delta > 0:  # adding risk: check budgets
                        tot, byc = open_risk_usd(ts, px_open)
                        room = min(risk.max_open_risk * risk.base_equity - tot,
                                   risk.cluster_caps.get(clus[j], 1.0) * risk.base_equity - byc.get(clus[j], 0.0))
                        add_r = delta * dist * U[ts, j]
                        mroom = risk.margin_utilisation * risk.base_equity - margin_used(t, px_open)
                        add_m = delta * abs(fill) * U[t, j] / lev[j]
                        scale = min(1.0, max(0.0, room / add_r) if add_r > 0 else 1.0,
                                    max(0.0, mroom / add_m) if add_m > 0 else 1.0)
                        delta *= scale
                        if delta <= 0:
                            continue
                    sg = seg(p)
                    # settle the existing units to the fill, then change size
                    g = (fill - p.mark) * p.side * p.units * U[t, j]
                    cost = fill_cost(j, abs(delta), fill, t)
                    sg["gross"] += g; sg["cost"] += cost
                    sg["adverse"] = max(sg["adverse"], (p.mark - fill) * p.side * p.units * U[t, j])
                    p.realized += g - cost; p.costs += cost
                    day_gross += g; day_cost += cost
                    if delta > 0:
                        p.entry_price = (p.entry_price * p.units + fill * delta) / (p.units + delta)
                    p.units += delta
                    p.max_units = max(p.max_units, p.units)
                    p.mark = fill
                    # the segment's start value is now re-based at the fill
                    sg["start"] = fill; sg["units"] = p.units
                    continue
                # ---- new entry ----
                if risk.require_fresh_signal and not F[ts, j]:
                    events.append((date, s, "skip_stale_signal", 0.0)); continue
                if s == "WTI" and (C[ts, j] < WTI_MIN_ENTRY_PRICE or fill < WTI_MIN_ENTRY_PRICE):
                    events.append((date, s, "skip_wti_low_price", fill)); continue
                if it.stop is not None:
                    stop = float(it.stop)
                elif it.stop_dist is not None and it.stop_dist > 0:
                    stop = float(fill - it.side * it.stop_dist)
                else:
                    events.append((date, s, "skip_no_stop", 0.0)); continue
                dist = (fill - stop) * it.side
                if dist <= 0:
                    events.append((date, s, "skip_gapped_through_stop", fill)); continue
                rp = min(it.risk_pct if it.risk_pct is not None else risk.risk_per_trade, risk.max_trade_risk)
                conv = U[ts, j]  # FX known at signal close
                units = it.units if it.units is not None else risk.base_equity * rp / (dist * conv)
                units = min(units, risk.base_equity * risk.max_trade_risk / (dist * conv))
                want = units
                tot, byc = open_risk_usd(ts, px_open)
                r_new = units * dist * conv
                room = min(risk.max_open_risk * risk.base_equity - tot,
                           risk.cluster_caps.get(clus[j], 1.0) * risk.base_equity - byc.get(clus[j], 0.0))
                if r_new > room:
                    units *= max(0.0, room) / r_new
                mroom = risk.margin_utilisation * risk.base_equity - margin_used(t, px_open)
                m_new = units * abs(fill) * U[t, j] / lev[j]
                if m_new > mroom:
                    units *= max(0.0, mroom) / m_new
                if units < risk.min_fill_fraction * want or units <= 0:
                    events.append((date, s, "skip_budget", units / want if want else 0.0)); continue
                if units < want * 0.999:
                    events.append((date, s, "clipped_budget", units / want))
                cost = fill_cost(j, units, fill, t)
                p = _Pos(s, j, it.side, units, fill, t, stop, stop, units * dist * conv,
                         next_id, it.tag, fill, max_units=units)
                next_id += 1
                p.costs += cost; p.realized -= cost
                positions[s] = p
                sg = seg(p)
                sg["open_kind"] = "entry"; sg["cost"] += cost; sg["start"] = fill
                day_cost += cost

        # ---------------- 2. protective stops on fresh bars ----------------
        if trading:
            for s in list(positions):
                p = positions[s]
                j = p.j
                if not F[t, j]:
                    continue
                hit = (L[t, j] <= p.stop) if p.side > 0 else (H[t, j] >= p.stop)
                if not hit:
                    continue
                gapped = (O[t, j] <= p.stop) if p.side > 0 else (O[t, j] >= p.stop)
                # a position opened today at the open cannot have gapped through its stop
                price = O[t, j] if gapped else p.stop
                sg = seg(p)
                gross, cost = close_pos(p, t, price, "stop_gap" if gapped else "stop", slip[j])
                sg["gross"] += gross; sg["cost"] += cost
                sg["adverse"] = max(sg["adverse"], (p.mark - price) * p.side * p.units * U[t, j])
                sg["close_kind"] = "stop"; sg["units"] = p.units
                day_gross += gross; day_cost += cost
                del positions[s]

        # ---------------- 3. mark to market at the close + financing ----------------
        for s, p in positions.items():
            j = p.j
            sg = seg(p)
            gross = (C[t, j] - p.mark) * p.side * p.units * U[t, j]
            worst = L[t, j] if p.side > 0 else H[t, j]
            sg["adverse"] = max(sg["adverse"], (p.mark - worst) * p.side * p.units * U[t, j])
            # financing accrues per calendar day the position is carried into this close
            # (Fri->Mon = 3 days); an entry filled at today's open pays one day.
            ndays = 1 if p.entry_t == t else cal_days[t]
            # a COSTS entry may give per-direction rates (broker swaps; negative = credit)
            rate = fin_dir[j][0 if p.side > 0 else 1] if fin_dir[j] is not None else fin[j]
            if fin_ts[j] is not None:
                hist = fin_ts[j][0 if p.side > 0 else 1][t]
                if np.isfinite(hist):
                    rate = hist
            fcost = rate / 365.0 * ndays * abs(p.units * C[t, j]) * U[t, j]
            sg["gross"] += gross; sg["cost"] += fcost
            p.realized += gross - fcost; p.costs += fcost
            day_gross += gross; day_cost += fcost
            p.mark = C[t, j]
            if F[t, j]:
                p.bars += 1

        # ---------------- 4. record segments ----------------
        if trading:
            for tid, sg in seg_acc.items():
                j = sg["j"]
                pnl = sg["gross"] - sg["cost"]
                mae = max(sg["adverse"] + sg["cost"], -pnl, 0.0)
                otime = _seg_time(date, "start")
                ctime = {"close": _seg_time(date, "close"), "stop": _seg_time(date, "stop"),
                         "open_exit": _seg_time(date, "open_exit")}[sg["close_kind"]]
                notional = max(abs(sg["units"] * sg["entry_price"]) * U[t, j], 1.0)
                segs.append((otime, ctime, sg["sym"], sg["units"], pnl, mae, sg["entry_price"],
                             notional, sg["trade_id"], sg["side"], sg["gross"], sg["cost"], date))
            tot_r, _ = open_risk_usd(t, C[t])
            daily_rows.append((date, day_gross - day_cost, day_gross, day_cost, len(positions),
                               tot_r, margin_used(t, C[t])))

        # ---------------- 5. strategy decision at the close of t ----------------
        pinfo = {s: PositionInfo(s, p.side, p.units, p.entry_price, mk.dates[p.entry_t], p.stop,
                                 p.initial_stop, p.bars, p.trade_id, p.tag)
                 for s, p in positions.items()}
        intents = strategy.on_bar(View(mk, t, pinfo)) or {}
        if record_intents:
            intents_log.append((date, {k: (v.side, v.stop, v.stop_dist, v.risk_pct, v.units, v.resize)
                                       for k, v in sorted(intents.items())}))
        if t + 1 >= T:
            break
        if t + 1 < t0:   # warm-up: decisions are computed but never traded
            continue
        if risk.enforce_open_risk and positions:
            intents = dict(intents)
            rk, cl_sum = {}, {}
            for s_, p in positions.items():
                it = intents.get(s_)
                if it is not None and it.side != p.side:
                    continue                               # exiting/flipping anyway
                stp = p.stop
                if it is not None and it.stop is not None:
                    stp = float(it.stop)
                elif it is not None and it.stop_dist is not None:
                    stp = float(C[t, p.j] - p.side * it.stop_dist)
                r_ = max(0.0, (C[t, p.j] - stp) * p.side * p.units * U[t, p.j])
                rk[s_] = r_
                cl_sum[clus[p.j]] = cl_sum.get(clus[p.j], 0.0) + r_
            fac = {}
            for s_, r_ in rk.items():
                c_ = clus[positions[s_].j]
                cap = risk.cluster_caps.get(c_, 1.0) * risk.base_equity
                fac[s_] = min(1.0, cap / cl_sum[c_]) if cl_sum[c_] > 0 else 1.0
            tot = sum(rk[s_] * fac[s_] for s_ in rk)
            g_ = min(1.0, risk.max_open_risk * risk.base_equity / tot) if tot > 0 else 1.0
            for s_ in rk:
                f_ = fac[s_] * g_
                if f_ < 1.0 - risk.trim_tolerance:
                    p = positions[s_]
                    it = intents.get(s_)
                    base_it = it if it is not None else Intent(p.side)
                    intents[s_] = Intent(p.side, stop=base_it.stop, stop_dist=base_it.stop_dist,
                                         priority=float("inf"), tag="trim",
                                         trim_units=p.units * f_)
        for s, it in intents.items():
            if s not in mk.symbols:
                raise KeyError(f"unknown symbol {s}")
            p = positions.get(s)
            if p is None and it.side == 0:
                pending.pop(s, None)
                continue
            if p is not None and it.side == p.side and it.stop is None and it.stop_dist is None and not it.resize \
                    and it.trim_units is None:
                continue
            pending[s] = (t, it)

    seg_cols = ["open_time", "close_time", "symbol", "units", "pnl", "mae", "price", "notional",
                "trade_id", "side", "gross", "costs", "date"]
    segments = pd.DataFrame(segs, columns=seg_cols)
    daily = pd.DataFrame(daily_rows, columns=["date", "pnl", "gross", "costs", "n_open",
                                              "open_risk", "margin"]).set_index("date")
    rt = pd.DataFrame(trips)
    # positions still open at the end: report as open round trips (marked at last close)
    for s, p in positions.items():
        rt = pd.concat([rt, pd.DataFrame([dict(
            trade_id=p.trade_id, symbol=p.sym, side=p.side, tag=p.tag, entry_date=mk.dates[p.entry_t],
            exit_date=mk.dates[T - 1], entry_price=p.entry_price, exit_price=C[T - 1, p.j],
            initial_stop=p.initial_stop, units=p.max_units, risk=p.initial_risk_usd, pnl=p.realized,
            costs=p.costs, bars=p.bars, exit_kind="open_at_end",
            notional=abs(p.max_units * p.entry_price) * U[p.entry_t, p.j])])], ignore_index=True)
    ev = pd.DataFrame(events, columns=["date", "symbol", "event", "value"])
    return Results(mk, getattr(strategy, "name", type(strategy).__name__), segments, rt, daily, ev,
                   risk, intents_log)


# --------------------------------------------------------------------------------------
# VELOX export
# --------------------------------------------------------------------------------------
def _iso(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def export_velox(results: Results, path_prefix: str | Path) -> dict[str, Path]:
    """Write <prefix>_mtm.csv, <prefix>_roundtrips.csv, <prefix>_daily.csv and
    <prefix>_leverage.yaml. Returns the written paths."""
    prefix = Path(path_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    seg = results.segments.copy()
    daily = results.daily
    traded_days = set(pd.to_datetime(seg["date"]).dt.normalize()) if len(seg) else set()
    flat = [d for d in daily.index if d not in traded_days]
    cash = pd.DataFrame({"open_time": [_seg_time(d, "start") for d in flat],
                         "close_time": [_seg_time(d, "close") for d in flat],
                         "symbol": "CASH", "units": 1.0, "pnl": 0.0, "mae": 0.0, "price": 1.0,
                         "notional": 1.0, "date": flat})
    mtm = pd.concat([seg[cash.columns], cash], ignore_index=True)
    mtm = mtm.sort_values(["close_time", "open_time", "symbol"], kind="stable")
    mtm["open_time"] = _iso(mtm["open_time"])
    mtm["close_time"] = _iso(mtm["close_time"])
    mtm["pnl"] = mtm["pnl"].round(2)
    mtm["mae"] = mtm["mae"].clip(lower=0).round(2)
    out["mtm"] = prefix.with_name(prefix.name + "_mtm.csv")
    mtm.drop(columns=["date"]).to_csv(out["mtm"], index=False)

    # (a') one row per trading day for the whole book. VELOX v1 treats rows as sequential,
    # so concurrent per-position rows understate floating drawdown; this file sums every
    # position's MAE (all adverse extremes assumed simultaneous = conservative) and
    # expresses the day's margin as an fx-class notional (margin * 50) so VELOX's leverage
    # check is equivalent to the engine's sum(notional/leverage) <= equity rule.
    if len(seg):
        lev_of = {s: LEVERAGE[COSTS[s]["asset_class"]] for s in COSTS}
        seg_m = seg.assign(margin=seg["notional"] / seg["symbol"].map(lev_of))
        g = seg_m.groupby("date").agg(pnl=("pnl", "sum"), mae=("mae", "sum"), margin=("margin", "sum"))
    else:
        g = pd.DataFrame(columns=["pnl", "mae", "margin"])
    g = g.reindex(daily.index).fillna(0.0)
    port = pd.DataFrame({
        "open_time": _iso(pd.Series([_seg_time(d, "start") for d in g.index])),
        "close_time": _iso(pd.Series([_seg_time(d, "close") for d in g.index])),
        "symbol": "PORTFOLIO", "units": 1.0, "pnl": g["pnl"].round(2).to_numpy(),
        "mae": np.maximum(g["mae"].to_numpy(), -g["pnl"].to_numpy()).clip(min=0).round(2),
        "price": 1.0, "notional": np.maximum(g["margin"].to_numpy() * LEVERAGE["fx"], 1.0).round(2)})
    out["portfolio"] = prefix.with_name(prefix.name + "_portfolio.csv")
    port.to_csv(out["portfolio"], index=False)

    rt = results.roundtrips.copy()
    if len(rt):
        rt = rt.sort_values("exit_date", kind="stable")
        rt["open_time"] = _iso(rt["entry_date"].map(lambda d: _seg_time(d, "start")))
        rt["close_time"] = _iso(rt["exit_date"].map(lambda d: _seg_time(d, "close")))
        rt["risk"] = rt["risk"].clip(lower=0.01).round(2)
        rt["pnl"] = rt["pnl"].round(2)
        rt["price"] = rt["entry_price"]
        cols = ["open_time", "close_time", "symbol", "units", "pnl", "risk", "price", "notional",
                "side", "exit_kind", "tag"]
        out["roundtrips"] = prefix.with_name(prefix.name + "_roundtrips.csv")
        rt[cols].to_csv(out["roundtrips"], index=False)

    out["daily"] = prefix.with_name(prefix.name + "_daily.csv")
    d = daily.copy()
    d["equity"] = results.risk.base_equity + d["pnl"].cumsum()
    d.to_csv(out["daily"], index_label="date")

    out["leverage"] = prefix.with_name(prefix.name + "_leverage.yaml")
    lines = ["classes: {fx: 50, metals: 50, indices: 10, oil: 5}", "symbols:",
             "  CASH: {asset_class: fx}", "  PORTFOLIO: {asset_class: fx}"]
    for s in results.market.symbols:
        lines.append(f"  {s}: {{asset_class: {COSTS[s]['asset_class']}}}")
    out["leverage"].write_text("\n".join(lines) + "\n")
    return out


def run_velox(csv: str | Path, leverage_yaml: str | Path | None = None, paths: int = 10000,
              k_min: float = 0.1, k_max: float = 3.0, k_step: float = 0.1,
              intratrade: str = "mae", funded_days: int = 126, start_balance: float = 99953.90,
              json_out: str | Path | None = None, html_out: str | Path | None = None,
              extra: list[str] | None = None) -> tuple[str, dict | None]:
    """Run ``velox simulate`` (samuel-instant-100k, live-account settings) on an export.
    Returns (stdout+stderr, parsed JSON or None). Needs ``uv`` on PATH."""
    import json
    import os
    import shutil
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.setdefault("UV_PROJECT_ENVIRONMENT", str(Path(os.environ.get("LOCALAPPDATA", "")) / "velox-venv"))
    csv = Path(csv).resolve()
    json_out = Path(json_out or csv.with_suffix(".velox.json")).resolve()
    cmd = [shutil.which("uv") or "uv", "run", "velox", "simulate", str(csv),
           "--preset", "samuel-instant-100k", "--fee", "0", "--monthly-fee", "190",
           "--funded-days", str(funded_days), "--start-balance", str(start_balance),
           "--paths", str(paths), "--intratrade", intratrade, "--k-min", str(k_min),
           "--k-max", str(k_max), "--k-step", str(k_step), "--json", str(json_out)]
    if leverage_yaml:
        cmd += ["--leverage", str(Path(leverage_yaml).resolve())]
    if html_out:
        cmd += ["--out", str(Path(html_out).resolve())]
    cmd += list(extra or [])
    p = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        raise RuntimeError(out[-4000:])
    return out, json.loads(json_out.read_text()) if json_out.exists() else None


# --------------------------------------------------------------------------------------
# Lookahead checker for strategy authors
# --------------------------------------------------------------------------------------
def check_no_lookahead(make_strategy: Callable[[], Strategy], market: Market, cut,
                       start=None, risk: RiskConfig | None = None) -> bool:
    """Run the strategy on the full market and on a copy whose data after ``cut`` is
    scrambled. All intents up to and including ``cut`` must be identical. Raises
    AssertionError naming the first differing date."""
    m2 = market.slice()
    k = int(np.searchsorted(m2.dates.values, np.datetime64(pd.Timestamp(cut)), side="right"))
    if k <= 0 or k >= len(m2.dates):
        raise ValueError("cut must fall strictly inside the market's dates")
    # Mirror every post-cut price around the last pre-cut close (log space where prices are
    # positive): every future move changes sign, so any peek changes some decision.
    ref = m2.close[k - 1]
    def mirror(a):
        a = a.copy()
        pos = (a[k:] > 0) & (ref > 0)
        a[k:] = np.where(pos, ref ** 2 / np.where(pos, a[k:], 1.0), 2 * ref - a[k:])
        return a
    o, h, l, c = (mirror(getattr(m2, f)) for f in ("open", "high", "low", "close"))
    m2.open, m2.close = o, c
    m2.high = np.maximum.reduce([h, l, o, c])
    m2.low = np.minimum.reduce([h, l, o, c])
    r1 = run_backtest(make_strategy(), market, start=start, risk=risk, record_intents=True)
    r2 = run_backtest(make_strategy(), m2, start=start, risk=risk, record_intents=True)
    for (d1, i1), (d2, i2) in zip(r1.intents_log, r2.intents_log):
        if d1 > pd.Timestamp(cut):
            break
        assert i1 == i2, f"lookahead: intents differ on {d1.date()}: {i1} vs {i2}"
    return True


# --------------------------------------------------------------------------------------
# Reference strategy: 100-day Donchian breakout, 2-ATR stop, ATR trailing exit
# --------------------------------------------------------------------------------------
def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 20) -> np.ndarray:
    """Wilder-style ATR on (T, N) arrays (causal; uses only rows <= t)."""
    pc = np.vstack([close[:1], close[:-1]])
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    out = pd.DataFrame(tr).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().to_numpy()
    return out


class BreakoutReference(Strategy):
    """Trivial pipeline-proving strategy: enter on a 100-day closing breakout, stop 2 ATR,
    exit on a 50-day opposite breakout or the trailing 3-ATR chandelier stop."""
    name = "breakout100_ref"

    def __init__(self, entry_n=100, exit_n=50, atr_n=20, stop_atr=2.0, trail_atr=3.0, risk_pct=0.0025):
        self.entry_n, self.exit_n, self.atr_n = entry_n, exit_n, atr_n
        self.stop_atr, self.trail_atr, self.risk_pct = stop_atr, trail_atr, risk_pct

    def prepare(self, market: Market) -> None:
        C = pd.DataFrame(market.close)
        self.hi_entry = C.rolling(self.entry_n).max().shift(1).to_numpy()
        self.lo_entry = C.rolling(self.entry_n).min().shift(1).to_numpy()
        self.hi_exit = C.rolling(self.exit_n).max().shift(1).to_numpy()
        self.lo_exit = C.rolling(self.exit_n).min().shift(1).to_numpy()
        self.atr = atr(market.high, market.low, market.close, self.atr_n)

    def on_bar(self, v: View) -> dict[str, Intent]:
        t = v.t
        c = v.close[t]
        out = {}
        for j, s in enumerate(v.symbols):
            a = self.atr[t, j]
            if not np.isfinite(a) or not v.fresh[t, j]:
                continue
            p = v.positions.get(s)
            if p is None:
                if c[j] > self.hi_entry[t, j]:
                    out[s] = Intent(+1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct)
                elif c[j] < self.lo_entry[t, j]:
                    out[s] = Intent(-1, stop_dist=self.stop_atr * a, risk_pct=self.risk_pct)
            else:
                if (p.side > 0 and c[j] < self.lo_exit[t, j]) or (p.side < 0 and c[j] > self.hi_exit[t, j]):
                    out[s] = Intent(0)
                else:
                    trail = c[j] - p.side * self.trail_atr * a
                    if (trail - p.stop) * p.side > 0:
                        out[s] = Intent(p.side, stop=trail)
        return out


if __name__ == "__main__":
    import sys
    import time
    from metrics import summarize, format_summary  # noqa: E402

    t0 = time.time()
    mkt = load_market()
    t1 = time.time()
    res = run_backtest(BreakoutReference(), mkt, start="2008-01-01", end="2019-12-31")
    t2 = time.time()
    outdir = Path(__file__).resolve().parent / "out"
    paths = export_velox(res, outdir / "ref_breakout100_2008_2019")
    print(f"load {t1 - t0:.1f}s  backtest {t2 - t1:.1f}s")
    print("\n".join(mkt.clean_log))
    print(format_summary(summarize(res)))
    print({k: str(v) for k, v in paths.items()})
