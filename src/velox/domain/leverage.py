"""Leverage (margin) caps: the largest size the broker lets each trade open.

Leverage of L:1 on an asset class means a position worth N (in account currency)
ties up N / L of margin, and a new position can only open while the margin of
everything already open, plus its own, fits in the account.

VELOX scales every trade by the size multiplier k, so at k the margin in use at any
moment is k times what the historical log had in use. Trade i can therefore open at
full size only while

    k * peak_margin_i <= margin_base

where ``peak_margin_i`` is the most margin the log had in use at any moment while
trade i was open (its own included). Above that the trade is cut to the size that
fits, as the broker would reject a larger order. This is conservative: the other
open trades are counted at full size even when they would themselves be cut.

``margin_base`` is the balance the run starts from. The running equity of each
simulated path is not tracked, which overstates the room after a drawdown by at most
that drawdown (5% on an account with a 5% maximum loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from velox.domain.trades import TradeLog

AssetClass = Literal["fx", "metals", "indices", "oil", "commodities", "crypto", "stocks"]
ASSET_CLASSES: tuple[str, ...] = AssetClass.__args__  # type: ignore[attr-defined]

# ISO codes that appear in FX symbols at retail brokers
CURRENCIES = frozenset([
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD", "SEK", "NOK", "DKK", "PLN",
    "HUF", "CZK", "TRY", "ZAR", "MXN", "SGD", "HKD", "CNH", "CNY", "ILS", "THB", "RUB",
    "INR", "KRW", "BRL", "CLP", "COP", "RON", "BGN", "ISK"
])
_METALS = ("XAU", "XAG", "XPT", "XPD")
_CRYPTO = frozenset([
    "BTC", "ETH", "XRP", "LTC", "SOL", "ADA", "DOGE", "BCH", "DOT", "LINK", "BNB", "AVAX",
    "XLM", "TRX", "MATIC", "POL", "UNI", "ATOM", "ETC", "XMR", "SHIB", "TON", "NEAR", "APT",
    "ARB", "OP", "SUI", "PEPE"
])
_STABLE = {"USDT": "USD", "USDC": "USD"}
# instrument names with no currency in them: (asset class, quote currency)
_NAMED: dict[str, tuple[str, str]] = {
    **{s: ("oil", "USD") for s in ("XTIUSD", "XBRUSD", "XTI", "XBR", "WTI", "BRENT", "USOIL",
                                   "UKOIL", "CL", "OIL", "SPOTCRUDE", "SPOTBRENT", "CRUDE")},
    **{s: ("commodities", "USD") for s in ("XNGUSD", "NATGAS", "NGAS", "XNG", "COPPER",
                                           "XCUUSD")},
    **{s: ("metals", "USD") for s in ("GOLD", "SILVER")},
    **{s: ("indices", "USD") for s in ("US30", "DJ30", "WS30", "US500", "SPX500", "SP500",
                                       "US100", "NAS100", "USTEC", "NDX100", "US2000",
                                       "RUSSELL2000", "CHINA50", "CN50", "USDINDEX", "DXY")},
    **{s: ("indices", "GBP") for s in ("UK100", "FTSE100")},
    **{s: ("indices", "EUR") for s in ("GER40", "DE40", "GER30", "DE30", "DAX40", "FRA40",
                                       "F40", "CAC40", "EU50", "EUSTX50", "STOXX50", "ESP35",
                                       "SPA35", "NETH25")},
    **{s: ("indices", "JPY") for s in ("JP225", "JPN225", "NIKKEI225")},
    **{s: ("indices", "AUD") for s in ("AUS200",)},
    **{s: ("indices", "HKD") for s in ("HK50", "HSI50")},
    **{s: ("indices", "CHF") for s in ("SWI20",)},
}
FX_LOT = 100_000.0  # base units in one standard FX lot


def normalize_symbol(symbol: str) -> str:
    """Broker symbols carry decorations: ``EURUSD.r``, ``EUR/USD``, ``US500.cash``,
    ``XAUUSD_ecn``. Keep the part a person would recognise, upper case."""
    s = str(symbol).strip().upper()
    for sep in (".", "_", " ", "-"):
        s = s.split(sep, 1)[0] if sep in s[1:] else s
    return s.replace("/", "")


@dataclass(frozen=True)
class Instrument:
    asset_class: str | None
    base: str | None    # base currency/asset (FX pairs, metals, crypto)
    quote: str | None   # currency the price is quoted in


def classify(symbol: str) -> Instrument:
    """Best-effort asset class and quote currency from the symbol alone."""
    s = normalize_symbol(symbol)
    if s in _NAMED:
        cls, quote = _NAMED[s]
        return Instrument(cls, None, quote)
    for metal in _METALS:
        if s.startswith(metal) and s[len(metal):] in CURRENCIES:
            return Instrument("metals", metal, s[len(metal):])
    if len(s) == 6 and s[:3] in CURRENCIES and s[3:] in CURRENCIES:
        return Instrument("fx", s[:3], s[3:])
    for coin in _CRYPTO:
        rest = s[len(coin):]
        if s.startswith(coin) and (rest in CURRENCIES or rest in _STABLE):
            return Instrument("crypto", coin, _STABLE.get(rest, rest))
    return Instrument(None, None, None)


class SymbolSpec(BaseModel):
    """Per-symbol override for anything the symbol name does not say."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_class: AssetClass | None = None
    quote: str | None = None                     # currency the price is quoted in
    lot_size: float | None = Field(default=None, gt=0)   # base units per lot
    leverage: float | None = Field(default=None, gt=0)   # L for L:1, beats the class

    @field_validator("quote")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.upper() if v else v


class LeverageLimits(BaseModel):
    """Maximum leverage per asset class (``fx: 50`` means 50:1), with per-symbol
    overrides and the exchange rates needed to value positions quoted in a currency
    other than the account's."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    classes: dict[AssetClass, float]
    symbols: dict[str, SymbolSpec] = Field(default_factory=dict)
    # value of one unit of each currency in the account currency, e.g. {EUR: 1.08}
    fx_rates: dict[str, float] = Field(default_factory=dict)
    account_currency: str = "USD"

    @field_validator("classes")
    @classmethod
    def _positive(cls, v: dict) -> dict:
        bad = {k: x for k, x in v.items() if not x > 0}
        if bad:
            raise ValueError(f"leverage must be above 0; got {bad}")
        if not v:
            raise ValueError("give the leverage of at least one asset class")
        return v

    @field_validator("symbols")
    @classmethod
    def _norm_symbols(cls, v: dict) -> dict:
        return {normalize_symbol(k): s for k, s in v.items()}

    @field_validator("fx_rates")
    @classmethod
    def _rates(cls, v: dict) -> dict:
        bad = {k: x for k, x in v.items() if not x > 0}
        if bad:
            raise ValueError(f"exchange rates must be above 0; got {bad}")
        return {k.upper(): float(x) for k, x in v.items()}

    @field_validator("account_currency")
    @classmethod
    def _ccy(cls, v: str) -> str:
        return v.upper()

    @classmethod
    def parse_inline(cls, text: str) -> LeverageLimits:
        """``fx=50,metals=50,indices=10,oil=5,crypto=2`` (``50:1`` also accepted)."""
        classes: dict[str, float] = {}
        for part in filter(None, (p.strip() for p in text.split(","))):
            name, sep, value = part.partition("=")
            if not sep:
                raise ValueError(f"'{part}' is not class=leverage (e.g. fx=50)")
            name = name.strip().lower()
            if name not in ASSET_CLASSES:
                raise ValueError(f"unknown asset class '{name}'; use "
                                 f"{', '.join(ASSET_CLASSES)}")
            value = value.strip().removesuffix(":1")
            try:
                classes[name] = float(value)
            except ValueError as e:
                raise ValueError(f"'{part}': leverage must be a number") from e
        return cls(classes=classes)

    def rate(self, ccy: str) -> float | None:
        return 1.0 if ccy == self.account_currency else self.fx_rates.get(ccy)


@dataclass(frozen=True)
class LeverageCaps:
    unit_caps: np.ndarray   # per trade, in log order: most units the margin allows
    k_cap: np.ndarray       # per trade: the multiplier at which it starts to be cut
    k_max: float            # largest multiplier at which no trade is cut
    margin_base: float
    notional: np.ndarray    # per trade, account currency, at the historical size
    leverage: np.ndarray    # per trade


def notional_and_leverage(log: TradeLog, limits: LeverageLimits
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Per-trade position value (account currency) and leverage.

    Raises ``ValueError`` listing every symbol that cannot be valued or has no
    leverage, so one run tells the user everything to fix."""
    n = len(log)
    notional = np.full(n, np.nan)
    leverage = np.full(n, np.nan)
    problems: list[str] = []
    acct = limits.account_currency
    for sym in sorted(set(map(str, log.symbol))):
        rows = log.symbol == sym
        key = normalize_symbol(sym)
        if not key:
            problems.append("some trades have no symbol; leverage caps need one per trade")
            continue
        auto = classify(key)
        over = limits.symbols.get(key, SymbolSpec())
        cls = over.asset_class or auto.asset_class
        if cls is None:
            problems.append(f"{sym}: unknown instrument; add it under symbols with its "
                            f"asset_class ({', '.join(ASSET_CLASSES)}) and quote currency")
            continue
        lev = over.leverage or limits.classes.get(cls)
        if lev is None:
            problems.append(f"{sym}: no leverage given for asset class '{cls}'")
            continue
        leverage[rows] = lev

        given = log.notional[rows]
        need = np.isnan(given)
        value = given.copy()
        if need.any():
            units = log.units[rows][need]
            if log.units_in_lots:
                lot = over.lot_size or (FX_LOT if cls == "fx" else None)
                if lot is None:
                    problems.append(f"{sym}: quantities are in lots and the lot size of a "
                                    f"{cls} symbol varies by broker; set its lot_size, or "
                                    "export volumes in units")
                    continue
                units = units * lot
            if cls == "fx" and auto.base == acct:
                value[need] = units          # USDJPY on a USD account: units are dollars
            else:
                quote = over.quote or auto.quote
                price = log.price[rows][need]
                if quote is None:
                    problems.append(f"{sym}: unknown quote currency; set its quote under "
                                    "symbols")
                    continue
                if np.isnan(price).any():
                    problems.append(f"{sym}: no entry price (or notional) to value the "
                                    "position")
                    continue
                rate = limits.rate(quote)
                if rate is None:
                    problems.append(f"{sym}: priced in {quote}; add fx_rates {quote}: "
                                    f"<{acct} per 1 {quote}>")
                    continue
                value[need] = units * price * rate
        notional[rows] = value
    if problems:
        raise ValueError("leverage caps: " + "; ".join(dict.fromkeys(problems)))
    return notional, leverage


def peak_concurrent(open_ns: np.ndarray, close_ns: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """For each trade, the most ``amount`` summed over trades open at the same
    moment, at any moment while it was open (its own included).

    At one timestamp, positions that close are freed before new ones open, so a
    trade closed at 10:00 and another opened at 10:00 never overlap. A trade that
    opens and closes at the same instant still counts its own amount."""
    n = len(amount)
    if n == 0:
        return np.zeros(0)
    times = np.concatenate([open_ns, close_ns])
    delta = np.concatenate([amount, -amount])
    instant = close_ns == open_ns
    # 0 = close (freed first), 1 = open, 2 = close of a zero-length trade (after its open)
    kind = np.concatenate([np.ones(n), np.where(instant, 2.0, 0.0)])
    order = np.lexsort((kind, times))
    level = np.cumsum(delta[order])
    pos = np.empty(2 * n, dtype=np.int64)
    pos[order] = np.arange(2 * n)
    s, e = pos[:n], pos[n:]            # level[s] is just after the open; e > s
    bounds = np.column_stack([s, e]).ravel()
    return np.maximum.reduceat(level, bounds)[::2]


def leverage_caps(log: TradeLog, limits: LeverageLimits, margin_base: float) -> LeverageCaps:
    if not margin_base > 0:
        raise ValueError("leverage caps need a positive starting balance")
    notional, leverage = notional_and_leverage(log, limits)
    margin = notional / leverage
    peak = peak_concurrent(log.open_time.asi8, log.close_time.asi8, margin)
    k_cap = margin_base / np.maximum(peak, margin)   # float dust: never below its own
    return LeverageCaps(unit_caps=log.units * k_cap, k_cap=k_cap, k_max=float(k_cap.min()),
                        margin_base=float(margin_base), notional=notional, leverage=leverage)
