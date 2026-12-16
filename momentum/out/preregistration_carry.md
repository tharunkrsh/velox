# Pre-registration: FX carry, historical swaps, trend + carry combination

Written and committed **before any carry test was run**. Same discipline as
[preregistration_meanrev.md](preregistration_meanrev.md): no changes after the first
result; a change is a new, separately logged strategy.

## Why this leg

On this account, holding positions costs money (swaps), and the trend strategies pay it.
Carry does the opposite: it holds the currency with the higher interest rate and is
**paid** the swap. It is a long-documented FX return source (e.g. Koijen, Moskowitz,
Pedersen & Vrugt, *Carry*, 2018) and is only loosely related to trend.

## Data

3-month interbank rates (OECD, via FRED) for USD, EUR, GBP, JPY, AUD and CAD, monthly:
`IR3TIB01{US,EZ,GB,JP,AU,CA}M156N`, stored in `data/rates/` (not in git).
**Publication lag:** a month's value is used only from the first day of the month after
next (e.g. the March figure from 1 May). Values are carried forward between updates.
The EUR and GBP series end in January 2026; their last value is carried forward after that.

## Rules (fixed; nothing fitted to our data)

- **Universe:** EURUSD, GBPUSD, AUDUSD, USDCAD, USDJPY, EURJPY, GBPJPY, AUDJPY.
- **Signal:** rate differential d = rate(base) − rate(quote), in percentage points.
- **Weekly** (Friday close, fresh bar): enter **long** if d ≥ +1.0, **short** if d ≤ −1.0.
  Hold while the sign agrees and |d| ≥ 0.5; exit at the next open otherwise (the 0.5
  band stops churn around the threshold).
- **Size and stop:** as the frozen tsmom design: 0.25% of $100k at risk to a 5 x ATR(20)
  catastrophe stop, the stop re-set and the position re-sized weekly (20% dead-band).
- **Risk caps:** USD pairs 0.5%, JPY crosses 0.5%, whole account 1.5% open risk.

## Swaps from history (applies to every FX position in this test, both legs)

Today's broker swap = today's rate differential + the broker's markup. So:
- markup(long) = today's long charge − (rate(quote) − rate(base)), using the latest rates;
  the same for short. Each markup is floored at 0.
- On each past day: charge(long) = rate(quote) − rate(base) + markup(long), and the mirror
  for short. A negative charge is a credit.

Non-FX instruments keep today's swaps (no history available). Spreads and commissions are
the broker sheet's London median.

## In-sample pass bar (2008-2019)

All must hold, or carry is dropped and logged as failed:

1. Net P&L > 0 and Sharpe >= 0.30.
2. At least 30 round trips (carry trades are long holds by design).
3. Correlation of its daily P&L with the tsmom leg's below 0.30.
4. Reported (not a pass condition): one-day-late fills, and the P&L with today's swaps.

The tsmom leg uses the frozen design on the universe the earlier cost filter kept, with the
same historical FX swaps.

## Combination, holdout and go/no-go

Unchanged from the mean-reversion pre-registration: risk-parity weights from in-sample
daily volatility; one holdout look (2020-2026 Yahoo, and the cTrader feed 2024-03 to
2026-12); VELOX on the cTrader result for the Samuel & Co Instant 100K at $99,953.90,
$190/month, 252 days. Go only if some size has breach-before-payout risk under 5%,
expected value above about +$2.3k a year, and stays positive with a 50% edge haircut.

## Multiple-testing log

Tried so far: breakout, tsmom, trend_regime, blend, Carver-style, index mean reversion
(failed). This is the **7th**: FX carry.
