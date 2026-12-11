# Pre-registration: index mean reversion, cost filter and trend + reversion combination

Written and committed **before any of these tests were run** (the git commit time is the
proof). Nothing below may be changed after the first result is seen; a change means a new,
separately logged strategy.

## Why this leg

The trend strategies (four designs tested so far) are safe but earn too little to cover
the $190/month fee. Short-term mean reversion in equity indices is the best-documented
daily-bar effect that is close to *uncorrelated* with trend following: it buys short,
sharp dips inside an uptrend and is out of the market most of the time. Adding an
uncorrelated leg raises return per unit of risk without raising breach risk much.

## Rules (fixed; published defaults, nothing fitted to our data)

Source of the defaults: L. Connors & C. Alvarez, *Short Term Trading Strategies That Work*
(2008): RSI(2) below 10, 200-day trend filter, exit on a close above the 5-day average.

- **Universe:** SPX500, NAS100, GER40, JPN225. Long only.
- **Signal** (at the close of day t, on a fresh bar only): close > SMA(200) **and**
  RSI(2) < 10 (Wilder smoothing).
- **Entry:** next day's open (the engine's rule: no same-close fills).
- **Exit:** a close above SMA(5) exits at the next open; or after 10 trading days held;
  or a catastrophe stop 3 x ATR(20) from the fill.
- **Size:** 0.25% of $100k at risk to the stop per position. The four indices are one
  risk bucket capped at 0.5% open risk (at most two positions' worth), inside the 1.5%
  account cap.
- **Costs:** the broker's cost sheet (London median round-trip cost; long/short swaps per
  night) applied to the Yahoo history.

## Cost filter (applied to every leg, in-sample only)

For each instrument in a leg: yearly cost = round trips per year x round-trip cost (% of
notional) + nights held per year x nightly swap (% of notional), measured on the 2008-2019
run. **An instrument whose yearly cost exceeds 2% of its average notional is dropped from
that leg.** The filter is applied once; the filtered leg is what goes forward.

## In-sample pass bar for the reversion leg (2008-2019, broker costs)

All must hold, or the leg is dropped and logged as a failed strategy:

1. Net P&L > 0 and Sharpe >= 0.30.
2. At least 100 round trips.
3. Correlation of its daily P&L with the tsmom leg's daily P&L below 0.30.
4. Reported (not a pass condition): P&L with every order filled one day late.

## Combination (decided now, applied mechanically)

- Legs: **tsmom** (the frozen 42/126/252 design) + **mean reversion**, if it passes.
- Weights by risk, never by past profit: each leg's sleeve gets a share of every risk limit
  proportional to 1 / (its in-sample daily P&L volatility), normalised so the shares add to
  1. The combined book can never take more risk than one strategy at the account caps
  (1.5% total open risk).
- **One holdout look:** the combined book is run once on 2020-2026 (Yahoo, broker costs)
  and once on the cTrader feed (2024-03 to 2026-12). No changes after that look.
- **Sizing and go/no-go:** VELOX on the cTrader-feed result, Samuel & Co Instant 100K,
  balance $99,953.90, $190/month, 252 days. Go only if, at some size, breach-before-payout
  risk is under 5% **and** expected value after fees is above about +$2.3k a year **and**
  it stays positive with a 50% edge haircut.

## Multiple-testing log

Strategies tried on this account so far: breakout, tsmom, trend_regime, blend (4), plus a
Carver-style system (`strat_carver.py`, not part of the agreed plan). This adds **one**:
index mean reversion (RSI-2). Any later variant counts as another.
