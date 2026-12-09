# Frozen momentum candidates on the Samuel & Co cTrader feed

Data: cTrader D1 bars, snapshot 2026-12-08 (`momentum/data/ctrader/2026-12-08`).
Costs: Rohan's *Instruments Summary.xlsx* — round-trip spread + commission + slippage
per unit, charged half per fill, plus today's broker swaps as per-direction financing.
Window: 2024-03-15 → 2026-12-07 (2.7 years). Nothing was retuned: these are the
parameters frozen on 2008-2019 Yahoo data. Rerun: `python momentum/run_ctrader.py`.

Caveats:
* tsmom needs 12 months of history before its first signal, so it trades only from
  2024-12 (2 years, 44 round trips). trend_regime starts 2024-10.
* This window overlaps the Yahoo 2020-2026 holdout, so it is not a new independent test;
  it checks the same period on the broker's own prices and costs.
* Swaps are today's values applied to the whole window.

## Backtest ($100k, 0.25% risk per trade)

| candidate | cost case | P&L | Sharpe | max DD | 5% trailing breaches | % positive months | worst month |
|---|---|---|---|---|---|---|---|
| **breakout** (primary) | London median | +924 | 0.11 | 5.4% | 1 | 50% | −1.39% |
| breakout | London p95 | +789 | 0.09 | 5.5% | 1 | 50% | −1.39% |
| breakout | FX at the daily open (rollover) | −506 | −0.06 | 5.9% | 1 | 50% | −1.47% |
| breakout | London median, no swap credits | +326 | 0.04 | 5.6% | 1 | 50% | −1.44% |
| tsmom | London median | +2,619 | 0.65 | 2.2% | 0 | 47% | −0.87% |
| trend_regime | London median | −150 | −0.02 | 3.8% | 0 | 38% | −1.50% |
| blend | London median | +1,131 | 0.22 | 3.7% | 0 | 50% | −1.05% |

Same window on Yahoo data, for comparison (breakout): +2,464 with the old cost model,
+1,725 with the cTrader costs. So of the drop from +2,464 to +924, about $740 is the
real costs and swaps and about $800 is the difference between Yahoo and broker prices.

Breakout by year: 2024 +464, 2025 +2,348, 2026 −1,888. By cluster: metals +3,211,
JPY crosses +543, equities +340, USD FX −527, oil −2,643.

## VELOX (start 99,953.90, 252 trading days, intraday dips counted, $190/month fee)

| | breakout | tsmom |
|---|---|---|
| at 0.25%/trade: P(first payout) | 31.5% | 7.6% |
| at 0.25%/trade: P(breach before payout) | 12.5% | 0.0% |
| largest size with breach-before-payout ≤ 5% | x0.8 (0.20%/trade) | x2.0 (0.50%/trade) |
| expected value at that size (after split and fees) | ≈ −$2,100 | ≈ −$1,700 |

VELOX's "best EV" sizes (x2.9 for breakout) come with a 97% chance of losing the account:
they are lottery tickets, not a plan.

## Read

1. The breakout's edge on broker prices and costs is close to zero (+$340 a year against
   $2,280 a year of fees). It was weak on Yahoo data; it is weaker here.
2. **Execution time matters a lot:** filling FX at the daily open (the rollover hour)
   turns breakout from +924 to −506. The cBot must trade in London hours.
3. Swaps are a real cost for multi-week holds: long gold, long indices and WTI cost
   7.5–13% a year.
4. tsmom looks best on both feeds (smooth, no breaches), but it was not the pre-registered
   pick, it has only 2 years and 44 trades here, and this window overlaps the earlier
   holdout. Treat it as the lead idea to test forward, not as proven.
