# Index mean reversion: pre-registered test result (2026-12-11)

Rules and pass bar: [preregistration_meanrev.md](../preregistration_meanrev.md), committed
before the test ran (commit 17cead2). Raw numbers: `in_sample.json`. Rerun:
`python momentum/run_meanrev.py is`.

## Verdict: FAILED, dropped. No holdout look was taken.

| Pass condition (2008-2019, broker costs) | Result | Pass? |
|---|---|---|
| Net P&L > 0 | −$425 | no |
| Sharpe ≥ 0.30 | −0.04 | no |
| At least 100 round trips | 331 | yes |
| Daily P&L correlation with tsmom < 0.30 | 0.15 | yes |
| (reported only) orders filled one day late | +$78 | — |

The idea works as advertised, but the edge is too small to pay for trading it:

- 62% of trades win. 282 trades exited on the signal made +$12,495.
- The 49 trades that hit the 3×ATR catastrophe stop lost $12,920, 10 of them through gaps.
- Before costs the leg made **+$2,888 over 12 years**, about $240 a year. Spread and swap
  cost **$3,313**, so it nets −$425.
- It does what a second leg should: correlation with trend is only 0.15. There's just not
  enough return in it.

The pre-registered cost filter kept all four indices (yearly cost 0.5–1.4% of notional,
under the 2% limit), so costs per trade are fine. The problem is the number of trades
times a thin edge.

## What the cost filter found for the trend leg (tsmom)

With the broker's costs, four instruments cost more than 2% of notional a year to hold in
tsmom and are dropped from that leg: **WTI (5.0%), gold (3.1%), silver (3.0%), NAS100
(2.6%)**. Swaps on long holds (avg 2–5 months) are the cause.

On 2008-2019 with those costs and that filter, tsmom made **−$3,526** (Sharpe −0.18), with
two days where an intraday dip crossed a 5% trailing drawdown.

Caveat: this applies **today's** swap rates to 2008-2019, when interest rates (and so
swaps) were near zero. It overstates history's costs. It is, though, the cost the live
account pays from now on, which is what matters for the decision.

## Multiple-testing log

Strategies tried on this account: breakout, tsmom, trend_regime, blend, Carver-style
(outside the plan), **index mean reversion (failed)**: 6. Any variant of mean
reversion (e.g. filling at the close instead of the next open, or no stop) is a new, 7th
strategy and must be pre-registered the same way.

## What's left in the agreed plan

FX carry. Testing it needs historical short-term interest rates for USD, EUR, GBP, JPY, AUD
and CAD (the broker sheet only has today's swaps). That data isn't in the repo.
