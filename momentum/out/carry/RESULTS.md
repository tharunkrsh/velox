# FX carry: pre-registered test result (2026-12-16)

Rules and pass bar: [preregistration_carry.md](../preregistration_carry.md), committed
before the test ran (commit e8705d6). Raw numbers: `in_sample.json`. Rerun:
`python momentum/run_carry.py is`.

## Verdict: FAILED, dropped. No holdout look was taken.

| Pass condition (2008-2019, broker costs, swaps from rate history) | Result | Pass? |
|---|---|---|
| Net P&L > 0 | −$5,636 | no |
| Sharpe ≥ 0.30 | −0.39 | no |
| At least 30 round trips | 35 | yes |
| Daily P&L correlation with tsmom < 0.30 | −0.04 | yes |
| (reported) one-day-late fills | −$5,284 | — |
| (reported) with today's swaps instead of history | −$7,046 | — |

- **Every pair lost money.** Worst: EURJPY −$1,225, AUDJPY −$1,083, GBPJPY −$1,055,
  EURUSD −$1,033.
- **2008 alone cost $3,778.** That's the classic carry crash: high-yield currencies fell
  hard against the yen when markets panicked. Only 2009, 2012 and 2016 were positive.
- **The swaps did help**, but not enough. The leg was net *paid* about $100 a year in
  swaps and spreads together, but price moves against the carry positions were far larger.
- **The broker keeps a large markup.** Today's swaps imply a markup of up to about 2.8% a
  year on AUDJPY longs, so most of the interest differential never reaches the account.
- It is genuinely unrelated to trend (correlation −0.04). It just doesn't make money here.

## The trend leg with historical swaps

With FX swaps from the rate history (no longer today's high rates), tsmom on its filtered
universe still made **−$3,798** over 2008-2019 (Sharpe −0.20), with one-day-late fills at
−$11. Non-FX positions still pay today's swaps, so equities are slightly over-charged,
but FX was most of the book.

## Engine change made for this test

`engine.py` accepts an optional swap history per instrument
(`COSTS[sym]["financing_ts"]`); without one, behaviour is unchanged. Covered by
`test_financing_history_overrides_fixed_rate_by_date` in `test_engine.py`.

## Multiple-testing log

Tried on this account: breakout, tsmom, trend_regime, blend, Carver-style, index mean
reversion (failed), **FX carry (failed)**: 7.

## Where the plan stands

All three legs of the agreed plan (trend, index mean reversion, FX carry) have now been
tested against the broker's real costs, and none clears its in-sample bar. With these
costs there's no combination to build, so the go/no-go is **no-go** for trading this
account for income with these strategies.
