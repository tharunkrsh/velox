# Momentum research for the Samuel & Co Instant Funded 100K: report for the trading team

Date: 2026-12-08. Code: `momentum/`. Exact port spec: `momentum/out/rules_for_cbot.md`.
Everything below can be reproduced with the commands in section 11.

## 0. Bottom line

* **The edge is weak and fragile.** The primary system (a 60/30-day Donchian breakout) made
  **+$4,628** over the 2020-2026 holdout at 0.25% risk per trade. That is a Sharpe of 0.23
  on a 2.8%-vol book. Most of it came in 2020 (+$6.1k) and 2025 (+$3.3k); 2021-2024 and 2026
  were flat to negative.
* **The result depends on fill timing.** If every order fills one day later, the holdout
  P&L falls to +$732 (Sharpe 0.04), and the in-sample P&L turns into a loss (-$892, Sharpe
  -0.03). Statistically the edge is indistinguishable from zero.
* **It is safe enough to run small, but it does not pay for itself.** VELOX gives
  P(breach before the first payout) of:
  - 1.9% over 6 months, 11.1% over 12 months and 26.5% over 24 months at 0.25% per trade;
  - 1.6% over 12 months at **0.175% per trade (k = 0.7)**.

  Expected value after the $190/month fee is negative at every safe size: about -$2.2k
  over 12 months at k = 0.7.
* **Go / no-go: NO-GO as an income strategy.** If the team wants the account running,
  trade it at **k = 0.7 (0.175% per trade)** as a live forward test of the cBot. Treat the
  fee as the cost of that test, and re-decide after 6 months of cTrader fills (section 10).

## 1. Fixes made in this round (after adversarial review)

All of these are in `engine.py` and `metrics.py`, with new tests in `test_engine.py`
(19 tests pass). No strategy parameter was changed. The pre-registered selection rule was
re-applied on in-sample data only.

| issue | fix |
|---|---|
| Wick clipping removed genuine BoJ/MoF intervention lows (USDJPY 2024-04-29, 2026-04-30, 2026-07-30 and the JPY crosses). | Raw High/Low are kept for every symbol. An FX wick more than 6 median ranges beyond the body is clipped only if no other FX pair sharing a currency shows a same-day wick above 3 median ranges, or if it exceeds 25 median ranges. The largest genuine in-sample wicks are about 10x: Brexit 2016-06-24 and 2015-08-24. All the intervention wicks are now kept. Only EURUSD/GBPUSD 2012-01-27 (49x and 109x) is clipped. |
| WTI negative-price expiry print booked fake short P&L. | Bars with any non-positive price are dropped for every symbol, including WTI (2020-04-20 and 04-21). A rolled CFD never printed -37. Positions are valued from the last valid close. |
| Yahoo holiday bad ticks (AUDJPY 2021-01-01) caused a fake gap stop. | FX bars on 1 Jan and 25 Dec are dropped. An FX open more than 3 median ranges from the prior close, on a day whose close is back inside the prior range, is replaced by the prior close. High/Low stay raw, so stops and MAE remain conservative. Every change is logged in `Market.clean_log`. |
| "Max open risk 1.5%" was checked only at entry. The book reached $3.5k of risk to stops. | `RiskConfig.enforce_open_risk` (on by default): at every close the cluster caps and the 1.5% total are recomputed on the open book, and positions are trimmed proportionally at the next open. Trims under 5% are skipped. Holdout days with risk above 1.5% at the close fell from 12.7% to 7.3% (these are days that get trimmed at the next open, or overshoots within the 5% tolerance). Days above 2% fell from 1.5% to 0.2%, and the maximum fell from $3,528 to $2,892. |
| The 126-day horizon hid the account-loss risk. | VELOX was run at 126, 252 and 504 days, with stationary and regime resamplers, on the summed-MAE portfolio file. The historical start-date sweep now runs every day (step = 1) from the live balance of 99,953.90 with a 100,000 peak, at 126, 252 and 504 days. |
| The sizing decision cited the per-position MTM file. | Sizing now uses the one-row-per-day portfolio file. It sums every position's MAE, which is conservative for concurrent dips. MTM is shown only as a cross-check. |
| Holdout contamination by design choices. | This cannot be undone and is stated in section 9. As a partial check, the cluster map was re-derived on 2008-2019 weekly returns only (`out/is_correlations.md`). It holds: SPX-NAS 0.92, SPX-GER 0.82, XAU-XAG 0.80, EURJPY-GBPJPY 0.78, AUDUSD-USDCAD -0.75, AUDJPY-SPX 0.64. |
| No timing-fragility evidence in the tables. | A one-day-delay row for every candidate, in-sample and holdout (`robustness.py`, `out/delay_sensitivity.json`). |

Effect on the primary's holdout P&L: the old figure was +$4,946. The data fixes alone give
+$5,933. Adding daily open-risk enforcement gives +$4,628. In-sample, enforcement improved
the primary (Sharpe 0.18 to 0.24, maxDD 9.2% to 7.1%). It was adopted as a risk rule before
any of these numbers were seen.

## 2. The strategies tested (all daily bars, all 15 symbols, identical rules per symbol)

The design rules come from the research findings:
* No fast daily signal, because daily autocorrelation is noise.
* Every position is sized by ATR, because volatility is forecastable.
* The four equity indices count as one risk bucket.
* Every cluster has a risk cap, because the effective number of independent bets is only
  about 5 to 9.

| candidate | rules |
|---|---|
| **breakout (PRIMARY)** | Enter on a close beyond the prior 60-day closing high or low. Initial stop 2.5 x ATR(20). Exit on a close beyond the 30-day opposite channel, or at a 3 x ATR chandelier stop (ratchet only). |
| tsmom | Mean of clipped, vol-normalised returns over 42, 126 and 252 days. Rebalanced on Fridays; enter when the signal magnitude is at least 0.25 and hold while the sign persists. 5 x ATR catastrophe stop, reset weekly, with re-sizing (20% dead-band). |
| trend_regime | EMA 50/200 trend with a rising slow EMA. Enter on a pullback to the fast EMA; no new entries while the ATR percentile is above 0.75. 3 x ATR stop, 3 x ATR chandelier, exit when the EMAs cross. |
| blend | The three above as 1/3-risk sleeves, each with every limit scaled by 1/3. |

Common risk settings at base size (k = 1):
* 0.25% of $100k at the initial stop per trade.
* Total open risk capped at 1.5%.
* Equities cluster capped at 0.25%; usd_fx, jpy_cross, metals and oil capped at 0.5% each.
* Margin limited by the firm's leverage caps (FX and metals 50:1, indices 10:1, oil 5:1).
* Sizing never compounds.

Fills happen at the next fresh open. Costs include spread, commission (FX and metals),
stop slippage and financing at 1-2.5% a year in both directions.

## 3. In-sample results (2008-01-01 to 2019-12-31) and selection

The data was loaded with `end=2019-12-31`. The rule was fixed in advance: score = Sharpe -
0.5 x (intraday 5% trailing breaches per year). The **primary is unchanged: breakout.**

| candidate | P&L | Sharpe | ann ret | ann vol | maxDD close | maxDD intraday | trail-5% events | % pos months | worst month | trades/yr | avg R | cost/yr | sweep breach 126/252/504d | score | 1-day-delay P&L (Sharpe) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **breakout** | +$8,483 | 0.240 | 0.71% | 2.85% | 7.08% | $7,264 | 2 | 43.1% | -1.55% | 65 | 0.04 | 0.71% | 0% / 0% / 10.0% | **0.157** | -$892 (-0.03) |
| tsmom | -$432 | -0.019 | -0.04% | 1.79% | 6.78% | $6,883 | 2 | 45.8% | -1.16% | 21 | -0.02 | 0.38% | 0% / 0% / 9.2% | -0.103 | +$2,272 (0.10) |
| trend_regime | +$1,872 | 0.061 | 0.16% | 2.49% | 8.69% | $8,931 | 3 | 46.5% | -1.60% | 73 | 0.00 | 0.72% | 1.5% / 16.2% / 41.8% | -0.064 | +$2,946 (0.10) |
| blend | +$3,308 | 0.139 | 0.28% | 1.92% | 6.44% | $6,609 | 1 | 45.1% | -1.15% | 158 | 0.01 | 0.61% | 0% / 0.1% / 9.2% | 0.098 | +$1,442 (0.06) |

The sweep starts a fresh account (balance 99,953.90, peak 100,000) on every trading day
and replays history.

## 4. Holdout results (2020-01-01 to 2026-12-04, 6.9 years, every candidate frozen)

| candidate | P&L | Sharpe | ann ret | ann vol | maxDD close | maxDD intraday | trail-5% events | % pos months | avg / median month | worst month | trades/yr | avg R | cost/yr | sweep breach 126/252/504d | 1-day-delay P&L (Sharpe) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **breakout (PRIMARY)** | +$4,628 | 0.228 | 0.67% | 2.83% | 6.62% | $6,721 | 3 | 54.8% | +0.06% / +0.11% | -2.05% | 65 | 0.04 | 0.65% | 0.1% / 12.6% / 45.8% | +$732 (0.04) |
| tsmom | +$3,883 | 0.331 | 0.56% | 1.64% | 3.19% | $3,320 | 0 | 51.2% | +0.05% / 0.00% | -1.29% | 21 | 0.25 | 0.37% | 0% / 0% / 0% | +$2,141 (0.18) |
| trend_regime | -$1,724 | -0.114 | -0.25% | 2.11% | 5.73% | $5,935 | 2 | 40.5% | -0.02% / -0.10% | -1.32% | 63 | -0.01 | 0.61% | 0% / 1.4% / 18.5% | -$2,726 (-0.19) |
| blend | +$2,262 | 0.182 | 0.33% | 1.74% | 4.45% | $4,691 | 0 | 47.6% | +0.03% / -0.05% | -0.94% | 149 | 0.05 | 0.54% | 0% / 0% / 0% | +$49 (0.00) |

**Primary by year:** 2020 +6,099; 2021 -2,669; 2022 +33; 2023 -691; 2024 -977; 2025 +3,298;
2026 -465.

**Primary by cluster:** metals +4,224, equities +2,421, oil +1,471 (no longer inflated by
the negative-price print), usd_fx -1,356, jpy_cross -2,132.

**Primary over the full 2008-2026 period** (this includes the in-sample years):
* +$12,906, Sharpe 0.23, 0.68% a year.
* MaxDD 8.19%, with 5 trailing-5% events in 18.9 years.
* 47.4% of months positive.
* Over 18 years, metals made +$14.0k while the JPY crosses and USD FX lost a combined $8.3k.

**Honest reading:**
* tsmom had the better holdout: higher Sharpe, no breaches, half the drawdown, and it was
  the most timing-robust. But it lost money in-sample, so the rule correctly did not pick
  it. Switching to it now would be selection on the holdout.
* The primary's edge sits in metals, equities and oil. FX trend-following has lost money in
  both periods.
* Do not drop FX on the strength of this table. That would be another holdout-informed
  choice. It is listed in section 10 as a hypothesis for a new blind test.

### Monthly P&L distribution, primary holdout, at k = 1 ($100k)

84 months. Mean +$55, median +$109, 54.8% positive. Standard deviation $899; 10th
percentile -$1,071, 90th percentile +$1,066. Worst month -$2,046 (2022-10), best +$3,358
(2020-03). The worst five were 2022-10 -2,046, 2026-07 -1,803, 2026-04 -1,574, 2020-09
-1,424 and 2026-08 -1,246. Everything scales linearly with k: at k = 0.7, the mean month is
about +$39 and the worst about -$1,430.

## 5. VELOX Monte Carlo (primary)

Settings for every run:
* preset samuel-instant-100k, fee 0, monthly fee 190;
* start balance 99,953.90, 10,000 paths, intratrade mae;
* leverage file `out/breakout_oos_leverage.yaml`;
* k = 1 means 0.25% risk per trade.

The main input is the **holdout portfolio file** (`out/breakout_oos_portfolio.csv`): one
row per day, with every position's MAE summed. Full tables are in `out/velox_tables.md`,
and the JSON and HTML for each run are in `out/velox_breakout_*`.

**Breach before the first payout / breach anywhere in the horizon / EV:**

| k (risk/trade) | 126d stationary | 126d regime | 252d stationary | 252d regime | 504d stationary | 252d full 2008-26 |
|---|---|---|---|---|---|---|
| 0.5 (0.125%) | 0.0 / 0.0% / -1,138 | 0.0 / 0.0% | 0.1 / 0.1% / -2,257 | 0.1 / 0.1% | **1.3 / 1.6%** / -4,391 | 0.0 / 0.0% |
| 0.6 (0.150%) | 0.0 / 0.0% | 0.0 / 0.0% | 0.4 / 0.5% | 0.5 / 0.6% | 4.5 / 6.2% / -4,201 | 0.3 / 0.4% |
| **0.7 (0.175%)** | 0.0 / 0.0% / -1,124 | 0.1 / 0.1% | **1.6 / 1.8% / -2,163** | 1.8 / 2.1% | 9.8 / 14.1% / -3,927 | 1.2 / 1.6% |
| 0.8 (0.200%) | 0.2 / 0.3% | 0.4 / 0.4% | 3.7 / 4.6% / -2,082 | 4.2 / 5.1% | 15.6 / 24.2% | 3.6 / 4.7% |
| 0.9 (0.225%) | 0.8 / 0.9% | 1.1 / 1.1% | 7.1 / 9.4% | 7.6 / 9.7% | 21.4 / 35.4% | 6.5 / 8.9% |
| 1.0 (0.250%) | 1.9 / 2.2% / -1,059 | 2.1 / 2.4% | 11.1 / 15.5% / -1,839 | 11.5 / 15.7% | 26.5 / 46.1% / -2,742 | 10.4 / 14.9% |
| 1.2 (0.300%) | 5.6 / 7.1% | 6.0 / 7.2% | 20.1 / 30.3% | 19.9 / 29.9% | 35.2 / 66.7% | 19.2 / 29.4% |
| 1.5 (0.375%) | 14.3 / 18.9% | 15.5 / 19.6% | 32.5 / 51.6% | 33.1 / 51.9% | 43.7 / 85.1% | 32.7 / 51.1% |

**P(first payout within the horizon)** at k = 0.7 is 3.8% over 126 days, 14.5% over 252
days and 33.0% over 504 days. At k = 1 it is 12.7%, 28.9% and 46.7%.

**Expected value** is negative at every size up to the 20%-breach limit in every horizon.
At k = 0.7 over 252 days:
* about 0.40 expected payouts;
* EV -$2,163;
* about $2,170 of monthly fees in that period.

**Largest k keeping breach before payout at or under 5% / 10% / 20%:**
* 126d: 1.1 / 1.3 / 1.6
* 252d: 0.8 / 0.9 / 1.1 (the same under the regime resampler and on the full-history file)
* 504d: 0.6 / 0.6 / 0.8

**Stress.** Edge haircuts of 25% and 50% leave EV negative at every k at or below 1.2. For
example, at 252d the best-EV k stays at 2.0 or 1.5, with EV of -$106 to -$986. The 126d
EV-maximising k = 3 (EV +$462) is a model artefact. A breach ends the monthly fees and
carries no penalty, so a 79% breach probability looks "profitable". Ignore it.

**Cross-checks:**
* MTM file at 126d: slightly lower breach than the portfolio file (1.7% vs 1.9% at k = 1,
  4.8% vs 5.6% at k = 1.2). VELOX warns of 9,749 overlapping rows.
* Stop-bound round trips at 126d: 29.5% breach before payout at k = 1, and the 5% limit is
  at k = 0.6. This is a worst-case bound, not an estimate. Only 317 bootstrap "days" exist
  (days with a trade close), and every open trade is assumed to sit at its full stop at
  the same moment.
* Historical replay (start-date sweep, every day): breach within 252 days is 12.6% at k = 1
  in the holdout and 4.2% over 2008-2026. Within 504 days it is 45.8% and 22.5%. VELOX's
  stationary 252d figure (15.5% at k = 1) sits between them.

**Why breach risk climbs so fast with the horizon.** The preset locks the floor at $100,000
once the first payout is taken. That leaves only about $3k of room on a book whose monthly
P&L standard deviation is about $900 at k = 1. At k = 1 over 504 days, 26.5 of the 46.1
percentage points of breach happen before the first payout and the other ~20 after it.

## 6. Recommended live risk settings (for Rohan)

| setting | value |
|---|---|
| size multiplier k | **0.7** (12-month plan). Use 0.5 if the account is meant to run 2 years or more, and 1.0 only for a 6-month trial. Never above 1.0. |
| risk per trade at the initial stop | 0.175% x $100k = **$175** (k 0.7) |
| max risk per trade | $175 (same as above) |
| max open risk, total | 1.05% ($1,050), enforced at every close by trimming |
| cluster caps | equities **$175** (all 4 indices together); usd_fx, jpy_cross, metals, oil **$350** each |
| leverage | FX/metals 50:1, indices 10:1, oil 5:1. The book used at most 3.2% of margin in the backtest, so this never binds. |
| sizing base | the constant $100,000, not the balance |
| daily loss | No simulated day lost more than 3% intraday (the unconfirmed daily limit never bound). |

Expected at k = 0.7, from the holdout scaled by 0.7:
* about +$39 in a mean month, a median month of about +$76, and 55% of months positive;
* a worst month of about -$1,430;
* about 0.4 payouts in 12 months.

The fees ($190 a month) exceed the expected P&L.

## 7. Knobs Rohan may adjust (semi-systematic), with safe ranges

These are the only discretionary levers. Everything else is fixed by the spec.

| knob | default | safe range | note |
|---|---|---|---|
| k (global size) | 0.7 | 0.5 to 1.0 | Cut to 0.5 after the first payout (the floor locks at 100k). Cut it also if equity is within $2,000 of the floor. |
| skip a symbol before known binary events (BoJ, NFP, FOMC) | trade | skip new entries only | Never widen or remove stops on open positions. |
| leave the 4 indices and the JPY crosses alone in a week with an equity crash and JPY spike | n/a | may skip new entries in those clusters | Finding 4: JPY crosses carry equity beta. |
| withdraw less than the full amount above 100k at a payout | n/a | keep a $1-2k buffer if the firm allows it | Room above the floor is the binding constraint. |
| entry/exit channels, ATR stops, trail | 60 / 30 / 2.5 / 3.0 | **do not change** | Tuned only on in-sample data. Any change needs a new blind test. |

## 8. How VELOX models this book (and what it misses)

* **Days, not trades, are resampled.** VELOX bootstraps blocks of days (mean block of 4
  days) from the daily file. Only days present in the file exist, which is why the
  per-trade round-trip file collapses about 7 years into 317 "days".
* **Intraday drawdown.** The portfolio file's `mae` is the sum of every position's maximum
  adverse excursion that day. That assumes every position's worst point happens at the same
  moment, which is conservative. The MTM file treats rows one after another, so it
  understates concurrent dips (VELOX warns about this).
* **Floor checks** use closed balance plus that MAE, against a floor that trails the closed
  balance and locks at 100k.
* **Not modelled:** weekend gaps beyond the history, broker-specific price differences, and
  any firm rule not in the preset (for example news-trading restrictions, minimum trading
  days, consistency rules).

## 9. Known limitations (read before going live)

1. **The holdout is only partly blind.** The architecture is not:
   - The research findings came from a 2-year Miro sample inside the 2020-2026 holdout: no
     fast signals, vol-sizing, one index bucket, cluster caps.
   - So did several cleaning thresholds: crash-day spike thresholds, the WTI under-$10
     guard, and the intervention-wick handling added in this round.

   Only the choice of parameters within the grid was blind. The cluster map does hold on
   2008-2019 data (`out/is_correlations.md`), which limits the damage. The only truly blind
   test left is forward trading.
2. **Yahoo FX "Close" is really a start-of-day price** from 2011 on. Open equals Close on
   most days, and High/Low span the following session. FX signals therefore run about one
   day late versus a cTrader 17:00 New York close, and the per-day FX MAE is shifted by one
   day. Because the edge does not survive a one-day delay, **cTrader-native FX results
   could differ materially in either direction.**
3. **Futures versus CFDs:**
   - Gold, silver and oil use GC=F, SI=F and CL=F front-month continuous futures, with roll
     gaps not adjusted. The channels and ATR see the roll jumps, while a CFD's price does
     not jump at the roll.
   - The indices are cash indices; GER40 trades in EUR and JPN225 in JPY.
   - Costs and financing are modelled, not taken from the broker. A reviewer's
     rate-differential swap model gave about the same total.
4. **Spike-filter lookahead in cleaning.** The filter looks at bar i+1 to remove bar i. Its
   only removals are 8 bars in 2008 (Yahoo date-swap rows), so the holdout impact is zero.
   It is not causal for live use, and the cBot does not need it.
5. **Firm rules not confirmed:**
   - the 3% daily loss limit (it never bound);
   - whether the trailing floor uses closed balance or equity (this assumes closed
     balance);
   - the floor locking at 100k after a payout;
   - payout size and timing rules (taken from the VELOX preset);
   - fees.
6. **Open-risk trimming happens at the next open.** Risk measured at the close can
   therefore still exceed the cap overnight: 7.3% of holdout closes were above 1.5% at
   k = 1, with a maximum of $2,892. A gap through all stops at once remains the tail
   scenario.
7. **The sample is small for the conclusions drawn.** 6.9 years of holdout and about 450
   trades give a Sharpe standard error of about 0.38. None of the candidates is
   significantly different from zero.

## 10. What to validate next with cTrader data

1. **Data parity.** Export D1 history from the Samuel & Co cTrader server for all 15
   symbols (2015 onwards if available). Rebuild the `data/*.csv` files from it and rerun
   `run_holdout.py` with the strategy frozen. This removes limitations 2 and 3, and it is
   the most important next step.
2. **Signal parity.** Run the cBot in backtest mode on cTrader over 2024-2026. Compare its
   decision log (`rules_for_cbot.md` section 9) against the Python run on the same bars.
   Every entry, exit, units value and stop should match within rounding.
3. **Fill realism.** Over 2-3 months of forward demo trading, measure the slippage of each
   market-at-open order against the bar open, actual spreads at 17:00-18:00 New York (they
   are wide at rollover), and swap charges. Then update `engine.COSTS`.
4. **Firm rules.** Get written confirmation of the daily loss limit, how the trailing floor
   is computed (balance or equity, intraday or end of day), the post-payout floor lock and
   the payout rules. Then re-run VELOX with a corrected preset.
5. **New blind test.** Freeze a version that drops FX and keeps metals, indices and oil.
   That is a hypothesis drawn from the holdout, so it can be judged only on data after
   2026-12-08 (paper or forward trading). Re-test it alongside the current system before
   changing anything.
6. **Re-run VELOX on cTrader-based exports** at 252 and 504 days before raising k.

## 11. Reproduce

```bash
cd "<repo>"
python -m pytest momentum/test_engine.py -q          # 19 tests
python momentum/run_selection.py                       # in-sample selection -> out/selection.md
python momentum/run_is_exports.py                      # in-sample exports + out/is_metrics.json
python momentum/run_holdout.py                         # holdout -> out/holdout_metrics.json, exports
python momentum/robustness.py                          # 1-day delay + in-sample correlations
python momentum/run_velox_primary.py oos_portfolio 252 # also 126/504, regime, oos_mtm, ...
python momentum/velox_tables.py                        # -> out/velox_tables.md
```

Pre-review VELOX outputs and reference runs were moved to `out/stale_pre_review/`.
