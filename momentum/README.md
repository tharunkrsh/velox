# momentum/ — shared research infrastructure (Samuel & Co Instant 100K)

Daily-bar portfolio backtester, cost model, risk-budget enforcement, metrics and VELOX
export for slow (weeks-to-months) momentum / trend strategies on 15 CFDs.

Files:
- `engine.py`: data loading and cleaning, `Market`, `Intent`, `View`, `Strategy`, `RiskConfig`, `run_backtest`, `export_velox`, `run_velox`, `check_no_lookahead`, and `BreakoutReference`.
- `metrics.py`: `summarize(results)`, `format_summary(dict)`.
- `test_engine.py`: run it with `python -m pytest momentum/test_engine.py -q`. It takes about 20 s and calls VELOX through `uv`.
- `out/`: exports and VELOX reports for the reference run.

## Quick start

```python
import sys; sys.path.insert(0, "momentum")
import engine as E, metrics as M

mkt = E.load_market()                                  # cleaned, aligned, 2007-2026
res = E.run_backtest(MyStrategy(), mkt, start="2008-01-01", end="2019-12-31",
                     risk=E.RiskConfig(risk_per_trade=0.0025))
print(M.format_summary(M.summarize(res)))
paths = E.export_velox(res, "momentum/out/my_strat_2008_2019")
log, vx = E.run_velox(paths["portfolio"], paths["leverage"], paths=10000)
print(log)
```
The reference run is `python momentum/engine.py`. It runs a 100-day breakout from 2008 to 2019: loading takes about 1 s and the backtest about 2 s.

## The strategy contract

```python
class MyStrategy(E.Strategy):
    name = "my_strat"
    def prepare(self, market: E.Market) -> None:      # optional, called once
        ...  # precompute CAUSAL indicators on (T, N) arrays: rolling(...).shift(...) etc.
    def on_bar(self, v: E.View) -> dict[str, E.Intent]:
        ...  # called after the CLOSE of every calendar row t
```

`View` (`v`) gives you the state at the close of day `t = v.t`:
- `v.open`, `v.high`, `v.low` and `v.close` are `(t+1, N)` numpy views of rows 0..t. Columns follow `v.symbols`; use `v.col(sym)` to get a column index.
- `v.fresh` is a `(t+1, N)` bool array. It is False where the symbol did not trade that day, so the price is forward-filled and only good for valuation. Do not generate signals from a stale bar.
- `v.usd` holds the USD value of one unit of the quote currency. `v.usd_per_point(sym)` gives the USD P&L for 1 unit and a 1.0 price move.
- `v.positions` maps `{sym: PositionInfo(side, units, entry_price, entry_date, stop, initial_stop, bars_held, trade_id, tag)}`.
- `v.frame("close")` returns a DataFrame of rows 0..t. It is convenient but slower.

`on_bar` returns `{symbol: Intent}`. A symbol you leave out keeps its current state.

| Intent field | meaning |
|---|---|
| `side` | `+1` long, `-1` short, `0` flat. An opposite side flips: the position closes at the open, then the new one opens. |
| `stop` | Absolute stop price. |
| `stop_dist` | Stop distance in price units, measured from the actual fill price. A new entry needs `stop` or `stop_dist`. |
| `risk_pct` | Loss at the initial stop as a fraction of $100k. The default is `RiskConfig.risk_per_trade` (0.25%) and it is capped by `max_trade_risk` (1%). |
| `units` | Explicit size. The caps below still apply. |
| `resize` | For an existing position on the same side, re-size it to the newly computed units if the change is more than 20%. This is for vol-targeted rebalancing. |
| `priority` | When the risk budget is scarce, higher priority fills first. |
| `tag` | Free text, carried into the round-trip log. |

An existing position with the same side and a new `stop` or `stop_dist` gets a stop update, effective from the next bar. A `stop_dist` update is measured from the signal close. Updates can loosen the stop, so if you want a ratchet, send only tighter stops. The reference strategy shows how.

### Execution semantics (enforced by the engine)
1. **Fills happen at the open of the symbol's next fresh bar**, never at the signal close. If the next calendar row is stale (a holiday), the order waits for the next fresh bar unless a newer intent replaces it.
2. Before an entry, the engine checks these conditions and skips the entry if one fails. Each skip is logged in `res.events`.
   - The signal bar must be fresh.
   - **WTI** needs a price ≥ 10 at the signal close and at the fill.
   - The open must not already be through the stop (`skip_gapped_through_stop`).
3. **Sizing** is fixed-fractional on a **constant $100,000** (no compounding): `units = 100k*risk_pct / (|fill-stop| * usd_per_point)`, where FX conversion uses the signal-day close. After sizing, the engine clips the entry in this order:
   1. the per-trade cap
   2. `max_open_risk` (2%): the sum over open positions of the loss to their stop from the current mark
   3. the per-cluster caps: usd_fx 1.0%, jpy_cross 0.75%, metals 0.75%, oil 0.5%, equities 0.75%. The four indices form one cluster.
   4. the leverage/margin cap: `sum(notional/leverage) <= 100k`, with FX and metals at 50, indices at 10 and oil at 5.

   An entry clipped below 25% of its intended size is skipped.
4. **Stops** are checked on every fresh bar, from the fill bar onward. A long is stopped when `Low <= stop` and a short when `High >= stop`. If the open gapped through the stop, the exit fills at the open; otherwise it fills at the stop. Either way the fill pays half the spread plus `stop_slip`. A stop is never checked on a stale bar.
5. Within a day, the engine runs these steps in this order:
   1. pending exits and flips at the open
   2. stop updates, resizes and entries, by priority
   3. intraday stops
   4. mark-to-market at the close, plus financing
   5. `on_bar(t)`
6. A position still open at the end shows up in the round trips with `exit_kind="open_at_end"`.

### Costs (`engine.COSTS`, USD account)
| | spread (full, price units) | stop slip | commission | financing (per yr of notional, per calendar day) |
|---|---|---|---|---|
| EURUSD / GBPUSD / AUDUSD / USDCAD | 0.5 / 0.8 / 0.6 / 0.9 pip | = spread | $3 per side per $100k notional | 1% |
| USDJPY / EURJPY / GBPJPY / AUDJPY | 0.6 / 1.0 / 1.8 / 1.2 pip | = spread | $3 per side per $100k notional | 1% |
| XAUUSD / XAGUSD | $0.30 / $0.03 | = spread | $3 per side per $100k notional | 1% |
| WTI | $0.04 | = spread | – | 2.5% |
| GER40 / SPX500 / NAS100 / JPN225 | 2.0 / 0.6 / 2.0 / 12 pts | = spread | – | 2.5% |

Half the spread is charged on every fill. Financing is always charged, with no positive carry; Friday to Monday counts as 3 days. Spreads are deliberately conservative for fills near the daily open.

**USD conversion:** P&L and notional are converted with the same day's close FX taken from the data. USDJPY, the JPY crosses and JPN225 use 1/USDJPY, USDCAD uses 1/USDCAD, and GER40 uses EURUSD.

## Exports (`export_velox(res, prefix)`)
- **`<prefix>_portfolio.csv`** (recommended for VELOX): one row per trading day, symbol `PORTFOLIO`.
  - `pnl` is the day's net USD P&L.
  - `mae` is the sum of the MAEs of every open position that day, which assumes all the adverse extremes happen at once (conservative).
  - `notional` is the margin used × 50, so VELOX's fx 50:1 check is equivalent to the engine's rule `sum(notional/lev) <= equity`.

  VELOX v1 treats rows as sequential, so this file avoids the "overlapping trades understate floating DD" problem.
- **`<prefix>_mtm.csv`**: one row per open position per day. These are mark-to-market segments: `pnl` is the day's net MTM change, `mae` is the adverse move in USD from the segment's start value plus that day's costs, and `price` is the entry price. On days with no position there is one `CASH` row (units 1, pnl 0, notional 1, price 1), so VELOX sees every trading day. This file gives per-symbol leverage checks in VELOX, but concurrent rows overlap and VELOX warns about it.
- **`<prefix>_roundtrips.csv`**: one row per trade, with `risk` = USD loss at the initial stop. It is not day-complete, so don't use it for the daily-loss or trailing rules.
- **`<prefix>_daily.csv`**: date, pnl, gross, costs, n_open, open_risk, margin and equity on $100k.
- **`<prefix>_leverage.yaml`**: pass it to VELOX with `--leverage`.

**Timestamps:** every timestamp is UTC with an offset. A day D segment runs from `D-1 22:00` (the session start, when entries and open exits fill) to `D 20:00` (the close); stops are stamped `D 12:00`. The task asked for 21:00 UTC. It isn't used because VELOX's America/New_York 17:00 rollover would put 21:00 UTC in the *next* trading day during US summer time.

**Running VELOX:** use `E.run_velox(csv, leverage_yaml, paths=10000, k_min=0.1, k_max=3, k_step=0.1)`. It applies the live-account settings: `--fee 0 --monthly-fee 190 --funded-days 126 --start-balance 99953.90 --intratrade mae`. The size multiplier k scales every row linearly, which works because sizing never compounds.

## Metrics (`metrics.summarize`)
`summarize` reports:
- returns and risk: CAGR on $100k, simple annual return, annual vol, Sharpe, Sortino, and max DD on closing equity and on intraday equity
- 5% trailing events: the count of separate drawdowns of more than $5k from the peak (the peak resets after each event), on closing equity and on intraday equity
- `days_to_first_trail5_breach`: uses the account rule, where the floor is `min(peak-5k, 100k)` and is checked intraday
- daily risk: days with an intraday loss above 3%, and the worst day
- monthly: % positive months, average, median and worst month, and monthly vol
- trading: trades per year, win rate, average R, turnover (× $100k per year), cost drag per year, gross per year, average open risk and peak margin
- P&L contribution per symbol, per cluster and per year
- order events (skips and clips)
- **start-date sweep**: a fresh account opened every 21 days, giving the breach rate within 126 and 252 days and the median P&L. This is the in-sample analogue of what VELOX estimates.

## Data cleaning (logged in `market.clean_log`)
The loader makes these changes:
- Drops duplicate dates, weekends, NaN rows and non-positive prices. WTI is exempt from the non-positive rule because its April 2020 negative prices were real.
- Removes reversing spike bars, where the whole bar is displaced and fully reverses on the next bar:
  - EURUSD: 5 bars, all on the 8th of a month in 2008.
  - USDJPY: 3 bars.
  - Genuine crash-and-rebound days on exchange products are kept, for example WTI in March 2020, the Nikkei on 5 August 2024 and SPX in March 2020.
- Widens High and Low to contain Open and Close. There are about 100–300 such bars per FX pair and about 150–230 in metals.
- Clips wicks more than 6 median ranges beyond the body to 1 median range. This affects a handful of bars per symbol.
- Gives flat bars (H == L) a synthetic median range so stops can still trigger. This covers 930 bars in XAGUSD, 222 in XAUUSD, a few in FX and 1 in JPN225.
- Leaves FX opens more than 3× the median range away from the prior close unchanged and only logs them. These usually come from a stale Yahoo close, and filling at the gapped open is the conservative choice.
- Aligns everything to the union weekday calendar and forward-fills for valuation only, so `fresh` stays False on those rows.

## Design guidance from the research findings
- There is no fast daily edge: lag 1–20 autocorrelation is noise, and indices show mild lag-1 reversal. Use lookbacks of weeks to months, and don't enter on a 1-day signal.
- Volatility is forecastable, so size by ATR or vol (`stop_dist = k*ATR`, `risk_pct` constant) and consider a vol-regime gate based on the ATR's 252-day percentile.
- The four indices are one bet, so the cluster caps already treat them as one bucket. The effective number of bets is about 5.5–9, so keep `max_open_risk` around 2% or less.
- Size against the 5% trailing floor:
  - Daily vol of about $350 (0.35%) means a 5% drawdown is roughly a 14σ-daily event.
  - Check the start-date sweep and VELOX's breach-before-payout probability, not CAGR.
- Always run `E.check_no_lookahead(lambda: MyStrategy(), mkt, "2014-06-30", start="2010-01-01")`. It mirrors every price after the cut and asserts that every intent up to the cut is unchanged.

## Review fixes (2026-12-08)

* Cleaning: raw High/Low are kept, except FX wicks that no pair sharing a currency confirms,
  or wicks above 25 median ranges (`_clip_fx_wicks`). Non-positive bars are dropped for every
  symbol (WTI 2020-04-20/21). FX 1-Jan/25-Dec bars are dropped. A bad-tick FX open (more than
  3 median ranges from the prior close, with the close back inside the prior range) is
  replaced by the prior close.
* `RiskConfig.enforce_open_risk=True` (default): the cluster caps and `max_open_risk` are
  re-checked at every close on the open book, and over-cap buckets are trimmed
  proportionally at the next open (`Intent.trim_units`, event `trim_open_risk`).
* `metrics.start_date_sweep`: every-day starts at balance 99,953.90 with a 100,000 peak,
  horizons 126/252/504.
* New scripts:
  * `robustness.py`: 1-day-delay rows and in-sample correlations.
  * `run_is_exports.py`: in-sample exports and metrics.
  * `velox_tables.py`: VELOX tables.
* `run_velox_primary.py <label> [days] [resampler] [k_max]`.
* Results and the live recommendation are in `REPORT.md`; the cBot spec is in
  `out/rules_for_cbot.md`.
