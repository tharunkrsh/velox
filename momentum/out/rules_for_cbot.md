# Primary strategy spec for the C# cTrader cBot: "breakout" (Donchian 60/30, 2.5-ATR stop, 3-ATR chandelier)

This is the exact logic of `momentum/strat_breakout.py` (class `DonchianBreakout`, parameters
`entry_n=60, exit_frac=0.5, stop_atr=2.5, trail_atr=3.0, atr_n=20`) running inside
`momentum/engine.py` with `strat_breakout.risk_config()`. Anything here that differs from
the Python code is a bug in this document.

## 1. Universe, clusters, leverage

| symbol | cluster | leverage class | quote ccy |
|---|---|---|---|
| EURUSD, GBPUSD, AUDUSD, USDCAD, USDJPY | usd_fx | fx (50:1) | USD, USD, USD, CAD, JPY |
| EURJPY, GBPJPY, AUDJPY | jpy_cross | fx (50:1) | JPY |
| XAUUSD, XAGUSD | metals | metals (50:1) | USD |
| WTI (US oil CFD) | oil | oil (5:1) | USD |
| GER40, SPX500, NAS100, JPN225 | equities (the four indices are ONE risk bucket) | indices (10:1) | EUR, USD, USD, JPY |

## 2. Constants

```
BASE_EQUITY        = 100000      // constant sizing base. Do NOT use current balance (no compounding)
K                  = 0.7         // live size multiplier (see REPORT.md section 6); 1.0 = backtest size
RISK_PER_TRADE     = 0.0025 * K  // fraction of BASE_EQUITY lost at the initial stop
MAX_TRADE_RISK     = 0.0025 * K
MAX_OPEN_RISK      = 0.0150 * K
CLUSTER_CAP        = { usd_fx: 0.0050*K, jpy_cross: 0.0050*K, metals: 0.0050*K,
                       oil: 0.0050*K, equities: 0.0025*K }
MARGIN_CAP         = 1.0 * BASE_EQUITY   // sum(notional_usd / leverage) <= 100k
MIN_FILL_FRACTION  = 0.25        // skip an entry clipped below 25% of its wanted size
TRIM_TOLERANCE     = 0.05        // skip open-risk trims smaller than 5% of a position
ENTRY_N = 60; EXIT_N = 30; ATR_N = 20; STOP_ATR = 2.5; TRAIL_ATR = 3.0
WTI_MIN_PRICE      = 10.0
```

All the risk limits scale with K. Because sizing never compounds, every P&L number scales
linearly with K.

## 3. Bars and timing

* Timeframe D1. A "bar" is one daily session of that symbol. Ignore Saturday/Sunday bars. For
  FX, also ignore the 1 January and 25 December sessions: no signals, fills or channel
  updates on them.
* Decision time is just after a D1 bar closes (OnBar for the new D1 bar, using `Bars.Last(1)`
  as "today", called `t` below). Decisions use only closed bars up to and including t.
* Execution: orders go out as market orders at the open of the next session (t+1). If the
  symbol has no session at t+1 (holiday), the order waits for its next session, unless a
  newer decision replaces it.
* Protective stops are broker-side stop-loss orders on the position at the stop price. The
  backtest triggers on the bar's High/Low and fills at the stop, or at the open when the
  market gaps through it. A server-side SL reproduces that.

## 4. Indicators (per symbol, on that symbol's own daily bars)

```
TR[t]  = max(High[t]-Low[t], |High[t]-Close[t-1]|, |Low[t]-Close[t-1]|)
ATR[t] = Wilder EMA of TR with alpha = 1/20 (ATR[t] = ATR[t-1] + (TR[t]-ATR[t-1])/20),
         seeded after 20 bars
HH60[t] = max(Close[t-60 .. t-1])     // previous 60 closes, EXCLUDING today
LL60[t] = min(Close[t-60 .. t-1])
HH30[t] = max(Close[t-30 .. t-1])     // exit channel, previous 30 closes
LL30[t] = min(Close[t-30 .. t-1])
```

The channels use CLOSES, not highs or lows. Python measures the window in weekdays of the
union calendar and needs at least 80% of them to have traded. "Previous 60/30 daily bars"
in cTrader is the intended equivalent.

## 5. Per-symbol decision at the close of bar t

```
for each symbol s with a fresh (real) bar at t and ATR[t] > 0:
    c = Close[t]
    if no position in s:
        if c > HH60[t]:  want LONG,  stop_dist = 2.5*ATR[t], priority = (c - HH60[t]) / ATR[t]
        elif c < LL60[t]: want SHORT, stop_dist = 2.5*ATR[t], priority = (LL60[t] - c) / ATR[t]
    else (position side d = +1 long / -1 short):
        if (d>0 and c < LL30[t]) or (d<0 and c > HH30[t]):
            CLOSE at next open                                   // channel exit
            continue
        trail = c - d * 3.0 * ATR[t]                            // chandelier
        if (trail - currentStop) * d > 0: newStop = trail      // ratchet only, never loosen
                                                                // takes effect from the next session
```

## 6. Execution at the next open, in this order

1. **Exits and flips**: close every position with an exit decision at the open.
2. **Open-risk trims** (section 7), computed at the previous close, execute next.
3. **Stop updates**: move the SL to newStop.
4. **New entries**, highest priority first. For each:
   ```
   if WTI and (signalClose < 10 or fill < 10): skip
   stop  = fill - side * stop_dist          // stop_dist from section 5, measured from the ACTUAL fill
   dist  = |fill - stop|; if the open is already beyond the stop: skip
   usdPerPoint = USD value of a 1.0 price move per unit, at the SIGNAL close's FX rate
   units = BASE_EQUITY * RISK_PER_TRADE / (dist * usdPerPoint)
   units = min(units, BASE_EQUITY * MAX_TRADE_RISK / (dist * usdPerPoint))
   want  = units
   // budgets, all in USD, risk measured from the CURRENT price (this open) to each stop:
   openRisk   = sum over open positions of max(0, (price - stop) * side * units * usdPerPoint)
   clusterRisk[c] = the same sum restricted to cluster c
   room = min(MAX_OPEN_RISK*BASE - openRisk, CLUSTER_CAP[cluster(s)]*BASE - clusterRisk[cluster(s)])
   if units*dist*usdPerPoint > room: units *= max(0, room) / (units*dist*usdPerPoint)
   marginRoom = MARGIN_CAP - sum(|units*price|*usd / leverage)
   if units*|fill|*usd/leverage(s) > marginRoom: scale units down to fit
   if units < 0.25 * want or units <= 0: skip
   send market order (side, units rounded DOWN to the volume step) with SL = stop
   ```
   Recompute the budgets after each fill, because later entries see the earlier ones.

## 7. Daily open-book risk enforcement (at every close, after section 5)

```
for each open position p that is not being exited:
    stop_p = newStop if updated today else currentStop
    r_p = max(0, (Close[t] - stop_p) * side_p * units_p * usdPerPoint_p)
for each cluster c: f_c = min(1, CLUSTER_CAP[c]*BASE / sum_{p in c} r_p)
g = min(1, MAX_OPEN_RISK*BASE / sum_p r_p * f_c(p))
for each p: f_p = f_c(p) * g
    if f_p < 1 - TRIM_TOLERANCE: reduce p to units_p * f_p at the next open (partial close)
```

This only ever trims. Nothing is added back later when risk falls. Risk here is measured
from the current price, so it includes open profit that would be given back at the stop.

## 8. What NOT to do

* Do not size from the current balance or equity. Use the constant 100k base times K.
* Do not run signals on intraday bars or tick data: the edge is multi-week (research
  finding 1).
* Do not loosen a stop. Do not re-enter on the same bar as an exit. A new entry needs a
  fresh close beyond the 60-day channel on a later decision.
* Do not pyramid. There is at most one position per symbol.

## 9. Logging the cBot must do (to validate against the backtest)

For every decision write: date, symbol, close, ATR, HH60/LL60/HH30/LL30, action, intended
units, units after caps, openRisk, clusterRisk, the reason for any skip or clip, the fill
price and the slippage against the bar open. Also export the daily closed balance and the
equity low. This lets section 10 of REPORT.md (the validation plan) be checked line by line.
