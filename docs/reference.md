# VELOX reference

Everything the README summarises, in full: how a run works, every input format and option, the HTTP API, the rule types a preset can use and the code layout.

- [How a simulation works](#how-a-simulation-works)
- [Funded-account mode](#funded-account-mode)
- [Leverage caps](#leverage-caps)
- [Rule presets](#rule-presets)
- [Web simulator and HTTP API](#web-simulator-and-http-api)
- [Layout](#layout)
- [Development](#development)

## How a simulation works

1. **Ingest:** the log is normalised to UTC trades.
2. **Group into days:** trades are grouped into the firm's trading days. FTMO resets at midnight
   Prague time; Topstep rolls over at 17:00 Chicago time.
3. **Resample:** each path replays whole historical trading days. The default is a stationary
   block bootstrap (`--block-len` days on average), which keeps losing streaks together.
   `--resampler regime` uses an HMM fitted to your daily P&L (needs >= 60 days and
   `velox[regime]`).
4. **Size grid:** every multiplier on the grid (`--k-min/--k-max/--k-step`, default 0.25-2.0 in
   steps of 0.05) replays the *same* paths (common random numbers). Trade units are rescaled per
   trade (`--unit-step`, `--max-units` for whole contracts and caps), then each path runs
   through the evaluation phases (capped at `--max-eval-days`) and, if it passes, the funded
   stage for `--funded-days` (default 60). The funded stage uses the firm's funded drawdown
   rules and payout policy.
5. **Economics:**
   `EV(k) = E[net funded payouts] - challenge fee - P(pass) x activation fee`.
   - Net payouts are the profit split times gross payouts, plus the fee refund where the firm
     refunds it.
   - Paths that fail are worth 0.
   - Payouts already taken before a funded breach are kept.
   - Profit left unwithdrawn at the horizon is not counted.

   `breakeven funded payout = fee / P(pass) + activation fee` is reported at every size as a
   model-free check.
6. **Uncertainty:**
   - every probability carries a 95% Wilson interval and EV a 95% normal interval;
   - 25% and 50% edge-haircut stress tests re-run the same paths with that share of your
     average edge removed.

Everything lands in one Pydantic `SimulationResult` (schema 1.4). `--json` writes it; the HTML
tearsheet is rendered from it by `report/assets/renderer.js`. Same inputs and seed produce
byte-identical JSON.

The step-shaped curves are real, not noise. A finite history has a few worst days. Once the
size multiplier pushes one of them past a daily-loss limit, every path containing that day
fails, so pass probability drops in steps. Small samples exaggerate this: see the data-quality
warnings.

### Trade log formats

| `--format` | file | notes |
|---|---|---|
| `generic` (default) | CSV with `open_time, close_time, pnl` [+ `symbol, units, risk, mae`] | `pnl` net of costs; `risk`/`mae` positive amounts |
| `mt5` | MT5 *Positions* history export | UTF-16/tab (desktop) or UTF-8/comma; commission + swap added; totals row dropped |
| `tradovate` | Tradovate *Performance* report | partial fills merged; P&L is gross, so use `--commission-per-unit` |
| `ctrader` | cTrader *History* export | columns matched by name; UTC offset read from the header; units or lots; Net, or Gross + Commission + Swap |

Naive timestamps (MT5, Tradovate) need `--tz`, because broker server time is rarely UTC.

### Intra-trade (floating) loss model: read this

Firms check equity *while trades are open*, but most logs only record realised P&L.
`--intratrade` chooses the assumption:

| model | assumption | bias |
|---|---|---|
| `realized` | equity dips only to the realised loss | optimistic |
| `mae` | equity dips to the recorded MAE | best available |
| `stop_bound` | every trade dips to its full planned risk | pessimistic |
| `auto` (default) | `mae` if present, else `realized` | - |

## Funded-account mode

Already funded? Tell VELOX where the account stands today and it simulates only what comes
next. Pass the numbers as flags, as a file (`--start-state account.yaml`, keys: `balance`,
`max_loss_floor`, `eod_peak`, `equity_peak`, `payouts_taken`, `days_since_payout`,
`wins_since_payout`, `withdrawn_total`, `best_day`, `best_day_since_payout`,
`balance_after_last_payout`), or both (flags win). The web UI has the same fields under
"My funded account".

```bash
velox simulate trades.csv -p samuel-instant-100k --tz America/New_York --fee 0 \
  --monthly-fee 150 --start-balance 102000 --start-floor 97500 --start-payouts 0
```

- `--start-floor` is the max-loss level your dashboard shows. VELOX works out the trailing peak
  from it, and rejects a level the preset's rules cannot produce from your state (a sign that
  the preset, the account size or the payouts taken do not match your account).
- Other flags: `--start-peak` (high-water mark), `--start-payouts`, `--start-days` (trading days
  since the last payout), `--start-withdrawn`, `--start-best-day`,
  `--start-best-day-since-payout` (defaults to `--start-best-day` before the first payout),
  `--start-after-payout`.
- The challenge and activation fees are sunk once you are funded, so a resumed run does not
  charge them. If the firm refunds the challenge fee with the first payout and you have not
  had one yet, pass the fee you paid with `--fee` and the refund is counted.
- A balance at or below a floor is rejected: that account has already breached.

Runs that start funded (a resumed account, or any instant-funded preset) add a **funded
outlook** to the result (`SimulationResult.funded`, the tearsheet and the web UI):

- P(reach the next payout) and P(breach before it), with 95% Wilson intervals; P(any breach),
  P(still open) at the end of the horizon;
- expected number of payouts, gross amount, amount to you after the split, and monthly fees;
- days to the next payout (p10-p90) and P(paid by day d); median size of that payout;
- breaches by rule;
- breach-before-payout risk at every size, and the largest size whose risk is at most 5%, 10%
  and 20% (judged on the upper end of the 95% interval), as a risk per trade when the log has
  a risk column.

`--monthly-fee` (any preset) subtracts a subscription from EV for every full
`--days-per-month` (default 21) trading days the account stays open; the first month is taken
to be in `--fee`. These are probabilities from your past trades, not advice.

## Leverage caps

Brokers limit how large a position can be for the margin in the account. Pass the limits per asset
class and VELOX cuts any scaled trade down to what the margin allows, counting positions that are
open at the same time:

```bash
velox simulate trades.csv -p samuel-instant-100k --tz UTC \
  --leverage "fx=50,metals=50,indices=10,oil=5,crypto=2"
```

Classes: `fx`, `metals`, `indices`, `oil`, `commodities`, `crypto`, `stocks` (`50:1` is also
accepted). Symbols are classified from their names (EURUSD, XAUUSD, US500, ...). The log needs a
`price` or `notional` column for the cap to apply; the result reports the largest size the
leverage allows (`leverage_k_max`).

## Rule presets

The presets in `src/velox/presets/*.yaml` are versioned data. Each one records `source_urls`,
`verified_at` and the `needs_verification` items it still has open, and covers the evaluation
phases plus the funded stage. Each preset names its `firm`; `velox presets`, the API
(`/api/meta`) and the web UI list presets grouped by firm. Bundled presets:

- **Samuel & Co Trading** (see [samuel-and-co.md](firms/samuel-and-co.md)):
  `samuel-instant-{5k,10k,25k,50k,100k}`, `samuel-qualified-{25k,50k,100k}`,
  `samuel-advanced-{250k,400k}`
- **FTMO:** `ftmo-2step`, `ftmo-1step` (Consistency rule), `ftmo-1step-bestday` (legacy Best Day rule)
- **Topstep:** `topstep-{50k,100k,150k}` (Combine + Express Funded Account, Standard payout path)
- **Apex Trader Funding:** `apex-eod-50k` (EOD evaluation + Performance Account: safety net,
  50% consistency, payout cap ladder, 6 payouts)
- **E8 Markets:** `e8-signature-50k` (futures)
- **FundingPips:** `fundingpips-2step-flex` (80%), `fundingpips-2step-flex-95` (95%, profitable
  days), `fundingpips-1step-flex`
- **FundedNext:** `fundednext-stellar-2step`, `fundednext-stellar-1step`
- **The5ers:** `the5ers-high-stakes-100k`
- **Alpha Capital Group:** `alpha-pro-6`, `alpha-pro-8`, `alpha-pro-10`, `alpha-swing`

The CFD presets are % based: pass `--balance` for another account size. Every preset lists what
it could not confirm under `needs_verification`; read it before trusting a number.

A custom firm is just another YAML file (`--preset path/to/firm.yaml`).

Supported rule types:

- **Floors:** static max loss (optional post-payout lock), EOD trailing max loss and intraday
  trailing max loss (each with a lock level and an optional post-payout lock), and daily loss
  limit (fail or halt-for-day; a `pct` limit is of the account size, or of the day's starting
  balance with `pct_of: day_start`).
- **Pass conditions:** profit target, minimum trading days, minimum profitable days
  (`min_profitable_days`: days whose net P&L reaches a threshold amount or % of the account),
  best-day consistency (total-profit or positive-days denominator). A phase can also have its own
  `max_trading_days` limit.
- **Instant funding:** `phases: []` with a funded stage; the account is funded from day 1.
- **Funded stage:** profit split, `max_payouts`, fee refund, activation fee, and a list of payout
  `conditions`: `min_days_since_payout` (with a separate wait before the first payout:
  `first_days: 0` means on demand), `min_winning_days` (also with `first_days`),
  `profit_buffer`, `payout_consistency` (lifetime or since the last payout; `strict: true` for
  "50% or more" wording) and `amount_limits` (share of profit, max amount, a per-payout cap
  ladder, minimum amount, or `min_amount_pct` of the account size). The older flat payout fields
  (`min_days_between`, `max_share`, ...) are still accepted.

## Web simulator and HTTP API

`velox serve` starts a local web UI and the HTTP API behind it (OpenAPI docs at `/api/docs`).
Upload a log, pick a preset, enter the fee, and the page shows a data-quality preview, then the
full report, drawn by the same `renderer.js` and `tearsheet.css` as the offline tearsheet.
Results download as HTML or JSON.

The API is stateless. Each request carries the log, preset and settings, uploads are parsed in
memory and never written to disk, and nothing is kept between requests.
`POST /api/simulate` returns the same bytes as `velox simulate --json` for the same inputs.

| endpoint | input | output |
|---|---|---|
| `GET /api/meta` | | presets, formats, request defaults, limits |
| `POST /api/inspect` | multipart `file`, `preset` (or `preset_file` YAML), `format`, `tz`, `commission_per_unit`, `balance` | data-quality summary |
| `POST /api/simulate` | the same fields + `request` (a `SimulationRequest` as JSON) | `SimulationResult` |
| `POST /api/report` | `SimulationResult` JSON | HTML tearsheet (attachment) |

Requests may name bundled presets only. A custom firm is sent as a YAML upload, never as a
server path. `ApiLimits` caps:

- upload size (10 MB)
- paths per size (50,000)
- grid size (121 multipliers)
- edge haircuts (4)
- simulated horizon (500 days)
- concurrent simulations (2; extra requests get `429`)

There is no authentication. If you bind anything other than localhost, `serve` prints a
warning. For a hosted deployment, run `uvicorn --factory velox.app.api:create_app` behind a
proxy that enforces auth and request size.

On OneDrive/Dropbox folders, keep the virtualenv outside the synced folder
(`UV_PROJECT_ENVIRONMENT=<path outside the sync folder>`). Sync clients lock files in `.venv`.

## Layout

```
src/velox/
  domain/    trades, calendar, sizing, leverage, daybook, stats, rules/{spec,reference}   (pure)
  ingest/    generic CSV, MT5, Tradovate, cTrader, data-quality report
  presets/   versioned firm rule YAMLs
  sim/       resamplers, regime HMM, vectorised engine, optimizer (EV, Wilson CIs)
  report/    HTML tearsheet: template + shared renderer.js / tearsheet.css
  app/       simulation orchestration, CLI, FastAPI app (api.py) + web UI (web/)
tests/       golden rule scenarios, engine-vs-reference parity, adapters, pipeline, API
```

The rule maths lives once, in `domain/rules/spec.py`, written with NumPy operations. The plain
Python reference engine (`domain/rules/reference.py`) and the vectorised engine
(`sim/engine.py`) both call it. `tests/unit/test_engine_parity.py` checks them against each
other outcome-for-outcome on more than 2,000 randomised multi-stage paths.

## Development

```bash
uv run pytest
uv run ruff check .

# web UI end to end (Playwright, part of the suite; skipped if Chromium is missing)
uv run playwright install chromium        # once
uv run pytest tests/ui                    # VELOX_UI_SHOTS=<dir> saves screenshots

# fallback without Playwright: headless Chrome over CDP (Node >= 22; needs `velox serve`)
node scripts/ui_smoke.mjs
```

`tests/ui/test_web_ui.py` starts the app on a free port and drives it like a trader: presets
grouped by firm, every Samuel & Co preset, each fixture export, inline validation of bad
input, an evaluation run, a funded-account run, both downloads, the "results out of date"
banner, remembered settings, and phone width in light and dark.

The pre-pivot equity backtester is archived on branch `legacy/backtester` and tag
`v0-legacy-backtester`.
