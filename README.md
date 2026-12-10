<div align="center">

# VELOX

**Know your odds before the prop firm does.**

VELOX replays your own trade log through a prop firm's exact rules, 10,000 times, at every
position size, and tells you how likely you are to pass, get paid or blow the account, and
which size gives you the best deal.

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-2667c9)
![Tests](https://img.shields.io/badge/tests-687%20passing-1d7a57)
![Firm presets](https://img.shields.io/badge/firm%20presets-28-56616d)
![Runs offline](https://img.shields.io/badge/runs-100%25%20offline-17212b)
![License: MIT](https://img.shields.io/badge/license-MIT-2667c9)

[Quickstart](#quickstart) · [What you get](#what-you-get) · [How it works](#how-it-works) ·
[Supported firms](#supported-firms) · [Reference](docs/reference.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/report-eval-dark.png">
  <img alt="A VELOX report: 100 simulated attempts at the Topstep 50K Combine, 79 pass and 21 break the max loss limit" src="docs/images/report-eval-light.png" width="860">
</picture>

</div>

## Why

Most prop-firm accounts are not lost to a bad strategy. They are lost to **position size**: an
ordinary losing streak, at slightly too large a size, hits a daily-loss or trailing-drawdown rule
before the edge has time to show up. Fee calculators and win-rate spreadsheets can't see this,
because it depends on *your* streaks, *your* worst days and the firm's exact rule wording.

VELOX answers three questions from the trades you have actually taken:

1. **At my current size, what are my odds?** Pass the challenge, or, on a funded account, reach
   the next payout before a breach.
2. **What size should I trade?** The size with the best expected value after fees, and the
   largest size that keeps breach risk under 5%, 10% or 20%.
3. **Why?** A one-file report that explains every number in plain language, which you can send
   to whoever you trade with.

## Quickstart

Needs Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tharunkrsh/velox && cd velox
uv sync

# open the web app at http://127.0.0.1:8765
uv run velox serve
```

Or from the command line, with the sample journal in the repo:

```bash
uv run velox simulate tests/fixtures/futures_journal.csv -p topstep-50k \
    --tz America/Chicago --fee 49 --out out/report.html
```

Open `out/report.html` in any browser. It's a single file with no network calls.

> [!TIP]
> On OneDrive or Dropbox, keep the virtualenv outside the synced folder, because sync clients
> lock files in `.venv`: set `UV_PROJECT_ENVIRONMENT` to a path outside it before `uv sync`.

## What you get

**A report that explains itself.** Every chart says what it answers, how to read it, and
what it means for your numbers. A glossary at the end covers every term. It works offline, in
light and dark mode.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/report-risk-dark.png">
  <img alt="Chart of the chance of a payout and of a breach before it, by position size, with the safe-size table" src="docs/images/report-risk-light.png" width="760">
</picture>

- **Challenge mode.** Pass probability at each size, how attempts fail (daily loss, max loss,
  out of time), the size with the best expected value per attempt, and the payout you would
  need just to break even on fees.
- **Funded-account mode.** Already funded? Enter your balance, drawdown floor and payouts so
  far, and VELOX simulates only what comes next: chance of the next payout, chance of breaching
  first, when the payout arrives, and the largest safe size.
- **Honest uncertainty.** Every probability comes with a 95% interval. Edge-haircut stress tests
  show what happens if 25% or 50% of your past edge doesn't carry forward.
- **Firm rules as data.** 28 versioned presets, each with its sources, the date it was
  checked, and the rule questions it could not settle. A custom firm is one YAML file.
- **Your broker's exports.** Generic CSV, MetaTrader 5, Tradovate and cTrader. A data-quality
  check runs before any simulation.
- **Real-world limits.** Intra-trade drawdown (MAE), whole-contract sizing, and broker leverage
  caps per asset class.
- **Three ways in.** The web app (`velox serve`), the CLI, and a stateless HTTP API with
  OpenAPI docs. All three produce the same result.
- **Private by design.** Everything runs on your machine. Uploads are parsed in memory and never
  stored, and there's no account or telemetry.

<details>
<summary><b>The web app</b></summary>
<br>
<img alt="The VELOX web app: upload a trade log, pick a firm preset, enter funded-account details" src="docs/images/web-app.png" width="760">
</details>

## How it works

```mermaid
flowchart LR
    A[Your trade log] --> B[Group into the firm's<br/>trading days]
    B --> C[Resample whole days<br/>in blocks: 10,000 futures]
    C --> D[Scale every trade<br/>×0.25 … ×2]
    D --> E[Apply the firm's rules<br/>day by day]
    E --> F[Pass / payout / breach<br/>odds and EV per size]
    F --> G[Report: HTML + JSON]
```

1. **Your trades, not assumptions.** VELOX never asks for a win rate or a risk-reward ratio. It
   resamples the trading days you actually had.
2. **Streaks survive.** Days are drawn in blocks (a stationary bootstrap), so a bad week stays a
   bad week. An optional regime model (HMM) keeps calm and volatile periods apart.
3. **Same futures at every size.** Each size multiplier replays the *same* simulated futures, so
   the differences between sizes come from size alone, not from noise.
4. **The firm's rules, exactly.** Static, end-of-day and intraday trailing drawdowns, daily loss
   limits, consistency rules, minimum days, profit buffers, payout schedules and caps, with day
   boundaries in the firm's own timezone.
5. **Money, not just odds.** Expected value counts your share of payouts minus challenge,
   activation and monthly fees.
6. **Reproducible.** The same inputs and seed give byte-identical results.

The rule logic is written once and checked by two independent engines: a readable reference
engine and a fast vectorised one. They are compared outcome for outcome on more than 2,000
randomised paths. More detail: [How a simulation works](docs/reference.md#how-a-simulation-works).

## Supported firms

| Firm | Presets |
|---|---|
| **FTMO** | `ftmo-2step`, `ftmo-1step`, `ftmo-1step-bestday` |
| **Topstep** | `topstep-50k`, `topstep-100k`, `topstep-150k` |
| **Apex Trader Funding** | `apex-eod-50k` |
| **E8 Markets** | `e8-signature-50k` |
| **FundingPips** | `fundingpips-2step-flex`, `fundingpips-2step-flex-95`, `fundingpips-1step-flex` |
| **FundedNext** | `fundednext-stellar-2step`, `fundednext-stellar-1step` |
| **The5ers** | `the5ers-high-stakes-100k` |
| **Alpha Capital Group** | `alpha-pro-6`, `alpha-pro-8`, `alpha-pro-10`, `alpha-swing` |
| **Samuel & Co Trading** | `samuel-instant-{5k…100k}`, `samuel-qualified-{25k,50k,100k}`, `samuel-advanced-{250k,400k}` ([notes](docs/firms/samuel-and-co.md)) |

`uv run velox presets` lists them all. Firms change their rules often: every preset records when
it was checked and what it still needs confirmed, so read those before trusting a number.

## Trade log formats

| `--format` | Source |
|---|---|
| `generic` | Any CSV with `open_time, close_time, pnl` (plus optional `symbol, units, risk, mae, price`) |
| `mt5` | MetaTrader 5 *Positions* history export |
| `tradovate` | Tradovate *Performance* report |
| `ctrader` | cTrader *History* export |

`velox inspect` shows what VELOX read before you simulate. See
[Trade log formats](docs/reference.md#trade-log-formats) for column details and timezones.

## Commands

| Command | What it does |
|---|---|
| `velox serve` | Web app and HTTP API on `127.0.0.1:8765` (API docs at `/api/docs`) |
| `velox simulate` | Monte Carlo across sizes and write the HTML/JSON report |
| `velox inspect` | Data-quality check of a log under a firm's trading calendar |
| `velox replay` | Run your actual history, in order, through the rules |
| `velox presets` | List bundled firm presets |

Every option is documented in [docs/reference.md](docs/reference.md) and in `--help`.

## What VELOX is not

- **Not a strategy or a signal.** It sizes the strategy you already have. If your trades have no
  edge, it will tell you so.
- **Not a forecast.** It shows the range of outcomes your past trades imply. Markets change, and
  edges decay: use the haircut stress test.
- **Not affiliated with any prop firm**, and not financial advice. Confirm rules on your own
  account.

## Development

```bash
uv run pytest            # unit, property, statistical, golden-rule and browser UI tests
uv run ruff check .
```

The UI tests drive the web app in headless Chromium (`uv run playwright install chromium` once).
Architecture decisions live in [docs/adr](docs/adr), and the domain vocabulary in
[GLOSSARY.md](GLOSSARY.md).

## License

[MIT](LICENSE). Use it, change it, ship it; keep the copyright notice.
