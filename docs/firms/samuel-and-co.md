# Samuel & Co Trading presets

Rules checked on 2026-11-30 against samuelandcotrading.com (the Get Funded page, the Get Funded
Programme Agreement and its Appendix A, the Instant Funding Trader Agreement and the Jan 2026
info packs). Each preset lists its sources and open questions.

| Preset | Evaluation | Daily loss | Max loss | Payouts |
|---|---|---|---|---|
| `samuel-instant-*` (5K-100K) | none | 3% | 5% trailing the closed balance, locks at the start; locks at the start on the first payout | 3% buffer stays in; best day <= 25% of lifetime profit; first on demand, then every 21 trading days |
| `samuel-qualified-*` (25K-100K) | none | 3% | as Instant | as Instant, every 10 trading days (14 calendar days) |
| `samuel-advanced-*` (250K, 400K) | 10% target | 5% | 6% static; locks at the start on the first payout | first on demand, then every 21 trading days |

All pay 80%, and the trading day rolls at 17:00 New York time. Fees are in GBP on the site:
convert them to USD for `--fee` / `--monthly-fee`.

Open questions (also listed in each preset):

- The payout cadence after the first payout is 30 days on one official page and 14 on two
  others. The Instant presets use about 30 days; change `min_days_since_payout` to 10 for 14.
- Is the daily loss % of the starting balance (modelled) or of the day's reference level
  (`pct_of: day_start`)?
- Does floating P&L count against the max loss (modelled: yes)?
- Advanced: the payout request policy (withdraw only profit above a 3% cushion, at least 1% of
  the account per request) is a VELOX assumption, not a firm rule. Withdrawing all profit would
  breach. Whether the funded account continues from the passed balance is not published.
- Not modelled: the 30-day inactivity breach, the 3-minute news blackout, and positions held
  over the 17:00 rollover.

VELOX is not affiliated with any prop firm. Firm rules change often, so confirm them on your
own account. Nothing here is financial advice.
