# VELOX results for the primary (breakout), preset samuel-instant-100k, start balance 99,953.90, fee 0, monthly fee 190, 10,000 paths

## velox_breakout_full_portfolio_incl_is_252d

VELOX EV-max k = 1.5 (EV -871); EV at k=1 -1,814. Largest size with breach-before-payout risk under 5%: x0.8. Largest size with breach-before-payout risk under 10%: x0.9. Largest size with breach-before-payout risk under 20%: x1.1.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 5.7% | 0.0% | 0.0% | 0.14 | -2,259 |
| 0.6 | 0.150% | 11.1% | 0.3% | 0.4% | 0.29 | -2,222 |
| 0.7 | 0.175% | 16.8% | 1.2% | 1.6% | 0.47 | -2,161 |
| 0.8 | 0.200% | 21.8% | 3.6% | 4.7% | 0.65 | -2,073 |
| 0.9 | 0.225% | 26.8% | 6.5% | 8.9% | 0.84 | -1,958 |
| 1.0 | 0.250% | 30.9% | 10.4% | 14.9% | 1.01 | -1,814 |
| 1.1 | 0.275% | 34.3% | 14.8% | 21.8% | 1.15 | -1,651 |
| 1.2 | 0.300% | 37.1% | 19.2% | 29.4% | 1.25 | -1,462 |
| 1.5 | 0.375% | 40.7% | 32.7% | 51.1% | 1.39 | -871 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_mtm_126d

VELOX EV-max k = 3.0 (EV +472); EV at k=1 -1,060. Largest size with breach-before-payout risk under 5%: x1.1. Largest size with breach-before-payout risk under 10%: x1.3. Largest size with breach-before-payout risk under 20%: x1.7.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 1.0% | 0.0% | 0.0% | 0.02 | -1,138 |
| 0.6 | 0.150% | 1.9% | 0.0% | 0.0% | 0.03 | -1,132 |
| 0.7 | 0.175% | 3.8% | 0.0% | 0.0% | 0.06 | -1,124 |
| 0.8 | 0.200% | 6.2% | 0.2% | 0.2% | 0.11 | -1,110 |
| 0.9 | 0.225% | 9.0% | 0.6% | 0.7% | 0.16 | -1,089 |
| 1.0 | 0.250% | 12.7% | 1.7% | 1.9% | 0.24 | -1,060 |
| 1.1 | 0.275% | 16.3% | 3.0% | 3.6% | 0.32 | -1,024 |
| 1.2 | 0.300% | 19.5% | 4.8% | 6.0% | 0.40 | -977 |
| 1.5 | 0.375% | 25.8% | 12.5% | 16.4% | 0.55 | -783 |
| 2.0 | 0.500% | 29.8% | 28.8% | 38.3% | 0.65 | -362 |
| 3.0 | 0.750% | 29.8% | 55.1% | 72.5% | 0.62 | +472 |

Warnings: 9749 trades overlap an earlier open trade. VELOX v1 treats trades as sequential, which understates floating drawdown when positions are held concurrently.; No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_portfolio_126d

VELOX EV-max k = 3.0 (EV +462); EV at k=1 -1,059. Largest size with breach-before-payout risk under 5%: x1.1. Largest size with breach-before-payout risk under 10%: x1.3. Largest size with breach-before-payout risk under 20%: x1.6.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 1.0% | 0.0% | 0.0% | 0.02 | -1,138 |
| 0.6 | 0.150% | 1.9% | 0.0% | 0.0% | 0.03 | -1,132 |
| 0.7 | 0.175% | 3.8% | 0.0% | 0.0% | 0.06 | -1,124 |
| 0.8 | 0.200% | 6.2% | 0.2% | 0.3% | 0.11 | -1,110 |
| 0.9 | 0.225% | 9.0% | 0.8% | 0.9% | 0.16 | -1,089 |
| 1.0 | 0.250% | 12.7% | 1.9% | 2.2% | 0.24 | -1,059 |
| 1.1 | 0.275% | 16.3% | 3.5% | 4.2% | 0.32 | -1,022 |
| 1.2 | 0.300% | 19.5% | 5.6% | 7.1% | 0.40 | -973 |
| 1.5 | 0.375% | 25.8% | 14.3% | 18.9% | 0.55 | -773 |
| 2.0 | 0.500% | 29.7% | 32.1% | 43.2% | 0.64 | -336 |
| 3.0 | 0.750% | 28.6% | 59.6% | 78.7% | 0.57 | +462 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_portfolio_126d_regime

VELOX EV-max k = 2.0 (EV -348); EV at k=1 -1,072. Largest size with breach-before-payout risk under 5%: x1.1. Largest size with breach-before-payout risk under 10%: x1.3. Largest size with breach-before-payout risk under 20%: x1.5.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 0.5% | 0.0% | 0.0% | 0.01 | -1,139 |
| 0.6 | 0.150% | 1.6% | 0.0% | 0.0% | 0.02 | -1,136 |
| 0.7 | 0.175% | 3.1% | 0.1% | 0.1% | 0.05 | -1,130 |
| 0.8 | 0.200% | 5.7% | 0.4% | 0.4% | 0.10 | -1,118 |
| 0.9 | 0.225% | 8.9% | 1.1% | 1.1% | 0.16 | -1,100 |
| 1.0 | 0.250% | 12.7% | 2.1% | 2.4% | 0.23 | -1,072 |
| 1.1 | 0.275% | 16.1% | 3.9% | 4.4% | 0.31 | -1,034 |
| 1.2 | 0.300% | 19.2% | 6.0% | 7.2% | 0.38 | -986 |
| 1.5 | 0.375% | 25.3% | 15.5% | 19.6% | 0.54 | -779 |
| 2.0 | 0.500% | 28.9% | 33.5% | 43.2% | 0.63 | -348 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_portfolio_252d

VELOX EV-max k = 2.0 (EV -48); EV at k=1 -1,839. Largest size with breach-before-payout risk under 5%: x0.8. Largest size with breach-before-payout risk under 10%: x0.9. Largest size with breach-before-payout risk under 20%: x1.1.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 6.0% | 0.1% | 0.1% | 0.15 | -2,257 |
| 0.6 | 0.150% | 10.1% | 0.4% | 0.5% | 0.26 | -2,218 |
| 0.7 | 0.175% | 14.5% | 1.6% | 1.8% | 0.40 | -2,163 |
| 0.8 | 0.200% | 19.1% | 3.7% | 4.6% | 0.57 | -2,082 |
| 0.9 | 0.225% | 24.1% | 7.1% | 9.4% | 0.74 | -1,973 |
| 1.0 | 0.250% | 28.9% | 11.1% | 15.5% | 0.93 | -1,839 |
| 1.1 | 0.275% | 33.3% | 15.4% | 22.4% | 1.09 | -1,684 |
| 1.2 | 0.300% | 36.6% | 20.1% | 30.3% | 1.23 | -1,506 |
| 1.5 | 0.375% | 41.5% | 32.5% | 51.6% | 1.43 | -928 |
| 2.0 | 0.500% | 41.7% | 47.9% | 77.0% | 1.34 | -48 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_portfolio_252d_regime

VELOX EV-max k = 1.5 (EV -943); EV at k=1 -1,863. Largest size with breach-before-payout risk under 5%: x0.8. Largest size with breach-before-payout risk under 10%: x0.9. Largest size with breach-before-payout risk under 20%: x1.1.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 5.0% | 0.1% | 0.1% | 0.11 | -2,265 |
| 0.6 | 0.150% | 9.0% | 0.5% | 0.6% | 0.24 | -2,234 |
| 0.7 | 0.175% | 14.1% | 1.8% | 2.1% | 0.39 | -2,181 |
| 0.8 | 0.200% | 19.7% | 4.2% | 5.1% | 0.57 | -2,103 |
| 0.9 | 0.225% | 24.9% | 7.6% | 9.7% | 0.76 | -1,998 |
| 1.0 | 0.250% | 29.8% | 11.5% | 15.7% | 0.96 | -1,863 |
| 1.1 | 0.275% | 33.8% | 15.9% | 22.9% | 1.13 | -1,705 |
| 1.2 | 0.300% | 37.0% | 19.9% | 29.9% | 1.27 | -1,529 |
| 1.5 | 0.375% | 41.1% | 33.1% | 51.9% | 1.44 | -943 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_portfolio_504d

VELOX EV-max k = 1.5 (EV -803); EV at k=1 -2,742. Largest size with breach-before-payout risk under 5%: x0.6. Largest size with breach-before-payout risk under 10%: x0.6. Largest size with breach-before-payout risk under 20%: x0.8.

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 20.6% | 1.3% | 1.6% | 0.92 | -4,391 |
| 0.6 | 0.150% | 27.1% | 4.5% | 6.2% | 1.28 | -4,201 |
| 0.7 | 0.175% | 33.0% | 9.8% | 14.1% | 1.64 | -3,927 |
| 0.8 | 0.200% | 38.2% | 15.6% | 24.2% | 1.97 | -3,583 |
| 0.9 | 0.225% | 43.0% | 21.4% | 35.4% | 2.26 | -3,172 |
| 1.0 | 0.250% | 46.7% | 26.5% | 46.1% | 2.51 | -2,742 |
| 1.1 | 0.275% | 49.6% | 31.1% | 56.8% | 2.66 | -2,309 |
| 1.2 | 0.300% | 51.3% | 35.2% | 66.7% | 2.73 | -1,875 |
| 1.5 | 0.375% | 51.4% | 43.7% | 85.1% | 2.56 | -803 |

Warnings: No per-trade risk column: risk-per-trade sizing advice is in units only.

## velox_breakout_oos_roundtrips_stopbound_126d

VELOX EV-max k = 2.0 (EV +1,136); EV at k=1 -180. Largest size with breach-before-payout risk under 5%: x0.6 (about 150 risk per trade). Largest size with breach-before-payout risk under 10%: x0.7 (about 175 risk per trade). Largest size with breach-before-payout risk under 20%: x0.8 (about 200 risk per trade).

| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |
|---|---|---|---|---|---|---|
| 0.5 | 0.125% | 15.0% | 1.2% | 1.4% | 0.29 | -935 |
| 0.6 | 0.150% | 16.1% | 4.3% | 5.1% | 0.32 | -809 |
| 0.7 | 0.175% | 16.9% | 9.2% | 10.5% | 0.34 | -668 |
| 0.8 | 0.200% | 17.4% | 15.3% | 17.5% | 0.35 | -513 |
| 0.9 | 0.225% | 17.5% | 22.4% | 25.4% | 0.35 | -349 |
| 1.0 | 0.250% | 17.5% | 29.5% | 33.2% | 0.34 | -180 |
| 1.1 | 0.275% | 17.5% | 36.6% | 41.0% | 0.34 | -12 |
| 1.2 | 0.300% | 17.3% | 42.3% | 47.6% | 0.33 | +148 |
| 1.5 | 0.375% | 16.7% | 55.7% | 62.7% | 0.31 | +593 |
| 2.0 | 0.500% | 15.1% | 67.9% | 76.9% | 0.27 | +1,136 |

Warnings: 416 trades overlap an earlier open trade. VELOX v1 treats trades as sequential, which understates floating drawdown when positions are held concurrently.
