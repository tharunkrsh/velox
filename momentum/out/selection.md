# In-sample selection (2008-01-01 .. 2019-12-31), decided BEFORE any holdout run

Rule (fixed in advance): score = Sharpe - 0.5 x (5% trailing-drawdown breaches per year, intraday equity, base risk 0.25%/trade). Highest score = PRIMARY.

Data loaded with load_market(end='2019-12-31'). Blend = the three frozen variants as sleeves, each at 1/3 of base risk with every limit scaled by 1/3 (aggregate caps unchanged).

| candidate | sharpe | ann_ret | ann_vol | maxdd_close | maxdd_intraday | trail5_breaches | breaches_per_yr | pos_months | worst_month | breach126 | score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| breakout | 0.24 | 0.71% | 2.85% | 7.08% | 7.26% | 2 | 0.167 | 43.1% | -1.55% | 0.0% | 0.1566 |
| tsmom | -0.019 | -0.04% | 1.79% | 6.78% | 6.88% | 2 | 0.167 | 45.8% | -1.16% | 0.0% | -0.1028 |
| trend_regime | 0.061 | 0.16% | 2.49% | 8.69% | 8.93% | 3 | 0.25 | 46.5% | -1.60% | 1.5% | -0.0643 |
| blend | 0.139 | 0.28% | 1.92% | 6.44% | 6.61% | 1 | 0.083 | 45.1% | -1.15% | 0.0% | 0.0976 |

**PRIMARY: breakout**
