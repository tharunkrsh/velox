"""``SimulationResult``: the single canonical payload of a simulation run.

The CLI writes it as JSON, the HTML tearsheet is rendered from it, and the
Phase 3 API will return it unchanged, so every surface shows the same numbers.
It contains no timestamps or timings, so the same inputs and seed produce
byte-identical JSON.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from velox.domain.leverage import LeverageLimits
from velox.domain.rules.spec import FundedStartState
from velox.domain.stats import PnlSummary
from velox.ingest.quality import DataQualityReport

SCHEMA_VERSION = "1.4"  # 1.1: RunConfig.preset_sha256 / trades_sha256; 1.2: RunConfig.start;
# 1.3: SimulationResult.funded (funded-account outlook), RunConfig.monthly_fee;
# 1.4: RunConfig.leverage / leverage_k_max


class _M(BaseModel):
    model_config = ConfigDict(frozen=True)


class Prob(_M):
    """Point estimate with a 95% Wilson score interval."""

    p: float
    lo: float
    hi: float
    n: int


class MultiplierStats(_M):
    k: float
    # evaluation
    p_pass: Prob
    p_fail_daily_loss: Prob
    p_fail_max_loss: Prob
    p_timeout: Prob
    p_consistency_delay: Prob        # passed, but later than the day the target was first hit
    mean_delay_days: float | None    # among delayed passes
    days_to_pass_p50: float | None
    days_to_pass_p90: float | None
    fail_rules: dict[str, float]     # share of all paths failing on each rule type
    # funded stage
    p_payout: Prob                   # at least one payout within the funded horizon
    p_funded_breach: Prob            # passed the evaluation, then breached while funded
    mean_payouts: float              # mean number of payouts per path
    mean_net_payout: float           # E[trader payouts + fee refund], 0 for failed paths
    # economics
    ev: float                        # mean_net_payout - fee - p_pass * activation_fee
                                     #   - expected monthly fees
    ev_lo: float                     # 95% CI (normal approximation)
    ev_hi: float
    breakeven_funded_payout: float | None  # fee / p_pass + activation_fee


class StressPoint(_M):
    k: float
    p_pass: Prob
    ev: float


class StressCase(_M):
    haircut: float                   # fraction of mean trade P&L removed
    grid: list[StressPoint]
    recommended_k: float
    at_base_recommendation: StressPoint
    at_current: StressPoint


class Recommendation(_M):
    k: float
    k_current: float
    ev: float
    ev_current: float
    p_pass: Prob
    p_pass_current: Prob
    risk_per_trade_current: float | None   # median historical risk per trade
    risk_per_trade_recommended: float | None
    rationale: list[str]


class FanChart(_M):
    k: float
    label: str
    days: list[int]
    quantiles: dict[str, list[float]]  # "p5", "p25", "p50", "p75", "p95" per day
    samples: list[list[float]]         # a few individual balance paths


class RulesetInfo(_M):
    id: str
    name: str
    version: str
    verified_at: str
    source_urls: list[str]
    needs_verification: list[str]
    notes: list[str]
    initial_balance: float
    phases: list[str]
    phase_targets: list[float]       # profit target of each phase (amount above start)
    funded: str | None
    funded_start_balance: float | None
    profit_split: float | None


class RunConfig(_M):
    n_paths: int
    seed: int
    # reproducibility manifest: (velox_version, preset_sha256, trades_sha256, this
    # config) determines the result exactly
    preset_sha256: str
    trades_sha256: str
    multipliers: list[float]
    resampler: str
    block_len: float
    max_eval_days: int
    funded_days: int
    payout_cap: float | None
    challenge_fee: float
    activation_fee: float
    fee_refund_on_first_payout: bool
    haircuts: list[float]
    unit_step: float | None
    max_units: float | None
    intratrade: str
    # subscription charged every ``trading_days_per_month`` trading days the account is open
    monthly_fee: float = 0.0
    trading_days_per_month: int = 21
    # the existing funded account the run resumed (None = a fresh evaluation, or a fresh
    # funded account for an instant-funded preset)
    start: FundedStartState | None = None
    # broker leverage limits applied to each trade's size, and the largest multiplier at
    # which none of them cuts a trade (None = no limits given)
    leverage: LeverageLimits | None = None
    leverage_k_max: float | None = None


class FundedSizeRisk(_M):
    k: float
    p_breach_before_payout: Prob     # breached before taking a payout in the horizon
    p_payout: Prob                   # took at least one payout in the horizon
    ev: float


class SafeSize(_M):
    """Largest size whose breach-before-payout risk is at most ``max_breach_risk``
    (judged on the upper end of its 95% interval). ``k`` None = no simulated size is."""

    max_breach_risk: float
    k: float | None
    at_grid_edge: bool = False       # k is the largest size simulated: larger may also be
    risk_per_trade: float | None     # median historical risk per trade x k, when known


class FundedOutlook(_M):
    """What happens next to an account that is already funded (runs that start
    funded: an instant-funded preset or a resumed account). Probabilities are over
    all simulated paths at size ``k`` within the funded horizon."""

    k: float
    payouts_taken_before: int        # payouts already taken when the run starts
    p_next_payout: Prob              # reach the next payout (the first one in the horizon)
    p_breach_before_payout: Prob     # breach before that payout
    p_breach: Prob                   # breach at any point in the horizon
    p_survive: Prob                  # still open and intact at the end of the horizon
    p_retired: Prob                  # took the last payout the policy allows
    mean_payouts: float              # expected number of payouts in the horizon
    mean_gross_payouts: float        # expected gross amount withdrawn
    mean_trader_payouts: float       # expected amount to the trader (after the split)
    mean_monthly_fees: float         # expected subscription fees paid in the horizon
    next_payout_gross_p50: float | None  # median gross size of the next payout, when paid
    days_to_next_payout: dict[str, float] | None  # p10..p90 trading days, among paid paths
    p_paid_by_day: list[float]       # P(next payout taken by funded trading day d), d = 1..
    breach_reasons: dict[str, float]  # share of all paths breached by each rule type
    by_size: list[FundedSizeRisk]
    safe_sizes: list[SafeSize]


class InputSummary(_M):
    quality: DataQualityReport
    trades: PnlSummary
    days: PnlSummary


class SimulationResult(_M):
    schema_version: str = SCHEMA_VERSION
    velox_version: str
    ruleset: RulesetInfo
    config: RunConfig
    inputs: InputSummary
    grid: list[MultiplierStats]
    recommendation: Recommendation
    stress: list[StressCase]
    fans: list[FanChart]
    funded: FundedOutlook | None = None  # runs that start funded
    warnings: list[str]
    disclaimers: list[str]
