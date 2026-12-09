"""Performance and prop-rule diagnostics for engine.Results (all on the constant $100k base)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import COSTS, BASE_EQUITY

TRAIL = 0.05          # 5% max loss trailing the closed balance
DAILY_LIMIT = 0.03    # 3% daily loss limit (preset assumption, unconfirmed)


def _intraday_low(res) -> pd.Series:
    """Conservative intraday equity low per day: prior close equity minus the sum of every
    open segment's MAE that day (assumes all adverse extremes coincide)."""
    d = res.daily
    eq = BASE_EQUITY + d["pnl"].cumsum()
    prev = eq.shift(1).fillna(BASE_EQUITY)
    if len(res.segments):
        mae = res.segments.groupby("date")["mae"].sum().reindex(d.index).fillna(0.0)
    else:
        mae = pd.Series(0.0, index=d.index)
    return np.minimum(prev - mae, eq)


def trailing_events(eq: pd.Series, low: pd.Series | None = None, dd: float = TRAIL,
                    base: float = BASE_EQUITY) -> int:
    """Count separate peak-to-trough drawdowns deeper than ``dd * base`` dollars. After an
    event the peak resets to that day's close (a fresh account at the same level)."""
    low = eq if low is None else low
    peak, n = base, 0
    for e, lo in zip(eq.to_numpy(), low.to_numpy()):
        if lo <= peak - dd * base:
            n += 1
            peak = e
        else:
            peak = max(peak, e)
    return n


def first_breach(eq: pd.Series, low: pd.Series, start_eq: float = BASE_EQUITY,
                 dd: float = TRAIL, lock: float = BASE_EQUITY) -> int | None:
    """Trading days until the account's trailing max-loss floor is hit, starting from
    ``start_eq`` (floor = min(peak - dd*base, lock); trails the CLOSED equity peak).
    None if never breached."""
    eqv = eq.to_numpy() - eq.iloc[0] + start_eq   # rebase is done by the caller
    lov = low.to_numpy() - eq.iloc[0] + start_eq
    peak = start_eq
    for i, (e, lo) in enumerate(zip(eqv, lov)):
        floor = min(peak - dd * BASE_EQUITY, lock)
        if lo <= floor:
            return i + 1
        peak = max(peak, e)
    return None


START_BALANCE = 99_953.90   # live account balance; closed-balance peak so far = 100,000


def start_date_sweep(res, horizons=(126, 252, 504), step: int = 1,
                     start_balance: float = START_BALANCE, start_peak: float = BASE_EQUITY) -> dict:
    """Open the live account (balance ``start_balance``, closed-balance peak ``start_peak``,
    so the floor starts at ~95,000) on EVERY ``step``-th trading day of the backtest and
    replay the actual daily P&L. Share of starts whose trailing floor (peak - 5%, locking
    at 100,000) is breached on intraday equity within each horizon, plus median P&L.
    Note: no payout / floor-lock-after-payout logic here (VELOX models that)."""
    d = res.daily
    pnl = d["pnl"].to_numpy()
    low = _intraday_low(res)
    eq = BASE_EQUITY + d["pnl"].cumsum()
    lowoff = (low.to_numpy() - eq.to_numpy())      # intraday excursion below the close (<= 0)
    out = {}
    for h in horizons:
        breaches, pl = [], []
        for s in range(0, len(pnl) - h + 1, step):
            e = start_balance + np.cumsum(pnl[s:s + h])
            lo = e + lowoff[s:s + h]
            peak = np.maximum.accumulate(np.r_[start_peak, e])[:-1]   # peak BEFORE each day
            floor = np.minimum(peak - TRAIL * BASE_EQUITY, BASE_EQUITY)
            breaches.append(bool((lo <= floor).any()))
            pl.append(e[-1] - start_balance)
        out[f"breach_rate_{h}d"] = float(np.mean(breaches)) if breaches else float("nan")
        out[f"median_pnl_{h}d"] = float(np.median(pl)) if pl else float("nan")
        out[f"n_starts_{h}d"] = len(breaches)
    return out


def summarize(res) -> dict:
    d = res.daily
    if d.empty:
        return {}
    pnl = d["pnl"]
    r = pnl / BASE_EQUITY
    eq = BASE_EQUITY + pnl.cumsum()
    low = _intraday_low(res)
    yrs = max((d.index[-1] - d.index[0]).days / 365.25, 1e-9)
    end = eq.iloc[-1]
    ann = 252
    sd = r.std(ddof=0)
    dn = np.sqrt((np.minimum(r, 0) ** 2).mean())
    peak = eq.cummax().clip(lower=BASE_EQUITY)
    dd = peak - eq
    dd_low = peak.shift(1).fillna(BASE_EQUITY).clip(lower=BASE_EQUITY) - low
    monthly = pnl.groupby(d.index.to_period("M")).sum()
    rt = res.roundtrips
    seg = res.segments
    traded_notional = float(2 * rt["notional"].sum()) if len(rt) else 0.0
    out = {
        "strategy": res.strategy_name,
        "start": str(d.index[0].date()), "end": str(d.index[-1].date()), "years": round(yrs, 2),
        "total_pnl": float(pnl.sum()),
        "cagr_on_100k": float((end / BASE_EQUITY) ** (1 / yrs) - 1) if end > 0 else float("nan"),
        "ann_return_simple": float(pnl.sum() / BASE_EQUITY / yrs),
        "ann_vol": float(sd * np.sqrt(ann)),
        "sharpe": float(r.mean() / sd * np.sqrt(ann)) if sd > 0 else float("nan"),
        "sortino": float(r.mean() / dn * np.sqrt(ann)) if dn > 0 else float("nan"),
        "max_dd_usd": float(dd.max()),
        "max_dd_pct_of_100k": float(dd.max() / BASE_EQUITY),
        "max_dd_intraday_usd": float(dd_low.max()),
        "trail5_events_close": trailing_events(eq),
        "trail5_events_intraday": trailing_events(eq, low),
        "days_to_first_trail5_breach": first_breach(eq, low),
        "daily_loss_gt3pct_days": int(((low - eq.shift(1).fillna(BASE_EQUITY)) <= -DAILY_LIMIT * BASE_EQUITY).sum()),
        "worst_day_usd": float(pnl.min()),
        "pct_positive_months": float((monthly > 0).mean()),
        "avg_monthly_return": float(monthly.mean() / BASE_EQUITY),
        "median_monthly_return": float(monthly.median() / BASE_EQUITY),
        "worst_month_return": float(monthly.min() / BASE_EQUITY),
        "monthly_vol": float(monthly.std(ddof=0) / BASE_EQUITY),
        "trades": int(len(rt)),
        "trades_per_year": float(len(rt) / yrs),
        "win_rate": float((rt["pnl"] > 0).mean()) if len(rt) else float("nan"),
        "avg_R": float((rt["pnl"] / rt["risk"].clip(lower=1)).mean()) if len(rt) else float("nan"),
        "turnover_x_per_year": float(traded_notional / BASE_EQUITY / yrs),
        "cost_drag_per_year": float(d["costs"].sum() / BASE_EQUITY / yrs),
        "gross_per_year": float(d["gross"].sum() / BASE_EQUITY / yrs),
        "avg_open_positions": float(d["n_open"].mean()),
        "avg_open_risk_pct": float(d["open_risk"].mean() / BASE_EQUITY),
        "max_margin_pct": float(d["margin"].max() / BASE_EQUITY),
        "pct_days_flat": float((d["n_open"] == 0).mean()),
    }
    if len(seg):
        by_sym = seg.groupby("symbol")["pnl"].sum()
        out["pnl_by_symbol"] = {k: round(float(v), 0) for k, v in by_sym.sort_values().items()}
        cl = seg["symbol"].map(lambda s: COSTS[s]["cluster"])
        out["pnl_by_cluster"] = {k: round(float(v), 0) for k, v in seg.groupby(cl)["pnl"].sum().sort_values().items()}
        out["pnl_by_year"] = {int(k): round(float(v), 0) for k, v in pnl.groupby(d.index.year).sum().items()}
    if len(res.events):
        out["order_events"] = res.events["event"].value_counts().to_dict()
    out.update(start_date_sweep(res))
    return out


def format_summary(s: dict) -> str:
    lines = []
    for k, v in s.items():
        if isinstance(v, float):
            if any(x in k for x in ("pct", "return", "cagr", "vol", "rate", "drag", "per_year")) and abs(v) < 5 and "trades" not in k and "turnover" not in k:
                lines.append(f"{k:32s} {v:8.2%}")
            else:
                lines.append(f"{k:32s} {v:12,.2f}")
        else:
            lines.append(f"{k:32s} {v}")
    return "\n".join(lines)
