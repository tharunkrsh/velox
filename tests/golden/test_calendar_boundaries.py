"""Golden trading-day boundaries: the exact rollover instant and DST change days.

Hand-derived. A day labelled D covers [D rollover, D+1 rollover) for a morning
rollover and [D-1 rollover, D rollover) for an evening one (Topstep 17:00 CT).
US DST 2024: 10 Mar (CST->CDT), 3 Nov (CDT->CST). EU 2024: 31 Mar, 27 Oct.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from velox.domain.calendar import SessionCalendar
from velox.domain.daybook import build_daybook
from velox.domain.outcomes import Outcome
from velox.domain.rules.reference import run_path
from velox.domain.rules.spec import RulesetSpec
from velox.domain.sizing import IntratradeModel
from velox.domain.trades import TradeLog

CHICAGO = SessionCalendar(timezone="America/Chicago", rollover=dt.time(17, 0))
PRAGUE = SessionCalendar(timezone="Europe/Prague", rollover=dt.time(0, 0))


def _days(cal: SessionCalendar, *utc: str) -> list[str]:
    return [str(d) for d in cal.trading_day(pd.DatetimeIndex(utc).tz_localize("UTC"))]


@pytest.mark.parametrize(("utc", "expected"), [
    # winter (CST = UTC-6): rollover 17:00 CST = 23:00 UTC
    ("2024-01-16 22:59:59", "2024-01-16"),
    ("2024-01-16 23:00:00", "2024-01-17"),   # exactly at the rollover: the new day
    # spring-forward Sunday: 17:00 CDT = 22:00 UTC
    ("2024-03-10 21:59:59", "2024-03-10"),
    ("2024-03-10 22:00:00", "2024-03-11"),
    # 08 Mar is still CST: 22:30 UTC = 16:30 CST, before the rollover
    ("2024-03-08 22:30:00", "2024-03-08"),
    # fall-back Sunday: 17:00 CST = 23:00 UTC; 22:30 UTC is 16:30 CST
    ("2024-11-03 22:30:00", "2024-11-03"),
    ("2024-11-03 23:00:00", "2024-11-04"),
])
def test_chicago_evening_rollover_boundaries(utc, expected):
    assert _days(CHICAGO, utc) == [expected]


@pytest.mark.parametrize(("utc", "expected"), [
    ("2024-03-30 22:59:59", "2024-03-30"),   # 23:59:59 CET
    ("2024-03-30 23:00:00", "2024-03-31"),   # midnight CET, the DST day starts
    ("2024-03-31 21:59:59", "2024-03-31"),   # 23:59:59 CEST: the 23-hour day
    ("2024-03-31 22:00:00", "2024-04-01"),
    ("2024-10-26 21:59:59", "2024-10-26"),   # 23:59:59 CEST
    ("2024-10-26 22:00:00", "2024-10-27"),   # the 25-hour day starts
    ("2024-10-27 22:59:59", "2024-10-27"),   # 23:59:59 CET
    ("2024-10-27 23:00:00", "2024-10-28"),
])
def test_prague_midnight_rollover_across_dst(utc, expected):
    assert _days(PRAGUE, utc) == [expected]


DLL_SPEC = RulesetSpec.model_validate({
    "id": "dll", "name": "dll", "version": "t", "source_urls": [],
    "verified_at": "2026-01-01", "initial_balance": 50_000,
    "calendar": {"timezone": "America/Chicago", "rollover": "17:00"},
    "phases": [{"name": "P1",
                "floors": [{"type": "daily_loss_limit", "amount": 500},
                           {"type": "static_max_loss", "amount": 2000}],
                "pass_conditions": [{"type": "profit_target", "amount": 3000}]}],
})


def _replay(*close_utc: str, pnl: float = -300.0):
    close = pd.DatetimeIndex(close_utc).tz_localize("UTC")
    log = TradeLog(open_time=close - pd.Timedelta(minutes=5), close_time=close,
                   symbol=np.full(len(close), "MES", dtype=object), units=np.ones(len(close)),
                   pnl=np.full(len(close), pnl), risk=np.full(len(close), np.nan),
                   mae=np.full(len(close), np.nan))
    book = build_daybook(log, DLL_SPEC.calendar, IntratradeModel.REALIZED)
    days = [(book.pnl_per_unit[book.day_slice(d)], book.adverse_per_unit[book.day_slice(d)],
             book.units[book.day_slice(d)]) for d in range(book.n_days)]
    return book, run_path(DLL_SPEC, days)


def test_daily_loss_resets_exactly_at_the_dst_shifted_rollover():
    # spring-forward Sunday: 16:59:59 CDT and 17:00:00 CDT are different trading days,
    # so two -300 losses never share one 500 daily limit
    book, r = _replay("2024-03-10 21:59:59", "2024-03-10 22:00:00")
    assert book.n_days == 2
    assert r.outcome is Outcome.INCOMPLETE


def test_daily_loss_counts_trades_on_the_same_side_of_the_rollover():
    # 21:59:59 and 22:30 UTC on 8 Mar are 15:59:59 / 16:30 CST: one trading day, -600
    book, r = _replay("2024-03-08 21:59:59", "2024-03-08 22:30:00")
    assert book.n_days == 1
    assert r.outcome is Outcome.FAIL_DAILY_LOSS
