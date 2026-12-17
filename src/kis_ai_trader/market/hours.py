from __future__ import annotations

from datetime import datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

from kis_ai_trader.models import Market

KST = ZoneInfo("Asia/Seoul")
US_EASTERN = ZoneInfo("America/New_York")

KR_OPEN = time(9, 0)
KR_CLOSE = time(15, 30)
US_OPEN = time(9, 30)
US_CLOSE = time(16, 0)


def is_market_open(market: Market, now: datetime | None = None) -> bool:
    """Return True if regular trading session is currently open for KR or US."""
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    if market == Market.KR:
        local = ref.astimezone(KST)
        if local.weekday() >= 5:
            return False
        return KR_OPEN <= local.time() <= KR_CLOSE

    local = ref.astimezone(US_EASTERN)
    if local.weekday() >= 5:
        return False
    return US_OPEN <= local.time() <= US_CLOSE


def get_market_status(market: Market, now: datetime | None = None) -> dict[str, Any]:
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    tz = KST if market == Market.KR else US_EASTERN
    local = ref.astimezone(tz)
    open_now = is_market_open(market, ref)
    session = "09:00~15:30 KST" if market == Market.KR else "09:30~16:00 ET"
    return {
        "market": market.value,
        "is_open": open_now,
        "label": "정규장 개장중" if open_now else "장 마감",
        "local_time": local.strftime("%Y-%m-%d %H:%M %Z"),
        "session_hours": session,
    }


def get_all_market_statuses(now: datetime | None = None) -> dict[str, dict[str, Any]]:
    return {
        "KR": get_market_status(Market.KR, now=now),
        "US": get_market_status(Market.US, now=now),
    }
