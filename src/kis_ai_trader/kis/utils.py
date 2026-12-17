from __future__ import annotations

import math

from kis_ai_trader.models import Market, OrderSide

# Mapping between KIS 3-letter quotation codes (EXCD) and 4-letter order/balance codes (OVRS_EXCG_CD)
_QUOTE_TO_ORDER_EXCHANGE = {
    "NAS": "NASD",
    "NASD": "NASD",
    "NASDAQ": "NASD",
    "NYS": "NYSE",
    "NYSE": "NYSE",
    "AMS": "AMEX",
    "AMEX": "AMEX",
    "KRX": "KRX",
    "KOSPI": "KRX",
    "KOSDAQ": "KRX",
}

_ORDER_TO_QUOTE_EXCHANGE = {
    "NAS": "NAS",
    "NASD": "NAS",
    "NASDAQ": "NAS",
    "NYS": "NYS",
    "NYSE": "NYS",
    "AMS": "AMS",
    "AMEX": "AMS",
    "KRX": "KRX",
    "KOSPI": "KRX",
    "KOSDAQ": "KRX",
}


def normalize_exchange_for_quote(market: Market, exchange: str | None) -> str:
    """Return KIS quotation exchange code (`KRX` for KR, `NAS`/`NYS`/`AMS` for US)."""
    if market == Market.KR:
        return "KRX"
    raw = (exchange or "NAS").strip().upper()
    return _ORDER_TO_QUOTE_EXCHANGE.get(raw, "NAS")


def normalize_exchange_for_order(market: Market, exchange: str | None) -> str:
    """Return KIS order/balance exchange code (`KRX` for KR, `NASD`/`NYSE`/`AMEX` for US)."""
    if market == Market.KR:
        return "KRX"
    raw = (exchange or "NASD").strip().upper()
    return _QUOTE_TO_ORDER_EXCHANGE.get(raw, "NASD")


def krx_tick_size(price: float) -> int:
    """Unified KRX (KOSPI/KOSDAQ) tick size table (effective 2023-01)."""
    if price < 2_000:
        return 1
    if price < 5_000:
        return 5
    if price < 20_000:
        return 10
    if price < 50_000:
        return 50
    if price < 200_000:
        return 100
    if price < 500_000:
        return 500
    return 1_000


def round_price_to_tick(
    market: Market,
    price: float,
    side: OrderSide | None = None,
) -> float:
    """Round an order price to the valid exchange tick increment.

    For BUY orders, rounds down to avoid exceeding intended spend unless rounding to 0.
    For SELL orders, rounds up to avoid underselling. If side is None, rounds to nearest.
    """
    if price <= 0:
        return 0.0

    if market == Market.US:
        tick = 0.01 if price >= 1.0 else 0.0001
        decimals = 2 if price >= 1.0 else 4
        if side == OrderSide.BUY:
            rounded = math.floor(price / tick) * tick
        elif side == OrderSide.SELL:
            rounded = math.ceil(price / tick) * tick
        else:
            rounded = round(price / tick) * tick
        return round(max(rounded, tick), decimals)

    tick = krx_tick_size(price)
    if side == OrderSide.BUY:
        rounded = math.floor(price / tick) * tick
    elif side == OrderSide.SELL:
        rounded = math.ceil(price / tick) * tick
    else:
        rounded = round(price / tick) * tick
    return float(max(int(rounded), tick))


def safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def safe_int(value: object, default: int = 0) -> int:
    return int(round(safe_float(value, float(default))))
