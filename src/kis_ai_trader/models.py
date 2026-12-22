from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Market(str, Enum):
    KR = "KR"
    US = "US"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class TradeAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderStatus(str, Enum):
    DRY_RUN = "DRY_RUN"
    SUBMITTED = "SUBMITTED"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class CashFlowType(str, Enum):
    DEPOSIT = "DEPOSIT"
    WITHDRAWAL = "WITHDRAWAL"


class CashFlowItem(BaseModel):
    id: int | None = None
    flow_date: str
    flow_type: CashFlowType
    currency: str = "KRW"
    amount: float = Field(gt=0)
    fx_rate: float = Field(default=1.0, gt=0)
    amount_krw: float = Field(gt=0)
    apply_to_daily_baseline: bool = True
    note: str = ""
    created_at: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def signed_amount_krw(self) -> float:
        return round(self.amount_krw if self.flow_type == CashFlowType.DEPOSIT else -self.amount_krw, 2)


class WatchlistItem(BaseModel):
    id: int | None = None
    market: Market
    symbol: str
    exchange: str = "KRX"
    name: str = ""
    enabled: bool = True


class WatchlistMa60Status(str, Enum):
    ABOVE = "ABOVE"      # >= 0% (상회)
    NEAR = "NEAR"        # -3% <= gap < 0% (근접)
    BELOW = "BELOW"      # < -3% (하단)
    UNKNOWN = "UNKNOWN"  # 미스캔 또는 60일 데이터 부족


class WatchlistSwingStatus(str, Enum):
    ENTRY_ALLOWED = "ENTRY_ALLOWED"  # close > ma20 and ma20 > ma60 (진입 가능(정배열))
    HOLD_ONLY = "HOLD_ONLY"          # close > ma20 and ma20 <= ma60 (보유만 가능(비정배열))
    WATCH = "WATCH"                  # close <= ma20 (관망(청산·하단))
    UNKNOWN = "UNKNOWN"              # 미스캔 또는 이동평균 데이터 부족


class WatchlistMa60Snapshot(BaseModel):
    id: int | None = None
    scan_date: str
    market: Market
    symbol: str
    exchange: str = "KRX"
    name: str = ""
    latest_bar_date: str = ""
    close_price: float = 0.0
    ma20: float | None = None
    ma60: float | None = None
    ma60_gap_pct: float | None = None
    ma60_status: WatchlistMa60Status = WatchlistMa60Status.UNKNOWN
    swing_status: WatchlistSwingStatus = WatchlistSwingStatus.UNKNOWN
    is_aligned: bool | None = None
    atr_14: float | None = None
    return_1d_pct: float | None = None
    return_5d_pct: float | None = None
    return_20d_pct: float | None = None
    scanned_at: str = Field(default_factory=utc_now_iso)


def is_ma_aligned(close_price: float, ma20: float | None, ma60: float | None) -> bool | None:
    if close_price <= 0 or ma20 is None or ma60 is None or ma20 <= 0 or ma60 <= 0:
        return None
    return bool(close_price > ma20 and ma20 > ma60)


def classify_swing_status(
    close_price: float,
    ma20: float | None,
    ma60: float | None,
) -> WatchlistSwingStatus:
    """Classify candidate under Simple Swing A 3-tier status."""
    if close_price <= 0 or ma20 is None or ma20 <= 0:
        return WatchlistSwingStatus.UNKNOWN
    if close_price <= ma20:
        return WatchlistSwingStatus.WATCH
    if ma60 is None or ma60 <= 0:
        return WatchlistSwingStatus.UNKNOWN
    if ma20 > ma60:
        return WatchlistSwingStatus.ENTRY_ALLOWED
    return WatchlistSwingStatus.HOLD_ONLY


def classify_ma60_gap(close_price: float, ma60: float | None) -> tuple[float | None, WatchlistMa60Status]:
    if close_price <= 0 or ma60 is None or ma60 <= 0:
        return None, WatchlistMa60Status.UNKNOWN
    gap_pct = round((close_price / ma60 - 1.0) * 100.0, 2)
    if gap_pct >= 0.0:
        return gap_pct, WatchlistMa60Status.ABOVE
    if gap_pct >= -3.0:
        return gap_pct, WatchlistMa60Status.NEAR
    return gap_pct, WatchlistMa60Status.BELOW


class Quote(BaseModel):
    market: Market
    symbol: str
    exchange: str
    name: str = ""
    price: float
    change: float = 0.0
    change_pct: float = 0.0
    volume: int = 0
    open_price: float = 0.0
    high_price: float = 0.0
    low_price: float = 0.0
    prev_close: float = 0.0
    currency: str = "KRW"
    timestamp: str = Field(default_factory=utc_now_iso)


class OHLCVBar(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class TechnicalSummary(BaseModel):
    market: Market
    symbol: str
    exchange: str
    latest_date: str
    latest_close: float
    return_1d_pct: float | None = None
    return_5d_pct: float | None = None
    return_20d_pct: float | None = None
    sma_5: float | None = None
    sma_20: float | None = None
    sma_60: float | None = None
    ema_12: float | None = None
    ema_26: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    bb_upper: float | None = None
    bb_mid: float | None = None
    bb_lower: float | None = None
    bb_pct_b: float | None = None
    atr_14: float | None = None
    volume_ratio_20d: float | None = None
    high_20d: float | None = None
    low_20d: float | None = None
    trend_summary: str = ""
    recent_bars: list[OHLCVBar] = Field(default_factory=list)


class NewsItem(BaseModel):
    title: str
    source: str = ""
    published: str = ""
    link: str = ""


class Position(BaseModel):
    market: Market
    symbol: str
    exchange: str
    name: str = ""
    quantity: int
    avg_price: float
    current_price: float
    eval_amount: float
    profit_loss: float
    profit_loss_pct: float
    currency: str = "KRW"


class PositionTarget(BaseModel):
    market: Market
    symbol: str
    take_profit_price: float | None = Field(default=None, gt=0)
    stop_loss_price: float | None = Field(default=None, gt=0)
    exit_reference_price: float | None = Field(default=None, gt=0)
    source: Literal["manual", "ai"] = "manual"
    updated_at: str = Field(default_factory=utc_now_iso)


class MarketAccount(BaseModel):
    market: Market
    currency: str
    cash_available: float = 0.0
    stock_eval_amount: float = 0.0
    total_eval_amount: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    positions: list[Position] = Field(default_factory=list)


class PortfolioSummary(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    mode: str
    dry_run: bool
    usd_krw_rate: float
    kr: MarketAccount
    us: MarketAccount
    total_equity_krw: float


class RiskConfig(BaseModel):
    """Deterministic risk guardrail thresholds stored in Supabase (`public.risk_config`)."""

    max_order_amount_krw: float = Field(default=500_000.0, gt=0)
    max_order_amount_usd: float = Field(default=400.0, gt=0)
    max_position_weight_pct: float = Field(default=20.0, gt=0, le=100.0)
    max_open_positions_per_market: int = Field(default=5, ge=1, le=50)
    max_daily_loss_pct: float = Field(default=3.0, gt=0, le=50.0)
    max_daily_orders: int = Field(default=10, ge=1, le=200)
    order_cooldown_minutes: int = Field(default=30, ge=0, le=1440)
    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    us_market_slippage_pct: float = Field(default=0.5, ge=0.0, le=5.0)
    allow_off_hours_execution: bool = False
    updated_at: str | None = None


class RiskCheckResult(BaseModel):
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    adjusted_price: float | None = None
    order_amount: float = 0.0


class TradeDecision(BaseModel):
    market: Market
    symbol: str
    exchange: str = ""
    name: str = ""
    action: TradeAction
    quantity: int = Field(default=0, ge=0)
    order_type: OrderType = OrderType.LIMIT
    limit_price: float | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    reasoning: str
    key_factors: list[str] = Field(default_factory=list)


class ToolCallTrace(BaseModel):
    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""
    duration_ms: int = 0


class OrderExecutionResult(BaseModel):
    status: OrderStatus
    kis_order_no: str | None = None
    message: str = ""
    executed_price: float = 0.0
    quantity: int = 0
    raw_response: dict[str, Any] | None = None
