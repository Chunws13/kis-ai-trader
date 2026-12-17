from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from kis_ai_trader.config import Settings
from kis_ai_trader.market.hours import KST, US_EASTERN, is_market_open
from kis_ai_trader.market.indicators import compute_technical_summary
from kis_ai_trader.models import (
    Market,
    MarketAccount,
    OHLCVBar,
    OrderExecutionResult,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSummary,
    Position,
    RiskConfig,
    TradeAction,
    TradeDecision,
)
from kis_ai_trader.risk.manager import RiskManager
from tests.fakes import FakeDatabase


def _sample_bars(count: int = 80) -> list[OHLCVBar]:
    bars = []
    start = datetime(2026, 1, 2, tzinfo=timezone.utc).date()
    price = 100.0
    for i in range(count):
        price = round(price * (1.003 if i % 3 != 0 else 0.996), 2)
        bars.append(
            OHLCVBar(
                date=(start + timedelta(days=i)).isoformat(),
                open=round(price * 0.995, 2),
                high=round(price * 1.01, 2),
                low=round(price * 0.99, 2),
                close=price,
                volume=1_000_000 + i * 10_000,
            )
        )
    return bars


def test_compute_technical_summary() -> None:
    bars = _sample_bars(80)
    summary = compute_technical_summary(Market.US, "AAPL", "NASD", bars)
    assert summary.latest_close == bars[-1].close
    assert summary.sma_5 is not None
    assert summary.sma_20 is not None
    assert summary.sma_60 is not None
    assert summary.rsi_14 is not None and 0 <= summary.rsi_14 <= 100
    assert summary.macd is not None and summary.macd_signal is not None
    assert summary.bb_upper is not None and summary.bb_lower is not None
    assert summary.bb_upper > summary.bb_lower
    assert summary.atr_14 is not None and summary.atr_14 > 0
    assert len(summary.recent_bars) == 10
    assert summary.trend_summary


def test_market_hours() -> None:
    # Wednesday 10:30 KST -> KR open
    kr_open = datetime(2026, 6, 10, 10, 30, tzinfo=KST)
    assert is_market_open(Market.KR, now=kr_open) is True
    # Saturday 10:30 KST -> KR closed
    kr_weekend = datetime(2026, 6, 13, 10, 30, tzinfo=KST)
    assert is_market_open(Market.KR, now=kr_weekend) is False
    # Wednesday 11:00 ET -> US open
    us_open = datetime(2026, 6, 10, 11, 0, tzinfo=US_EASTERN)
    assert is_market_open(Market.US, now=us_open) is True
    # Wednesday 18:00 ET -> US closed
    us_closed = datetime(2026, 6, 10, 18, 0, tzinfo=US_EASTERN)
    assert is_market_open(Market.US, now=us_closed) is False


def _sample_portfolio(kr_cash: float = 5_000_000.0, total_krw: float = 10_000_000.0) -> PortfolioSummary:
    return PortfolioSummary(
        mode="paper",
        dry_run=True,
        usd_krw_rate=1400.0,
        kr=MarketAccount(
            market=Market.KR,
            currency="KRW",
            cash_available=kr_cash,
            stock_eval_amount=5_000_000.0,
            total_eval_amount=kr_cash + 5_000_000.0,
            positions=[
                Position(
                    market=Market.KR,
                    symbol="005930",
                    exchange="KRX",
                    name="삼성전자",
                    quantity=10,
                    avg_price=70_000.0,
                    current_price=72_000.0,
                    eval_amount=720_000.0,
                    profit_loss=20_000.0,
                    profit_loss_pct=2.86,
                    currency="KRW",
                )
            ],
        ),
        us=MarketAccount(market=Market.US, currency="USD", cash_available=5_000.0, total_eval_amount=5_000.0),
        total_equity_krw=total_krw,
    )


def test_risk_manager_guardrails() -> None:
    settings = Settings(_env_file=None, dry_run=True)
    db = FakeDatabase()
    db.update_risk_config(
        RiskConfig(
            max_order_amount_krw=500_000,
            max_position_weight_pct=20.0,
            max_daily_loss_pct=3.0,
            max_daily_orders=5,
            order_cooldown_minutes=30,
            min_confidence=0.65,
        )
    )
    rm = RiskManager(settings, db)
    pf = _sample_portfolio()
    kr_open = datetime(2026, 6, 10, 10, 30, tzinfo=KST)

    # 1. Valid BUY passes
    valid_buy = TradeDecision(
        market=Market.KR,
        symbol="000660",
        exchange="KRX",
        action=TradeAction.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=200_000,
        confidence=0.80,
        reasoning="강세 추세",
    )
    res = rm.validate_decision(valid_buy, pf, current_price=200_000, now=kr_open)
    assert res.approved is True
    assert res.order_amount == 400_000

    # 2. Exceeds max order amount -> rejected
    too_big = valid_buy.model_copy(update={"quantity": 4})
    res_big = rm.validate_decision(too_big, pf, current_price=200_000, now=kr_open)
    assert res_big.approved is False
    assert any("1회 주문 금액" in r for r in res_big.reasons)

    # 3. Low confidence -> rejected
    low_conf = valid_buy.model_copy(update={"confidence": 0.40})
    assert rm.validate_decision(low_conf, pf, current_price=200_000, now=kr_open).approved is False

    # 4. Kill switch -> rejected
    db.set_kill_switch(True, "테스트 중지")
    res_ks = rm.validate_decision(valid_buy, pf, current_price=200_000, now=kr_open)
    assert res_ks.approved is False
    assert any("Kill Switch" in r for r in res_ks.reasons)
    db.set_kill_switch(False)

    # 5. Daily loss limit blocks BUY but allows protective SELL
    today_str = kr_open.strftime("%Y-%m-%d")
    db.set_state(f"daily_baseline_equity_krw:{today_str}", "10000000")
    loss_pf = _sample_portfolio(total_krw=9_600_000.0)  # -4% drawdown
    res_loss_buy = rm.validate_decision(valid_buy, loss_pf, current_price=200_000, now=kr_open)
    assert res_loss_buy.approved is False
    assert any("일일 손실 한도" in r for r in res_loss_buy.reasons)

    protective_sell = TradeDecision(
        market=Market.KR,
        symbol="005930",
        exchange="KRX",
        action=TradeAction.SELL,
        quantity=5,
        order_type=OrderType.LIMIT,
        limit_price=72_000,
        confidence=0.80,
        reasoning="손실 방어 매도",
    )
    res_loss_sell = rm.validate_decision(protective_sell, loss_pf, current_price=72_000, now=kr_open)
    assert res_loss_sell.approved is True

    # 6. Cooldown blocks repeat order on same symbol
    db.record_order(
        run_id=None,
        decision_id=None,
        market=Market.KR,
        symbol="000660",
        exchange="KRX",
        name="SK하이닉스",
        side=OrderSide.BUY,
        quantity=1,
        order_type="LIMIT",
        price=200_000,
        currency="KRW",
        mode="paper",
        dry_run=True,
        result=OrderExecutionResult(status=OrderStatus.DRY_RUN, executed_price=200_000, quantity=1),
    )
    res_cd = rm.validate_decision(valid_buy, pf, current_price=200_000, now=kr_open)
    assert res_cd.approved is False
    assert any("쿨다운" in r for r in res_cd.reasons)
