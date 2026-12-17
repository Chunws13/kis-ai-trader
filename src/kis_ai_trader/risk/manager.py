from __future__ import annotations

from datetime import datetime, timezone

from kis_ai_trader.config import Settings
from kis_ai_trader.db import TradingRepository
from kis_ai_trader.kis.utils import round_price_to_tick
from kis_ai_trader.market.hours import KST, is_market_open
from kis_ai_trader.models import (
    Market,
    OrderSide,
    PortfolioSummary,
    RiskCheckResult,
    RiskConfig,
    TradeAction,
    TradeDecision,
)


class RiskManager:
    """Deterministic risk guardrail engine reading live limits from DB (`risk_config`)."""

    def __init__(self, settings: Settings, db: TradingRepository) -> None:
        self.settings = settings
        self.db = db

    def get_config(self) -> RiskConfig:
        return self.db.get_risk_config()

    def get_daily_loss_pct(self, portfolio: PortfolioSummary, now: datetime | None = None) -> float:
        ref = (now or datetime.now(timezone.utc)).astimezone(KST)
        today_str = ref.strftime("%Y-%m-%d")
        baseline = self.db.get_or_set_daily_baseline_equity(today_str, portfolio.total_equity_krw)
        if baseline <= 0:
            return 0.0
        return round((portfolio.total_equity_krw - baseline) / baseline * 100.0, 2)

    def get_today_order_count(self, now: datetime | None = None) -> int:
        ref = (now or datetime.now(timezone.utc)).astimezone(KST)
        start_of_day_utc = ref.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
        return self.db.count_orders_since(start_of_day_utc.isoformat())

    def validate_decision(
        self,
        decision: TradeDecision,
        portfolio: PortfolioSummary,
        current_price: float,
        *,
        now: datetime | None = None,
        bypass_market_hours: bool = False,
    ) -> RiskCheckResult:
        if decision.action == TradeAction.HOLD:
            return RiskCheckResult(approved=True, reasons=["HOLD 판단 (주문 없음)"])

        cfg = self.get_config()
        side = OrderSide.BUY if decision.action == TradeAction.BUY else OrderSide.SELL
        reasons: list[str] = []

        # 1. Kill switch
        if self.db.is_kill_switch_active():
            reasons.append("긴급 매매 중지(Kill Switch)가 활성화되어 있습니다.")

        # 2. Market hours
        enforce_hours = not bypass_market_hours and not cfg.allow_off_hours_execution
        if enforce_hours and not is_market_open(decision.market, now=now):
            reasons.append(f"{decision.market.value} 정규장 거래 시간이 아닙니다.")

        # 3. Confidence threshold
        if decision.confidence < cfg.min_confidence:
            reasons.append(
                f"AI 신뢰도({decision.confidence:.2f})가 최소 기준({cfg.min_confidence:.2f}) 미만입니다."
            )

        # 4. Quantity & reference price sanity
        if decision.quantity <= 0:
            reasons.append("주문 수량은 1주 이상이어야 합니다.")

        ref_price = decision.limit_price if (decision.limit_price and decision.limit_price > 0) else current_price
        if ref_price <= 0:
            reasons.append("유효한 주문 기준 가격을 확인할 수 없습니다.")
            return RiskCheckResult(approved=False, reasons=reasons)

        adjusted_price = round_price_to_tick(decision.market, ref_price, side=side)
        order_amount = round(adjusted_price * decision.quantity, 2)

        # Prevent extreme limit price deviation (> 10% away from market price)
        if current_price > 0:
            deviation_pct = abs(adjusted_price - current_price) / current_price * 100.0
            if deviation_pct > 10.0:
                reasons.append(
                    f"주문 가격({adjusted_price})이 현재가({current_price}) 대비 {deviation_pct:.1f}% 괴리되어 있습니다(최대 10%)."
                )

        # 5. Daily order count cap
        today_orders = self.get_today_order_count(now=now)
        if today_orders >= cfg.max_daily_orders:
            reasons.append(
                f"일일 최대 주문 횟수({cfg.max_daily_orders}회)에 도달했습니다 (현재 {today_orders}회)."
            )

        # 6. Per-symbol cooldown
        if self.db.has_recent_order_for_symbol(
            decision.market,
            decision.symbol,
            cfg.order_cooldown_minutes,
        ):
            reasons.append(
                f"{decision.symbol} 종목은 최근 {cfg.order_cooldown_minutes}분 이내 주문 이력이 있어 쿨다운 중입니다."
            )

        # 7. Market account specific checks
        account = portfolio.kr if decision.market == Market.KR else portfolio.us
        existing_pos = next(
            (p for p in account.positions if p.symbol.upper() == decision.symbol.upper()),
            None,
        )

        if side == OrderSide.BUY:
            daily_change_pct = self.get_daily_loss_pct(portfolio, now=now)
            if daily_change_pct <= -abs(cfg.max_daily_loss_pct):
                reasons.append(
                    f"일일 손실 한도(-{cfg.max_daily_loss_pct:.1f}%) 도달로 신규 매수가 차단되었습니다 (현재 {daily_change_pct:.2f}%)."
                )

            max_order = cfg.max_order_amount_krw if decision.market == Market.KR else cfg.max_order_amount_usd
            if order_amount > max_order:
                reasons.append(
                    f"1회 주문 금액({order_amount:,.2f} {account.currency})이 한도({max_order:,.2f} {account.currency})를 초과합니다."
                )

            if order_amount > account.cash_available:
                reasons.append(
                    f"주문 가능 현금 부족 (필요: {order_amount:,.2f}, 가용: {account.cash_available:,.2f} {account.currency})."
                )

            if existing_pos is None and len(account.positions) >= cfg.max_open_positions_per_market:
                reasons.append(
                    f"{decision.market.value} 시장 최대 보유 종목 수({cfg.max_open_positions_per_market}개)에 도달했습니다."
                )

            if account.total_eval_amount > 0:
                current_eval = existing_pos.eval_amount if existing_pos else 0.0
                projected_weight = (current_eval + order_amount) / account.total_eval_amount * 100.0
                if projected_weight > cfg.max_position_weight_pct:
                    reasons.append(
                        f"매수 후 종목 비중({projected_weight:.1f}%)이 최대 한도({cfg.max_position_weight_pct:.1f}%)를 초과합니다."
                    )
        else:
            held_qty = existing_pos.quantity if existing_pos else 0
            if held_qty <= 0:
                reasons.append(f"{decision.symbol} 보유 수량이 없어 매도할 수 없습니다.")
            elif decision.quantity > held_qty:
                reasons.append(
                    f"매도 수량({decision.quantity}주)이 보유 수량({held_qty}주)을 초과합니다."
                )

        return RiskCheckResult(
            approved=len(reasons) == 0,
            reasons=reasons,
            adjusted_price=adjusted_price,
            order_amount=order_amount,
        )

    def get_risk_snapshot(self, portfolio: PortfolioSummary) -> dict[str, object]:
        cfg = self.get_config()
        return {
            "kill_switch": self.db.get_kill_switch_status(),
            "daily_change_pct": self.get_daily_loss_pct(portfolio),
            "today_orders": self.get_today_order_count(),
            **cfg.model_dump(),
        }
