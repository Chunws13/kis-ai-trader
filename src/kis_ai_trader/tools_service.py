from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Literal

from kis_ai_trader.config import Settings
from kis_ai_trader.db import TradingRepository, create_database, position_target_key
from kis_ai_trader.kis.client import BrokerClient, KisClient
from kis_ai_trader.kis.utils import normalize_exchange_for_order
from kis_ai_trader.market.hours import get_all_market_statuses
from kis_ai_trader.market.indicators import compute_technical_summary
from kis_ai_trader.market.news import NewsFetcher
from kis_ai_trader.models import (
    Market,
    OrderExecutionResult,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSummary,
    RiskCheckResult,
    ToolCallTrace,
    TradeAction,
    TradeDecision,
    WatchlistItem,
)
from kis_ai_trader.risk.manager import RiskManager

logger = logging.getLogger(__name__)


class TradingToolService:
    """Core service layer shared by the MCP server, REST Tool API, and Web Dashboard.

    Every trade request passes through the deterministic RiskManager and is recorded
    in Supabase so the Web Dashboard displays all agent reasoning, risk checks, and orders.
    """

    def __init__(
        self,
        settings: Settings,
        db: TradingRepository,
        broker: BrokerClient,
        risk_manager: RiskManager,
        news_fetcher: NewsFetcher,
    ) -> None:
        self.settings = settings
        self.db = db
        self.broker = broker
        self.risk_manager = risk_manager
        self.news_fetcher = news_fetcher
        self.db.seed_watchlist_if_empty(self.settings.parse_default_watchlist())

    def refresh_portfolio_snapshot(self) -> PortfolioSummary:
        summary = self.broker.get_portfolio_summary(enabled_markets=[Market.KR, Market.US])
        self.db.record_portfolio_snapshot(summary)
        return summary

    def _resolve_exchange_and_name(
        self,
        market: Market,
        symbol: str,
        exchange: str = "",
        name: str = "",
    ) -> tuple[str, str]:
        sym = symbol.strip().upper()
        resolved_ex = exchange.strip().upper()
        resolved_name = name.strip()

        if not resolved_ex or not resolved_name:
            for item in self.db.list_watchlist(market=market):
                if item.symbol.upper() == sym:
                    resolved_ex = resolved_ex or item.exchange
                    resolved_name = resolved_name or item.name
                    break

        return normalize_exchange_for_order(market, resolved_ex), resolved_name

    # ------------------------------------------------------------------
    # Account, Market Status & Watchlist
    # ------------------------------------------------------------------
    def get_market_status(self) -> dict[str, Any]:
        risk_cfg = self.risk_manager.get_config()
        return {
            "mode": "real",
            "dry_run": self.settings.dry_run,
            "db_backend": self.db.backend_name,
            "enabled_markets": ["KR", "US"],
            "allow_off_hours_execution": risk_cfg.allow_off_hours_execution,
            "kill_switch": self.db.get_kill_switch_status(),
            "market_hours": get_all_market_statuses(),
        }

    def get_portfolio_summary(self, refresh: bool = True) -> dict[str, Any]:
        if refresh:
            summary = self.refresh_portfolio_snapshot()
            positions = [p.model_dump() for p in [*summary.kr.positions, *summary.us.positions]]
            return {
                "portfolio": summary.model_dump(),
                "position_targets": self.get_position_targets(positions),
                "market_hours": get_all_market_statuses(),
                "risk": self.risk_manager.get_risk_snapshot(summary),
            }

        latest = self.db.get_latest_snapshot()
        if latest is None:
            summary = self.refresh_portfolio_snapshot()
            positions = [p.model_dump() for p in [*summary.kr.positions, *summary.us.positions]]
            return {
                "portfolio": summary.model_dump(),
                "position_targets": self.get_position_targets(positions),
                "market_hours": get_all_market_statuses(),
                "risk": self.risk_manager.get_risk_snapshot(summary),
            }
        return {
            "portfolio": latest,
            "position_targets": self.get_position_targets(latest.get("positions") or []),
            "market_hours": get_all_market_statuses(),
            "kill_switch": self.db.get_kill_switch_status(),
        }

    def _sync_ai_position_target(self, decision: TradeDecision) -> None:
        tp = decision.take_profit_price if (decision.take_profit_price and decision.take_profit_price > 0) else None
        sl = decision.stop_loss_price if (decision.stop_loss_price and decision.stop_loss_price > 0) else None
        if tp is None and sl is None:
            return
        if tp is not None and sl is not None and tp <= sl:
            return
        try:
            self.db.upsert_position_target(
                decision.market,
                decision.symbol,
                take_profit_price=tp,
                stop_loss_price=sl,
                source="ai",
                preserve_unset=True,
            )
        except Exception as exc:
            logger.warning("Failed to sync AI position target for %s:%s: %s", decision.market.value, decision.symbol, exc)

    def get_position_targets(self, positions: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        if positions is None:
            latest = self.db.get_latest_snapshot()
            positions = list(latest.get("positions") or []) if latest else []

        saved_targets = self.db.list_position_targets()
        ai_defaults = self.db.get_latest_decision_targets(limit=200)

        recent_buys: dict[str, dict[str, Any]] = {}
        for order in self.db.get_recent_orders(limit=100):
            if str(order.get("side") or "").upper() != "BUY":
                continue
            if str(order.get("status") or "").upper() not in {"SUBMITTED", "DRY_RUN"}:
                continue
            okey = position_target_key(str(order.get("market") or ""), str(order.get("symbol") or ""))
            if okey not in recent_buys:
                recent_buys[okey] = order

        items: list[dict[str, Any]] = []
        for pos in positions:
            raw_mkt = pos.get("market") or "KR"
            mkt = raw_mkt.value if isinstance(raw_mkt, Market) else str(raw_mkt).strip().upper()
            sym = str(pos.get("symbol") or "").strip().upper()
            key = position_target_key(mkt, sym)

            entry_price = float(pos.get("avg_price") or 0.0)
            current_price = float(pos.get("current_price") or 0.0)
            currency = str(pos.get("currency") or ("USD" if mkt == "US" else "KRW")).upper()

            saved = saved_targets.get(key)
            ai_def = ai_defaults.get(key)
            active = saved if saved is not None else ai_def

            tp = active.take_profit_price if active is not None else None
            sl = active.stop_loss_price if active is not None else None

            if active is None or (tp is None and sl is None):
                source = "none"
            else:
                source = active.source

            to_tp_pct = round((tp - current_price) / current_price * 100.0, 2) if (tp and current_price > 0) else None
            to_sl_pct = round((sl - current_price) / current_price * 100.0, 2) if (sl and current_price > 0) else None
            entry_to_tp_pct = round((tp - entry_price) / entry_price * 100.0, 2) if (tp and entry_price > 0) else None
            entry_to_sl_pct = round((sl - entry_price) / entry_price * 100.0, 2) if (sl and entry_price > 0) else None

            risk_reward_ratio: float | None = None
            if tp and sl and entry_price > 0 and tp > entry_price > sl:
                risk_reward_ratio = round((tp - entry_price) / (entry_price - sl), 2)

            range_progress_pct: float | None = None
            entry_progress_pct: float | None = None
            if tp and sl and tp > sl:
                span = tp - sl
                if current_price > 0:
                    range_progress_pct = round((current_price - sl) / span * 100.0, 1)
                if entry_price > 0:
                    entry_progress_pct = round((entry_price - sl) / span * 100.0, 1)

            if tp and current_price > 0 and current_price >= tp:
                target_status = "TP_REACHED"
            elif sl and current_price > 0 and current_price <= sl:
                target_status = "SL_TRIGGERED"
            elif tp or sl:
                target_status = "ACTIVE"
            else:
                target_status = "UNSET"

            last_buy = recent_buys.get(key)
            items.append(
                {
                    "market": mkt,
                    "symbol": sym,
                    "exchange": str(pos.get("exchange") or ("KRX" if mkt == "KR" else "NASD")),
                    "name": str(pos.get("name") or sym),
                    "currency": currency,
                    "quantity": int(pos.get("quantity") or 0),
                    "avg_price": entry_price,
                    "current_price": current_price,
                    "eval_amount": float(pos.get("eval_amount") or 0.0),
                    "profit_loss": float(pos.get("profit_loss") or 0.0),
                    "profit_loss_pct": float(pos.get("profit_loss_pct") or 0.0),
                    "last_buy_price": float(last_buy["price"]) if last_buy and last_buy.get("price") else None,
                    "last_buy_at": str(last_buy["created_at"]) if last_buy and last_buy.get("created_at") else None,
                    "take_profit_price": tp,
                    "stop_loss_price": sl,
                    "target_source": source,
                    "has_manual_override": bool(saved is not None and saved.source == "manual"),
                    "ai_default_take_profit": ai_def.take_profit_price if ai_def else None,
                    "ai_default_stop_loss": ai_def.stop_loss_price if ai_def else None,
                    "to_tp_pct": to_tp_pct,
                    "to_sl_pct": to_sl_pct,
                    "entry_to_tp_pct": entry_to_tp_pct,
                    "entry_to_sl_pct": entry_to_sl_pct,
                    "risk_reward_ratio": risk_reward_ratio,
                    "range_progress_pct": range_progress_pct,
                    "entry_progress_pct": entry_progress_pct,
                    "target_status": target_status,
                    "target_updated_at": active.updated_at if active is not None else None,
                }
            )
        return items

    def set_position_target(
        self,
        market: str,
        symbol: str,
        *,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        source: Literal["manual", "ai"] = "manual",
    ) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        if not sym:
            raise ValueError("종목코드(symbol)를 입력하세요.")
        if take_profit_price is not None and take_profit_price <= 0:
            raise ValueError("목표 익절가는 0보다 커야 합니다.")
        if stop_loss_price is not None and stop_loss_price <= 0:
            raise ValueError("목표 손절가는 0보다 커야 합니다.")
        if (
            take_profit_price is not None
            and stop_loss_price is not None
            and take_profit_price <= stop_loss_price
        ):
            raise ValueError("목표 익절가는 목표 손절가보다 높아야 합니다.")

        saved = self.db.upsert_position_target(
            mkt,
            sym,
            take_profit_price=take_profit_price,
            stop_loss_price=stop_loss_price,
            source=source,
            preserve_unset=False,
        )
        return {"ok": True, "target": saved.model_dump()}

    def reset_position_target(self, market: str, symbol: str) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        deleted = self.db.delete_position_target(mkt, sym)
        return {"ok": True, "deleted": deleted}

    def get_watchlist(self, market: str = "ALL", enabled_only: bool = True) -> dict[str, Any]:
        filt = market.strip().upper()
        mkt = Market(filt) if filt in {"KR", "US"} else None
        items = self.db.list_watchlist(market=mkt, enabled_only=enabled_only)
        return {"items": [w.model_dump() for w in items]}

    def manage_watchlist(
        self,
        operation: str,
        *,
        market: str = "KR",
        symbol: str = "",
        exchange: str = "",
        name: str = "",
        item_id: int | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        op = operation.strip().lower()
        if op == "add":
            if not symbol.strip():
                raise ValueError("추가할 종목코드(symbol)를 입력하세요.")
            mkt = Market(market.strip().upper())
            ex = normalize_exchange_for_order(mkt, exchange)
            item = self.db.upsert_watchlist_item(
                market=mkt,
                symbol=symbol,
                exchange=ex,
                name=name or symbol.upper(),
                enabled=enabled,
            )
            return {"ok": True, "operation": "add", "item": item.model_dump()}

        if op == "toggle":
            if item_id is None:
                raise ValueError("toggle 작업에는 item_id가 필요합니다.")
            ok = self.db.toggle_watchlist_item(item_id, enabled)
            return {"ok": ok, "operation": "toggle", "item_id": item_id, "enabled": enabled}

        if op == "delete":
            if item_id is None:
                raise ValueError("delete 작업에는 item_id가 필요합니다.")
            ok = self.db.delete_watchlist_item(item_id)
            return {"ok": ok, "operation": "delete", "item_id": item_id}

        raise ValueError(f"지원하지 않는 operation입니다: {operation} (add | toggle | delete)")

    # ------------------------------------------------------------------
    # Quotes, Technical Indicators & News
    # ------------------------------------------------------------------
    def get_stock_quote(self, market: str, symbol: str, exchange: str = "") -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        ex, known_name = self._resolve_exchange_and_name(mkt, symbol, exchange)
        quote = self.broker.get_quote(mkt, symbol.strip().upper(), exchange=ex)
        if known_name and (not quote.name or quote.name == quote.symbol):
            quote = quote.model_copy(update={"name": known_name})
        return {"quote": quote.model_dump()}

    def get_watchlist_quotes(self, market: str = "ALL") -> dict[str, Any]:
        filt = market.strip().upper()
        mkt_filter = Market(filt) if filt in {"KR", "US"} else None
        items = self.db.list_watchlist(market=mkt_filter, enabled_only=True)

        enabled_markets = [mkt_filter] if mkt_filter else [Market.KR, Market.US]
        portfolio = self.broker.get_portfolio_summary(enabled_markets=enabled_markets)
        seen = {(w.market, w.symbol.upper()) for w in items}
        for acc in (portfolio.kr, portfolio.us):
            if mkt_filter and acc.market != mkt_filter:
                continue
            for pos in acc.positions:
                if (pos.market, pos.symbol.upper()) not in seen:
                    items.append(
                        WatchlistItem(
                            market=pos.market,
                            symbol=pos.symbol,
                            exchange=pos.exchange,
                            name=pos.name,
                            enabled=True,
                        )
                    )
                    seen.add((pos.market, pos.symbol.upper()))

        quotes: list[dict[str, Any]] = []
        errors: list[str] = []
        for item in items:
            try:
                q = self.broker.get_quote(item.market, item.symbol, exchange=item.exchange)
                if item.name and (not q.name or q.name == q.symbol):
                    q = q.model_copy(update={"name": item.name})
                quotes.append(q.model_dump())
            except Exception as exc:
                errors.append(f"{item.market.value}:{item.symbol}: {exc}")

        return {"quotes": quotes, "errors": errors}

    def get_stock_technical_analysis(
        self,
        market: str,
        symbol: str,
        exchange: str = "",
        days: int = 90,
    ) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        ex, known_name = self._resolve_exchange_and_name(mkt, sym, exchange)
        clamped_days = max(20, min(int(days), 250))
        quote = self.broker.get_quote(mkt, sym, exchange=ex)
        if known_name and (not quote.name or quote.name == quote.symbol):
            quote = quote.model_copy(update={"name": known_name})
        bars = self.broker.get_daily_ohlcv(mkt, sym, exchange=ex, days=clamped_days)
        summary = compute_technical_summary(mkt, sym, ex, bars)
        return {"quote": quote.model_dump(), "technical": summary.model_dump()}

    def get_stock_news(
        self,
        market: str,
        symbol: str,
        name: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        _, known_name = self._resolve_exchange_and_name(mkt, sym, name=name)
        resolved_name = name.strip() or known_name
        articles = self.news_fetcher.fetch_stock_news(
            mkt,
            sym,
            name=resolved_name,
            limit=max(1, min(int(limit), 15)),
        )
        return {
            "market": mkt.value,
            "symbol": sym,
            "name": resolved_name or sym,
            "articles": [a.model_dump() for a in articles],
        }

    # ------------------------------------------------------------------
    # Risk Preview & Guarded Trade Execution
    # ------------------------------------------------------------------
    def preview_order_risk(
        self,
        market: str,
        symbol: str,
        action: str,
        quantity: int,
        *,
        exchange: str = "",
        limit_price: float = 0.0,
        confidence: float = 0.75,
        ignore_market_hours: bool = False,
    ) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        act = TradeAction(action.strip().upper())
        ex, known_name = self._resolve_exchange_and_name(mkt, sym, exchange)

        portfolio = self.broker.get_portfolio_summary(enabled_markets=[Market.KR, Market.US])
        quote = self.broker.get_quote(mkt, sym, exchange=ex)

        candidate = TradeDecision(
            market=mkt,
            symbol=sym,
            exchange=ex,
            name=known_name or quote.name or sym,
            action=act,
            quantity=int(quantity),
            order_type=OrderType.LIMIT,
            limit_price=limit_price if limit_price > 0 else quote.price,
            confidence=float(confidence),
            reasoning="리스크 사전 검증 요청",
        )
        check = self.risk_manager.validate_decision(
            candidate,
            portfolio,
            current_price=quote.price,
            bypass_market_hours=ignore_market_hours,
        )
        return {
            "mode": "real",
            "dry_run": self.settings.dry_run,
            "current_price": quote.price,
            "currency": quote.currency,
            "risk_check": check.model_dump(),
        }

    def execute_trade(
        self,
        market: str,
        symbol: str,
        action: str,
        quantity: int,
        reasoning: str,
        *,
        exchange: str = "",
        name: str = "",
        order_type: str = "LIMIT",
        limit_price: float = 0.0,
        confidence: float = 0.75,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        key_factors: list[str] | None = None,
        market_summary: str = "",
        agent_name: str = "gemini-mcp-agent",
        ignore_market_hours: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        act = TradeAction(action.strip().upper())
        ord_type = OrderType(order_type.strip().upper())
        ex, known_name = self._resolve_exchange_and_name(mkt, sym, exchange, name)

        enabled_markets = [Market.KR, Market.US]
        portfolio = self.broker.get_portfolio_summary(enabled_markets=enabled_markets)
        self.db.record_portfolio_snapshot(portfolio)

        quote = self.broker.get_quote(mkt, sym, exchange=ex)
        resolved_name = name.strip() or known_name or quote.name or sym

        decision = TradeDecision(
            market=mkt,
            symbol=sym,
            exchange=ex,
            name=resolved_name,
            action=act,
            quantity=max(int(quantity), 0),
            order_type=ord_type,
            limit_price=limit_price if limit_price > 0 else quote.price,
            confidence=max(0.0, min(float(confidence), 1.0)),
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            reasoning=reasoning.strip() or "외부 AI 에이전트 판단",
            key_factors=list(key_factors or []),
        )

        run_uid = f"run-{uuid.uuid4().hex[:10]}"
        run_id = self.db.create_agent_run(
            run_uid=run_uid,
            markets=[mkt],
            mode="real",
            dry_run=self.settings.dry_run,
            model_name=agent_name,
        )

        summary_text = market_summary.strip() or (
            f"[{agent_name}] {mkt.value}:{sym}({resolved_name}) {act.value} "
            f"{decision.quantity}주 요청 — {decision.reasoning}"
        )

        if act == TradeAction.HOLD:
            risk_res = RiskCheckResult(approved=True, reasons=["HOLD 판단 기록 (주문 없음)"])
            decision_id = self.db.record_decision(run_id, decision, risk_res, OrderStatus.SKIPPED)
            self._sync_ai_position_target(decision)
            trace = ToolCallTrace(
                step=1,
                tool_name="execute_trade",
                arguments={"market": mkt.value, "symbol": sym, "action": "HOLD"},
                result_preview="HOLD decision logged without placing an order.",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            self.db.complete_agent_run(run_id, status="COMPLETED", market_summary=summary_text, tool_trace=[trace])
            return {
                "ok": True,
                "run_id": run_id,
                "decision_id": decision_id,
                "status": OrderStatus.SKIPPED.value,
                "risk_check": risk_res.model_dump(),
                "order": None,
            }

        risk_res = self.risk_manager.validate_decision(
            decision,
            portfolio,
            current_price=quote.price,
            bypass_market_hours=ignore_market_hours,
        )
        side = OrderSide.BUY if act == TradeAction.BUY else OrderSide.SELL
        currency = "KRW" if mkt == Market.KR else "USD"
        exec_price = risk_res.adjusted_price or decision.limit_price or quote.price

        if not risk_res.approved:
            decision_id = self.db.record_decision(run_id, decision, risk_res, OrderStatus.REJECTED)
            rejected_res = OrderExecutionResult(
                status=OrderStatus.REJECTED,
                message="; ".join(risk_res.reasons),
                executed_price=exec_price,
                quantity=decision.quantity,
            )
            order_id = self.db.record_order(
                run_id=run_id,
                decision_id=decision_id,
                market=mkt,
                symbol=sym,
                exchange=ex,
                name=resolved_name,
                side=side,
                quantity=decision.quantity,
                order_type=ord_type.value,
                price=exec_price,
                currency=currency,
                mode="real",
                dry_run=self.settings.dry_run,
                result=rejected_res,
            )
            trace = ToolCallTrace(
                step=1,
                tool_name="execute_trade",
                arguments={"market": mkt.value, "symbol": sym, "action": act.value, "quantity": decision.quantity},
                result_preview=f"REJECTED by RiskManager: {rejected_res.message}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            self.db.complete_agent_run(run_id, status="COMPLETED", market_summary=summary_text, tool_trace=[trace])
            return {
                "ok": False,
                "run_id": run_id,
                "decision_id": decision_id,
                "order_id": order_id,
                "status": OrderStatus.REJECTED.value,
                "risk_check": risk_res.model_dump(),
                "order": rejected_res.model_dump(),
            }

        risk_cfg = self.risk_manager.get_config()
        exec_result = self.broker.place_order(
            market=mkt,
            symbol=sym,
            exchange=ex,
            side=side,
            quantity=decision.quantity,
            order_type=ord_type,
            price=exec_price,
            slippage_pct=risk_cfg.us_market_slippage_pct,
        )
        decision_id = self.db.record_decision(run_id, decision, risk_res, exec_result.status)
        order_id = self.db.record_order(
            run_id=run_id,
            decision_id=decision_id,
            market=mkt,
            symbol=sym,
            exchange=ex,
            name=resolved_name,
            side=side,
            quantity=decision.quantity,
            order_type=ord_type.value,
            price=exec_result.executed_price or exec_price,
            currency=currency,
            mode="real",
            dry_run=self.settings.dry_run,
            result=exec_result,
        )
        if exec_result.status in {OrderStatus.SUBMITTED, OrderStatus.DRY_RUN} and act == TradeAction.BUY:
            self._sync_ai_position_target(decision)
        if exec_result.status == OrderStatus.SUBMITTED:
            updated_pf = self.broker.get_portfolio_summary(enabled_markets=enabled_markets)
            self.db.record_portfolio_snapshot(updated_pf)

        trace = ToolCallTrace(
            step=1,
            tool_name="execute_trade",
            arguments={
                "market": mkt.value,
                "symbol": sym,
                "action": act.value,
                "quantity": decision.quantity,
                "price": exec_price,
            },
            result_preview=f"{exec_result.status.value}: {exec_result.message} (order_no={exec_result.kis_order_no})",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        self.db.complete_agent_run(run_id, status="COMPLETED", market_summary=summary_text, tool_trace=[trace])
        return {
            "ok": exec_result.status in {OrderStatus.SUBMITTED, OrderStatus.DRY_RUN},
            "run_id": run_id,
            "decision_id": decision_id,
            "order_id": order_id,
            "status": exec_result.status.value,
            "risk_check": risk_res.model_dump(),
            "order": exec_result.model_dump(),
        }

    # ------------------------------------------------------------------
    # History & Kill Switch
    # ------------------------------------------------------------------
    def get_recent_trades_and_decisions(self, limit: int = 20) -> dict[str, Any]:
        n = max(1, min(int(limit), 100))
        return {
            "runs": self.db.get_recent_runs(limit=n),
            "orders": self.db.get_recent_orders(limit=n),
        }

    def set_kill_switch(self, active: bool, reason: str = "") -> dict[str, Any]:
        self.db.set_kill_switch(active, reason)
        return {"ok": True, "kill_switch": self.db.get_kill_switch_status()}


def build_tool_service(settings: Settings) -> TradingToolService:
    """Assemble Supabase DB, KIS real broker, RiskManager, and NewsFetcher."""
    db = create_database(settings)
    if not settings.has_kis_credentials:
        raise ValueError(
            "한국투자증권 실전투자 API 키(KIS_REAL_APP_KEY, KIS_REAL_APP_SECRET, KIS_REAL_CANO)가 설정되지 않았습니다."
        )
    broker = KisClient(settings, state_store=db)
    return TradingToolService(
        settings=settings,
        db=db,
        broker=broker,
        risk_manager=RiskManager(settings, db),
        news_fetcher=NewsFetcher(),
    )
