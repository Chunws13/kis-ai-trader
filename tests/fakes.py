from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from kis_ai_trader.config import DEFAULT_USD_KRW_RATE, Settings
from kis_ai_trader.db import (
    POSITION_TARGETS_STATE_KEY,
    aggregate_daily_equity,
    extract_latest_decision_targets,
    parse_position_targets_state,
    position_target_key,
    serialize_position_targets_state,
)
from kis_ai_trader.kis.utils import normalize_exchange_for_order, round_price_to_tick
from kis_ai_trader.market.news import NewsFetcher
from kis_ai_trader.models import (
    CashFlowItem,
    CashFlowType,
    Market,
    MarketAccount,
    OHLCVBar,
    OrderExecutionResult,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSummary,
    Position,
    PositionTarget,
    Quote,
    RiskCheckResult,
    RiskConfig,
    ToolCallTrace,
    TradeDecision,
    WatchlistItem,
    WatchlistMa60Snapshot,
    WatchlistMa60Status,
    utc_now_iso,
)
from kis_ai_trader.risk.manager import RiskManager
from kis_ai_trader.tools_service import TradingToolService


class FakeDatabase:
    """In-memory repository double used strictly inside unit tests."""

    backend_name = "supabase"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: dict[str, str] = {}
        self._risk_config = RiskConfig(updated_at=utc_now_iso())
        self._watchlist: list[dict[str, Any]] = []
        self._runs: list[dict[str, Any]] = []
        self._decisions: list[dict[str, Any]] = []
        self._orders: list[dict[str, Any]] = []
        self._snapshots: list[dict[str, Any]] = []
        self._cash_flows: list[CashFlowItem] = []
        self._wl_ma60_snapshots: dict[tuple[str, str, str], WatchlistMa60Snapshot] = {}
        self._seq = {"watchlist": 0, "runs": 0, "decisions": 0, "orders": 0, "snapshots": 0, "cash_flows": 0, "wl_ma60": 0}

    def _next_id(self, name: str) -> int:
        self._seq[name] += 1
        return self._seq[name]

    def check_connection(self) -> dict[str, Any]:
        return {"ok": True, "backend": "supabase"}

    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            return self._state.get(key, default)

    def set_state(self, key: str, value: str) -> None:
        with self._lock:
            self._state[key] = value

    def is_kill_switch_active(self) -> bool:
        return (self.get_state("kill_switch", "false") or "false").lower() == "true"

    def set_kill_switch(self, active: bool, reason: str = "") -> None:
        self.set_state("kill_switch", "true" if active else "false")
        self.set_state("kill_switch_reason", reason)

    def get_kill_switch_status(self) -> dict[str, Any]:
        return {"active": self.is_kill_switch_active(), "reason": self.get_state("kill_switch_reason", "") or ""}

    def get_risk_config(self) -> RiskConfig:
        with self._lock:
            return self._risk_config.model_copy()

    def update_risk_config(self, cfg: RiskConfig) -> RiskConfig:
        with self._lock:
            self._risk_config = cfg.model_copy(update={"updated_at": utc_now_iso()})
            return self._risk_config.model_copy()

    def list_position_targets(self) -> dict[str, PositionTarget]:
        return parse_position_targets_state(self.get_state(POSITION_TARGETS_STATE_KEY))

    def upsert_position_target(
        self,
        market: Market,
        symbol: str,
        *,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        exit_reference_price: float | None = None,
        source: Literal["manual", "ai"] = "manual",
        preserve_unset: bool = False,
    ) -> PositionTarget:
        sym = symbol.strip().upper()
        key = position_target_key(market, sym)
        with self._lock:
            targets = self.list_position_targets()
            existing = targets.get(key)
            tp = take_profit_price if (take_profit_price is not None or not preserve_unset) else (existing.take_profit_price if existing else None)
            sl = stop_loss_price if (stop_loss_price is not None or not preserve_unset) else (existing.stop_loss_price if existing else None)
            exit_ref = (
                exit_reference_price
                if (exit_reference_price is not None or not preserve_unset)
                else (existing.exit_reference_price if existing else None)
            )
            item = PositionTarget(
                market=market,
                symbol=sym,
                take_profit_price=tp,
                stop_loss_price=sl,
                exit_reference_price=exit_ref,
                source=source,
                updated_at=utc_now_iso(),
            )
            targets[key] = item
            self.set_state(POSITION_TARGETS_STATE_KEY, serialize_position_targets_state(targets))
            return item

    def delete_position_target(self, market: Market, symbol: str) -> bool:
        key = position_target_key(market, symbol)
        with self._lock:
            targets = self.list_position_targets()
            if key not in targets:
                return False
            targets.pop(key, None)
            self.set_state(POSITION_TARGETS_STATE_KEY, serialize_position_targets_state(targets))
            return True

    def get_latest_decision_targets(self, limit: int = 200) -> dict[str, PositionTarget]:
        with self._lock:
            rows = list(reversed(self._decisions[-limit:]))
        return extract_latest_decision_targets(rows)

    def get_or_set_daily_baseline_equity(self, date_str: str, current_equity_krw: float) -> float:
        key = f"daily_baseline_equity_krw:{date_str}"
        existing = self.get_state(key)
        if existing is not None:
            val = float(existing)
            if val > 0:
                return val
        if current_equity_krw > 0:
            self.set_state(key, f"{current_equity_krw:.2f}")
        return current_equity_krw

    def adjust_daily_baseline_equity(self, date_str: str, delta_krw: float) -> float | None:
        key = f"daily_baseline_equity_krw:{date_str}"
        existing = self.get_state(key)
        if existing is None:
            return None
        updated = max(0.0, round(float(existing) + float(delta_krw), 2))
        self.set_state(key, f"{updated:.2f}")
        return updated

    def list_cash_flows(self, limit: int = 200) -> list[CashFlowItem]:
        with self._lock:
            ordered = sorted(self._cash_flows, key=lambda i: (i.flow_date, i.id or 0), reverse=True)
            return [i.model_copy() for i in ordered[:limit]]

    def add_cash_flow(
        self,
        *,
        flow_date: str,
        flow_type: CashFlowType,
        currency: str,
        amount: float,
        fx_rate: float,
        amount_krw: float,
        apply_to_daily_baseline: bool = True,
        note: str = "",
    ) -> CashFlowItem:
        with self._lock:
            item = CashFlowItem(
                id=self._next_id("cash_flows"),
                flow_date=flow_date,
                flow_type=flow_type,
                currency=currency.upper(),
                amount=round(float(amount), 2),
                fx_rate=round(float(fx_rate), 4),
                amount_krw=round(float(amount_krw), 0),
                apply_to_daily_baseline=bool(apply_to_daily_baseline),
                note=note.strip(),
                created_at=utc_now_iso(),
            )
            self._cash_flows.append(item)
            return item.model_copy()

    def delete_cash_flow(self, flow_id: int) -> CashFlowItem | None:
        with self._lock:
            for idx, item in enumerate(self._cash_flows):
                if item.id == flow_id:
                    return self._cash_flows.pop(idx)
            return None

    def seed_watchlist_if_empty(self, items: list[dict[str, str]]) -> None:
        with self._lock:
            if self._watchlist:
                return
            for item in items:
                self.upsert_watchlist_item(
                    Market(item["market"].upper()),
                    item["symbol"],
                    item["exchange"],
                    item.get("name", ""),
                )

    def list_watchlist(self, market: Market | None = None, enabled_only: bool = False) -> list[WatchlistItem]:
        with self._lock:
            rows = [
                r
                for r in self._watchlist
                if (market is None or r["market"] == market.value) and (not enabled_only or r["enabled"])
            ]
            return [
                WatchlistItem(
                    id=r["id"],
                    market=Market(r["market"]),
                    symbol=r["symbol"],
                    exchange=r["exchange"],
                    name=r["name"],
                    enabled=r["enabled"],
                )
                for r in rows
            ]

    def upsert_watchlist_item(
        self,
        market: Market,
        symbol: str,
        exchange: str,
        name: str = "",
        enabled: bool = True,
    ) -> WatchlistItem:
        sym = symbol.strip().upper()
        ex = exchange.strip().upper() or ("KRX" if market == Market.KR else "NASD")
        nm = name.strip() or sym
        with self._lock:
            for r in self._watchlist:
                if r["market"] == market.value and r["symbol"] == sym:
                    r.update({"exchange": ex, "name": nm, "enabled": enabled})
                    return WatchlistItem(id=r["id"], market=market, symbol=sym, exchange=ex, name=nm, enabled=enabled)
            row = {"id": self._next_id("watchlist"), "market": market.value, "symbol": sym, "exchange": ex, "name": nm, "enabled": enabled}
            self._watchlist.append(row)
            return WatchlistItem(id=row["id"], market=market, symbol=sym, exchange=ex, name=nm, enabled=enabled)

    def toggle_watchlist_item(self, item_id: int, enabled: bool) -> bool:
        with self._lock:
            for r in self._watchlist:
                if r["id"] == item_id:
                    r["enabled"] = enabled
                    return True
            return False

    def delete_watchlist_item(self, item_id: int) -> bool:
        with self._lock:
            before = len(self._watchlist)
            self._watchlist = [r for r in self._watchlist if r["id"] != item_id]
            return len(self._watchlist) < before

    def upsert_watchlist_ma60_snapshots(self, snapshots: list[WatchlistMa60Snapshot]) -> list[WatchlistMa60Snapshot]:
        saved: list[WatchlistMa60Snapshot] = []
        with self._lock:
            for s in snapshots:
                key = (s.scan_date, s.market.value, s.symbol.strip().upper())
                existing = self._wl_ma60_snapshots.get(key)
                rec_id = existing.id if existing and existing.id is not None else self._next_id("wl_ma60")
                item = s.model_copy(update={"id": rec_id, "symbol": s.symbol.strip().upper(), "exchange": s.exchange.strip().upper()})
                self._wl_ma60_snapshots[key] = item
                saved.append(item.model_copy())
        return saved

    def get_latest_watchlist_ma60_snapshots(self) -> list[WatchlistMa60Snapshot]:
        with self._lock:
            ordered = sorted(
                self._wl_ma60_snapshots.values(),
                key=lambda s: (s.scan_date, s.scanned_at, s.id or 0),
                reverse=True,
            )
            latest: dict[tuple[str, str], WatchlistMa60Snapshot] = {}
            for snap in ordered:
                key = (snap.market.value, snap.symbol)
                if key not in latest:
                    latest[key] = snap.model_copy()
            return list(latest.values())

    def has_watchlist_ma60_scan_for_date(self, scan_date: str, *, min_scanned_at_iso: str | None = None) -> bool:
        with self._lock:
            return any(
                s.scan_date == scan_date
                and (min_scanned_at_iso is None or s.scanned_at >= min_scanned_at_iso)
                for s in self._wl_ma60_snapshots.values()
            )

    def create_agent_run(self, run_uid: str, markets: list[Market], mode: str, dry_run: bool, model_name: str) -> int:
        with self._lock:
            run_id = self._next_id("runs")
            self._runs.append({
                "id": run_id,
                "run_uid": run_uid,
                "started_at": utc_now_iso(),
                "finished_at": None,
                "markets": [m.value for m in markets],
                "mode": mode,
                "dry_run": bool(dry_run),
                "model_name": model_name,
                "status": "RUNNING",
                "market_summary": "",
                "tool_trace": [],
                "error_message": None,
            })
            return run_id

    def complete_agent_run(
        self,
        run_id: int,
        status: str,
        market_summary: str,
        tool_trace: list[ToolCallTrace],
        error_message: str | None = None,
    ) -> None:
        with self._lock:
            for r in self._runs:
                if r["id"] == run_id:
                    r.update({
                        "finished_at": utc_now_iso(),
                        "status": status,
                        "market_summary": market_summary,
                        "tool_trace": [t.model_dump() for t in tool_trace],
                        "error_message": error_message,
                    })
                    return

    def record_decision(
        self,
        run_id: int,
        decision: TradeDecision,
        risk_result: RiskCheckResult,
        execution_status: OrderStatus,
    ) -> int:
        with self._lock:
            dec_id = self._next_id("decisions")
            self._decisions.append({
                "id": dec_id,
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "market": decision.market.value,
                "symbol": decision.symbol.upper(),
                "exchange": decision.exchange.upper(),
                "name": decision.name or decision.symbol.upper(),
                "action": decision.action.value,
                "quantity": decision.quantity,
                "order_type": decision.order_type.value,
                "limit_price": decision.limit_price,
                "confidence": decision.confidence,
                "stop_loss_price": decision.stop_loss_price,
                "take_profit_price": decision.take_profit_price,
                "reasoning": decision.reasoning,
                "key_factors": list(decision.key_factors),
                "risk_approved": bool(risk_result.approved),
                "risk_reasons": list(risk_result.reasons),
                "execution_status": execution_status.value,
            })
            return dec_id

    def record_order(
        self,
        run_id: int | None,
        decision_id: int | None,
        market: Market,
        symbol: str,
        exchange: str,
        name: str,
        side: OrderSide,
        quantity: int,
        order_type: str,
        price: float,
        currency: str,
        mode: str,
        dry_run: bool,
        result: OrderExecutionResult,
    ) -> int:
        with self._lock:
            ord_id = self._next_id("orders")
            self._orders.append({
                "id": ord_id,
                "run_id": run_id,
                "decision_id": decision_id,
                "created_at": utc_now_iso(),
                "market": market.value,
                "symbol": symbol.upper(),
                "exchange": exchange.upper(),
                "name": name or symbol.upper(),
                "side": side.value,
                "quantity": quantity,
                "order_type": order_type,
                "price": price,
                "amount": round(price * quantity, 2),
                "currency": currency,
                "status": result.status.value,
                "mode": mode,
                "dry_run": bool(dry_run),
                "kis_order_no": result.kis_order_no,
                "message": result.message,
                "raw_response": result.raw_response,
            })
            return ord_id

    def record_portfolio_snapshot(self, summary: PortfolioSummary) -> int:
        with self._lock:
            snap_id = self._next_id("snapshots")
            self._snapshots.append({
                "id": snap_id,
                "timestamp": summary.timestamp,
                "mode": summary.mode,
                "dry_run": bool(summary.dry_run),
                "kr_cash": summary.kr.cash_available,
                "kr_stock_eval": summary.kr.stock_eval_amount,
                "kr_total": summary.kr.total_eval_amount,
                "kr_pnl": summary.kr.unrealized_pnl,
                "us_cash": summary.us.cash_available,
                "us_stock_eval": summary.us.stock_eval_amount,
                "us_total": summary.us.total_eval_amount,
                "us_pnl": summary.us.unrealized_pnl,
                "usd_krw_rate": summary.usd_krw_rate,
                "total_equity_krw": summary.total_equity_krw,
                "positions": [p.model_dump() for p in [*summary.kr.positions, *summary.us.positions]],
            })
            return snap_id

    def count_orders_since(self, since_iso: str, statuses: tuple[str, ...] = ("SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN")) -> int:
        with self._lock:
            return sum(1 for o in self._orders if o["created_at"] >= since_iso and o["status"] in statuses)

    def has_recent_order_for_symbol(
        self,
        market: Market,
        symbol: str,
        within_minutes: int,
        statuses: tuple[str, ...] = ("SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN"),
    ) -> bool:
        if within_minutes <= 0:
            return False
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=within_minutes)).isoformat()
        with self._lock:
            return any(
                o["market"] == market.value
                and o["symbol"] == symbol.upper()
                and o["created_at"] >= cutoff
                and o["status"] in statuses
                for o in self._orders
            )

    def get_latest_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._snapshots[-1]) if self._snapshots else None

    def get_equity_history(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            return [{k: v for k, v in s.items() if k != "positions"} for s in self._snapshots[-limit:]]

    def get_daily_equity_history(self, days: int = 90) -> list[dict[str, Any]]:
        clamped_days = min(max(int(days), 1), 365)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=clamped_days)).isoformat()
        with self._lock:
            recent = [
                {k: v for k, v in s.items() if k != "positions"}
                for s in self._snapshots
                if str(s.get("timestamp", "")) >= cutoff
            ]
        return aggregate_daily_equity(recent)

    def get_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {**dict(r), "decisions": [dict(d) for d in self._decisions if d["run_id"] == r["id"]]}
                for r in reversed(self._runs[-limit:])
            ]

    def get_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(o) for o in reversed(self._orders[-limit:])]

    def get_order_by_id(self, order_id: int) -> dict[str, Any] | None:
        with self._lock:
            for o in self._orders:
                if o["id"] == order_id:
                    return dict(o)
            return None

    def update_order(
        self,
        order_id: int,
        *,
        order_type: str | None = None,
        quantity: int | None = None,
        price: float | None = None,
        amount: float | None = None,
        status: str | None = None,
        kis_order_no: str | None = None,
        message: str | None = None,
        raw_response: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            for o in self._orders:
                if o["id"] == order_id:
                    if order_type is not None:
                        o["order_type"] = order_type.strip().upper()
                    if quantity is not None:
                        o["quantity"] = int(quantity)
                    if price is not None:
                        o["price"] = float(price)
                    if amount is not None:
                        o["amount"] = round(float(amount), 2)
                    if status is not None:
                        o["status"] = status.strip().upper()
                    if kis_order_no is not None:
                        o["kis_order_no"] = kis_order_no.strip()
                    if message is not None:
                        o["message"] = message
                    if raw_response is not None:
                        o["raw_response"] = raw_response
                    return dict(o)
            return None

    def update_decision_execution_status(self, decision_id: int, execution_status: str) -> None:
        with self._lock:
            for d in self._decisions:
                if d["id"] == decision_id:
                    d["execution_status"] = execution_status.strip().upper()
                    return


class FakeBroker:
    """Minimal broker double for offline unit tests."""

    _PRICES = {
        ("KR", "005930"): ("삼성전자", 72_500.0, "KRX"),
        ("KR", "000660"): ("SK하이닉스", 198_000.0, "KRX"),
        ("KR", "035420"): ("NAVER", 205_000.0, "KRX"),
        ("US", "AAPL"): ("Apple", 228.50, "NASD"),
        ("US", "NVDA"): ("NVIDIA", 136.80, "NASD"),
        ("US", "MSFT"): ("Microsoft", 425.20, "NASD"),
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.kr_cash = 10_000_000.0
        self.us_cash = 10_000.0
        self.mock_executions: list[dict[str, Any]] = []

    def get_order_executions(self, *, markets: list[Market] | None = None, days: int = 7) -> list[dict[str, Any]]:
        targets = {m.value for m in (markets or [Market.KR, Market.US])}
        return [dict(r) for r in self.mock_executions if r.get("market") in targets]

    def get_quote(self, market: Market, symbol: str, exchange: str = "") -> Quote:
        name, price, ex = self._PRICES.get(
            (market.value, symbol.upper()),
            (symbol.upper(), 50_000.0 if market == Market.KR else 100.0, normalize_exchange_for_order(market, exchange)),
        )
        return Quote(
            market=market,
            symbol=symbol.upper(),
            exchange=ex,
            name=name,
            price=price,
            change=1.0,
            change_pct=0.5,
            volume=1_000_000,
            currency="KRW" if market == Market.KR else "USD",
        )

    def get_daily_ohlcv(self, market: Market, symbol: str, exchange: str = "", days: int = 90) -> list[OHLCVBar]:
        quote = self.get_quote(market, symbol, exchange)
        start = datetime(2026, 1, 2, tzinfo=timezone.utc).date()
        bars: list[OHLCVBar] = []
        p = quote.price * 0.9
        for i in range(days):
            p = round(p * (1.002 if i % 3 != 0 else 0.998), 2 if market == Market.US else 0)
            bars.append(
                OHLCVBar(
                    date=(start + timedelta(days=i)).isoformat(),
                    open=p,
                    high=round(p * 1.01, 2),
                    low=round(p * 0.99, 2),
                    close=p,
                    volume=1_000_000,
                )
            )
        return bars

    def get_portfolio_summary(self, enabled_markets: list[Market] | None = None) -> PortfolioSummary:
        kr_pos = Position(
            market=Market.KR,
            symbol="005930",
            exchange="KRX",
            name="삼성전자",
            quantity=10,
            avg_price=70_000.0,
            current_price=72_500.0,
            eval_amount=725_000.0,
            profit_loss=25_000.0,
            profit_loss_pct=3.57,
            currency="KRW",
        )
        kr = MarketAccount(
            market=Market.KR,
            currency="KRW",
            cash_available=self.kr_cash,
            stock_eval_amount=725_000.0,
            total_eval_amount=self.kr_cash + 725_000.0,
            unrealized_pnl=25_000.0,
            unrealized_pnl_pct=3.57,
            positions=[kr_pos],
        )
        us = MarketAccount(
            market=Market.US,
            currency="USD",
            cash_available=self.us_cash,
            stock_eval_amount=0.0,
            total_eval_amount=self.us_cash,
        )
        fx = DEFAULT_USD_KRW_RATE
        return PortfolioSummary(
            mode="real",
            dry_run=self.settings.dry_run,
            usd_krw_rate=fx,
            kr=kr,
            us=us,
            total_equity_krw=round(kr.total_eval_amount + us.total_eval_amount * fx, 0),
        )

    def place_order(
        self,
        market: Market,
        symbol: str,
        exchange: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float,
        *,
        slippage_pct: float = 0.5,
    ) -> OrderExecutionResult:
        exec_price = round_price_to_tick(market, price, side=side)
        status = OrderStatus.DRY_RUN if self.settings.dry_run else OrderStatus.SUBMITTED
        return OrderExecutionResult(
            status=status,
            kis_order_no=f"TEST-{int(time.time() * 1000)}",
            message="테스트 주문 처리 완료",
            executed_price=exec_price,
            quantity=quantity,
        )

    def check_connection(self) -> dict[str, Any]:
        return {"ok": True, "mode": "real"}


class OfflineNewsFetcher(NewsFetcher):
    def fetch_stock_news(self, market, symbol, name="", limit=5):
        return []


def build_test_service(settings: Settings, risk_config: RiskConfig | None = None) -> TradingToolService:
    db = FakeDatabase()
    if risk_config is not None:
        db.update_risk_config(risk_config)
    broker = FakeBroker(settings)
    return TradingToolService(
        settings=settings,
        db=db,
        broker=broker,
        risk_manager=RiskManager(settings, db),
        news_fetcher=OfflineNewsFetcher(),
    )
