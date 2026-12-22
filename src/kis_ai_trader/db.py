from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol

import httpx

from kis_ai_trader.config import Settings
from kis_ai_trader.models import (
    CashFlowItem,
    CashFlowType,
    Market,
    OrderExecutionResult,
    OrderSide,
    OrderStatus,
    PortfolioSummary,
    PositionTarget,
    RiskCheckResult,
    RiskConfig,
    ToolCallTrace,
    TradeDecision,
    WatchlistItem,
    WatchlistMa60Snapshot,
    WatchlistMa60Status,
    WatchlistSwingStatus,
    classify_swing_status,
    utc_now_iso,
)

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))
POSITION_TARGETS_STATE_KEY = "position_targets"


def position_target_key(market: Market | str, symbol: str) -> str:
    mkt = market.value if isinstance(market, Market) else str(market).strip().upper()
    return f"{mkt}:{symbol.strip().upper()}"


def parse_position_targets_state(raw: str | None) -> dict[str, PositionTarget]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    targets: dict[str, PositionTarget] = {}
    for key, val in parsed.items():
        if not isinstance(val, dict):
            continue
        try:
            item = PositionTarget.model_validate(val)
            targets[position_target_key(item.market, item.symbol)] = item
        except Exception:
            continue
    return targets


def serialize_position_targets_state(targets: dict[str, PositionTarget]) -> str:
    return json.dumps({k: v.model_dump(mode="json") for k, v in sorted(targets.items())}, ensure_ascii=False)


def extract_latest_decision_targets(rows: list[dict[str, Any]]) -> dict[str, PositionTarget]:
    """Extract the most recent AI-provided take-profit / stop-loss per (market, symbol)."""
    latest: dict[str, PositionTarget] = {}
    for row in rows:
        status = str(row.get("execution_status") or "").upper()
        if status in {"REJECTED", "FAILED"}:
            continue
        raw_tp = row.get("take_profit_price")
        raw_sl = row.get("stop_loss_price")
        tp = float(raw_tp) if raw_tp is not None and float(raw_tp) > 0 else None
        sl = float(raw_sl) if raw_sl is not None and float(raw_sl) > 0 else None
        if tp is None and sl is None:
            continue
        try:
            mkt = Market(str(row.get("market") or "").upper())
        except ValueError:
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        key = position_target_key(mkt, sym)
        if key in latest:
            continue
        latest[key] = PositionTarget(
            market=mkt,
            symbol=sym,
            take_profit_price=tp,
            stop_loss_price=sl,
            source="ai",
            updated_at=str(row.get("created_at") or utc_now_iso()),
        )
    return latest


def _parse_iso_dt(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def aggregate_daily_equity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse timestamped snapshots into one latest closing point per KST date."""
    by_date: dict[str, dict[str, Any]] = {}
    for row in rows:
        dt = _parse_iso_dt(row.get("timestamp"))
        date_key = dt.astimezone(_KST).strftime("%Y-%m-%d") if dt else str(row.get("timestamp", ""))[:10]
        if not date_key:
            continue
        existing = by_date.get(date_key)
        cur_key = (str(row.get("timestamp", "")), int(row.get("id", 0)))
        if existing is None or cur_key >= (str(existing.get("timestamp", "")), int(existing.get("id", 0))):
            entry = dict(row)
            entry["date"] = date_key
            by_date[date_key] = entry
    return [by_date[k] for k in sorted(by_date.keys())]


def summarize_cash_flows(
    items: list[CashFlowItem],
    *,
    current_equity_krw: float | None,
    today_kst: str,
) -> dict[str, Any]:
    total_dep = round(sum(i.amount_krw for i in items if i.flow_type == CashFlowType.DEPOSIT), 0)
    total_wd = round(sum(i.amount_krw for i in items if i.flow_type == CashFlowType.WITHDRAWAL), 0)
    net_invested = round(total_dep - total_wd, 0)
    today_net = round(sum(i.signed_amount_krw for i in items if i.flow_date == today_kst), 0)

    net_profit: float | None = None
    net_return_pct: float | None = None
    if items and current_equity_krw is not None:
        net_profit = round(float(current_equity_krw) - net_invested, 0)
        if net_invested > 0:
            net_return_pct = round((net_profit / net_invested) * 100.0, 2)

    return {
        "count": len(items),
        "total_deposited_krw": total_dep,
        "total_withdrawn_krw": total_wd,
        "net_invested_krw": net_invested,
        "today_net_flow_krw": today_net,
        "net_profit_krw": net_profit,
        "net_return_pct": net_return_pct,
    }


class SupabaseDatabaseError(RuntimeError):
    """Raised when a Supabase PostgREST operation fails."""


class TradingRepository(Protocol):
    """Repository interface implemented by SupabaseDatabase."""

    backend_name: str

    def check_connection(self) -> dict[str, Any]: ...
    def get_state(self, key: str, default: str | None = None) -> str | None: ...
    def set_state(self, key: str, value: str) -> None: ...
    def is_kill_switch_active(self) -> bool: ...
    def set_kill_switch(self, active: bool, reason: str = "") -> None: ...
    def get_kill_switch_status(self) -> dict[str, Any]: ...
    def get_risk_config(self) -> RiskConfig: ...
    def update_risk_config(self, cfg: RiskConfig) -> RiskConfig: ...
    def list_position_targets(self) -> dict[str, PositionTarget]: ...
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
    ) -> PositionTarget: ...
    def delete_position_target(self, market: Market, symbol: str) -> bool: ...
    def get_latest_decision_targets(self, limit: int = 200) -> dict[str, PositionTarget]: ...
    def get_or_set_daily_baseline_equity(self, date_str: str, current_equity_krw: float) -> float: ...
    def adjust_daily_baseline_equity(self, date_str: str, delta_krw: float) -> float | None: ...
    def list_cash_flows(self, limit: int = 200) -> list[CashFlowItem]: ...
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
    ) -> CashFlowItem: ...
    def delete_cash_flow(self, flow_id: int) -> CashFlowItem | None: ...
    def seed_watchlist_if_empty(self, items: list[dict[str, str]]) -> None: ...
    def list_watchlist(self, market: Market | None = None, enabled_only: bool = False) -> list[WatchlistItem]: ...
    def upsert_watchlist_item(self, market: Market, symbol: str, exchange: str, name: str = "", enabled: bool = True) -> WatchlistItem: ...
    def toggle_watchlist_item(self, item_id: int, enabled: bool) -> bool: ...
    def delete_watchlist_item(self, item_id: int) -> bool: ...
    def upsert_watchlist_ma60_snapshots(self, snapshots: list[WatchlistMa60Snapshot]) -> list[WatchlistMa60Snapshot]: ...
    def get_latest_watchlist_ma60_snapshots(self) -> list[WatchlistMa60Snapshot]: ...
    def has_watchlist_ma60_scan_for_date(self, scan_date: str, *, min_scanned_at_iso: str | None = None) -> bool: ...
    def create_agent_run(self, run_uid: str, markets: list[Market], mode: str, dry_run: bool, model_name: str) -> int: ...
    def complete_agent_run(self, run_id: int, status: str, market_summary: str, tool_trace: list[ToolCallTrace], error_message: str | None = None) -> None: ...
    def record_decision(self, run_id: int, decision: TradeDecision, risk_result: RiskCheckResult, execution_status: OrderStatus) -> int: ...
    def record_order(self, run_id: int | None, decision_id: int | None, market: Market, symbol: str, exchange: str, name: str, side: OrderSide, quantity: int, order_type: str, price: float, currency: str, mode: str, dry_run: bool, result: OrderExecutionResult) -> int: ...
    def record_portfolio_snapshot(self, summary: PortfolioSummary) -> int: ...
    def count_orders_since(self, since_iso: str, statuses: tuple[str, ...] = ("SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN")) -> int: ...
    def has_recent_order_for_symbol(self, market: Market, symbol: str, within_minutes: int, statuses: tuple[str, ...] = ("SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN")) -> bool: ...
    def get_latest_snapshot(self) -> dict[str, Any] | None: ...
    def get_equity_history(self, limit: int = 120) -> list[dict[str, Any]]: ...
    def get_daily_equity_history(self, days: int = 90) -> list[dict[str, Any]]: ...
    def get_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]: ...
    def get_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def get_order_by_id(self, order_id: int) -> dict[str, Any] | None: ...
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
    ) -> dict[str, Any] | None: ...
    def update_decision_execution_status(self, decision_id: int, execution_status: str) -> None: ...


class SupabaseDatabase:
    """Supabase PostgreSQL repository via PostgREST HTTPS API.

    Supports both modern Supabase Secret keys (`sb_secret_...`) and legacy
    `service_role` JWT keys without requiring native Postgres C drivers.
    """

    backend_name = "supabase"

    def __init__(
        self,
        supabase_url: str,
        api_key: str,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.supabase_url = supabase_url.rstrip("/")
        self.rest_url = f"{self.supabase_url}/rest/v1"
        self.api_key = api_key.strip()
        if not self.supabase_url or not self.api_key:
            raise ValueError("SUPABASE_URL 및 SUPABASE_SECRET_KEY가 모두 필요합니다.")
        self._http = http_client or httpx.Client(timeout=timeout)
        self._owns_client = http_client is None

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _headers(self, *, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {self.api_key}"
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def _request(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        prefer: str | None = None,
    ) -> Any:
        url = f"{self.rest_url}/{table}"
        verb = method.upper()
        max_attempts = 2 if verb == "GET" else 1
        resp: httpx.Response | None = None
        for attempt in range(max_attempts):
            try:
                resp = self._http.request(
                    method=verb,
                    url=url,
                    headers=self._headers(prefer=prefer),
                    params=params,
                    json=json_body,
                )
                break
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
                if attempt + 1 < max_attempts:
                    logger.warning("Supabase transient %s error on %s, retrying once: %s", verb, table, exc)
                    continue
                raise SupabaseDatabaseError(f"Supabase 네트워크 오류 ({table}): {exc}") from exc
            except httpx.HTTPError as exc:
                raise SupabaseDatabaseError(f"Supabase 네트워크 오류 ({table}): {exc}") from exc

        assert resp is not None
        if resp.status_code >= 400:
            raise SupabaseDatabaseError(
                f"Supabase API 오류 ({resp.status_code} {method} {table}): {resp.text[:400]}"
            )

        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    def check_connection(self) -> dict[str, Any]:
        rows = self._request("GET", "watchlist", params={"select": "id", "limit": "1"})
        return {
            "ok": True,
            "backend": "supabase",
            "supabase_url": self.supabase_url,
            "watchlist_reachable": isinstance(rows, list),
        }

    # --- Bot State & Risk Config ---
    def get_state(self, key: str, default: str | None = None) -> str | None:
        rows = self._request("GET", "bot_state", params={"select": "value", "key": f"eq.{key}", "limit": "1"})
        if isinstance(rows, list) and rows:
            return str(rows[0].get("value", default if default is not None else ""))
        return default

    def set_state(self, key: str, value: str) -> None:
        self._request(
            "POST",
            "bot_state",
            params={"on_conflict": "key"},
            json_body={"key": key, "value": value, "updated_at": utc_now_iso()},
            prefer="resolution=merge-duplicates,return=minimal",
        )

    def is_kill_switch_active(self) -> bool:
        return (self.get_state("kill_switch", "false") or "false").lower() == "true"

    def set_kill_switch(self, active: bool, reason: str = "") -> None:
        self.set_state("kill_switch", "true" if active else "false")
        self.set_state("kill_switch_reason", reason)

    def get_kill_switch_status(self) -> dict[str, Any]:
        return {
            "active": self.is_kill_switch_active(),
            "reason": self.get_state("kill_switch_reason", "") or "",
        }

    def get_risk_config(self) -> RiskConfig:
        rows = self._request("GET", "risk_config", params={"select": "*", "id": "eq.1", "limit": "1"})
        if isinstance(rows, list) and rows:
            row = dict(rows[0])
            row.pop("id", None)
            return RiskConfig.model_validate(row)
        return self.update_risk_config(RiskConfig())

    def update_risk_config(self, cfg: RiskConfig) -> RiskConfig:
        payload = cfg.model_dump(exclude={"updated_at"})
        payload["id"] = 1
        payload["updated_at"] = utc_now_iso()
        rows = self._request(
            "POST",
            "risk_config",
            params={"on_conflict": "id"},
            json_body=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        if isinstance(rows, list) and rows:
            row = dict(rows[0])
            row.pop("id", None)
            return RiskConfig.model_validate(row)
        return cfg.model_copy(update={"updated_at": payload["updated_at"]})

    # --- Position Targets (Take-Profit / Stop-Loss) ---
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
        targets = self.list_position_targets()
        if key not in targets:
            return False
        targets.pop(key, None)
        self.set_state(POSITION_TARGETS_STATE_KEY, serialize_position_targets_state(targets))
        return True

    def get_latest_decision_targets(self, limit: int = 200) -> dict[str, PositionTarget]:
        rows = self._request(
            "GET",
            "ai_decisions",
            params={
                "select": "id,market,symbol,action,stop_loss_price,take_profit_price,created_at,execution_status",
                "order": "id.desc",
                "limit": str(limit),
            },
        ) or []
        return extract_latest_decision_targets(rows)

    def get_or_set_daily_baseline_equity(self, date_str: str, current_equity_krw: float) -> float:
        key = f"daily_baseline_equity_krw:{date_str}"
        existing = self.get_state(key)
        if existing is not None:
            try:
                val = float(existing)
                if val > 0:
                    return val
            except ValueError:
                pass
        if current_equity_krw > 0:
            self.set_state(key, f"{current_equity_krw:.2f}")
        return current_equity_krw

    def adjust_daily_baseline_equity(self, date_str: str, delta_krw: float) -> float | None:
        key = f"daily_baseline_equity_krw:{date_str}"
        existing = self.get_state(key)
        if existing is None:
            return None
        try:
            cur = float(existing)
        except ValueError:
            return None
        updated = max(0.0, round(cur + float(delta_krw), 2))
        self.set_state(key, f"{updated:.2f}")
        return updated

    # --- Cash Flows (Deposits / Withdrawals) ---
    def list_cash_flows(self, limit: int = 200) -> list[CashFlowItem]:
        rows = self._request(
            "GET",
            "cash_flows",
            params={
                "select": "id,flow_date,flow_type,currency,amount,fx_rate,amount_krw,apply_to_daily_baseline,note,created_at",
                "order": "flow_date.desc,id.desc",
                "limit": str(limit),
            },
        ) or []
        return [
            CashFlowItem(
                id=int(r["id"]),
                flow_date=str(r["flow_date"])[:10],
                flow_type=CashFlowType(str(r["flow_type"]).upper()),
                currency=str(r.get("currency", "KRW")).upper(),
                amount=float(r["amount"]),
                fx_rate=float(r.get("fx_rate", 1.0)),
                amount_krw=float(r["amount_krw"]),
                apply_to_daily_baseline=bool(r.get("apply_to_daily_baseline", True)),
                note=str(r.get("note") or ""),
                created_at=str(r.get("created_at") or ""),
            )
            for r in rows
        ]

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
        rows = self._request(
            "POST",
            "cash_flows",
            json_body={
                "flow_date": flow_date,
                "flow_type": flow_type.value,
                "currency": currency.upper(),
                "amount": round(float(amount), 2),
                "fx_rate": round(float(fx_rate), 4),
                "amount_krw": round(float(amount_krw), 0),
                "apply_to_daily_baseline": bool(apply_to_daily_baseline),
                "note": note.strip(),
                "created_at": utc_now_iso(),
            },
            prefer="return=representation",
        )
        r = rows[0]
        return CashFlowItem(
            id=int(r["id"]),
            flow_date=str(r["flow_date"])[:10],
            flow_type=CashFlowType(str(r["flow_type"]).upper()),
            currency=str(r.get("currency", "KRW")).upper(),
            amount=float(r["amount"]),
            fx_rate=float(r.get("fx_rate", 1.0)),
            amount_krw=float(r["amount_krw"]),
            apply_to_daily_baseline=bool(r.get("apply_to_daily_baseline", True)),
            note=str(r.get("note") or ""),
            created_at=str(r.get("created_at") or ""),
        )

    def delete_cash_flow(self, flow_id: int) -> CashFlowItem | None:
        rows = self._request(
            "DELETE",
            "cash_flows",
            params={"id": f"eq.{flow_id}"},
            prefer="return=representation",
        )
        if not isinstance(rows, list) or not rows:
            return None
        r = rows[0]
        return CashFlowItem(
            id=int(r["id"]),
            flow_date=str(r["flow_date"])[:10],
            flow_type=CashFlowType(str(r["flow_type"]).upper()),
            currency=str(r.get("currency", "KRW")).upper(),
            amount=float(r["amount"]),
            fx_rate=float(r.get("fx_rate", 1.0)),
            amount_krw=float(r["amount_krw"]),
            apply_to_daily_baseline=bool(r.get("apply_to_daily_baseline", True)),
            note=str(r.get("note") or ""),
            created_at=str(r.get("created_at") or ""),
        )

    # --- Watchlist ---
    def seed_watchlist_if_empty(self, items: list[dict[str, str]]) -> None:
        existing = self._request("GET", "watchlist", params={"select": "id", "limit": "1"})
        if isinstance(existing, list) and len(existing) > 0:
            return
        now = utc_now_iso()
        payload = [
            {
                "market": item["market"].upper(),
                "symbol": item["symbol"].upper(),
                "exchange": item["exchange"].upper(),
                "name": item.get("name") or item["symbol"].upper(),
                "enabled": True,
                "created_at": now,
            }
            for item in items
        ]
        if payload:
            self._request(
                "POST",
                "watchlist",
                params={"on_conflict": "market,symbol"},
                json_body=payload,
                prefer="resolution=ignore-duplicates,return=minimal",
            )

    def list_watchlist(self, market: Market | None = None, enabled_only: bool = False) -> list[WatchlistItem]:
        params: dict[str, str] = {
            "select": "id,market,symbol,exchange,name,enabled",
            "order": "market.asc,symbol.asc",
        }
        if market is not None:
            params["market"] = f"eq.{market.value}"
        if enabled_only:
            params["enabled"] = "eq.true"
        rows = self._request("GET", "watchlist", params=params) or []
        return [
            WatchlistItem(
                id=int(row["id"]),
                market=Market(row["market"]),
                symbol=row["symbol"],
                exchange=row["exchange"],
                name=row["name"],
                enabled=bool(row["enabled"]),
            )
            for row in rows
        ]

    def upsert_watchlist_item(
        self,
        market: Market,
        symbol: str,
        exchange: str,
        name: str = "",
        enabled: bool = True,
    ) -> WatchlistItem:
        symbol_clean = symbol.strip().upper()
        exchange_clean = exchange.strip().upper() or ("KRX" if market == Market.KR else "NASD")
        name_clean = name.strip() or symbol_clean
        rows = self._request(
            "POST",
            "watchlist",
            params={"on_conflict": "market,symbol"},
            json_body={
                "market": market.value,
                "symbol": symbol_clean,
                "exchange": exchange_clean,
                "name": name_clean,
                "enabled": bool(enabled),
                "created_at": utc_now_iso(),
            },
            prefer="resolution=merge-duplicates,return=representation",
        )
        row = rows[0]
        return WatchlistItem(
            id=int(row["id"]),
            market=Market(row["market"]),
            symbol=row["symbol"],
            exchange=row["exchange"],
            name=row["name"],
            enabled=bool(row["enabled"]),
        )

    def toggle_watchlist_item(self, item_id: int, enabled: bool) -> bool:
        rows = self._request(
            "PATCH",
            "watchlist",
            params={"id": f"eq.{item_id}"},
            json_body={"enabled": bool(enabled)},
            prefer="return=representation",
        )
        return isinstance(rows, list) and len(rows) > 0

    def delete_watchlist_item(self, item_id: int) -> bool:
        rows = self._request(
            "DELETE",
            "watchlist",
            params={"id": f"eq.{item_id}"},
            prefer="return=representation",
        )
        return isinstance(rows, list) and len(rows) > 0

    # --- Watchlist MA60 Daily Snapshots (separate table) ---
    @staticmethod
    def _row_to_ma60_snapshot(row: dict[str, Any]) -> WatchlistMa60Snapshot:
        close_price = float(row.get("close_price") or 0.0)
        ma20 = float(row["ma20"]) if row.get("ma20") is not None else None
        ma60 = float(row["ma60"]) if row.get("ma60") is not None else None
        raw_swing = str(row.get("swing_status") or "").strip().upper()
        try:
            swing_status = (
                WatchlistSwingStatus(raw_swing)
                if raw_swing
                else classify_swing_status(close_price, ma20, ma60)
            )
        except ValueError:
            swing_status = classify_swing_status(close_price, ma20, ma60)
        return WatchlistMa60Snapshot(
            id=int(row["id"]) if row.get("id") is not None else None,
            scan_date=str(row["scan_date"])[:10],
            market=Market(str(row["market"]).upper()),
            symbol=str(row["symbol"]).strip().upper(),
            exchange=str(row.get("exchange") or "KRX").strip().upper(),
            name=str(row.get("name") or ""),
            latest_bar_date=str(row.get("latest_bar_date") or ""),
            close_price=close_price,
            ma20=ma20,
            ma60=ma60,
            ma60_gap_pct=float(row["ma60_gap_pct"]) if row.get("ma60_gap_pct") is not None else None,
            ma60_status=WatchlistMa60Status(str(row.get("ma60_status") or "UNKNOWN").upper()),
            swing_status=swing_status,
            is_aligned=bool(row["is_aligned"]) if row.get("is_aligned") is not None else None,
            atr_14=float(row["atr_14"]) if row.get("atr_14") is not None else None,
            return_1d_pct=float(row["return_1d_pct"]) if row.get("return_1d_pct") is not None else None,
            return_5d_pct=float(row["return_5d_pct"]) if row.get("return_5d_pct") is not None else None,
            return_20d_pct=float(row["return_20d_pct"]) if row.get("return_20d_pct") is not None else None,
            scanned_at=str(row.get("scanned_at") or ""),
        )

    def upsert_watchlist_ma60_snapshots(self, snapshots: list[WatchlistMa60Snapshot]) -> list[WatchlistMa60Snapshot]:
        if not snapshots:
            return []
        payload = [
            {
                "scan_date": s.scan_date,
                "market": s.market.value,
                "symbol": s.symbol.strip().upper(),
                "exchange": s.exchange.strip().upper(),
                "name": s.name,
                "latest_bar_date": s.latest_bar_date,
                "close_price": float(s.close_price),
                "ma20": s.ma20,
                "ma60": s.ma60,
                "ma60_gap_pct": s.ma60_gap_pct,
                "ma60_status": s.ma60_status.value,
                "swing_status": s.swing_status.value,
                "is_aligned": s.is_aligned,
                "atr_14": s.atr_14,
                "return_1d_pct": s.return_1d_pct,
                "return_5d_pct": s.return_5d_pct,
                "return_20d_pct": s.return_20d_pct,
                "scanned_at": s.scanned_at or utc_now_iso(),
            }
            for s in snapshots
        ]
        rows = self._request(
            "POST",
            "watchlist_ma60_snapshots",
            params={"on_conflict": "scan_date,market,symbol"},
            json_body=payload,
            prefer="resolution=merge-duplicates,return=representation",
        ) or []
        return [self._row_to_ma60_snapshot(r) for r in rows]

    def get_latest_watchlist_ma60_snapshots(self) -> list[WatchlistMa60Snapshot]:
        rows = self._request(
            "GET",
            "watchlist_ma60_snapshots",
            params={
                "select": (
                    "id,scan_date,market,symbol,exchange,name,latest_bar_date,"
                    "close_price,ma20,ma60,ma60_gap_pct,ma60_status,swing_status,is_aligned,"
                    "atr_14,return_1d_pct,return_5d_pct,return_20d_pct,scanned_at"
                ),
                "order": "scan_date.desc,scanned_at.desc,id.desc",
                "limit": "300",
            },
        ) or []
        latest_by_symbol: dict[tuple[str, str], WatchlistMa60Snapshot] = {}
        for row in rows:
            snap = self._row_to_ma60_snapshot(row)
            key = (snap.market.value, snap.symbol)
            if key not in latest_by_symbol:
                latest_by_symbol[key] = snap
        return list(latest_by_symbol.values())

    def has_watchlist_ma60_scan_for_date(self, scan_date: str, *, min_scanned_at_iso: str | None = None) -> bool:
        params: dict[str, str] = {"select": "id", "scan_date": f"eq.{scan_date}", "limit": "1"}
        if min_scanned_at_iso:
            params["scanned_at"] = f"gte.{min_scanned_at_iso}"
        rows = self._request("GET", "watchlist_ma60_snapshots", params=params)
        return isinstance(rows, list) and len(rows) > 0

    # --- Runs, Decisions & Orders ---
    def create_agent_run(
        self,
        run_uid: str,
        markets: list[Market],
        mode: str,
        dry_run: bool,
        model_name: str,
    ) -> int:
        rows = self._request(
            "POST",
            "agent_runs",
            json_body={
                "run_uid": run_uid,
                "started_at": utc_now_iso(),
                "markets": [m.value for m in markets],
                "mode": mode,
                "dry_run": bool(dry_run),
                "model_name": model_name,
                "status": "RUNNING",
            },
            prefer="return=representation",
        )
        return int(rows[0]["id"])

    def complete_agent_run(
        self,
        run_id: int,
        status: str,
        market_summary: str,
        tool_trace: list[ToolCallTrace],
        error_message: str | None = None,
    ) -> None:
        self._request(
            "PATCH",
            "agent_runs",
            params={"id": f"eq.{run_id}"},
            json_body={
                "finished_at": utc_now_iso(),
                "status": status,
                "market_summary": market_summary,
                "tool_trace": [t.model_dump() for t in tool_trace],
                "error_message": error_message,
            },
            prefer="return=minimal",
        )

    def record_decision(
        self,
        run_id: int,
        decision: TradeDecision,
        risk_result: RiskCheckResult,
        execution_status: OrderStatus,
    ) -> int:
        rows = self._request(
            "POST",
            "ai_decisions",
            json_body={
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
                "key_factors": decision.key_factors,
                "risk_approved": bool(risk_result.approved),
                "risk_reasons": risk_result.reasons,
                "execution_status": execution_status.value,
            },
            prefer="return=representation",
        )
        return int(rows[0]["id"])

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
        amount = round(price * quantity, 2)
        rows = self._request(
            "POST",
            "orders",
            json_body={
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
                "amount": amount,
                "currency": currency,
                "status": result.status.value,
                "mode": mode,
                "dry_run": bool(dry_run),
                "kis_order_no": result.kis_order_no,
                "message": result.message,
                "raw_response": result.raw_response,
            },
            prefer="return=representation",
        )
        return int(rows[0]["id"])

    # --- Snapshots & Queries ---
    def record_portfolio_snapshot(self, summary: PortfolioSummary) -> int:
        positions_all = [p.model_dump() for p in [*summary.kr.positions, *summary.us.positions]]
        rows = self._request(
            "POST",
            "portfolio_snapshots",
            json_body={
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
                "positions": positions_all,
            },
            prefer="return=representation",
        )
        return int(rows[0]["id"])

    def count_orders_since(
        self,
        since_iso: str,
        statuses: tuple[str, ...] = ("SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN"),
    ) -> int:
        rows = self._request(
            "GET",
            "orders",
            params={
                "select": "id",
                "created_at": f"gte.{since_iso}",
                "status": f"in.({','.join(statuses)})",
            },
        )
        return len(rows) if isinstance(rows, list) else 0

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
        rows = self._request(
            "GET",
            "orders",
            params={
                "select": "id",
                "market": f"eq.{market.value}",
                "symbol": f"eq.{symbol.upper()}",
                "created_at": f"gte.{cutoff}",
                "status": f"in.({','.join(statuses)})",
                "limit": "1",
            },
        )
        return isinstance(rows, list) and len(rows) > 0

    def get_latest_snapshot(self) -> dict[str, Any] | None:
        rows = self._request("GET", "portfolio_snapshots", params={"select": "*", "order": "id.desc", "limit": "1"})
        if not isinstance(rows, list) or not rows:
            return None
        row = dict(rows[0])
        row["dry_run"] = bool(row.get("dry_run", True))
        row["positions"] = row.get("positions") or []
        return row

    def get_equity_history(self, limit: int = 120) -> list[dict[str, Any]]:
        rows = self._request(
            "GET",
            "portfolio_snapshots",
            params={
                "select": (
                    "id,timestamp,mode,dry_run,"
                    "kr_cash,kr_stock_eval,kr_total,kr_pnl,"
                    "us_cash,us_stock_eval,us_total,us_pnl,"
                    "usd_krw_rate,total_equity_krw"
                ),
                "order": "id.desc",
                "limit": str(limit),
            },
        ) or []
        items = [dict(r) for r in reversed(rows)]
        for item in items:
            item["dry_run"] = bool(item.get("dry_run", True))
        return items

    def get_daily_equity_history(self, days: int = 90) -> list[dict[str, Any]]:
        clamped_days = min(max(int(days), 1), 365)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=clamped_days)).isoformat()
        rows = self._request(
            "GET",
            "portfolio_snapshots",
            params={
                "select": (
                    "id,timestamp,mode,dry_run,"
                    "kr_cash,kr_stock_eval,kr_total,kr_pnl,"
                    "us_cash,us_stock_eval,us_total,us_pnl,"
                    "usd_krw_rate,total_equity_krw"
                ),
                "timestamp": f"gte.{cutoff}",
                "order": "id.desc",
                "limit": "2000",
            },
        ) or []
        items = [dict(r) for r in reversed(rows)]
        for item in items:
            item["dry_run"] = bool(item.get("dry_run", True))
        return aggregate_daily_equity(items)

    def get_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._request(
            "GET",
            "agent_runs",
            params={"select": "*,ai_decisions(*)", "order": "id.desc", "limit": str(limit)},
        ) or []
        results: list[dict[str, Any]] = []
        for row in rows:
            run_dict = dict(row)
            run_dict["dry_run"] = bool(run_dict.get("dry_run", True))
            run_dict["markets"] = run_dict.get("markets") or []
            run_dict["tool_trace"] = run_dict.get("tool_trace") or []
            raw_decisions = run_dict.pop("ai_decisions", None) or []
            run_dict["decisions"] = [
                {
                    **dict(dr),
                    "risk_approved": bool(dr.get("risk_approved", False)),
                    "key_factors": dr.get("key_factors") or [],
                    "risk_reasons": dr.get("risk_reasons") or [],
                }
                for dr in sorted(raw_decisions, key=lambda d: int(d.get("id", 0)))
            ]
            results.append(run_dict)
        return results

    def get_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._request("GET", "orders", params={"select": "*", "order": "id.desc", "limit": str(limit)}) or []
        return [{**dict(r), "dry_run": bool(r.get("dry_run", True))} for r in rows]

    def get_order_by_id(self, order_id: int) -> dict[str, Any] | None:
        rows = self._request("GET", "orders", params={"select": "*", "id": f"eq.{order_id}", "limit": "1"}) or []
        if not isinstance(rows, list) or not rows:
            return None
        return {**dict(rows[0]), "dry_run": bool(rows[0].get("dry_run", True))}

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
        patch: dict[str, Any] = {}
        if order_type is not None:
            patch["order_type"] = order_type.strip().upper()
        if quantity is not None:
            patch["quantity"] = int(quantity)
        if price is not None:
            patch["price"] = float(price)
        if amount is not None:
            patch["amount"] = round(float(amount), 2)
        if status is not None:
            patch["status"] = status.strip().upper()
        if kis_order_no is not None:
            patch["kis_order_no"] = kis_order_no.strip()
        if message is not None:
            patch["message"] = message
        if raw_response is not None:
            patch["raw_response"] = raw_response
        if not patch:
            return self.get_order_by_id(order_id)
        rows = self._request(
            "PATCH",
            "orders",
            params={"id": f"eq.{order_id}"},
            json_body=patch,
            prefer="return=representation",
        )
        if not isinstance(rows, list) or not rows:
            return None
        return {**dict(rows[0]), "dry_run": bool(rows[0].get("dry_run", True))}

    def update_decision_execution_status(self, decision_id: int, execution_status: str) -> None:
        self._request(
            "PATCH",
            "ai_decisions",
            params={"id": f"eq.{decision_id}"},
            json_body={"execution_status": execution_status.strip().upper()},
            prefer="return=minimal",
        )


def create_database(settings: Settings) -> SupabaseDatabase:
    """Create the SupabaseDatabase repository."""
    if not settings.has_supabase_credentials:
        ref = settings.supabase_project_id or "<project-ref>"
        raise ValueError(
            "Supabase 연결을 위해 SUPABASE_URL과 SUPABASE_SECRET_KEY 환경변수가 필요합니다.\n"
            f"Secret key 확인: https://supabase.com/dashboard/project/{ref}/settings/api-keys"
        )
    logger.info("Connecting to Supabase PostgreSQL (%s)", settings.supabase_url)
    return SupabaseDatabase(
        supabase_url=settings.supabase_url,
        api_key=settings.supabase_secret_key,
    )
