from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from kis_ai_trader.config import DEFAULT_USD_KRW_RATE, Settings, load_settings
from kis_ai_trader.db import summarize_cash_flows
from kis_ai_trader.market.hours import KST, get_all_market_statuses
from kis_ai_trader.mcp_oauth import OAuthBasicToPostMiddleware
from kis_ai_trader.mcp_server import create_mcp_server
from kis_ai_trader.models import CashFlowItem, CashFlowType, Market, RiskConfig
from kis_ai_trader.tools_service import TradingToolService, build_tool_service

logger = logging.getLogger(__name__)
STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"


class WatchlistCreateRequest(BaseModel):
    market: Market
    symbol: str = Field(min_length=1, max_length=20)
    exchange: str = Field(default="")
    name: str = Field(default="")


class WatchlistToggleRequest(BaseModel):
    enabled: bool


class KillSwitchRequest(BaseModel):
    active: bool
    reason: str = ""


class PositionTargetUpdateRequest(BaseModel):
    take_profit_price: float | None = Field(default=None, gt=0)
    stop_loss_price: float | None = Field(default=None, gt=0)
    exit_reference_price: float | None = Field(default=None, gt=0)
    clear_take_profit: bool = False
    clear_stop_loss: bool = False
    clear_exit_reference: bool = False


class CashFlowCreateRequest(BaseModel):
    flow_date: str = Field(default="")
    flow_type: CashFlowType
    currency: Literal["KRW", "USD"] = "KRW"
    amount: float = Field(gt=0)
    fx_rate: float | None = Field(default=None, gt=0)
    apply_to_daily_baseline: bool = True
    note: str = Field(default="", max_length=200)


class OrderUpdateRequest(BaseModel):
    order_type: Literal["LIMIT", "MARKET"] | None = None
    quantity: int | None = Field(default=None, ge=1)
    price: float | None = Field(default=None, ge=0)
    status: str | None = None
    kis_order_no: str | None = None
    message: str | None = Field(default=None, max_length=400)


class NoCacheDashboardMiddleware:
    """Force no-store cache headers on dashboard HTML (`/`) and `/api/*` JSON routes."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path != "/" and not path.startswith("/api/"):
            await self.app(scope, receive, send)
            return

        async def send_with_no_cache(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in list(message.get("headers", []))
                    if k.lower() not in {b"cache-control", b"pragma", b"expires"}
                ]
                headers.extend(
                    [
                        (b"cache-control", b"no-store, no-cache, must-revalidate, max-age=0"),
                        (b"pragma", b"no-cache"),
                        (b"expires", b"0"),
                    ]
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_no_cache)


def _detect_unrecorded_cash_flow(
    snapshots: list[dict[str, Any]],
    recent_orders: list[dict[str, Any]],
    cash_flows: list[CashFlowItem],
) -> dict[str, Any] | None:
    """Detect probable external deposit/withdrawal between the latest two snapshots."""
    if len(snapshots) < 2:
        return None
    prev, curr = snapshots[-2], snapshots[-1]
    prev_ts = str(prev.get("timestamp") or "")
    curr_ts = str(curr.get("timestamp") or "")
    if not prev_ts or not curr_ts or prev_ts >= curr_ts:
        return None

    fx = float(curr.get("usd_krw_rate") or DEFAULT_USD_KRW_RATE)
    cash_delta_krw = round(
        (float(curr.get("kr_cash") or 0.0) - float(prev.get("kr_cash") or 0.0))
        + (float(curr.get("us_cash") or 0.0) - float(prev.get("us_cash") or 0.0)) * fx,
        0,
    )
    equity_delta_krw = round(
        float(curr.get("total_equity_krw") or 0.0) - float(prev.get("total_equity_krw") or 0.0),
        0,
    )

    # Require both cash and total equity to move >= 10,000 KRW in the same direction
    # (filters out stock price moves, FX conversions, and manual MTS stock trades).
    if abs(cash_delta_krw) < 10_000 or abs(equity_delta_krw) < 10_000:
        return None
    if cash_delta_krw * equity_delta_krw <= 0:
        return None

    # Ignore if a real order was executed in this window
    for o in recent_orders:
        if o.get("status") == "SUBMITTED":
            ots = str(o.get("created_at") or "")
            if prev_ts <= ots <= curr_ts:
                return None

    # Subtract new deposits/withdrawals already recorded after prev_ts
    recorded_delta_krw = sum(
        cf.signed_amount_krw
        for cf in cash_flows
        if cf.apply_to_daily_baseline and cf.created_at and cf.created_at >= prev_ts
    )
    remaining_delta_krw = round(cash_delta_krw - recorded_delta_krw, 0)
    if abs(remaining_delta_krw) < 10_000:
        return None

    return {
        "flow_type": CashFlowType.DEPOSIT.value if remaining_delta_krw > 0 else CashFlowType.WITHDRAWAL.value,
        "estimated_amount_krw": abs(remaining_delta_krw),
        "signed_delta_krw": remaining_delta_krw,
        "from_timestamp": prev_ts,
        "to_timestamp": curr_ts,
    }


class ToolPositionTargetUpdateRequest(BaseModel):
    market: Market
    symbol: str = Field(min_length=1, max_length=20)
    take_profit_price: float | None = Field(default=None, gt=0)
    stop_loss_price: float | None = Field(default=None, gt=0)
    exit_reference_price: float | None = Field(default=None, gt=0)
    clear_take_profit: bool = False
    clear_stop_loss: bool = False
    clear_exit_reference: bool = False


class ToolPreviewRiskRequest(BaseModel):
    market: Market
    symbol: str = Field(min_length=1, max_length=20)
    action: str = Field(description="BUY | SELL | HOLD")
    quantity: int = Field(ge=0)
    exchange: str = ""
    limit_price: float = 0.0
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    ignore_market_hours: bool = False


class ToolExecuteTradeRequest(BaseModel):
    market: Market
    symbol: str = Field(min_length=1, max_length=20)
    action: str = Field(description="BUY | SELL | HOLD")
    quantity: int = Field(default=0, ge=0)
    reasoning: str = Field(min_length=1, description="AI 판단 근거 (한국어 권장)")
    exchange: str = ""
    name: str = ""
    order_type: str = Field(default="LIMIT", description="LIMIT | MARKET")
    limit_price: float = 0.0
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    key_factors: list[str] = Field(default_factory=list)
    market_summary: str = ""
    agent_name: str = "rest-ai-agent"
    ignore_market_hours: bool = False


def create_app(
    settings: Settings | None = None,
    service: TradingToolService | None = None,
    *,
    public_url: str = "",
    enable_oauth: bool | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    tool_service = service or build_tool_service(cfg)

    resolved_public = (public_url.strip().rstrip("/") or cfg.resolved_public_url)
    use_oauth = (cfg.has_mcp_oauth and bool(resolved_public)) if enable_oauth is None else enable_oauth

    allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    if resolved_public:
        parsed_pub = urlparse(resolved_public)
        if parsed_pub.hostname:
            allowed_hosts.append(parsed_pub.hostname)
            allowed_hosts.append(f"{parsed_pub.hostname}:*")

    mcp_server = create_mcp_server(
        tool_service,
        public_url=resolved_public,
        enable_oauth=use_oauth,
    )
    mcp_http_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host=cfg.host,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "https://*"],
        ),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(
        title="KIS AI Trader · Cloud MCP & Dashboard Server",
        description=(
            "한국투자증권 국내/미국 실전 주식 자동매매 OAuth 2.0 MCP 서버(`/mcp`), "
            "REST Tool API(`/api/tools/*`), Supabase 모니터링 웹 대시보드(`/`) 통합 서버"
        ),
        version="0.5.0",
        lifespan=lifespan,
    )
    app.add_middleware(NoCacheDashboardMiddleware)
    if use_oauth:
        app.add_middleware(OAuthBasicToPostMiddleware)

    app.state.settings = cfg
    app.state.tool_service = tool_service
    app.state.mcp_server = mcp_server
    app.state.oauth_enabled = use_oauth

    # ------------------------------------------------------------------
    # Healthcheck & Web Dashboard Routes
    # ------------------------------------------------------------------
    @app.get("/healthz", tags=["System"])
    def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "real",
            "dry_run": cfg.dry_run,
            "db_backend": tool_service.db.backend_name,
            "oauth_enabled": use_oauth,
        }

    @app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
    def index() -> HTMLResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=500, detail="Dashboard HTML 파일을 찾을 수 없습니다.")
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/overview", tags=["Dashboard"])
    def get_overview() -> dict[str, Any]:
        db = tool_service.db
        rm = tool_service.risk_manager
        risk_cfg = rm.get_config()
        latest = db.get_latest_snapshot()
        if latest is None:
            try:
                summary = tool_service.refresh_portfolio_snapshot()
                latest = db.get_latest_snapshot()
                risk_snap = rm.get_risk_snapshot(summary)
            except Exception as exc:
                logger.warning("Initial portfolio snapshot failed: %s", exc)
                risk_snap = {
                    "kill_switch": db.get_kill_switch_status(),
                    "daily_change_pct": None,
                    "today_orders": rm.get_today_order_count(),
                    **risk_cfg.model_dump(),
                }
        else:
            today_str = datetime.now(timezone.utc).astimezone(KST).strftime("%Y-%m-%d")
            daily_pct = None
            if tool_service.portfolio_data_status(latest)["state"] == "cached":
                baseline = db.get_or_set_daily_baseline_equity(today_str, float(latest["total_equity_krw"]))
                daily_pct = (
                    round((float(latest["total_equity_krw"]) - baseline) / baseline * 100.0, 2)
                    if baseline > 0
                    else 0.0
                )
            risk_snap = {
                "kill_switch": db.get_kill_switch_status(),
                "daily_change_pct": daily_pct,
                "today_orders": rm.get_today_order_count(),
                **risk_cfg.model_dump(),
            }

        today_str = datetime.now(timezone.utc).astimezone(KST).strftime("%Y-%m-%d")
        cash_flows = db.list_cash_flows(limit=500)
        cur_eq = float(latest["total_equity_krw"]) if latest is not None else None
        cf_summary = summarize_cash_flows(cash_flows, current_equity_krw=cur_eq, today_kst=today_str)
        cf_hint = (
            _detect_unrecorded_cash_flow(db.get_equity_history(limit=2), db.get_recent_orders(limit=20), cash_flows)
            if tool_service.portfolio_data_status(latest)["state"] == "cached" else None
        )

        return {
            "config": {
                "mode": "real",
                "dry_run": cfg.dry_run,
                "db_backend": db.backend_name,
                "supabase_url": cfg.supabase_url,
                "supabase_project_id": cfg.supabase_project_id,
                "has_supabase_credentials": cfg.has_supabase_credentials,
                "has_kis_credentials": cfg.has_kis_credentials,
                "oauth_enabled": use_oauth,
                "oauth_client_id": cfg.mcp_oauth_client_id if use_oauth else "",
                "mcp_public_url": resolved_public,
                "enabled_markets": ["KR", "US"],
                "allow_off_hours_execution": risk_cfg.allow_off_hours_execution,
                "mcp_http_path": "/mcp",
                "openapi_docs_path": "/docs",
            },
            "market_hours": get_all_market_statuses(),
            "kill_switch": db.get_kill_switch_status(),
            "risk": risk_snap,
            "portfolio": latest,
            "portfolio_data_status": tool_service.portfolio_data_status(latest),
            "cash_flow_summary": cf_summary,
            "cash_flow_hint": cf_hint,
        }

    @app.get("/api/risk-config", tags=["Dashboard"])
    def get_risk_config() -> dict[str, Any]:
        return {"risk_config": tool_service.db.get_risk_config().model_dump()}

    @app.put("/api/risk-config", tags=["Dashboard"])
    def update_risk_config(payload: RiskConfig) -> dict[str, Any]:
        saved = tool_service.db.update_risk_config(payload)
        return {"ok": True, "risk_config": saved.model_dump()}

    @app.get("/api/equity", tags=["Dashboard"])
    def get_equity(limit: int = 120, mode: str = "snapshot", days: int = 90) -> dict[str, Any]:
        m = mode.strip().lower()
        if m == "daily":
            clamped_days = min(max(days, 1), 365)
            return {
                "mode": "daily",
                "days": clamped_days,
                "items": tool_service.db.get_daily_equity_history(days=clamped_days),
            }
        return {
            "mode": "snapshot",
            "items": tool_service.db.get_equity_history(limit=min(max(limit, 1), 500)),
        }

    @app.get("/api/runs", tags=["Dashboard"])
    def get_runs(limit: int = 15) -> dict[str, Any]:
        return {"items": tool_service.db.get_recent_runs(limit=min(max(limit, 1), 100))}

    @app.get("/api/position-targets", tags=["Dashboard"])
    def get_position_targets() -> dict[str, Any]:
        return {"items": tool_service.get_position_targets()}

    @app.put("/api/position-targets/{market}/{symbol}", tags=["Dashboard"])
    def update_position_target(
        market: Market,
        symbol: str,
        payload: PositionTargetUpdateRequest,
    ) -> dict[str, Any]:
        try:
            return tool_service.set_position_target(
                market.value,
                symbol,
                take_profit_price=payload.take_profit_price,
                stop_loss_price=payload.stop_loss_price,
                exit_reference_price=payload.exit_reference_price,
                clear_take_profit=payload.clear_take_profit,
                clear_stop_loss=payload.clear_stop_loss,
                clear_exit_reference=payload.clear_exit_reference,
                source="manual",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/position-targets/{market}/{symbol}", tags=["Dashboard"])
    def reset_position_target(market: Market, symbol: str) -> dict[str, Any]:
        return tool_service.reset_position_target(market.value, symbol)

    @app.get("/api/orders", tags=["Dashboard"])
    def get_orders(limit: int = 50) -> dict[str, Any]:
        return {"items": tool_service.db.get_recent_orders(limit=min(max(limit, 1), 200))}

    @app.post("/api/orders/sync", tags=["Dashboard"])
    async def sync_orders(days: int = 7, market: str = "ALL") -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.sync_order_executions, days=days, market=market)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.patch("/api/orders/{order_id}", tags=["Dashboard"])
    def patch_order(order_id: int, payload: OrderUpdateRequest) -> dict[str, Any]:
        try:
            return tool_service.update_order_record(
                order_id,
                order_type=payload.order_type,
                quantity=payload.quantity,
                price=payload.price,
                status=payload.status,
                kis_order_no=payload.kis_order_no,
                message=payload.message,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/watchlist", tags=["Dashboard"])
    def get_watchlist() -> dict[str, Any]:
        return tool_service.get_watchlist_with_ma60()

    @app.post("/api/watchlist/scan", tags=["Dashboard"])
    async def scan_watchlist_manual() -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.scan_watchlist_ma60, force=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/watchlist", tags=["Dashboard"])
    def add_watchlist(payload: WatchlistCreateRequest) -> dict[str, Any]:
        exchange = payload.exchange.strip().upper() or ("KRX" if payload.market == Market.KR else "NASD")
        item = tool_service.db.upsert_watchlist_item(
            market=payload.market,
            symbol=payload.symbol,
            exchange=exchange,
            name=payload.name or payload.symbol.upper(),
            enabled=True,
        )
        return {"item": item.model_dump()}

    @app.patch("/api/watchlist/{item_id}", tags=["Dashboard"])
    def toggle_watchlist(item_id: int, payload: WatchlistToggleRequest) -> dict[str, Any]:
        if not tool_service.db.toggle_watchlist_item(item_id, payload.enabled):
            raise HTTPException(status_code=404, detail="관심 종목을 찾을 수 없습니다.")
        return {"ok": True}

    @app.delete("/api/watchlist/{item_id}", tags=["Dashboard"])
    def delete_watchlist(item_id: int) -> dict[str, Any]:
        if not tool_service.db.delete_watchlist_item(item_id):
            raise HTTPException(status_code=404, detail="관심 종목을 찾을 수 없습니다.")
        return {"ok": True}

    @app.get("/api/cash-flows", tags=["Dashboard"])
    def get_cash_flows(limit: int = 200) -> dict[str, Any]:
        db = tool_service.db
        today_str = datetime.now(timezone.utc).astimezone(KST).strftime("%Y-%m-%d")
        items = db.list_cash_flows(limit=min(max(limit, 1), 1000))
        latest = db.get_latest_snapshot()
        cur_eq = float(latest["total_equity_krw"]) if latest is not None else None
        return {
            "items": [i.model_dump() for i in items],
            "summary": summarize_cash_flows(items, current_equity_krw=cur_eq, today_kst=today_str),
        }

    @app.post("/api/cash-flows", tags=["Dashboard"])
    def create_cash_flow(payload: CashFlowCreateRequest) -> dict[str, Any]:
        db = tool_service.db
        today_str = datetime.now(timezone.utc).astimezone(KST).strftime("%Y-%m-%d")
        flow_date = payload.flow_date.strip() or today_str
        try:
            datetime.strptime(flow_date, "%Y-%m-%d")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="날짜 형식은 YYYY-MM-DD 여야 합니다.") from exc

        if payload.currency == "KRW":
            fx_rate = 1.0
            amount_krw = round(payload.amount, 0)
        else:
            latest = db.get_latest_snapshot()
            default_fx = float(latest["usd_krw_rate"]) if latest and latest.get("usd_krw_rate") else DEFAULT_USD_KRW_RATE
            fx_rate = float(payload.fx_rate or default_fx)
            amount_krw = round(payload.amount * fx_rate, 0)

        item = db.add_cash_flow(
            flow_date=flow_date,
            flow_type=payload.flow_type,
            currency=payload.currency,
            amount=payload.amount,
            fx_rate=fx_rate,
            amount_krw=amount_krw,
            apply_to_daily_baseline=payload.apply_to_daily_baseline,
            note=payload.note,
        )

        adjusted_baseline: float | None = None
        if item.apply_to_daily_baseline and item.flow_date == today_str:
            adjusted_baseline = db.adjust_daily_baseline_equity(today_str, item.signed_amount_krw)

        return {
            "ok": True,
            "item": item.model_dump(),
            "adjusted_daily_baseline": adjusted_baseline,
        }

    @app.delete("/api/cash-flows/{flow_id}", tags=["Dashboard"])
    def remove_cash_flow(flow_id: int) -> dict[str, Any]:
        db = tool_service.db
        deleted = db.delete_cash_flow(flow_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="입출금 기록을 찾을 수 없습니다.")

        today_str = datetime.now(timezone.utc).astimezone(KST).strftime("%Y-%m-%d")
        adjusted_baseline: float | None = None
        if deleted.apply_to_daily_baseline and deleted.flow_date == today_str:
            adjusted_baseline = db.adjust_daily_baseline_equity(today_str, -deleted.signed_amount_krw)

        return {
            "ok": True,
            "deleted": deleted.model_dump(),
            "adjusted_daily_baseline": adjusted_baseline,
        }

    @app.post("/api/refresh-portfolio", tags=["Dashboard"])
    async def refresh_portfolio() -> dict[str, Any]:
        try:
            summary = await run_in_threadpool(tool_service.refresh_portfolio_snapshot)
            synced_orders = 0
            recent_orders = tool_service.db.get_recent_orders(limit=30)
            has_pending = any(
                not o.get("dry_run") and o.get("status") in {"SUBMITTED", "PARTIAL"} and o.get("kis_order_no")
                for o in recent_orders
            )
            if has_pending:
                try:
                    sync_res = await run_in_threadpool(tool_service.sync_order_executions, days=7)
                    synced_orders = int(sync_res.get("updated_count", 0))
                except Exception as exc:
                    logger.warning("Auto order sync during portfolio refresh failed: %s", exc)
            return {"ok": True, "portfolio": summary.model_dump(), "synced_orders": synced_orders}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.api_route("/api/cron/watchlist-scan", methods=["GET", "POST"], tags=["System"])
    async def cron_watchlist_scan(force: bool = False) -> dict[str, Any]:
        """Scheduled weekday post-close (15:40+ KST) once-daily MA60 scan for watchlist candidates.

        Always returns HTTP 200 so external cron jobs are not disabled on transient errors.
        """
        try:
            return await run_in_threadpool(tool_service.scan_watchlist_ma60, force=force)
        except Exception as exc:
            logger.warning("Cron watchlist MA60 scan skipped due to error: %s", exc)
            return {"ok": False, "scanned": False, "error": str(exc)}

    @app.api_route("/api/cron/snapshot", methods=["GET", "POST"], tags=["System"])
    async def cron_snapshot(min_interval_minutes: int = 60) -> dict[str, Any]:
        """Keep-alive & scheduled snapshot endpoint for external cron (e.g. cron-job.org).

        Records a fresh KIS portfolio snapshot at most once per `min_interval_minutes`
        (or once a new KST date starts, with a 5-minute hard anti-spam floor), and
        automatically triggers the once-daily weekday post-close (15:40+ KST) watchlist MA60 scan.
        Always returns HTTP 200 so external cron jobs are not disabled during KIS maintenance.
        """
        interval = min(max(int(min_interval_minutes), 5), 1440)
        now_utc = datetime.now(timezone.utc)
        now_kst_date = now_utc.astimezone(KST).strftime("%Y-%m-%d")

        async def _try_daily_watchlist_scan() -> dict[str, Any] | None:
            try:
                return await run_in_threadpool(tool_service.scan_watchlist_ma60, force=False)
            except Exception as exc:
                logger.warning("Piggyback watchlist MA60 scan failed: %s", exc)
                return {"ok": False, "scanned": False, "error": str(exc)}

        latest = tool_service.db.get_latest_snapshot()
        if latest and latest.get("timestamp"):
            ts_str = str(latest["timestamp"]).strip()
            if ts_str.endswith("Z"):
                ts_str = ts_str[:-1] + "+00:00"
            try:
                last_dt = datetime.fromisoformat(ts_str)
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                elapsed_min = (now_utc - last_dt).total_seconds() / 60.0
                last_kst_date = last_dt.astimezone(KST).strftime("%Y-%m-%d")
                is_new_day = last_kst_date != now_kst_date
                if elapsed_min < 5.0 or (not is_new_day and elapsed_min < interval):
                    wl_scan = await _try_daily_watchlist_scan()
                    return {
                        "ok": True,
                        "recorded": False,
                        "reason": "throttled",
                        "min_interval_minutes": interval,
                        "elapsed_minutes": round(elapsed_min, 1),
                        "last_timestamp": latest["timestamp"],
                        "total_equity_krw": latest.get("total_equity_krw"),
                        "watchlist_scan": wl_scan,
                    }
            except ValueError:
                pass

        try:
            summary = await run_in_threadpool(tool_service.refresh_portfolio_snapshot)
            wl_scan = await _try_daily_watchlist_scan()
            return {
                "ok": True,
                "recorded": True,
                "timestamp": summary.timestamp,
                "total_equity_krw": summary.total_equity_krw,
                "watchlist_scan": wl_scan,
            }
        except Exception as exc:
            logger.warning("Cron portfolio snapshot skipped due to error: %s", exc)
            return {
                "ok": False,
                "recorded": False,
                "reason": "portfolio_refresh_failed",
                "last_timestamp": latest.get("timestamp") if latest else None,
                "error": str(exc),
            }

    @app.post("/api/kill-switch", tags=["Dashboard"])
    def set_kill_switch(payload: KillSwitchRequest) -> dict[str, Any]:
        return tool_service.set_kill_switch(payload.active, payload.reason)

    # ------------------------------------------------------------------
    # REST Tool API (/api/tools/*)
    # ------------------------------------------------------------------
    @app.get("/api/tools/market-status", tags=["AI Agent Tools"])
    def tool_market_status() -> dict[str, Any]:
        return tool_service.get_market_status()

    @app.get("/api/tools/portfolio", tags=["AI Agent Tools"])
    async def tool_portfolio(refresh: bool = True) -> dict[str, Any]:
        return await run_in_threadpool(tool_service.get_portfolio_summary, refresh)

    @app.get("/api/tools/watchlist", tags=["AI Agent Tools"])
    def tool_watchlist(market: str = "ALL", enabled_only: bool = True) -> dict[str, Any]:
        return tool_service.get_watchlist(market=market, enabled_only=enabled_only)

    @app.post("/api/tools/scan-watchlist-ma60", tags=["AI Agent Tools"])
    async def tool_scan_watchlist_ma60(force: bool = True) -> dict[str, Any]:
        try:
            scan_res = await run_in_threadpool(tool_service.scan_watchlist_ma60, force=force)
            view = tool_service.get_watchlist_with_ma60()
            return {**scan_res, "summary": view["summary"], "items": view["items"]}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/quote", tags=["AI Agent Tools"])
    async def tool_quote(market: str, symbol: str, exchange: str = "") -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.get_stock_quote, market, symbol, exchange)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/watchlist-quotes", tags=["AI Agent Tools"])
    async def tool_watchlist_quotes(market: str = "ALL") -> dict[str, Any]:
        return await run_in_threadpool(tool_service.get_watchlist_quotes, market)

    @app.get("/api/tools/technical", tags=["AI Agent Tools"])
    async def tool_technical(market: str, symbol: str, exchange: str = "", days: int = 90) -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.get_stock_technical_analysis, market, symbol, exchange, days)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/news", tags=["AI Agent Tools"])
    async def tool_news(market: str, symbol: str, name: str = "", limit: int = 5) -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.get_stock_news, market, symbol, name, limit)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tools/preview-risk", tags=["AI Agent Tools"])
    async def tool_preview_risk(payload: ToolPreviewRiskRequest) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                tool_service.preview_order_risk,
                payload.market.value,
                payload.symbol,
                payload.action,
                payload.quantity,
                exchange=payload.exchange,
                limit_price=payload.limit_price,
                confidence=payload.confidence,
                ignore_market_hours=payload.ignore_market_hours,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tools/execute-trade", tags=["AI Agent Tools"])
    async def tool_execute_trade(payload: ToolExecuteTradeRequest) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                tool_service.execute_trade,
                payload.market.value,
                payload.symbol,
                payload.action,
                payload.quantity,
                payload.reasoning,
                exchange=payload.exchange,
                name=payload.name,
                order_type=payload.order_type,
                limit_price=payload.limit_price,
                confidence=payload.confidence,
                stop_loss_price=payload.stop_loss_price,
                take_profit_price=payload.take_profit_price,
                key_factors=payload.key_factors,
                market_summary=payload.market_summary,
                agent_name=payload.agent_name,
                ignore_market_hours=payload.ignore_market_hours,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tools/history", tags=["AI Agent Tools"])
    def tool_history(limit: int = 20) -> dict[str, Any]:
        return tool_service.get_recent_trades_and_decisions(limit=limit)

    @app.post("/api/tools/sync-orders", tags=["AI Agent Tools"])
    async def tool_sync_orders(days: int = 7, market: str = "ALL") -> dict[str, Any]:
        try:
            return await run_in_threadpool(tool_service.sync_order_executions, days=days, market=market)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/tools/position-target", tags=["AI Agent Tools"])
    def tool_update_position_target(payload: ToolPositionTargetUpdateRequest) -> dict[str, Any]:
        try:
            return tool_service.set_position_target(
                payload.market.value,
                payload.symbol,
                take_profit_price=payload.take_profit_price,
                stop_loss_price=payload.stop_loss_price,
                exit_reference_price=payload.exit_reference_price,
                clear_take_profit=payload.clear_take_profit,
                clear_stop_loss=payload.clear_stop_loss,
                clear_exit_reference=payload.clear_exit_reference,
                source="ai",
                preserve_unset=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    app.mount("/", mcp_http_app)
    return app
