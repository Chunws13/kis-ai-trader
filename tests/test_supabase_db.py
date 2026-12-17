from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from kis_ai_trader.config import Settings
from kis_ai_trader.db import SupabaseDatabase, create_database
from kis_ai_trader.models import (
    Market,
    MarketAccount,
    OrderExecutionResult,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSummary,
    RiskCheckResult,
    RiskConfig,
    ToolCallTrace,
    TradeAction,
    TradeDecision,
)


def test_create_database_factory() -> None:
    cfg_missing = Settings(
        _env_file=None,
        supabase_project_id="demo-project",
        supabase_url="https://demo.supabase.co",
        supabase_secret_key="",
    )
    with pytest.raises(ValueError, match="SUPABASE_SECRET_KEY"):
        create_database(cfg_missing)

    cfg_ready = cfg_missing.model_copy(update={"supabase_secret_key": "sb_secret_test_key"})
    db = create_database(cfg_ready)
    assert isinstance(db, SupabaseDatabase)
    assert db.backend_name == "supabase"


def test_supabase_database_crud_and_headers() -> None:
    captured_headers: list[dict[str, str]] = []
    state_store: dict[str, str] = {}
    risk_row: dict = {}
    watchlist_rows: list[dict] = []
    runs: list[dict] = []
    decisions: list[dict] = []
    orders: list[dict] = []
    snapshots: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        table = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8")) if request.content else None

        if table == "risk_config":
            if request.method == "POST":
                risk_row.clear()
                risk_row.update(body)
                return httpx.Response(201, json=[risk_row])
            if request.method == "GET":
                return httpx.Response(200, json=[risk_row] if risk_row else [])

        if table == "bot_state":
            if request.method == "POST":
                state_store[body["key"]] = body["value"]
                return httpx.Response(201)
            if request.method == "GET":
                key = request.url.params.get("key", "").removeprefix("eq.")
                return httpx.Response(200, json=[{"value": state_store[key]}] if key in state_store else [])

        if table == "watchlist":
            if request.method == "POST":
                item = {"id": len(watchlist_rows) + 1, **body}
                watchlist_rows.append(item)
                return httpx.Response(201, json=[item])
            if request.method == "GET":
                return httpx.Response(200, json=watchlist_rows)
            if request.method == "PATCH":
                row_id = int(request.url.params["id"].removeprefix("eq."))
                for r in watchlist_rows:
                    if r["id"] == row_id:
                        r.update(body)
                        return httpx.Response(200, json=[r])
                return httpx.Response(200, json=[])
            if request.method == "DELETE":
                row_id = int(request.url.params["id"].removeprefix("eq."))
                matched = [r for r in watchlist_rows if r["id"] == row_id]
                watchlist_rows[:] = [r for r in watchlist_rows if r["id"] != row_id]
                return httpx.Response(200, json=matched)

        if table == "agent_runs":
            if request.method == "POST":
                run = {"id": len(runs) + 1, **body}
                runs.append(run)
                return httpx.Response(201, json=[run])
            if request.method == "PATCH":
                row_id = int(request.url.params["id"].removeprefix("eq."))
                for r in runs:
                    if r["id"] == row_id:
                        r.update(body)
                return httpx.Response(204)
            if request.method == "GET":
                out = [
                    {**r, "ai_decisions": [d for d in decisions if d["run_id"] == r["id"]]}
                    for r in reversed(runs)
                ]
                return httpx.Response(200, json=out)

        if table == "ai_decisions":
            if request.method == "POST":
                d = {"id": len(decisions) + 1, **body}
                decisions.append(d)
                return httpx.Response(201, json=[d])
            if request.method == "GET":
                return httpx.Response(200, json=list(reversed(decisions)))

        if table == "orders":
            if request.method == "POST":
                o = {"id": len(orders) + 1, **body}
                orders.append(o)
                return httpx.Response(201, json=[o])
            if request.method == "GET":
                return httpx.Response(200, json=list(reversed(orders)))

        if table == "portfolio_snapshots":
            if request.method == "POST":
                s = {"id": len(snapshots) + 1, **body}
                snapshots.append(s)
                return httpx.Response(201, json=[s])
            if request.method == "GET":
                return httpx.Response(200, json=list(reversed(snapshots)))

        return httpx.Response(404, json={"message": f"unhandled {request.method} {table}"})

    # Modern sb_secret_ key -> apikey header only
    db = SupabaseDatabase(
        "https://demo.supabase.co",
        "sb_secret_abc123",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert db.check_connection()["ok"] is True
    assert captured_headers[-1]["apikey"] == "sb_secret_abc123"
    assert "authorization" not in {k.lower() for k in captured_headers[-1]}

    db.set_kill_switch(True, "점검 중지")
    assert db.is_kill_switch_active() is True

    updated_rc = db.update_risk_config(RiskConfig(max_order_amount_krw=750_000, max_order_amount_usd=550.0))
    assert updated_rc.max_order_amount_krw == 750_000
    assert db.get_risk_config().max_order_amount_usd == 550.0

    item = db.upsert_watchlist_item(Market.US, "NVDA", "NASD", "NVIDIA")
    assert item.id == 1
    assert db.toggle_watchlist_item(1, False) is True
    assert db.delete_watchlist_item(1) is True

    run_id = db.create_agent_run("uid-1", [Market.KR], "paper", True, "gemini-mcp-agent")
    dec = TradeDecision(
        market=Market.KR,
        symbol="005930",
        exchange="KRX",
        name="삼성전자",
        action=TradeAction.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=72000,
        confidence=0.82,
        stop_loss_price=68000,
        take_profit_price=82000,
        reasoning="분할 매수",
        key_factors=["정배열"],
    )
    dec_id = db.record_decision(run_id, dec, RiskCheckResult(approved=True), OrderStatus.DRY_RUN)
    db.record_order(
        run_id=run_id,
        decision_id=dec_id,
        market=Market.KR,
        symbol="005930",
        exchange="KRX",
        name="삼성전자",
        side=OrderSide.BUY,
        quantity=2,
        order_type="LIMIT",
        price=72000,
        currency="KRW",
        mode="paper",
        dry_run=True,
        result=OrderExecutionResult(status=OrderStatus.DRY_RUN, kis_order_no="DRY-1", executed_price=72000, quantity=2),
    )
    db.complete_agent_run(
        run_id,
        status="COMPLETED",
        market_summary="요약",
        tool_trace=[ToolCallTrace(step=1, tool_name="execute_trade", arguments={}, result_preview="ok", duration_ms=5)],
    )
    db.record_portfolio_snapshot(
        PortfolioSummary(
            mode="paper",
            dry_run=True,
            usd_krw_rate=1400.0,
            kr=MarketAccount(market=Market.KR, currency="KRW", cash_available=1_000_000, total_eval_amount=1_000_000),
            us=MarketAccount(market=Market.US, currency="USD"),
            total_equity_krw=1_000_000,
        )
    )

    assert db.get_recent_runs(limit=5)[0]["decisions"][0]["symbol"] == "005930"
    assert db.count_orders_since("2020-01-01T00:00:00+00:00") == 1
    assert db.has_recent_order_for_symbol(Market.KR, "005930", within_minutes=30) is True
    assert db.get_latest_snapshot()["total_equity_krw"] == 1_000_000
    assert len(db.get_equity_history()) == 1

    ai_targets = db.get_latest_decision_targets()
    assert ai_targets["KR:005930"].take_profit_price == 82000.0
    assert ai_targets["KR:005930"].stop_loss_price == 68000.0

    saved_t = db.upsert_position_target(Market.KR, "005930", take_profit_price=85000.0, stop_loss_price=67000.0)
    assert saved_t.source == "manual"
    assert db.list_position_targets()["KR:005930"].take_profit_price == 85000.0
    assert db.delete_position_target(Market.KR, "005930") is True
    assert "KR:005930" not in db.list_position_targets()

    # Legacy JWT key -> apikey + Authorization Bearer
    legacy_headers: list[dict[str, str]] = []
    legacy_db = SupabaseDatabase(
        "https://demo.supabase.co",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda req: (legacy_headers.append(dict(req.headers)), httpx.Response(200, json=[]))[1])
        ),
    )
    legacy_db.check_connection()
    assert legacy_headers[0]["authorization"].startswith("Bearer eyJ")
