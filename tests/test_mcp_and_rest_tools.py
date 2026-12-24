from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import pytest
from fastapi.testclient import TestClient

from kis_ai_trader.config import Settings
from kis_ai_trader.dashboard.app import create_app
from kis_ai_trader.db import aggregate_daily_equity
from kis_ai_trader.mcp_server import create_mcp_server
from kis_ai_trader.models import (
    RiskConfig,
    WatchlistMa60Status,
    WatchlistSwingStatus,
    classify_ma60_gap,
    classify_swing_status,
    is_ma_aligned,
)
from tests.fakes import build_test_service


def _settings(*, dry_run: bool = False) -> Settings:
    return Settings(_env_file=None, dry_run=dry_run)


@pytest.mark.asyncio
async def test_mcp_server_tools_and_risk_enforcement() -> None:
    cfg = _settings(dry_run=False)
    service = build_test_service(
        cfg,
        risk_config=RiskConfig(
            max_order_amount_krw=500_000,
            max_order_amount_usd=1_000.0,
            allow_off_hours_execution=True,
        ),
    )
    mcp = create_mcp_server(service)

    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    expected = {
        "get_portfolio_summary",
        "get_market_status",
        "get_watchlist",
        "manage_watchlist",
        "scan_watchlist_ma60",
        "get_stock_quote",
        "get_watchlist_quotes",
        "get_stock_technical_analysis",
        "get_stock_news",
        "preview_order_risk",
        "execute_trade",
        "get_recent_trades_and_decisions",
        "sync_order_executions",
        "update_position_target",
        "set_kill_switch",
    }
    assert expected.issubset(tool_names)

    pf_res = await mcp.call_tool("get_portfolio_summary", {"refresh": True})
    assert not pf_res.is_error
    pf_data = pf_res.structured_content or json.loads(pf_res.content[0].text)
    assert pf_data["portfolio"]["total_equity_krw"] > 0

    tech_res = await mcp.call_tool(
        "get_stock_technical_analysis",
        {"market": "US", "symbol": "NVDA", "exchange": "NASD"},
    )
    assert not tech_res.is_error
    tech_data = tech_res.structured_content or json.loads(tech_res.content[0].text)
    assert tech_data["technical"]["rsi_14"] is not None

    # Risk-rejected BUY (exceeds $1,000 limit)
    rej_res = await mcp.call_tool(
        "execute_trade",
        {
            "market": "US",
            "symbol": "NVDA",
            "action": "BUY",
            "quantity": 50,
            "confidence": 0.85,
            "reasoning": "한도 초과 테스트 매수",
            "agent_name": "gemini-web-mcp",
        },
    )
    rej_data = rej_res.structured_content or json.loads(rej_res.content[0].text)
    assert rej_data["ok"] is False
    assert rej_data["status"] == "REJECTED"
    assert any("1회 주문 금액" in r for r in rej_data["risk_check"]["reasons"])

    # Valid BUY within risk limits -> SUBMITTED
    ok_res = await mcp.call_tool(
        "execute_trade",
        {
            "market": "US",
            "symbol": "NVDA",
            "action": "BUY",
            "quantity": 2,
            "confidence": 0.82,
            "reasoning": "기술적 정배열 및 모멘텀 확인 후 분할 매수",
            "key_factors": ["RSI 안정권", "정배열"],
            "agent_name": "gemini-web-mcp",
        },
    )
    ok_data = ok_res.structured_content or json.loads(ok_res.content[0].text)
    assert ok_data["ok"] is True
    assert ok_data["status"] == "SUBMITTED"
    assert ok_data["order"]["kis_order_no"]

    hist_res = await mcp.call_tool("get_recent_trades_and_decisions", {"limit": 10})
    hist_data = hist_res.structured_content or json.loads(hist_res.content[0].text)
    assert len(hist_data["runs"]) == 2
    assert len(hist_data["orders"]) == 2

    # Direct MCP target price update (without adding agent_runs or orders)
    tp_res = await mcp.call_tool(
        "update_position_target",
        {"market": "US", "symbol": "NVDA", "take_profit_price": 160.0, "stop_loss_price": 125.0},
    )
    assert not tp_res.is_error
    tp_data = tp_res.structured_content or json.loads(tp_res.content[0].text)
    assert tp_data["ok"] is True
    assert tp_data["target"]["take_profit_price"] == 160.0
    assert tp_data["target"]["stop_loss_price"] == 125.0
    assert tp_data["target"]["source"] == "ai"

    sl_res = await mcp.call_tool(
        "update_position_target",
        {"market": "US", "symbol": "NVDA", "stop_loss_price": 130.0},
    )
    assert not sl_res.is_error
    sl_data = sl_res.structured_content or json.loads(sl_res.content[0].text)
    assert sl_data["target"]["take_profit_price"] == 160.0
    assert sl_data["target"]["stop_loss_price"] == 130.0

    # Clear stop_loss_price explicitly using clear flag with no price arguments
    clr_res = await mcp.call_tool(
        "update_position_target",
        {"market": "US", "symbol": "NVDA", "clear_stop_loss": True},
    )
    assert not clr_res.is_error
    clr_data = clr_res.structured_content or json.loads(clr_res.content[0].text)
    assert clr_data["target"]["take_profit_price"] == 160.0
    assert clr_data["target"]["stop_loss_price"] is None

    # Set reference-only exit_reference_price (SMA20) and clear take_profit_price
    ref_res = await mcp.call_tool(
        "update_position_target",
        {"market": "US", "symbol": "NVDA", "exit_reference_price": 128.5, "clear_take_profit": True},
    )
    assert not ref_res.is_error
    ref_data = ref_res.structured_content or json.loads(ref_res.content[0].text)
    assert ref_data["target"]["take_profit_price"] is None
    assert ref_data["target"]["stop_loss_price"] is None
    assert ref_data["target"]["exit_reference_price"] == 128.5

    # Ensure no new runs or orders were created by target updates
    hist_after = await mcp.call_tool("get_recent_trades_and_decisions", {"limit": 10})
    hist_after_data = hist_after.structured_content or json.loads(hist_after.content[0].text)
    assert len(hist_after_data["runs"]) == 2
    assert len(hist_after_data["orders"]) == 2


def test_dashboard_rest_tools_and_streamable_http_mcp() -> None:
    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert client.get("/healthz").status_code == 200
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "no-store" in r_index.headers.get("cache-control", "")
        assert "KIS AI Trader" in r_index.text
        assert client.get("/docs").status_code == 200

        r_ov = client.get("/api/overview")
        assert "no-store" in r_ov.headers.get("cache-control", "")
        ov = r_ov.json()
        assert ov["config"]["mode"] == "real"
        assert ov["portfolio"]["total_equity_krw"] > 0

        # Watchlist CRUD
        r_add = client.post(
            "/api/watchlist",
            json={"market": "US", "symbol": "TSLA", "exchange": "NASD", "name": "Tesla"},
        )
        assert r_add.status_code == 200
        item_id = r_add.json()["item"]["id"]
        assert client.patch(f"/api/watchlist/{item_id}", json={"enabled": False}).status_code == 200
        assert client.delete(f"/api/watchlist/{item_id}").status_code == 200

        # REST Tool API
        assert client.get("/api/tools/market-status").status_code == 200
        assert client.get("/api/tools/quote?market=KR&symbol=005930").json()["quote"]["price"] > 0
        assert client.get("/api/tools/technical?market=KR&symbol=005930").json()["technical"]["sma_20"] is not None

        r_preview = client.post(
            "/api/tools/preview-risk",
            json={"market": "KR", "symbol": "005930", "action": "BUY", "quantity": 2, "confidence": 0.80},
        )
        assert r_preview.json()["risk_check"]["approved"] is True

        r_exec = client.post(
            "/api/tools/execute-trade",
            json={
                "market": "KR",
                "symbol": "005930",
                "action": "BUY",
                "quantity": 2,
                "confidence": 0.80,
                "reasoning": "웹 에이전트 REST 도구 호출 테스트",
                "key_factors": ["분할 매수"],
                "agent_name": "gemini-web-rest",
            },
        )
        assert r_exec.status_code == 200
        assert r_exec.json()["status"] == "DRY_RUN"

        r_hold = client.post(
            "/api/tools/execute-trade",
            json={
                "market": "US",
                "symbol": "MSFT",
                "action": "HOLD",
                "quantity": 0,
                "confidence": 0.62,
                "reasoning": "방향성 대기 관망",
                "agent_name": "gemini-web-rest",
            },
        )
        assert r_hold.status_code == 200
        assert r_hold.json()["status"] == "SKIPPED"

        assert len(client.get("/api/runs").json()["items"]) == 2
        assert len(client.get("/api/orders").json()["items"]) == 1
        assert len(client.get("/api/equity").json()["items"]) >= 2

        # Kill switch & RiskConfig editor
        assert client.post("/api/kill-switch", json={"active": True, "reason": "점검"}).json()["kill_switch"]["active"] is True
        r_rc = client.put(
            "/api/risk-config",
            json={
                "max_order_amount_krw": 800000,
                "max_order_amount_usd": 600.0,
                "max_position_weight_pct": 25.0,
                "max_open_positions_per_market": 6,
                "max_daily_loss_pct": 4.0,
                "max_daily_orders": 12,
                "order_cooldown_minutes": 15,
                "min_confidence": 0.70,
                "us_market_slippage_pct": 0.4,
                "allow_off_hours_execution": False,
            },
        )
        assert r_rc.status_code == 200
        assert r_rc.json()["risk_config"]["max_order_amount_krw"] == 800000
        assert client.get("/api/risk-config").json()["risk_config"]["max_order_amount_usd"] == 600.0

        # Streamable HTTP MCP (/mcp)
        mcp_headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        r_init = client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-client", "version": "0.1.0"},
                },
            },
        )
        assert r_init.status_code == 200
        assert r_init.json()["result"]["serverInfo"]["name"] == "kis-ai-trader"

        r_list = client.post(
            "/mcp",
            headers=mcp_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert r_list.status_code == 200
        listed = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert "execute_trade" in listed and "get_portfolio_summary" in listed


def test_daily_equity_aggregation_and_cron_snapshot() -> None:
    # 2026-12-16 14:50 UTC = 2026-12-16 23:50 KST
    # 2026-12-16 15:10 UTC = 2026-12-17 00:10 KST (rolls into next KST date!)
    # 2026-12-17 06:35 UTC = 2026-12-17 15:35 KST (latest on 2026-12-17)
    daily = aggregate_daily_equity(
        [
            {"id": 1, "timestamp": "2026-12-16T01:00:00+00:00", "total_equity_krw": 1_000_000},
            {"id": 2, "timestamp": "2026-12-16T14:50:00+00:00", "total_equity_krw": 1_020_000},
            {"id": 3, "timestamp": "2026-12-16T15:10:00+00:00", "total_equity_krw": 1_015_000},
            {"id": 4, "timestamp": "2026-12-17T06:35:00+00:00", "total_equity_krw": 1_050_000},
        ]
    )
    assert [d["date"] for d in daily] == ["2026-12-16", "2026-12-17"]
    assert daily[0]["total_equity_krw"] == 1_020_000
    assert daily[1]["total_equity_krw"] == 1_050_000

    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # First cron call records snapshot when none exists yet
        r1 = client.get("/api/cron/snapshot?min_interval_minutes=60")
        assert r1.status_code == 200
        assert r1.json()["ok"] is True
        assert r1.json()["recorded"] is True

        # Immediate second call is throttled (no duplicate KIS call)
        r2 = client.get("/api/cron/snapshot?min_interval_minutes=60")
        assert r2.status_code == 200
        assert r2.json()["ok"] is True
        assert r2.json()["recorded"] is False
        assert r2.json()["reason"] == "throttled"

        # Daily equity API returns 1 entry with KST date
        r_daily = client.get("/api/equity?mode=daily&days=90")
        assert r_daily.status_code == 200
        body = r_daily.json()
        assert body["mode"] == "daily"
        assert len(body["items"]) == 1
        assert len(body["items"][0]["date"]) == 10


def test_cash_flow_ledger_baseline_adjustment_and_hint() -> None:
    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Initial overview creates first snapshot (~24,000,000 KRW in FakeBroker) and sets daily baseline
        ov0 = client.get("/api/overview").json()
        initial_eq = float(ov0["portfolio"]["total_equity_krw"])
        assert ov0["cash_flow_summary"]["count"] == 0
        assert ov0["cash_flow_hint"] is None

        # 1) Record existing balance as initial principal (apply_to_daily_baseline=False -> daily_change stays 0%)
        r_init = client.post(
            "/api/cash-flows",
            json={
                "flow_type": "DEPOSIT",
                "currency": "KRW",
                "amount": initial_eq,
                "apply_to_daily_baseline": False,
                "note": "초기 원금",
            },
        )
        assert r_init.status_code == 200
        assert r_init.json()["adjusted_daily_baseline"] is None
        ov1 = client.get("/api/overview").json()
        assert ov1["risk"]["daily_change_pct"] == 0.0
        assert ov1["cash_flow_summary"]["net_invested_krw"] == round(initial_eq, 0)
        assert ov1["cash_flow_summary"]["net_profit_krw"] == 0.0

        # 2) Simulate user depositing +1,000,000 KRW into KIS without recording yet
        service.broker.kr_cash += 1_000_000.0
        assert client.post("/api/refresh-portfolio").status_code == 200
        ov_unrecorded = client.get("/api/overview").json()
        assert ov_unrecorded["cash_flow_hint"] is not None
        assert ov_unrecorded["cash_flow_hint"]["flow_type"] == "DEPOSIT"
        assert ov_unrecorded["cash_flow_hint"]["estimated_amount_krw"] == 1_000_000.0

        # 3) Record the +1,000,000 KRW deposit (apply_to_daily_baseline=True -> daily baseline shifts +1,000,000!)
        r_dep = client.post(
            "/api/cash-flows",
            json={
                "flow_type": "DEPOSIT",
                "currency": "KRW",
                "amount": 1_000_000,
                "apply_to_daily_baseline": True,
                "note": "추가 입금",
            },
        )
        assert r_dep.status_code == 200
        dep_id = r_dep.json()["item"]["id"]
        assert r_dep.json()["adjusted_daily_baseline"] == pytest.approx(initial_eq + 1_000_000.0, abs=1.0)

        ov_after = client.get("/api/overview").json()
        assert ov_after["risk"]["daily_change_pct"] == 0.0
        assert ov_after["cash_flow_summary"]["net_profit_krw"] == 0.0
        assert ov_after["cash_flow_hint"] is None

        # 4) Delete the deposit -> baseline cleanly reverses back
        r_del = client.delete(f"/api/cash-flows/{dep_id}")
        assert r_del.status_code == 200
        assert r_del.json()["adjusted_daily_baseline"] == pytest.approx(initial_eq, abs=1.0)


def test_position_targets_ai_sync_manual_override_and_dashboard_tab() -> None:
    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Dashboard UI uses Simple Swing A exit reference (SMA20) 3-item view
        html = client.get("/").text
        assert "청산기준 (SMA20)" in html
        assert "장중 자동 매도 트리거 아님" in html
        assert "AI 판단 근거 &amp; 도구 추적" not in html

        # Initial overview creates snapshot with held KR:005930 (avg 70,000, current 72,500)
        assert client.get("/api/overview").status_code == 200
        res0 = client.get("/api/position-targets").json()["items"]
        assert len(res0) == 1
        assert res0[0]["symbol"] == "005930"
        assert res0[0]["avg_price"] == 70_000.0
        assert res0[0]["current_price"] == 72_500.0
        assert res0[0]["target_status"] == "UNSET"
        assert res0[0]["target_source"] == "none"
        assert res0[0]["exit_reference_status"] == "UNSET"
        assert res0[0]["is_reference_only"] is True

        # AI execute_trade automatically syncs take_profit_price / stop_loss_price
        r_exec = client.post(
            "/api/tools/execute-trade",
            json={
                "market": "KR",
                "symbol": "005930",
                "action": "BUY",
                "quantity": 1,
                "confidence": 0.85,
                "take_profit_price": 80000,
                "stop_loss_price": 65000,
                "reasoning": "실적 모멘텀 매수",
            },
        )
        assert r_exec.status_code == 200

        res1 = client.get("/api/position-targets").json()["items"]
        assert res1[0]["take_profit_price"] == 80_000.0
        assert res1[0]["stop_loss_price"] == 65_000.0
        assert res1[0]["target_source"] == "ai"
        assert res1[0]["target_status"] == "ACTIVE"
        assert res1[0]["risk_reward_ratio"] == 2.0
        assert res1[0]["range_progress_pct"] == 50.0

        # Invalid manual target (TP <= SL) is rejected with 400
        r_bad = client.put(
            "/api/position-targets/KR/005930",
            json={"take_profit_price": 65000, "stop_loss_price": 70000},
        )
        assert r_bad.status_code == 400

        # Manual override from dashboard (TP reached because current_price=72,500 >= 72,000)
        r_put = client.put(
            "/api/position-targets/KR/005930",
            json={"take_profit_price": 72000, "stop_loss_price": 66000},
        )
        assert r_put.status_code == 200
        res2 = client.get("/api/position-targets").json()["items"]
        assert res2[0]["take_profit_price"] == 72_000.0
        assert res2[0]["stop_loss_price"] == 66_000.0
        assert res2[0]["target_source"] == "manual"
        assert res2[0]["has_manual_override"] is True
        assert res2[0]["target_status"] == "TP_REACHED"
        assert res2[0]["ai_default_take_profit"] == 80_000.0
        assert res2[0]["ai_default_stop_loss"] == 65_000.0

        # Portfolio tool exposes user-edited targets to MCP / AI agents
        pf_tool = client.get("/api/tools/portfolio?refresh=false").json()
        assert pf_tool["position_targets"][0]["take_profit_price"] == 72_000.0

        # Resetting manual override restores AI decision defaults
        r_del = client.delete("/api/position-targets/KR/005930")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        res3 = client.get("/api/position-targets").json()["items"]
        assert res3[0]["take_profit_price"] == 80_000.0
        assert res3[0]["stop_loss_price"] == 65_000.0
        assert res3[0]["target_source"] == "ai"
        assert res3[0]["has_manual_override"] is False

        # Agent tool updates only stop_loss_price (e.g. ATR trailing stop) while preserving TP & without adding orders/runs
        runs_before = len(client.get("/api/runs").json()["items"])
        orders_before = len(client.get("/api/orders").json()["items"])
        r_tool_upd = client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930", "stop_loss_price": 69500},
        )
        assert r_tool_upd.status_code == 200
        assert r_tool_upd.json()["target"]["take_profit_price"] == 80_000.0
        assert r_tool_upd.json()["target"]["stop_loss_price"] == 69_500.0
        assert r_tool_upd.json()["target"]["source"] == "ai"
        assert len(client.get("/api/runs").json()["items"]) == runs_before
        assert len(client.get("/api/orders").json()["items"]) == orders_before

        # Partial update violating final TP > SL or omitting all fields/flags is rejected with 400
        assert client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930", "stop_loss_price": 81000},
        ).status_code == 400
        assert client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930"},
        ).status_code == 400

        # Clear flags work with NO price arguments (null saved to DB) and stop_loss_price does not reappear from ai_defaults
        r_clr_sl = client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930", "clear_stop_loss": True, "clear_take_profit": True},
        )
        assert r_clr_sl.status_code == 200
        assert r_clr_sl.json()["target"]["stop_loss_price"] is None
        assert r_clr_sl.json()["target"]["take_profit_price"] is None
        res_clr = client.get("/api/position-targets").json()["items"]
        assert res_clr[0]["stop_loss_price"] is None
        assert res_clr[0]["take_profit_price"] is None

        # Explicit exit_reference_price computes gap %: (72500 - 70000) / 70000 = +3.57% (SAFE), below -> CAUTION
        r_ref_safe = client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930", "exit_reference_price": 70000},
        )
        assert r_ref_safe.status_code == 200
        res_safe = client.get("/api/position-targets").json()["items"][0]
        assert res_safe["exit_reference_price"] == 70_000.0
        assert res_safe["exit_reference_gap_pct"] == 3.57
        assert res_safe["exit_reference_status"] == "SAFE"

        r_ref_caution = client.put(
            "/api/tools/position-target",
            json={"market": "KR", "symbol": "005930", "exit_reference_price": 75000},
        )
        assert r_ref_caution.status_code == 200
        res_caution = client.get("/api/position-targets").json()["items"][0]
        assert res_caution["exit_reference_gap_pct"] == -3.33
        assert res_caution["exit_reference_status"] == "CAUTION"


def test_order_execution_sync_with_modified_market_order_and_manual_edit() -> None:
    cfg = _settings(dry_run=False)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # AI places a LIMIT order
        r_exec = client.post(
            "/api/tools/execute-trade",
            json={
                "market": "KR",
                "symbol": "005930",
                "action": "BUY",
                "quantity": 2,
                "order_type": "LIMIT",
                "limit_price": 72_000,
                "confidence": 0.85,
                "reasoning": "지정가 분할 매수",
                "agent_name": "gemini-web-mcp",
            },
        )
        assert r_exec.status_code == 200
        exec_body = r_exec.json()
        order_id = exec_body["order_id"]
        orig_odno = exec_body["order"]["kis_order_no"]
        assert exec_body["status"] == "SUBMITTED"

        # Simulate user modifying the unfilled LIMIT order to a MARKET order in KIS MTS
        service.broker.mock_executions = [
            {
                "market": "KR",
                "currency": "KRW",
                "ord_dt": "20261218",
                "ord_tmd": "091543",
                "odno": orig_odno,
                "orgn_odno": "",
                "symbol": "005930",
                "name": "삼성전자",
                "exchange": "KRX",
                "side": "BUY",
                "order_type": "LIMIT",
                "ord_dvsn_cd": "00",
                "ord_dvsn_name": "지정가",
                "sll_buy_dvsn_name": "현금매수",
                "ord_qty": 2,
                "ord_price": 72_000.0,
                "filled_qty": 0,
                "avg_fill_price": 0.0,
                "filled_amount": 0.0,
                "remaining_qty": 0,
                "canceled_qty": 0,
                "rejected_qty": 0,
                "cncl_yn": "",
                "raw": {"odno": orig_odno},
            },
            {
                "market": "KR",
                "currency": "KRW",
                "ord_dt": "20261218",
                "ord_tmd": "092147",
                "odno": "0005245800",
                "orgn_odno": orig_odno,
                "symbol": "005930",
                "name": "삼성전자",
                "exchange": "KRX",
                "side": "BUY",
                "order_type": "MARKET",
                "ord_dvsn_cd": "01",
                "ord_dvsn_name": "시장가",
                "sll_buy_dvsn_name": "매수정정*",
                "ord_qty": 2,
                "ord_price": 0.0,
                "filled_qty": 2,
                "avg_fill_price": 72_600.0,
                "filled_amount": 145_200.0,
                "remaining_qty": 0,
                "canceled_qty": 0,
                "rejected_qty": 0,
                "cncl_yn": "",
                "raw": {"odno": "0005245800", "orgn_odno": orig_odno},
            },
        ]

        # Sync via REST tool / dashboard endpoint
        r_sync = client.post("/api/orders/sync?days=7")
        assert r_sync.status_code == 200
        assert r_sync.json()["updated_count"] == 1

        orders = client.get("/api/orders").json()["items"]
        synced = next(o for o in orders if o["id"] == order_id)
        assert synced["order_type"] == "MARKET"
        assert synced["status"] == "FILLED"
        assert synced["price"] == 72_600.0
        assert synced["amount"] == 145_200.0
        assert synced["kis_order_no"] == "0005245800"
        assert "정정(시장가)" in synced["message"]

        # Linked decision execution_status is also updated to FILLED
        runs = client.get("/api/runs").json()["items"]
        assert runs[0]["decisions"][0]["execution_status"] == "FILLED"

        # Daily order count still counts FILLED orders
        ov = client.get("/api/overview").json()
        assert ov["risk"]["today_orders"] == 1

        # Re-syncing is idempotent
        assert client.post("/api/orders/sync?days=7").json()["updated_count"] == 0

        # Manual order edit via PATCH /api/orders/{id}
        r_patch = client.patch(
            f"/api/orders/{order_id}",
            json={"order_type": "MARKET", "quantity": 2, "price": 72_700, "status": "FILLED", "message": "수동 확인 완료"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["order"]["amount"] == 145_400.0
        assert r_patch.json()["order"]["message"] == "수동 확인 완료"


def test_watchlist_ma60_scanner_schedule_sorting_and_select_only_read() -> None:
    # Threshold boundary checks: >=0 ABOVE, [-3, 0) NEAR, <-3 BELOW
    assert classify_ma60_gap(10000, 10000) == (0.0, WatchlistMa60Status.ABOVE)
    assert classify_ma60_gap(10500, 10000) == (5.0, WatchlistMa60Status.ABOVE)
    assert classify_ma60_gap(9850, 10000) == (-1.5, WatchlistMa60Status.NEAR)
    assert classify_ma60_gap(9700, 10000) == (-3.0, WatchlistMa60Status.NEAR)
    assert classify_ma60_gap(9690, 10000) == (-3.1, WatchlistMa60Status.BELOW)
    assert classify_ma60_gap(10000, None) == (None, WatchlistMa60Status.UNKNOWN)
    assert is_ma_aligned(11000, 10500, 10000) is True
    assert is_ma_aligned(10400, 10500, 10000) is False
    assert is_ma_aligned(11000, 9900, 10000) is False
    assert is_ma_aligned(11000, None, 10000) is None

    # Simple Swing A 3-tier status boundary checks
    assert classify_swing_status(29770, 27986, 27042) == WatchlistSwingStatus.ENTRY_ALLOWED
    # 091180 / 487240 case: close > ma60 but ma20 <= ma60 -> HOLD_ONLY (not ENTRY_ALLOWED)
    assert classify_swing_status(25410, 22809, 23098) == WatchlistSwingStatus.HOLD_ONLY
    assert classify_swing_status(28005, 25755, 26931) == WatchlistSwingStatus.HOLD_ONLY
    assert classify_swing_status(26000, 25000, 25000) == WatchlistSwingStatus.HOLD_ONLY
    # Exit / watch when close <= ma20 (even when ma60 is missing)
    assert classify_swing_status(22809, 22809, 23098) == WatchlistSwingStatus.WATCH
    assert classify_swing_status(22000, 22809, 21000) == WatchlistSwingStatus.WATCH
    assert classify_swing_status(22000, 22809, None) == WatchlistSwingStatus.WATCH
    # Missing required moving average for close > ma20 -> UNKNOWN
    assert classify_swing_status(26000, 25000, None) == WatchlistSwingStatus.UNKNOWN
    assert classify_swing_status(26000, None, 25000) == WatchlistSwingStatus.UNKNOWN

    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)
    kst = timezone(timedelta(hours=9))

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Ensure portfolio snapshot exists (contains held KR:005930)
        assert client.get("/api/overview").status_code == 200

        # Track broker daily OHLCV calls
        ohlcv_calls = 0
        orig_get_ohlcv = service.broker.get_daily_ohlcv

        def tracked_ohlcv(*args, **kwargs):
            nonlocal ohlcv_calls
            ohlcv_calls += 1
            return orig_get_ohlcv(*args, **kwargs)

        service.broker.get_daily_ohlcv = tracked_ohlcv  # type: ignore[method-assign]

        # 1) GET /api/watchlist must NOT call live KIS OHLCV API
        wl0 = client.get("/api/watchlist").json()
        assert ohlcv_calls == 0
        assert wl0["last_scanned_at"] is None
        assert wl0["summary"]["held_count"] == 1

        # 2) Scheduled scan before 15:40 KST on weekday skips with 0 KIS calls
        res_early = service.scan_watchlist_ma60(force=False, now=datetime(2026, 12, 18, 15, 30, tzinfo=kst))
        assert res_early["scanned"] is False
        assert res_early["reason"] == "outside_scan_window"
        assert ohlcv_calls == 0

        # 3) Scheduled scan on Saturday skips with 0 KIS calls
        res_weekend = service.scan_watchlist_ma60(force=False, now=datetime(2026, 12, 19, 16, 0, tzinfo=kst))
        assert res_weekend["scanned"] is False
        assert res_weekend["reason"] == "outside_scan_window"
        assert ohlcv_calls == 0

        # 4) Scheduled scan on weekday 15:45 KST runs once
        res_run = service.scan_watchlist_ma60(force=False, now=datetime(2026, 12, 18, 15, 45, tzinfo=kst))
        assert res_run["scanned"] is True
        assert res_run["scanned_count"] == len(wl0["items"])
        calls_after_first = ohlcv_calls
        assert calls_after_first == len(wl0["items"])

        # 5) Re-running scheduled scan same weekday 15:55 KST skips (once per day)
        res_dup = service.scan_watchlist_ma60(force=False, now=datetime(2026, 12, 18, 15, 55, tzinfo=kst))
        assert res_dup["scanned"] is False
        assert res_dup["reason"] == "already_scanned_today"
        assert ohlcv_calls == calls_after_first

        # 6) GET /api/watchlist reads only saved snapshot (0 new KIS calls), sorted by ma60_gap_pct DESC
        wl1 = client.get("/api/watchlist").json()
        assert ohlcv_calls == calls_after_first
        assert wl1["last_scan_date"] == "2026-12-18"
        gaps = [i["ma60_gap_pct"] for i in wl1["items"] if i["ma60_gap_pct"] is not None]
        assert gaps == sorted(gaps, reverse=True)
        samsung = next(i for i in wl1["items"] if i["symbol"] == "005930")
        assert samsung["is_held"] is True
        assert samsung["close_price"] > 0 and samsung["ma20"] > 0 and samsung["ma60"] > 0
        assert samsung["return_1d_pct"] is not None
        assert samsung["return_5d_pct"] is not None
        assert samsung["return_20d_pct"] is not None
        assert samsung["is_aligned"] == (samsung["close_price"] > samsung["ma20"] > samsung["ma60"])
        assert samsung["swing_status"] == classify_swing_status(
            samsung["close_price"], samsung["ma20"], samsung["ma60"]
        ).value
        assert samsung["atr_14"] is not None
        assert "aligned_count" in wl1["summary"]
        assert "entry_count" in wl1["summary"]
        assert "hold_only_count" in wl1["summary"]
        assert "watch_count" in wl1["summary"]
        assert "swing_unknown_count" in wl1["summary"]
        assert (
            wl1["summary"]["entry_count"]
            + wl1["summary"]["hold_only_count"]
            + wl1["summary"]["watch_count"]
            + wl1["summary"]["swing_unknown_count"]
        ) == wl1["summary"]["total"]

        # Watchlist HTML hides ATR(14) column and displays Simple Swing A 3-tier status, columns & sort controls
        html = client.get("/").text
        assert "ATR14" not in html
        assert "전일대비" in html and "MA20" in html and "20일 수익률" in html and "정배열" in html
        assert "aligned_ret20" in html and "ret20_desc" in html
        assert "진입 가능(정배열)" in html
        assert "보유만 가능(비정배열)" in html
        assert "관망(청산·하단)" in html
        assert "상회 · 진입 가능" not in html
        assert "근접 · 교체 대기" not in html

        # 7) Existing watchlist CRUD (add / update / toggle / delete) + REST scan tool work cleanly
        r_add = client.post("/api/watchlist", json={"market": "KR", "symbol": "445290", "exchange": "KRX", "name": "KODEX 로봇액티브"})
        assert r_add.status_code == 200
        new_id = r_add.json()["item"]["id"]
        upd = service.manage_watchlist("update", item_id=new_id, name="KODEX 로봇액티브(수정)", enabled=False)
        assert upd["ok"] is True
        assert upd["item"]["name"] == "KODEX 로봇액티브(수정)"
        assert upd["item"]["enabled"] is False
        r_tool_scan = client.post("/api/tools/scan-watchlist-ma60?force=true")
        assert r_tool_scan.status_code == 200
        assert r_tool_scan.json()["scanned"] is True
        assert any(i["symbol"] == "445290" for i in r_tool_scan.json()["items"])
        assert client.patch(f"/api/watchlist/{new_id}", json={"enabled": True}).status_code == 200
        assert client.delete(f"/api/watchlist/{new_id}").status_code == 200


def test_failed_portfolio_refresh_preserves_last_good_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    from kis_ai_trader.kis.client import KisApiError

    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)
    good_fetch = service.broker.get_portfolio_summary
    good = service.refresh_portfolio_snapshot()
    latest = service.db.get_latest_snapshot()
    assert latest and good.total_equity_krw > 0
    # Age the fixture so the scheduled endpoint actually attempts a refresh.
    service.db._snapshots[-1]["timestamp"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    prior = service.db.get_latest_snapshot()

    def failed_fetch(*args, **kwargs):
        raise KisApiError("simulated KIS timeout")

    monkeypatch.setattr(service.broker, "get_portfolio_summary", failed_fetch)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        cron = client.get("/api/cron/snapshot?min_interval_minutes=25")
        assert cron.status_code == 200
        assert cron.json()["ok"] is False and cron.json()["recorded"] is False
        assert cron.json()["last_timestamp"] == prior["timestamp"]
        assert service.db.get_latest_snapshot() == prior
        assert client.post("/api/refresh-portfolio").status_code == 500
        overview = client.get("/api/overview").json()
        assert overview["portfolio"]["total_equity_krw"] == good.total_equity_krw
        assert overview["portfolio_data_status"]["state"] == "stale"
        assert overview["risk"]["daily_change_pct"] is None
        assert overview["cash_flow_hint"] is None
        assert service.get_portfolio_summary(refresh=False)["portfolio_data_status"]["state"] == "stale"
        assert len(service.db.get_equity_history()) == 1

        # Recover without changing the cron configuration.
        monkeypatch.setattr(service.broker, "get_portfolio_summary", good_fetch)
        recovery = client.get("/api/cron/snapshot?min_interval_minutes=25")
        assert recovery.json()["recorded"] is True
        overview = client.get("/api/overview").json()
        assert overview["portfolio_data_status"]["state"] == "cached"
        assert overview["portfolio_data_status"]["last_error_at"] is None
        assert len(service.db.get_equity_history()) == 2


def test_failed_initial_portfolio_never_creates_zero_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    from kis_ai_trader.kis.client import KisApiError

    cfg = _settings(dry_run=True)
    service = build_test_service(cfg, risk_config=RiskConfig(allow_off_hours_execution=True))
    app = create_app(settings=cfg, service=service)

    def failed_fetch(*args, **kwargs):
        raise KisApiError("simulated KIS timeout")

    monkeypatch.setattr(service.broker, "get_portfolio_summary", failed_fetch)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        overview = client.get("/api/overview").json()
        assert overview["portfolio"] is None
        assert overview["portfolio_data_status"]["state"] == "unavailable"
        assert overview["risk"]["daily_change_pct"] is None
        assert not service.db.get_equity_history()
