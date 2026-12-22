from __future__ import annotations

from typing import Any

from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse

from kis_ai_trader.mcp_oauth import KisMcpOAuthProvider
from kis_ai_trader.tools_service import TradingToolService

MCP_INSTRUCTIONS = """한국투자증권(KIS) Open API 국내(KR) + 미국(US) 주식 매매 MCP 서버입니다.

## 권장 매매 분석 절차
1. `get_portfolio_summary` 및 `get_market_status`로 현재 KR/US 잔고, 보유종목, 리스크 한도, 정규장 개장 여부를 확인하세요.
2. `get_watchlist_quotes`로 관심 종목과 보유 종목의 최신 시세를 파악하세요.
3. 진입/청산 후보 종목에 대해 `get_stock_technical_analysis`와 `get_stock_news`를 호출해 기술적 지표(이평선, RSI, MACD, 볼린저밴드, ATR, 거래량)와 최신 뉴스를 종합 분석하세요.
4. 매수(`BUY`) 또는 매도(`SELL`)를 실행하기 전에 반드시 `preview_order_risk`로 리스크 가드레일(1회 주문 한도, 종목 비중, 예수금, 보유수량, 일일 손실/주문 한도, 쿨다운) 통과 여부를 확인하세요.
5. `execute_trade` 호출 시 상세한 한국어 판단 근거(`reasoning`), 핵심 요인(`key_factors`), 신뢰도(`confidence`), 손절가/목표가를 함께 전달하세요. 모든 판단과 주문 결과는 Supabase와 웹 대시보드에 자동 기록됩니다.
"""


def create_mcp_server(
    service: TradingToolService,
    *,
    public_url: str = "",
    enable_oauth: bool = False,
) -> MCPServer:
    """Create a configured MCPServer exposing 12 KIS tools and optional OAuth 2.0 protection."""
    cfg = service.settings
    auth_provider: KisMcpOAuthProvider | None = None
    auth_settings: AuthSettings | None = None
    normalized_public = public_url.strip().rstrip("/")

    if enable_oauth:
        if not normalized_public:
            raise ValueError("OAuth 2.0 MCP 서버에는 MCP_PUBLIC_URL(https://...)이 필요합니다.")
        if not cfg.has_mcp_oauth:
            raise ValueError(
                "OAuth 2.0 활성화에는 MCP_OAUTH_CLIENT_ID, MCP_OAUTH_CLIENT_SECRET, "
                "MCP_OAUTH_ADMIN_PASSWORD 환경변수가 필요합니다."
            )
        resource_url = f"{normalized_public}/mcp"
        auth_provider = KisMcpOAuthProvider(
            issuer_url=normalized_public,
            resource_server_url=resource_url,
            client_id=cfg.mcp_oauth_client_id.strip(),
            client_secret=cfg.mcp_oauth_client_secret.strip(),
            admin_password=cfg.mcp_oauth_admin_password.strip(),
            state_store=service.db,
            allow_dcr=True,
        )
        auth_settings = AuthSettings(
            issuer_url=AnyHttpUrl(normalized_public),
            resource_server_url=AnyHttpUrl(resource_url),
            client_registration_options=ClientRegistrationOptions(
                enabled=True,
                valid_scopes=["kis:trade"],
                default_scopes=["kis:trade"],
            ),
            revocation_options=RevocationOptions(enabled=True),
            required_scopes=["kis:trade"],
            validate_token_resource=False,
        )

    mcp = MCPServer(
        name="kis-ai-trader",
        title="KIS AI Trader (한국투자증권 국내/미국 주식 MCP)",
        description="한국투자증권 Open API 국내/미국 시세·지표·뉴스·잔고 조회 및 리스크 검증 매매 MCP 서버",
        instructions=MCP_INSTRUCTIONS,
        version="0.4.0",
        auth_server_provider=auth_provider,
        auth=auth_settings,
    )

    if auth_provider is not None:
        @mcp.custom_route("/oauth/consent", methods=["GET", "POST"])
        async def oauth_consent(request: Request):
            if request.method == "POST":
                return await auth_provider.handle_consent_post(request)
            return await auth_provider.handle_consent_get(request)

        @mcp.custom_route("/.well-known/oauth-protected-resource", methods=["GET"])
        async def protected_resource_root(_request: Request):
            return JSONResponse(
                {
                    "resource": f"{normalized_public}/mcp",
                    "authorization_servers": [normalized_public],
                    "scopes_supported": ["kis:trade"],
                    "bearer_methods_supported": ["header"],
                }
            )

    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
    mutate_safe = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

    @mcp.tool(
        name="get_portfolio_summary",
        description="한국(KR) 및 미국(US) 계좌 잔고, 가용 현금, 보유 종목, 평가손익, 정규장 상태, 리스크 한도를 조회합니다.",
        annotations=readonly,
    )
    def get_portfolio_summary(refresh: bool = True) -> dict[str, Any]:
        return service.get_portfolio_summary(refresh=refresh)

    @mcp.tool(
        name="get_market_status",
        description="현재 DRY_RUN 여부, 긴급 매매 중지 상태, KR/US 정규장 개장 여부를 확인합니다.",
        annotations=readonly,
    )
    def get_market_status() -> dict[str, Any]:
        return service.get_market_status()

    @mcp.tool(
        name="get_watchlist",
        description="관심 종목 리스트를 조회합니다. market은 'ALL', 'KR', 'US' 중 선택합니다.",
        annotations=readonly,
    )
    def get_watchlist(market: str = "ALL", enabled_only: bool = True) -> dict[str, Any]:
        return service.get_watchlist(market=market, enabled_only=enabled_only)

    @mcp.tool(
        name="manage_watchlist",
        description="관심 종목을 추가('add'), 수정('update'), 활성/비활성 전환('toggle'), 삭제('delete')합니다.",
        annotations=mutate_safe,
    )
    def manage_watchlist(
        operation: str,
        market: str = "KR",
        symbol: str = "",
        exchange: str = "",
        name: str = "",
        item_id: int | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        return service.manage_watchlist(
            operation=operation,
            market=market,
            symbol=symbol,
            exchange=exchange,
            name=name,
            item_id=item_id,
            enabled=enabled,
        )

    @mcp.tool(
        name="scan_watchlist_ma60",
        description=(
            "관심 종목 전체(활성·비활성 후보 포함)의 일봉 데이터를 조회해 종가, 전일대비(return_1d_pct), "
            "MA20/MA60, 단순 스윙 A 3단계 상태(swing_status: ENTRY_ALLOWED 진입 가능(정배열) / "
            "HOLD_ONLY 보유만 가능(비정배열) / WATCH 관망(청산·하단)), "
            "보조 참고용 MA60 이격률·상태(ma60_gap_pct, ma60_status), 정배열 여부(is_aligned: 종가>MA20>MA60), "
            "5일/20일 수익률(return_5d_pct/return_20d_pct) 스냅샷을 별도 테이블(watchlist_ma60_snapshots)에 저장하고 "
            "MA60 이격률 내림차순 결과를 반환합니다. 관심 종목을 추가·수정한 직후 force=true로 호출하면 즉시 반영됩니다."
        ),
        annotations=mutate_safe,
    )
    def scan_watchlist_ma60(force: bool = True) -> dict[str, Any]:
        scan_res = service.scan_watchlist_ma60(force=force)
        view = service.get_watchlist_with_ma60()
        return {**scan_res, "summary": view["summary"], "items": view["items"]}

    @mcp.tool(
        name="get_stock_quote",
        description="특정 종목의 현재가, 전일 대비 등락률, 거래량을 조회합니다. (예: market='KR', symbol='005930' 또는 market='US', symbol='AAPL', exchange='NASD')",
        annotations=readonly,
    )
    def get_stock_quote(market: str, symbol: str, exchange: str = "") -> dict[str, Any]:
        return service.get_stock_quote(market=market, symbol=symbol, exchange=exchange)

    @mcp.tool(
        name="get_watchlist_quotes",
        description="활성 관심 종목과 보유 종목 전체의 현재가·등락률·거래량을 일괄 조회합니다. (market: 'ALL'|'KR'|'US')",
        annotations=readonly,
    )
    def get_watchlist_quotes(market: str = "ALL") -> dict[str, Any]:
        return service.get_watchlist_quotes(market=market)

    @mcp.tool(
        name="get_stock_technical_analysis",
        description="일봉 데이터 기반 이동평균(SMA 5/20/60, EMA 12/26), RSI(14), MACD, 볼린저밴드, ATR(14), 거래량비, 20일 고저점을 계산합니다.",
        annotations=readonly,
    )
    def get_stock_technical_analysis(
        market: str,
        symbol: str,
        exchange: str = "",
        days: int = 90,
    ) -> dict[str, Any]:
        return service.get_stock_technical_analysis(market=market, symbol=symbol, exchange=exchange, days=days)

    @mcp.tool(
        name="get_stock_news",
        description="종목의 최신 뉴스 헤드라인을 RSS에서 수집합니다.",
        annotations=readonly,
    )
    def get_stock_news(market: str, symbol: str, name: str = "", limit: int = 5) -> dict[str, Any]:
        return service.get_stock_news(market=market, symbol=symbol, name=name, limit=limit)

    @mcp.tool(
        name="preview_order_risk",
        description="실제 주문을 보내기 전에 리스크 가드레일(1회 주문 한도, 최대 비중, 가용 현금/보유수량, 일일 손실·주문 한도, 쿨다운) 통과 여부를 사전 검증합니다.",
        annotations=readonly,
    )
    def preview_order_risk(
        market: str,
        symbol: str,
        action: str,
        quantity: int,
        exchange: str = "",
        limit_price: float = 0.0,
        confidence: float = 0.75,
        ignore_market_hours: bool = False,
    ) -> dict[str, Any]:
        return service.preview_order_risk(
            market=market,
            symbol=symbol,
            action=action,
            quantity=quantity,
            exchange=exchange,
            limit_price=limit_price,
            confidence=confidence,
            ignore_market_hours=ignore_market_hours,
        )

    @mcp.tool(
        name="execute_trade",
        description=(
            "리스크 가드레일 검증 후 한국투자증권 API로 매수('BUY'), 매도('SELL') 주문을 실행하거나 "
            "관망('HOLD') 판단을 Supabase DB에 기록합니다. DRY_RUN=true일 때는 실제 주문을 전송하지 않고 가상 기록만 저장합니다."
        ),
        annotations=mutate_safe,
    )
    def execute_trade(
        market: str,
        symbol: str,
        action: str,
        quantity: int,
        reasoning: str,
        exchange: str = "",
        name: str = "",
        order_type: str = "LIMIT",
        limit_price: float = 0.0,
        confidence: float = 0.75,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        key_factors: list[str] | None = None,
        market_summary: str = "",
        agent_name: str = "gemini-web-mcp",
        ignore_market_hours: bool = False,
    ) -> dict[str, Any]:
        return service.execute_trade(
            market=market,
            symbol=symbol,
            action=action,
            quantity=quantity,
            reasoning=reasoning,
            exchange=exchange,
            name=name,
            order_type=order_type,
            limit_price=limit_price,
            confidence=confidence,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            key_factors=key_factors,
            market_summary=market_summary,
            agent_name=agent_name,
            ignore_market_hours=ignore_market_hours,
        )

    @mcp.tool(
        name="get_recent_trades_and_decisions",
        description="최근 AI 매매 판단 기록, 리스크 차단 사유, 주문 체결 이력을 조회합니다.",
        annotations=readonly,
    )
    def get_recent_trades_and_decisions(limit: int = 20) -> dict[str, Any]:
        return service.get_recent_trades_and_decisions(limit=limit)

    @mcp.tool(
        name="sync_order_executions",
        description=(
            "한국투자증권 실제 주문·체결 내역(국내 TTTC0081R, 미국 TTTS3035R)을 조회해 "
            "Supabase 주문/체결 DB를 최신 상태로 동기화합니다. "
            "사용자가 MTS/HTS에서 미체결 지정가 주문을 시장가로 정정하거나 취소한 경우에도 원주문번호를 추적해 "
            "실제 주문유형(MARKET/LIMIT), 체결평균단가, 체결금액, 상태(FILLED/PARTIAL/CANCELED)를 자동 반영합니다."
        ),
        annotations=mutate_safe,
    )
    def sync_order_executions(days: int = 7, market: str = "ALL") -> dict[str, Any]:
        return service.sync_order_executions(days=days, market=market)

    @mcp.tool(
        name="update_position_target",
        description=(
            "보유 종목의 청산기준 참고가(exit_reference_price, 예: SMA20) 또는 기존 목표 익절가(take_profit_price) / "
            "손절가(stop_loss_price)를 단독으로 수정하거나 초기화(null 저장)합니다. "
            "exit_reference_price는 단순 스윙 A(전일 종가 < SMA20 → 익일 시가 시장가 매도) 참고 표시용이며 장중 자동 매도 트리거가 아닙니다. "
            "생략(null)한 값은 기존 값을 유지하고, 값을 비우려면 clear_stop_loss=true, clear_take_profit=true, "
            "clear_exit_reference=true 플래그를 사용하세요(가격 인자 없이 플래그만 true여도 가능)."
        ),
        annotations=mutate_safe,
    )
    def update_position_target(
        market: str,
        symbol: str,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        exit_reference_price: float | None = None,
        clear_take_profit: bool = False,
        clear_stop_loss: bool = False,
        clear_exit_reference: bool = False,
    ) -> dict[str, Any]:
        return service.set_position_target(
            market=market,
            symbol=symbol,
            take_profit_price=take_profit_price,
            stop_loss_price=stop_loss_price,
            exit_reference_price=exit_reference_price,
            clear_take_profit=clear_take_profit,
            clear_stop_loss=clear_stop_loss,
            clear_exit_reference=clear_exit_reference,
            source="ai",
            preserve_unset=True,
        )

    @mcp.tool(
        name="set_kill_switch",
        description="긴급 매매 중지(Kill Switch)를 켜거나(active=True) 해제(active=False)합니다.",
        annotations=mutate_safe,
    )
    def set_kill_switch(active: bool, reason: str = "") -> dict[str, Any]:
        return service.set_kill_switch(active=active, reason=reason)

    @mcp.prompt(
        name="trading_review_cycle",
        description="국내/미국 계좌와 관심 종목을 점검하고 리스크 한도 내에서 매매 의사결정을 수행하는 표준 프롬프트",
    )
    def trading_review_cycle(markets: str = "KR,US") -> str:
        return (
            f"[{markets}] 시장을 대상으로 한국투자증권 자율 매매 점검을 진행해 주세요.\n"
            "1. `get_portfolio_summary`와 `get_watchlist_quotes`로 계좌 잔고, 보유종목, 리스크 한도, 현재가를 확인하세요.\n"
            "2. 주요 종목에 대해 `get_stock_technical_analysis`와 `get_stock_news`로 차트와 뉴스를 종합 분석하세요.\n"
            "3. 매수/매도 후보가 있다면 반드시 `preview_order_risk`로 리스크 한도를 사전 확인한 뒤 `execute_trade`를 호출하세요.\n"
            "4. 진입 근거가 부족하면 무리하게 주문하지 말고 `execute_trade(action='HOLD', ...)`로 판단 근거를 기록한 뒤 한국어로 결과를 보고해 주세요."
        )

    return mcp
