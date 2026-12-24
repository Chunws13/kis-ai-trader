from __future__ import annotations

import json

import httpx
import pytest

from kis_ai_trader.config import Settings
from kis_ai_trader.kis.client import KisClient
from kis_ai_trader.kis.utils import (
    normalize_exchange_for_order,
    normalize_exchange_for_quote,
    round_price_to_tick,
)
from kis_ai_trader.models import Market, OrderSide, OrderStatus, OrderType
from tests.fakes import FakeDatabase


def test_exchange_normalization() -> None:
    assert normalize_exchange_for_quote(Market.US, "NASD") == "NAS"
    assert normalize_exchange_for_quote(Market.US, "NYSE") == "NYS"
    assert normalize_exchange_for_quote(Market.US, "AMEX") == "AMS"
    assert normalize_exchange_for_order(Market.US, "NAS") == "NASD"
    assert normalize_exchange_for_order(Market.US, "NYS") == "NYSE"
    assert normalize_exchange_for_order(Market.US, "AMS") == "AMEX"
    assert normalize_exchange_for_order(Market.KR, "") == "KRX"


def test_tick_size_rounding() -> None:
    assert round_price_to_tick(Market.KR, 1523.7, OrderSide.BUY) == 1523.0
    assert round_price_to_tick(Market.KR, 3457, OrderSide.BUY) == 3455.0
    assert round_price_to_tick(Market.KR, 3457, OrderSide.SELL) == 3460.0
    assert round_price_to_tick(Market.KR, 72540, OrderSide.BUY) == 72500.0
    assert round_price_to_tick(Market.KR, 72540, OrderSide.SELL) == 72600.0
    assert round_price_to_tick(Market.KR, 215300, OrderSide.BUY) == 215000.0
    assert round_price_to_tick(Market.KR, 612400, OrderSide.SELL) == 613000.0
    assert round_price_to_tick(Market.US, 123.456, OrderSide.BUY) == 123.45
    assert round_price_to_tick(Market.US, 123.451, OrderSide.SELL) == 123.46


def _make_settings(*, dry_run: bool) -> Settings:
    return Settings(
        _env_file=None,
        dry_run=dry_run,
        kis_real_app_key="real-key-12345678",
        kis_real_app_secret="real-secret",
        kis_real_cano="60012345",
        kis_real_acnt_prdt_cd="01",
    )


def test_kis_client_real_quotes_and_orders() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        tr_id = request.headers.get("tr_id", "")
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append({
            "method": request.method,
            "path": path,
            "tr_id": tr_id,
            "params": dict(request.url.params),
            "body": body,
            "hashkey": request.headers.get("hashkey"),
        })

        if path == "/oauth2/tokenP":
            return httpx.Response(200, json={"access_token": "tok_real123", "expires_in": 86400})
        if path == "/uapi/hashkey":
            return httpx.Response(200, json={"HASH": "hash_xyz"})
        if path == "/uapi/domestic-stock/v1/quotations/inquire-price":
            return httpx.Response(200, json={
                "rt_cd": "0",
                "output": {
                    "hts_kor_isnm": "삼성전자",
                    "stck_prpr": "73000",
                    "prdy_vrss": "1200",
                    "prdy_ctrt": "1.67",
                    "acml_vol": "1234567",
                    "stck_oprc": "72000",
                    "stck_hgpr": "73500",
                    "stck_lwpr": "71800",
                    "stck_sdpr": "71800",
                },
            })
        if path == "/uapi/overseas-price/v1/quotations/price":
            return httpx.Response(200, json={
                "rt_cd": "0",
                "output": {
                    "last": "231.45",
                    "base": "229.00",
                    "diff": "2.45",
                    "rate": "1.07",
                    "sign": "2",
                    "tvol": "9876543",
                },
            })
        if path == "/uapi/domestic-stock/v1/trading/order-cash":
            return httpx.Response(200, json={"rt_cd": "0", "msg1": "정상주문", "output": {"ODNO": "0001234"}})
        if path == "/uapi/overseas-stock/v1/trading/order":
            return httpx.Response(200, json={"rt_cd": "0", "msg1": "해외주문완료", "output": {"ODNO": "0099887"}})
        return httpx.Response(404, json={"rt_cd": "1", "msg1": "not found"})

    settings = _make_settings(dry_run=False)
    state_db = FakeDatabase()
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = KisClient(settings, http_client=http_client, state_store=state_db)
    client._limiter.min_interval_sec = 0.0

    kr_q = client.get_quote(Market.KR, "005930")
    assert kr_q.price == 73000.0
    assert kr_q.currency == "KRW"

    us_q = client.get_quote(Market.US, "AAPL", "NASD")
    assert us_q.price == 231.45
    assert us_q.currency == "USD"
    us_quote_call = [c for c in calls if c["path"] == "/uapi/overseas-price/v1/quotations/price"][0]
    assert us_quote_call["params"]["EXCD"] == "NAS"

    # KR real buy order uses TTTC0012U + EXCG_ID_DVSN_CD=KRX + hashkey
    kr_res = client.place_order(Market.KR, "005930", "KRX", OrderSide.BUY, 2, OrderType.LIMIT, 73040)
    assert kr_res.status == OrderStatus.SUBMITTED
    assert kr_res.kis_order_no == "0001234"
    kr_ord_call = [c for c in calls if c["path"] == "/uapi/domestic-stock/v1/trading/order-cash"][0]
    assert kr_ord_call["tr_id"] == "TTTC0012U"
    assert kr_ord_call["hashkey"] == "hash_xyz"
    assert kr_ord_call["body"]["EXCG_ID_DVSN_CD"] == "KRX"
    assert kr_ord_call["body"]["ORD_UNPR"] == "73000"

    # US real sell order uses TTTT1006U + 4-letter OVRS_EXCG_CD=NASD + ORD_DVSN=00
    us_res = client.place_order(Market.US, "AAPL", "NAS", OrderSide.SELL, 1, OrderType.MARKET, 230.00)
    assert us_res.status == OrderStatus.SUBMITTED
    us_ord_call = [c for c in calls if c["path"] == "/uapi/overseas-stock/v1/trading/order"][0]
    assert us_ord_call["tr_id"] == "TTTT1006U"
    assert us_ord_call["body"]["OVRS_EXCG_CD"] == "NASD"
    assert us_ord_call["body"]["ORD_DVSN"] == "00"
    assert float(us_ord_call["body"]["OVRS_ORD_UNPR"]) < 230.00

    # Token issued once and cached in DB state store
    assert len([c for c in calls if c["path"] == "/oauth2/tokenP"]) == 1
    assert state_db.get_state("kis_oauth_token:real") is not None


def test_cloud_public_url_auto_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    monkeypatch.delenv("RAILWAY_PUBLIC_DOMAIN", raising=False)
    monkeypatch.delenv("FLY_APP_NAME", raising=False)

    s = Settings(_env_file=None)
    assert s.resolved_public_url == ""

    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://kis-bot.onrender.com/")
    assert s.resolved_public_url == "https://kis-bot.onrender.com"

    monkeypatch.delenv("RENDER_EXTERNAL_URL")
    monkeypatch.setenv("RAILWAY_PUBLIC_DOMAIN", "kis-bot.up.railway.app")
    assert s.resolved_public_url == "https://kis-bot.up.railway.app"

    monkeypatch.delenv("RAILWAY_PUBLIC_DOMAIN")
    monkeypatch.setenv("FLY_APP_NAME", "kis-bot")
    assert s.resolved_public_url == "https://kis-bot.fly.dev"


def test_portfolio_balance_failure_is_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from kis_ai_trader.kis.client import KisApiError
    from kis_ai_trader.models import MarketAccount

    client = KisClient(_make_settings(dry_run=True))
    calls: list[str] = []

    def failed_kr():
        calls.append("KR")
        raise KisApiError("simulated connect timeout")

    def successful_us():
        calls.append("US")
        return MarketAccount(market=Market.US, currency="USD"), 1338.0

    monkeypatch.setattr(client, "get_kr_account", failed_kr)
    monkeypatch.setattr(client, "get_us_account", successful_us)
    with pytest.raises(KisApiError, match="connect timeout"):
        client.get_portfolio_summary()
    assert calls == ["KR"], "Do not query a second market after the first has failed"

    # Truly empty but successfully fetched balances are valid.
    monkeypatch.setattr(client, "get_kr_account", lambda: MarketAccount(market=Market.KR, currency="KRW"))
    assert client.get_portfolio_summary().total_equity_krw == 0

    def failed_us():
        raise KisApiError("simulated US timeout")

    monkeypatch.setattr(client, "get_us_account", failed_us)
    with pytest.raises(KisApiError, match="US timeout"):
        client.get_portfolio_summary()


def test_us_cash_failure_is_not_fallback_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from kis_ai_trader.kis.client import KisApiError

    client = KisClient(_make_settings(dry_run=True))

    def request(method, path, *args, **kwargs):
        if "inquire-present-balance" in path:
            raise KisApiError("simulated cash timeout")
        return {"rt_cd": "0", "output1": [], "output2": {}}

    monkeypatch.setattr(client, "_request", request)
    with pytest.raises(KisApiError, match="cash timeout"):
        client.get_portfolio_summary(enabled_markets=[Market.US])


def test_kis_token_refresh_reuses_shared_db_token_and_surfaces_auth_error() -> None:
    import time
    from kis_ai_trader.kis.auth import KisAuthError

    settings = _make_settings(dry_run=True)
    state_db = FakeDatabase()
    future_exp = time.time() + 3600
    state_db.set_state(
        "kis_oauth_token:real",
        json.dumps(
            {
                "base_url": settings.kis_base_url,
                "app_key_prefix": settings.kis_real_app_key[:8],
                "access_token": "tok_old",
                "expires_at": future_exp,
            }
        ),
    )
    token_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        if request.url.path == "/oauth2/tokenP":
            token_calls += 1
            return httpx.Response(
                403,
                json={"error_code": "EGW00133", "error_description": "접근토큰 발급 잠시 후 다시 시도하세요(1분당 1회)"},
            )
        auth = request.headers.get("authorization")
        if auth == "Bearer tok_old":
            # Simulate another instance having rotated the token in DB.
            state_db.set_state(
                "kis_oauth_token:real",
                json.dumps(
                    {
                        "base_url": settings.kis_base_url,
                        "app_key_prefix": settings.kis_real_app_key[:8],
                        "access_token": "tok_rotated",
                        "expires_at": future_exp,
                    }
                ),
            )
            return httpx.Response(200, json={"rt_cd": "1", "msg_cd": "EGW00121", "msg1": "유효하지 않은 token 입니다."})
        if auth == "Bearer tok_rotated":
            return httpx.Response(
                200,
                json={"rt_cd": "0", "output": {"stck_prpr": "70000", "prdy_vrss": "0", "prdy_ctrt": "0"}},
            )
        return httpx.Response(404, json={"rt_cd": "1", "msg1": "unexpected"})

    client = KisClient(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)), state_store=state_db)
    client._limiter.min_interval_sec = 0.0

    q = client.get_quote(Market.KR, "005930")
    assert q.price == 70000.0
    assert token_calls == 0, "Should reuse rotated token from DB instead of calling /oauth2/tokenP"

    # If force refresh has no newer DB token, KIS auth JSON error details must be preserved.
    with pytest.raises(KisAuthError, match="EGW00133"):
        client.auth.get_access_token(force_refresh=True)
    assert token_calls == 1

