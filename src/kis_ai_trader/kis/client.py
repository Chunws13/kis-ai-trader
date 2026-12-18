from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import httpx

from kis_ai_trader.config import DEFAULT_USD_KRW_RATE, Settings
from kis_ai_trader.kis.auth import KisAuthManager
from kis_ai_trader.kis.utils import (
    normalize_exchange_for_order,
    normalize_exchange_for_quote,
    round_price_to_tick,
    safe_float,
    safe_int,
)
from kis_ai_trader.market.hours import KST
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
    Quote,
)

logger = logging.getLogger(__name__)


class KisApiError(RuntimeError):
    """Raised when KIS Open API returns a non-zero error response."""

    def __init__(self, message: str, msg_cd: str = "", raw: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.msg_cd = msg_cd
        self.raw = raw or {}


class BrokerClient(Protocol):
    """Broker interface implemented by KisClient."""

    def get_quote(self, market: Market, symbol: str, exchange: str = "") -> Quote: ...

    def get_daily_ohlcv(
        self,
        market: Market,
        symbol: str,
        exchange: str = "",
        days: int = 90,
    ) -> list[OHLCVBar]: ...

    def get_portfolio_summary(self, enabled_markets: list[Market] | None = None) -> PortfolioSummary: ...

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
    ) -> OrderExecutionResult: ...

    def check_connection(self) -> dict[str, Any]: ...

    def get_order_executions(
        self,
        *,
        markets: list[Market] | None = None,
        days: int = 7,
    ) -> list[dict[str, Any]]: ...


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter for KIS real API quotas (~12 req/sec)."""

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_call = time.monotonic()


class KisClient:
    """Korea Investment & Securities (KIS) Real REST client supporting KR & US stocks."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        auth_manager: KisAuthManager | None = None,
        state_store: Any | None = None,
    ) -> None:
        self.settings = settings
        self.base_url = settings.kis_base_url.rstrip("/")
        self.cano = settings.kis_real_cano
        self.acnt_prdt_cd = settings.kis_real_acnt_prdt_cd
        self._http = http_client or httpx.Client(timeout=20.0)
        self._owns_client = http_client is None
        self.auth = auth_manager or KisAuthManager(
            base_url=self.base_url,
            app_key=settings.kis_real_app_key,
            app_secret=settings.kis_real_app_secret,
            http_client=self._http,
            state_store=state_store,
            state_key="kis_oauth_token:real",
        )
        self._limiter = _RateLimiter(0.08)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _headers(
        self,
        tr_id: str,
        *,
        token: str,
        hashkey: str | None = None,
        tr_cont: str = "",
    ) -> dict[str, str]:
        headers = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {token}",
            "appkey": self.settings.kis_real_app_key,
            "appsecret": self.settings.kis_real_app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }
        if tr_cont:
            headers["tr_cont"] = tr_cont
        if hashkey:
            headers["hashkey"] = hashkey
        return headers

    def _request(
        self,
        method: str,
        path: str,
        tr_id: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        use_hashkey: bool = False,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None

        for attempt in range(1, max_retries + 1):
            self._limiter.wait()
            token = self.auth.get_access_token(
                force_refresh=(
                    attempt > 1
                    and isinstance(last_error, KisApiError)
                    and last_error.msg_cd == "EGW00123"
                )
            )
            hashkey = self.auth.get_hashkey(json_body) if (use_hashkey and json_body is not None) else None
            headers = self._headers(tr_id, token=token, hashkey=hashkey)

            try:
                resp = self._http.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    params=params,
                    json=json_body,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < max_retries:
                    time.sleep(0.6 * attempt)
                    continue
                raise KisApiError(f"KIS 네트워크 오류 ({path}): {exc}") from exc

            if resp.status_code in {429, 500, 502, 503, 504}:
                last_error = KisApiError(f"KIS HTTP {resp.status_code} ({path})")
                if attempt < max_retries:
                    time.sleep(0.8 * attempt)
                    continue
                raise last_error

            try:
                data = resp.json()
            except ValueError as exc:
                raise KisApiError(f"KIS 응답 JSON 파싱 실패 ({resp.status_code}): {resp.text[:300]}") from exc

            rt_cd = str(data.get("rt_cd", ""))
            msg_cd = str(data.get("msg_cd", ""))
            msg1 = str(data.get("msg1", ""))

            if resp.status_code >= 400 or (rt_cd and rt_cd != "0"):
                err = KisApiError(f"KIS API 오류 [{msg_cd}] {msg1} ({path})", msg_cd=msg_cd, raw=data)
                last_error = err
                if msg_cd == "EGW00123" and attempt < max_retries:
                    logger.warning("KIS token expired (EGW00123); forcing refresh.")
                    continue
                if msg_cd in {"EGW00201", "EGW00202"} and attempt < max_retries:
                    time.sleep(1.0 * attempt)
                    continue
                raise err

            return data

        raise last_error or KisApiError(f"KIS 요청 실패 ({path})")

    # ------------------------------------------------------------------
    # Quotes
    # ------------------------------------------------------------------
    def get_quote(self, market: Market, symbol: str, exchange: str = "") -> Quote:
        if market == Market.KR:
            return self._get_kr_quote(symbol)
        return self._get_us_quote(symbol, exchange)

    def _get_kr_quote(self, symbol: str) -> Quote:
        data = self._request(
            "GET",
            "/uapi/domestic-stock/v1/quotations/inquire-price",
            tr_id="FHKST01010100",
            params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol.strip()},
        )
        out = data.get("output", {}) or {}
        price = safe_float(out.get("stck_prpr"))
        change = safe_float(out.get("prdy_vrss"))
        prev_close = safe_float(out.get("stck_sdpr"), price - change)
        return Quote(
            market=Market.KR,
            symbol=symbol.strip().upper(),
            exchange="KRX",
            name=str(out.get("rprs_mrkt_kor_name") or out.get("hts_kor_isnm") or symbol).strip(),
            price=price,
            change=change,
            change_pct=safe_float(out.get("prdy_ctrt")),
            volume=safe_int(out.get("acml_vol")),
            open_price=safe_float(out.get("stck_oprc")),
            high_price=safe_float(out.get("stck_hgpr")),
            low_price=safe_float(out.get("stck_lwpr")),
            prev_close=prev_close,
            currency="KRW",
        )

    def _get_us_quote(self, symbol: str, exchange: str = "NASD") -> Quote:
        excd = normalize_exchange_for_quote(Market.US, exchange)
        order_excd = normalize_exchange_for_order(Market.US, exchange)
        data = self._request(
            "GET",
            "/uapi/overseas-price/v1/quotations/price",
            tr_id="HHDFS00000300",
            params={"AUTH": "", "EXCD": excd, "SYMB": symbol.strip().upper()},
        )
        out = data.get("output", {}) or {}
        price = safe_float(out.get("last"))
        base_price = safe_float(out.get("base"))
        diff = safe_float(out.get("diff"), price - base_price if base_price else 0.0)
        sign = str(out.get("sign", ""))
        if sign in {"4", "5"} and diff > 0:
            diff = -diff
        rate = safe_float(out.get("rate"))
        if sign in {"4", "5"} and rate > 0:
            rate = -rate
        return Quote(
            market=Market.US,
            symbol=symbol.strip().upper(),
            exchange=order_excd,
            name=symbol.strip().upper(),
            price=price,
            change=round(diff, 4),
            change_pct=round(rate, 4),
            volume=safe_int(out.get("tvol")),
            open_price=safe_float(out.get("open")),
            high_price=safe_float(out.get("high")),
            low_price=safe_float(out.get("low")),
            prev_close=base_price,
            currency="USD",
        )

    # ------------------------------------------------------------------
    # Historical OHLCV
    # ------------------------------------------------------------------
    def get_daily_ohlcv(
        self,
        market: Market,
        symbol: str,
        exchange: str = "",
        days: int = 90,
    ) -> list[OHLCVBar]:
        if market == Market.KR:
            return self._get_kr_daily_ohlcv(symbol, days=days)
        return self._get_us_daily_ohlcv(symbol, exchange, days=days)

    def _get_kr_daily_ohlcv(self, symbol: str, days: int = 90) -> list[OHLCVBar]:
        end_dt = datetime.now(timezone(timedelta(hours=9)))
        start_dt = end_dt - timedelta(days=int(days * 1.6) + 15)
        data = self._request(
            "GET",
            "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
            tr_id="FHKST03010100",
            params={
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": symbol.strip(),
                "FID_INPUT_DATE_1": start_dt.strftime("%Y%m%d"),
                "FID_INPUT_DATE_2": end_dt.strftime("%Y%m%d"),
                "FID_PERIOD_DIV_CODE": "D",
                "FID_ORG_ADJ_PRC": "0",
            },
        )
        bars: list[OHLCVBar] = []
        for row in data.get("output2", []) or []:
            dt = str(row.get("stck_bsop_date", "")).strip()
            close = safe_float(row.get("stck_clpr"))
            if not dt or close <= 0:
                continue
            bars.append(
                OHLCVBar(
                    date=f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}" if len(dt) == 8 else dt,
                    open=safe_float(row.get("stck_oprc"), close),
                    high=safe_float(row.get("stck_hgpr"), close),
                    low=safe_float(row.get("stck_lwpr"), close),
                    close=close,
                    volume=safe_int(row.get("acml_vol")),
                )
            )
        bars.sort(key=lambda b: b.date)
        return bars[-days:]

    def _get_us_daily_ohlcv(self, symbol: str, exchange: str = "NASD", days: int = 90) -> list[OHLCVBar]:
        excd = normalize_exchange_for_quote(Market.US, exchange)
        bymd = datetime.now(timezone.utc).strftime("%Y%m%d")
        data = self._request(
            "GET",
            "/uapi/overseas-price/v1/quotations/dailyprice",
            tr_id="HHDFS76240000",
            params={
                "AUTH": "",
                "EXCD": excd,
                "SYMB": symbol.strip().upper(),
                "GUBN": "0",
                "BYMD": bymd,
                "MODP": "1",
            },
        )
        bars: list[OHLCVBar] = []
        for row in data.get("output2", []) or []:
            dt = str(row.get("xymd", "")).strip()
            close = safe_float(row.get("clos"))
            if not dt or close <= 0:
                continue
            bars.append(
                OHLCVBar(
                    date=f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}" if len(dt) == 8 else dt,
                    open=safe_float(row.get("open"), close),
                    high=safe_float(row.get("high"), close),
                    low=safe_float(row.get("low"), close),
                    close=close,
                    volume=safe_int(row.get("tvol")),
                )
            )
        bars.sort(key=lambda b: b.date)
        return bars[-days:]

    # ------------------------------------------------------------------
    # Account & Positions
    # ------------------------------------------------------------------
    def get_kr_account(self) -> MarketAccount:
        data = self._request(
            "GET",
            "/uapi/domestic-stock/v1/trading/inquire-balance",
            tr_id="TTTC8434R",
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "AFHR_FLPR_YN": "N",
                "OFL_YN": "",
                "INQR_DVSN": "02",
                "UNPR_DVSN": "01",
                "FUND_STTL_ICLD_YN": "N",
                "FNCG_AMT_AUTO_RDPT_YN": "N",
                "PRCS_DVSN": "00",
                "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "",
            },
        )
        positions: list[Position] = []
        for row in data.get("output1", []) or []:
            qty = safe_int(row.get("hldg_qty"))
            if qty <= 0:
                continue
            avg_price = safe_float(row.get("pchs_avg_pric"))
            cur_price = safe_float(row.get("prpr"))
            eval_amt = safe_float(row.get("evlu_amt"), cur_price * qty)
            pnl = safe_float(row.get("evlu_pfls_amt"), (cur_price - avg_price) * qty)
            pnl_pct = safe_float(
                row.get("evlu_pfls_rt"),
                ((cur_price - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0,
            )
            positions.append(
                Position(
                    market=Market.KR,
                    symbol=str(row.get("pdno", "")).strip(),
                    exchange="KRX",
                    name=str(row.get("prdt_name", "")).strip(),
                    quantity=qty,
                    avg_price=avg_price,
                    current_price=cur_price,
                    eval_amount=eval_amt,
                    profit_loss=pnl,
                    profit_loss_pct=round(pnl_pct, 2),
                    currency="KRW",
                )
            )

        summary_list = data.get("output2", []) or []
        summary = (
            summary_list[0]
            if isinstance(summary_list, list) and summary_list
            else (summary_list if isinstance(summary_list, dict) else {})
        )
        cash = safe_float(summary.get("prvs_rcdl_excc_amt") or summary.get("dnca_tot_amt"))
        stock_eval = safe_float(summary.get("scts_evlu_amt"), sum(p.eval_amount for p in positions))
        total_eval = safe_float(summary.get("tot_evlu_amt"), cash + stock_eval)
        unrealized_pnl = safe_float(summary.get("evlu_pfls_smtl_amt"), sum(p.profit_loss for p in positions))
        cost_basis = sum(p.avg_price * p.quantity for p in positions)
        pnl_pct = round((unrealized_pnl / cost_basis * 100.0), 2) if cost_basis > 0 else 0.0

        return MarketAccount(
            market=Market.KR,
            currency="KRW",
            cash_available=cash,
            stock_eval_amount=stock_eval,
            total_eval_amount=total_eval,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=pnl_pct,
            positions=positions,
        )

    def _get_us_cash_and_fx(self) -> tuple[float, float]:
        try:
            data = self._request(
                "GET",
                "/uapi/overseas-stock/v1/trading/inquire-present-balance",
                tr_id="CTRP6504R",
                params={
                    "CANO": self.cano,
                    "ACNT_PRDT_CD": self.acnt_prdt_cd,
                    "WCRC_FRCR_DVSN_CD": "02",
                    "NATN_CD": "840",
                    "TR_MKET_CD": "00",
                    "INQR_DVSN_CD": "00",
                },
            )
            usd_cash = 0.0
            fx_rate = DEFAULT_USD_KRW_RATE
            for row in data.get("output2", []) or []:
                crcy = str(row.get("crcy_cd", "")).upper()
                if crcy == "USD" or not crcy:
                    usd_cash = safe_float(row.get("frcr_dncl_amt_2") or row.get("frcr_drwg_psbl_amt_1"))
                    rate = safe_float(row.get("frst_bltn_exrt"))
                    if rate > 500:
                        fx_rate = rate
                    if crcy == "USD":
                        break
            return usd_cash, fx_rate
        except KisApiError as exc:
            logger.warning("Failed to fetch US present balance (using fallback): %s", exc)
            return 0.0, DEFAULT_USD_KRW_RATE

    def get_us_account(self) -> tuple[MarketAccount, float]:
        data = self._request(
            "GET",
            "/uapi/overseas-stock/v1/trading/inquire-balance",
            tr_id="TTTS3012R",
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "OVRS_EXCG_CD": "NASD",
                "TR_CRCY_CD": "USD",
                "CTX_AREA_FK200": "",
                "CTX_AREA_NK200": "",
            },
        )
        positions: list[Position] = []
        for row in data.get("output1", []) or []:
            qty = safe_int(row.get("ovrs_cblc_qty"))
            if qty <= 0:
                continue
            avg_price = safe_float(row.get("pchs_avg_pric"))
            cur_price = safe_float(row.get("now_pric2"))
            eval_amt = safe_float(row.get("ovrs_stck_evlu_amt"), cur_price * qty)
            pnl = safe_float(row.get("frcr_evlu_pfls_amt"), (cur_price - avg_price) * qty)
            pnl_pct = safe_float(
                row.get("evlu_pfls_rt"),
                ((cur_price - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0,
            )
            positions.append(
                Position(
                    market=Market.US,
                    symbol=str(row.get("ovrs_pdno", "")).strip().upper(),
                    exchange=normalize_exchange_for_order(Market.US, str(row.get("ovrs_excg_cd", "NASD"))),
                    name=str(row.get("ovrs_item_name") or row.get("ovrs_pdno") or "").strip(),
                    quantity=qty,
                    avg_price=avg_price,
                    current_price=cur_price,
                    eval_amount=eval_amt,
                    profit_loss=pnl,
                    profit_loss_pct=round(pnl_pct, 2),
                    currency="USD",
                )
            )

        out2 = data.get("output2", {}) or {}
        if isinstance(out2, list):
            out2 = out2[0] if out2 else {}
        stock_eval = sum(p.eval_amount for p in positions)
        unrealized_pnl = safe_float(out2.get("ovrs_tot_pfls"), sum(p.profit_loss for p in positions))
        usd_cash, fx_rate = self._get_us_cash_and_fx()
        total_eval = round(usd_cash + stock_eval, 2)
        cost_basis = sum(p.avg_price * p.quantity for p in positions)
        pnl_pct = round((unrealized_pnl / cost_basis * 100.0), 2) if cost_basis > 0 else 0.0

        return (
            MarketAccount(
                market=Market.US,
                currency="USD",
                cash_available=round(usd_cash, 2),
                stock_eval_amount=round(stock_eval, 2),
                total_eval_amount=total_eval,
                unrealized_pnl=round(unrealized_pnl, 2),
                unrealized_pnl_pct=pnl_pct,
                positions=positions,
            ),
            fx_rate,
        )

    def get_portfolio_summary(self, enabled_markets: list[Market] | None = None) -> PortfolioSummary:
        markets = enabled_markets or [Market.KR, Market.US]
        kr_account = MarketAccount(market=Market.KR, currency="KRW")
        us_account = MarketAccount(market=Market.US, currency="USD")
        fx_rate = DEFAULT_USD_KRW_RATE

        if Market.KR in markets:
            try:
                kr_account = self.get_kr_account()
            except KisApiError as exc:
                logger.error("KR 계좌 잔고 조회 실패: %s", exc)
        if Market.US in markets:
            try:
                us_account, fx_rate = self.get_us_account()
            except KisApiError as exc:
                logger.error("US 계좌 잔고 조회 실패: %s", exc)

        total_equity_krw = round(kr_account.total_eval_amount + us_account.total_eval_amount * fx_rate, 0)
        return PortfolioSummary(
            mode="real",
            dry_run=self.settings.dry_run,
            usd_krw_rate=fx_rate,
            kr=kr_account,
            us=us_account,
            total_equity_krw=total_equity_krw,
        )

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------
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
        if self.settings.dry_run:
            exec_price = round_price_to_tick(market, price, side=side)
            return OrderExecutionResult(
                status=OrderStatus.DRY_RUN,
                kis_order_no=f"DRY-{int(time.time() * 1000)}",
                message="DRY_RUN 모드: 실제 KIS 주문을 전송하지 않고 가상 기록만 저장했습니다.",
                executed_price=exec_price,
                quantity=quantity,
            )

        if market == Market.KR:
            return self._place_kr_order(symbol, side, quantity, order_type, price)
        return self._place_us_order(symbol, exchange, side, quantity, order_type, price, slippage_pct=slippage_pct)

    def _place_kr_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float,
    ) -> OrderExecutionResult:
        tr_id = "TTTC0012U" if side == OrderSide.BUY else "TTTC0011U"
        ord_dvsn = "01" if order_type == OrderType.MARKET else "00"
        rounded_price = 0.0 if order_type == OrderType.MARKET else round_price_to_tick(Market.KR, price, side=side)

        payload: dict[str, str] = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "PDNO": symbol.strip(),
            "ORD_DVSN": ord_dvsn,
            "ORD_QTY": str(quantity),
            "ORD_UNPR": "0" if order_type == OrderType.MARKET else str(int(rounded_price)),
            "EXCG_ID_DVSN_CD": "KRX",
            "SLL_TYPE": "01" if side == OrderSide.SELL else "",
            "CNDT_PRIC": "",
        }
        try:
            data = self._request(
                "POST",
                "/uapi/domestic-stock/v1/trading/order-cash",
                tr_id=tr_id,
                json_body=payload,
                use_hashkey=True,
                max_retries=1,
            )
            out = data.get("output", {}) or {}
            return OrderExecutionResult(
                status=OrderStatus.SUBMITTED,
                kis_order_no=str(out.get("ODNO") or out.get("KRX_FWDG_ORD_ORGNO") or ""),
                message=str(data.get("msg1", "주문 접수 완료")),
                executed_price=rounded_price if rounded_price > 0 else price,
                quantity=quantity,
                raw_response=data,
            )
        except KisApiError as exc:
            return OrderExecutionResult(
                status=OrderStatus.FAILED,
                message=str(exc),
                executed_price=price,
                quantity=quantity,
                raw_response=exc.raw,
            )

    def _place_us_order(
        self,
        symbol: str,
        exchange: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float,
        *,
        slippage_pct: float = 0.5,
    ) -> OrderExecutionResult:
        tr_id = "TTTT1002U" if side == OrderSide.BUY else "TTTT1006U"
        target_price = price
        if order_type == OrderType.MARKET:
            slip = slippage_pct / 100.0
            target_price = price * (1.0 + slip) if side == OrderSide.BUY else price * (1.0 - slip)
        rounded_price = round_price_to_tick(Market.US, target_price, side=side)

        payload: dict[str, str] = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "OVRS_EXCG_CD": normalize_exchange_for_order(Market.US, exchange),
            "PDNO": symbol.strip().upper(),
            "ORD_QTY": str(quantity),
            "OVRS_ORD_UNPR": f"{rounded_price:.2f}",
            "ORD_SVR_DVSN_CD": "0",
            "ORD_DVSN": "00",
        }
        try:
            data = self._request(
                "POST",
                "/uapi/overseas-stock/v1/trading/order",
                tr_id=tr_id,
                json_body=payload,
                use_hashkey=True,
                max_retries=1,
            )
            out = data.get("output", {}) or {}
            return OrderExecutionResult(
                status=OrderStatus.SUBMITTED,
                kis_order_no=str(out.get("ODNO") or out.get("KRX_FWDG_ORD_ORGNO") or ""),
                message=str(data.get("msg1", "해외주식 주문 접수 완료")),
                executed_price=rounded_price,
                quantity=quantity,
                raw_response=data,
            )
        except KisApiError as exc:
            return OrderExecutionResult(
                status=OrderStatus.FAILED,
                message=str(exc),
                executed_price=rounded_price,
                quantity=quantity,
                raw_response=exc.raw,
            )

    def check_connection(self) -> dict[str, Any]:
        token = self.auth.get_access_token()
        summary = self.get_portfolio_summary()
        return {
            "ok": True,
            "mode": "real",
            "base_url": self.base_url,
            "token_preview": f"{token[:10]}...({len(token)} chars)",
            "kr_cash": summary.kr.cash_available,
            "us_cash": summary.us.cash_available,
            "total_equity_krw": summary.total_equity_krw,
        }

    # ------------------------------------------------------------------
    # Order Execution Inquiry (KR: TTTC0081R, US: TTTS3035R)
    # ------------------------------------------------------------------
    @staticmethod
    def _sanitize_order_row(row: dict[str, Any]) -> dict[str, Any]:
        redact = {"ctac_tlno", "inqr_ip_addr"}
        return {k: v for k, v in row.items() if k not in redact}

    def get_kr_order_executions(self, days: int = 7) -> list[dict[str, Any]]:
        clamped_days = min(max(int(days), 1), 90)
        now_kst = datetime.now(timezone.utc).astimezone(KST)
        end_dt = now_kst.strftime("%Y%m%d")
        start_dt = (now_kst - timedelta(days=clamped_days)).strftime("%Y%m%d")
        data = self._request(
            "GET",
            "/uapi/domestic-stock/v1/trading/inquire-daily-ccld",
            tr_id="TTTC0081R",
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "INQR_STRT_DT": start_dt,
                "INQR_END_DT": end_dt,
                "SLL_BUY_DVSN_CD": "00",
                "INQR_DVSN": "00",
                "PDNO": "",
                "CCLD_DVSN": "00",
                "ORD_GNO_BRNO": "",
                "ODNO": "",
                "INQR_DVSN_3": "00",
                "INQR_DVSN_1": "",
                "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "",
                "EXCG_ID_DVSN_CD": "ALL",
            },
        )
        results: list[dict[str, Any]] = []
        for row in data.get("output1", []) or []:
            ord_dvsn_cd = str(row.get("ord_dvsn_cd", "")).strip()
            ord_dvsn_name = str(row.get("ord_dvsn_name", "")).strip()
            sll_buy_cd = str(row.get("sll_buy_dvsn_cd", "")).strip()
            sll_buy_name = str(row.get("sll_buy_dvsn_cd_name", "")).strip()
            ord_type = "MARKET" if (ord_dvsn_cd == "01" or "시장가" in ord_dvsn_name) else "LIMIT"
            filled_qty = safe_int(row.get("tot_ccld_qty"))
            avg_fill_price = safe_float(row.get("avg_prvs"))
            filled_amt = safe_float(row.get("tot_ccld_amt"), avg_fill_price * filled_qty)
            results.append(
                {
                    "market": "KR",
                    "currency": "KRW",
                    "ord_dt": str(row.get("ord_dt", "")).strip(),
                    "ord_tmd": str(row.get("ord_tmd", "")).strip(),
                    "odno": str(row.get("odno", "")).strip(),
                    "orgn_odno": str(row.get("orgn_odno", "")).strip(),
                    "symbol": str(row.get("pdno", "")).strip(),
                    "name": str(row.get("prdt_name", "")).strip(),
                    "exchange": str(row.get("excg_id_dvsn_cd") or "KRX").strip(),
                    "side": "BUY" if sll_buy_cd == "02" else "SELL",
                    "order_type": ord_type,
                    "ord_dvsn_cd": ord_dvsn_cd,
                    "ord_dvsn_name": ord_dvsn_name,
                    "sll_buy_dvsn_name": sll_buy_name,
                    "ord_qty": safe_int(row.get("ord_qty")),
                    "ord_price": safe_float(row.get("ord_unpr")),
                    "filled_qty": filled_qty,
                    "avg_fill_price": avg_fill_price,
                    "filled_amount": filled_amt,
                    "remaining_qty": safe_int(row.get("rmn_qty")),
                    "canceled_qty": safe_int(row.get("cncl_cfrm_qty")),
                    "rejected_qty": safe_int(row.get("rjct_qty")),
                    "cncl_yn": str(row.get("cncl_yn", "")).strip().upper(),
                    "raw": self._sanitize_order_row(row),
                }
            )
        return results

    def get_us_order_executions(self, days: int = 7) -> list[dict[str, Any]]:
        clamped_days = min(max(int(days), 1), 90)
        now_kst = datetime.now(timezone.utc).astimezone(KST)
        end_dt = now_kst.strftime("%Y%m%d")
        start_dt = (now_kst - timedelta(days=clamped_days)).strftime("%Y%m%d")
        data = self._request(
            "GET",
            "/uapi/overseas-stock/v1/trading/inquire-ccnl",
            tr_id="TTTS3035R",
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "PDNO": "",
                "ORD_STRT_DT": start_dt,
                "ORD_END_DT": end_dt,
                "SLL_BUY_DVSN_CD": "00",
                "CCLD_NCCS_DVSN": "00",
                "OVRS_EXCG_CD": "",
                "SORT_SQN": "DS",
                "ORD_DT": "",
                "ORD_GNO_BRNO": "",
                "ODNO": "",
                "CTX_AREA_FK200": "",
                "CTX_AREA_NK200": "",
            },
        )
        results: list[dict[str, Any]] = []
        for row in data.get("output", []) or []:
            ord_dvsn_name = str(row.get("ord_dvsn_name") or row.get("prcs_stat_name") or "").strip()
            sll_buy_cd = str(row.get("sll_buy_dvsn_cd", "")).strip()
            sll_buy_name = str(row.get("sll_buy_dvsn_cd_name", "")).strip()
            ord_type = "MARKET" if "시장가" in ord_dvsn_name else "LIMIT"
            ord_qty = safe_int(row.get("ft_ord_qty") or row.get("ord_qty"))
            ord_price = safe_float(row.get("ft_ord_unpr3") or row.get("ord_unpr"))
            filled_qty = safe_int(row.get("ft_ccld_qty") or row.get("ccld_qty"))
            avg_fill_price = safe_float(row.get("ft_ccld_unpr3") or row.get("ccld_unpr"))
            filled_amt = safe_float(
                row.get("ft_ccld_amt3") or row.get("ccld_amt"),
                round(avg_fill_price * filled_qty, 2),
            )
            remaining_qty = safe_int(row.get("nccs_qty") or row.get("rmn_qty"))
            rjct_qty = safe_int(row.get("rjct_qty"))
            rvse_cncl_name = str(row.get("rvse_cncl_dvsn_name", "")).strip()
            canceled_qty = ord_qty if ("취소" in rvse_cncl_name or "취소" in sll_buy_name) else 0
            results.append(
                {
                    "market": "US",
                    "currency": "USD",
                    "ord_dt": str(row.get("ord_dt", "")).strip(),
                    "ord_tmd": str(row.get("ord_tmd", "")).strip(),
                    "odno": str(row.get("odno", "")).strip(),
                    "orgn_odno": str(row.get("orgn_odno", "")).strip(),
                    "symbol": str(row.get("pdno", "")).strip().upper(),
                    "name": str(row.get("prdt_name") or row.get("pdno") or "").strip(),
                    "exchange": normalize_exchange_for_order(Market.US, str(row.get("ovrs_excg_cd", "NASD"))),
                    "side": "BUY" if sll_buy_cd == "02" else "SELL",
                    "order_type": ord_type,
                    "ord_dvsn_cd": str(row.get("ord_dvsn_cd", "")).strip(),
                    "ord_dvsn_name": ord_dvsn_name or "지정가",
                    "sll_buy_dvsn_name": rvse_cncl_name or sll_buy_name,
                    "ord_qty": ord_qty,
                    "ord_price": ord_price,
                    "filled_qty": filled_qty,
                    "avg_fill_price": avg_fill_price,
                    "filled_amount": filled_amt,
                    "remaining_qty": remaining_qty,
                    "canceled_qty": canceled_qty,
                    "rejected_qty": rjct_qty,
                    "cncl_yn": "Y" if canceled_qty > 0 else "",
                    "raw": self._sanitize_order_row(row),
                }
            )
        return results

    def get_order_executions(
        self,
        *,
        markets: list[Market] | None = None,
        days: int = 7,
    ) -> list[dict[str, Any]]:
        targets = markets or [Market.KR, Market.US]
        rows: list[dict[str, Any]] = []
        if Market.KR in targets:
            try:
                rows.extend(self.get_kr_order_executions(days=days))
            except KisApiError as exc:
                logger.warning("KR 주문/체결 내역 조회 실패: %s", exc)
        if Market.US in targets:
            try:
                rows.extend(self.get_us_order_executions(days=days))
            except KisApiError as exc:
                logger.warning("US 주문/체결 내역 조회 실패: %s", exc)
        return rows
