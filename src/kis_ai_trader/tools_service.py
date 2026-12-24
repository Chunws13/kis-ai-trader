from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from kis_ai_trader.config import Settings
from kis_ai_trader.db import TradingRepository, create_database, position_target_key
from kis_ai_trader.kis.auth import KisAuthError
from kis_ai_trader.kis.client import BrokerClient, KisApiError, KisClient
from kis_ai_trader.kis.utils import normalize_exchange_for_order
from kis_ai_trader.market.hours import KST, get_all_market_statuses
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
    WatchlistMa60Snapshot,
    WatchlistMa60Status,
    WatchlistSwingStatus,
    classify_ma60_gap,
    classify_swing_status,
    is_ma_aligned,
    utc_now_iso,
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
        self._portfolio_refresh_error_at: str | None = None

    def refresh_portfolio_snapshot(self) -> PortfolioSummary:
        try:
            summary = self.broker.get_portfolio_summary(enabled_markets=[Market.KR, Market.US])
            self.db.record_portfolio_snapshot(summary)
        except Exception:
            # A failed/partial request is not a zero-balance observation.
            self._portfolio_refresh_error_at = datetime.now(timezone.utc).isoformat()
            raise
        self._portfolio_refresh_error_at = None
        return summary

    def portfolio_data_status(self, latest: dict[str, Any] | None) -> dict[str, Any]:
        timestamp = latest.get("timestamp") if latest else None
        stale = bool(self._portfolio_refresh_error_at)
        if timestamp:
            try:
                dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                now = datetime.now(timezone.utc)
                # The dashboard's usual snapshot cadence is 30–60 minutes.
                stale = stale or (now - dt).total_seconds() > 65 * 60
                stale = stale or dt.astimezone(KST).date() != now.astimezone(KST).date()
            except ValueError:
                stale = True
        return {
            "state": ("unavailable" if not timestamp else ("stale" if stale else "cached")),
            "last_success_at": timestamp,
            "last_error_at": self._portfolio_refresh_error_at,
        }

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
            "portfolio_data_status": self.portfolio_data_status(latest),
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
        ma60_snaps = self.db.get_latest_watchlist_ma60_snapshots()
        snap_by_key = {(s.market.value, s.symbol.upper()): s for s in ma60_snaps}

        recent_buys: dict[str, dict[str, Any]] = {}
        for order in self.db.get_recent_orders(limit=100):
            if str(order.get("side") or "").upper() != "BUY":
                continue
            if str(order.get("status") or "").upper() not in {"SUBMITTED", "FILLED", "PARTIAL", "DRY_RUN"}:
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

            # Simple Swing A reference-only exit baseline (explicit exit_reference_price -> latest daily SMA20 snapshot)
            snap = snap_by_key.get((mkt, sym))
            snapshot_ma20 = float(snap.ma20) if (snap and snap.ma20 is not None and snap.ma20 > 0) else None
            snapshot_scan_date = snap.scan_date if snap else ""
            saved_exit_ref = (
                float(saved.exit_reference_price)
                if (saved is not None and saved.exit_reference_price is not None and saved.exit_reference_price > 0)
                else None
            )
            if saved_exit_ref is not None:
                exit_ref = saved_exit_ref
                exit_ref_source = saved.source
            elif snapshot_ma20 is not None:
                exit_ref = snapshot_ma20
                exit_ref_source = "snapshot_ma20"
            else:
                exit_ref = None
                exit_ref_source = "none"

            exit_ref_gap_pct = (
                round((current_price - exit_ref) / exit_ref * 100.0, 2)
                if (exit_ref and exit_ref > 0 and current_price > 0)
                else None
            )
            if exit_ref is None or exit_ref_gap_pct is None:
                exit_ref_status = "UNSET"
            elif exit_ref_gap_pct >= 0.0:
                exit_ref_status = "SAFE"
            else:
                exit_ref_status = "CAUTION"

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
                    "exit_reference_price": exit_ref,
                    "saved_exit_reference_price": saved_exit_ref,
                    "exit_reference_source": exit_ref_source,
                    "exit_reference_gap_pct": exit_ref_gap_pct,
                    "exit_reference_status": exit_ref_status,
                    "snapshot_ma20": snapshot_ma20,
                    "snapshot_scan_date": snapshot_scan_date,
                    "is_reference_only": True,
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
        exit_reference_price: float | None = None,
        clear_take_profit: bool = False,
        clear_stop_loss: bool = False,
        clear_exit_reference: bool = False,
        source: Literal["manual", "ai"] = "manual",
        preserve_unset: bool = False,
    ) -> dict[str, Any]:
        mkt = Market(market.strip().upper())
        sym = symbol.strip().upper()
        if not sym:
            raise ValueError("종목코드(symbol)를 입력하세요.")
        if take_profit_price is not None and take_profit_price <= 0:
            raise ValueError("목표 익절가는 0보다 커야 합니다.")
        if stop_loss_price is not None and stop_loss_price <= 0:
            raise ValueError("목표 손절가는 0보다 커야 합니다.")
        if exit_reference_price is not None and exit_reference_price <= 0:
            raise ValueError("청산기준 참고가는 0보다 커야 합니다.")

        has_any_change = (
            take_profit_price is not None
            or stop_loss_price is not None
            or exit_reference_price is not None
            or clear_take_profit
            or clear_stop_loss
            or clear_exit_reference
        )
        if preserve_unset and not has_any_change:
            raise ValueError(
                "수정할 가격(exit_reference_price, take_profit_price, stop_loss_price) 또는 "
                "초기화 플래그(clear_exit_reference, clear_take_profit, clear_stop_loss) 중 하나 이상을 입력하세요."
            )

        if preserve_unset:
            key = position_target_key(mkt, sym)
            saved_only = self.db.list_position_targets().get(key)
            base = saved_only if saved_only is not None else self.db.get_latest_decision_targets(limit=200).get(key)
            final_tp = None if clear_take_profit else (
                take_profit_price if take_profit_price is not None else (base.take_profit_price if base else None)
            )
            final_sl = None if clear_stop_loss else (
                stop_loss_price if stop_loss_price is not None else (base.stop_loss_price if base else None)
            )
            final_exit_ref = None if clear_exit_reference else (
                exit_reference_price if exit_reference_price is not None else (saved_only.exit_reference_price if saved_only else None)
            )
        else:
            final_tp = None if clear_take_profit else take_profit_price
            final_sl = None if clear_stop_loss else stop_loss_price
            final_exit_ref = None if clear_exit_reference else exit_reference_price

        if final_tp is not None and final_sl is not None and final_tp <= final_sl:
            raise ValueError("목표 익절가는 목표 손절가보다 높아야 합니다.")

        saved = self.db.upsert_position_target(
            mkt,
            sym,
            take_profit_price=final_tp,
            stop_loss_price=final_sl,
            exit_reference_price=final_exit_ref,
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

    def get_watchlist_with_ma60(self) -> dict[str, Any]:
        """Read-only DB SELECT merging watchlist, latest MA60 snapshots, and held positions.

        Never calls live KIS API; sorts by MA60 gap descending (unscanned items last).
        """
        watchlist_items = self.db.list_watchlist(enabled_only=False)
        ma60_snaps = self.db.get_latest_watchlist_ma60_snapshots()
        snap_by_key = {(s.market.value, s.symbol.upper()): s for s in ma60_snaps}

        latest_pf = self.db.get_latest_snapshot()
        held_qty_by_key: dict[tuple[str, str], int] = {}
        if latest_pf:
            for pos in latest_pf.get("positions") or []:
                qty = int(pos.get("quantity") or 0)
                if qty <= 0:
                    continue
                raw_mkt = pos.get("market") or "KR"
                mkt_str = raw_mkt.value if isinstance(raw_mkt, Market) else str(raw_mkt).strip().upper()
                sym = str(pos.get("symbol") or "").strip().upper()
                if sym:
                    held_qty_by_key[(mkt_str, sym)] = qty

        merged: list[dict[str, Any]] = []
        last_scanned_at: str | None = None
        last_scan_date: str | None = None
        counts = {"ABOVE": 0, "NEAR": 0, "BELOW": 0, "UNKNOWN": 0}
        swing_counts = {"ENTRY_ALLOWED": 0, "HOLD_ONLY": 0, "WATCH": 0, "UNKNOWN": 0}
        aligned_count = 0
        held_count = 0

        for w in watchlist_items:
            key = (w.market.value, w.symbol.upper())
            snap = snap_by_key.get(key)
            held_qty = held_qty_by_key.get(key, 0)
            is_held = held_qty > 0
            if is_held:
                held_count += 1

            status = snap.ma60_status.value if snap else WatchlistMa60Status.UNKNOWN.value
            counts[status] = counts.get(status, 0) + 1

            swing_status = snap.swing_status.value if snap else WatchlistSwingStatus.UNKNOWN.value
            if snap is not None and swing_status == WatchlistSwingStatus.UNKNOWN.value:
                swing_status = classify_swing_status(snap.close_price, snap.ma20, snap.ma60).value
            swing_counts[swing_status] = swing_counts.get(swing_status, 0) + 1

            aligned = snap.is_aligned if snap else None
            if aligned is None and snap is not None:
                aligned = is_ma_aligned(snap.close_price, snap.ma20, snap.ma60)
            if aligned is True:
                aligned_count += 1

            if snap and snap.scanned_at:
                if last_scanned_at is None or snap.scanned_at > last_scanned_at:
                    last_scanned_at = snap.scanned_at
                    last_scan_date = snap.scan_date

            merged.append(
                {
                    **w.model_dump(),
                    "currency": "USD" if w.market == Market.US else "KRW",
                    "is_held": is_held,
                    "held_quantity": held_qty,
                    "close_price": snap.close_price if snap else None,
                    "ma20": snap.ma20 if snap else None,
                    "ma60": snap.ma60 if snap else None,
                    "ma60_gap_pct": snap.ma60_gap_pct if snap else None,
                    "ma60_status": status,
                    "swing_status": swing_status,
                    "is_aligned": aligned,
                    "atr_14": snap.atr_14 if snap else None,
                    "return_1d_pct": snap.return_1d_pct if snap else None,
                    "return_5d_pct": snap.return_5d_pct if snap else None,
                    "return_20d_pct": snap.return_20d_pct if snap else None,
                    "latest_bar_date": snap.latest_bar_date if snap else "",
                    "scan_date": snap.scan_date if snap else "",
                    "scanned_at": snap.scanned_at if snap else "",
                }
            )

        # Default sort: MA60 gap descending (items with no scan/MA60 placed at the bottom)
        merged.sort(
            key=lambda item: (
                0 if item["ma60_gap_pct"] is not None else 1,
                -(float(item["ma60_gap_pct"])) if item["ma60_gap_pct"] is not None else 0.0,
                str(item["symbol"]),
            )
        )

        return {
            "items": merged,
            "last_scanned_at": last_scanned_at,
            "last_scan_date": last_scan_date,
            "summary": {
                "total": len(merged),
                "entry_count": swing_counts["ENTRY_ALLOWED"],
                "hold_only_count": swing_counts["HOLD_ONLY"],
                "watch_count": swing_counts["WATCH"],
                "swing_unknown_count": swing_counts["UNKNOWN"],
                "aligned_count": aligned_count,
                "above_count": counts["ABOVE"],
                "near_count": counts["NEAR"],
                "below_count": counts["BELOW"],
                "unknown_count": counts["UNKNOWN"],
                "held_count": held_count,
            },
        }

    def scan_watchlist_ma60(
        self,
        *,
        force: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Scan daily bars for all watchlist candidates and persist MA60 snapshots.

        When `force=False` (scheduled mode): runs only on weekdays after 15:40 KST
        and at most once per KST scan_date.
        """
        now_kst = (now or datetime.now(timezone.utc)).astimezone(KST)
        today_kst = now_kst.strftime("%Y-%m-%d")

        if not force:
            is_weekday = now_kst.weekday() < 5
            after_close = (now_kst.hour, now_kst.minute) >= (15, 40)
            if not (is_weekday and after_close):
                return {
                    "ok": True,
                    "scanned": False,
                    "reason": "outside_scan_window",
                    "scan_date": today_kst,
                    "kst_time": now_kst.strftime("%H:%M"),
                }
            post_close_cutoff_utc = (
                now_kst.replace(hour=15, minute=40, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
            )
            if self.db.has_watchlist_ma60_scan_for_date(today_kst, min_scanned_at_iso=post_close_cutoff_utc):
                return {
                    "ok": True,
                    "scanned": False,
                    "reason": "already_scanned_today",
                    "scan_date": today_kst,
                }

        watchlist_items = self.db.list_watchlist(enabled_only=False)
        if not watchlist_items:
            return {
                "ok": True,
                "scanned": False,
                "reason": "empty_watchlist",
                "scan_date": today_kst,
                "scanned_count": 0,
            }

        scanned_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        snapshots: list[WatchlistMa60Snapshot] = []
        errors: list[str] = []

        for item in watchlist_items:
            try:
                bars = self.broker.get_daily_ohlcv(item.market, item.symbol, exchange=item.exchange, days=90)
                tech = compute_technical_summary(item.market, item.symbol, item.exchange, bars)
                gap_pct, ma60_status = classify_ma60_gap(tech.latest_close, tech.sma_60)
                swing_status = classify_swing_status(tech.latest_close, tech.sma_20, tech.sma_60)
                aligned = is_ma_aligned(tech.latest_close, tech.sma_20, tech.sma_60)
                snapshots.append(
                    WatchlistMa60Snapshot(
                        scan_date=today_kst,
                        market=item.market,
                        symbol=item.symbol.upper(),
                        exchange=item.exchange.upper(),
                        name=item.name or item.symbol.upper(),
                        latest_bar_date=tech.latest_date,
                        close_price=tech.latest_close,
                        ma20=tech.sma_20,
                        ma60=tech.sma_60,
                        ma60_gap_pct=gap_pct,
                        ma60_status=ma60_status,
                        swing_status=swing_status,
                        is_aligned=aligned,
                        atr_14=tech.atr_14,
                        return_1d_pct=tech.return_1d_pct,
                        return_5d_pct=tech.return_5d_pct,
                        return_20d_pct=tech.return_20d_pct,
                        scanned_at=scanned_at,
                    )
                )
            except Exception as exc:
                logger.warning("MA60 scan failed for %s:%s: %s", item.market.value, item.symbol, exc)
                errors.append(f"{item.market.value}:{item.symbol}: {exc}")

        saved = self.db.upsert_watchlist_ma60_snapshots(snapshots) if snapshots else []
        return {
            "ok": True,
            "scanned": True,
            "scan_date": today_kst,
            "scanned_at": scanned_at,
            "scanned_count": len(saved),
            "total_watchlist": len(watchlist_items),
            "errors": errors,
        }

    def manage_watchlist(
        self,
        operation: str,
        *,
        market: str = "KR",
        symbol: str = "",
        exchange: str = "",
        name: str = "",
        item_id: int | None = None,
        enabled: bool | None = None,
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
                enabled=True if enabled is None else bool(enabled),
            )
            return {"ok": True, "operation": "add", "item": item.model_dump()}

        if op == "update":
            existing_items = self.db.list_watchlist(enabled_only=False)
            target: WatchlistItem | None = None
            if item_id is not None:
                target = next((w for w in existing_items if w.id == item_id), None)
            if target is None and symbol.strip():
                mkt_lookup = Market(market.strip().upper())
                sym_lookup = symbol.strip().upper()
                target = next(
                    (w for w in existing_items if w.market == mkt_lookup and w.symbol.upper() == sym_lookup),
                    None,
                )
            if target is None:
                if not symbol.strip():
                    raise ValueError("수정할 종목의 item_id 또는 symbol을 입력하세요.")
                mkt = Market(market.strip().upper())
                ex = normalize_exchange_for_order(mkt, exchange)
                item = self.db.upsert_watchlist_item(
                    market=mkt,
                    symbol=symbol,
                    exchange=ex,
                    name=name or symbol.upper(),
                    enabled=True if enabled is None else bool(enabled),
                )
                return {"ok": True, "operation": "update", "item": item.model_dump()}

            new_ex = normalize_exchange_for_order(target.market, exchange or target.exchange)
            new_name = name.strip() or target.name or target.symbol
            new_enabled = target.enabled if enabled is None else bool(enabled)
            item = self.db.upsert_watchlist_item(
                market=target.market,
                symbol=target.symbol,
                exchange=new_ex,
                name=new_name,
                enabled=new_enabled,
            )
            return {"ok": True, "operation": "update", "item": item.model_dump()}

        if op == "toggle":
            if item_id is None:
                raise ValueError("toggle 작업에는 item_id가 필요합니다.")
            target_enabled = True if enabled is None else bool(enabled)
            ok = self.db.toggle_watchlist_item(item_id, target_enabled)
            return {"ok": ok, "operation": "toggle", "item_id": item_id, "enabled": target_enabled}

        if op == "delete":
            if item_id is None:
                raise ValueError("delete 작업에는 item_id가 필요합니다.")
            ok = self.db.delete_watchlist_item(item_id)
            return {"ok": ok, "operation": "delete", "item_id": item_id}

        raise ValueError(f"지원하지 않는 operation입니다: {operation} (add | update | toggle | delete)")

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
        self._portfolio_refresh_error_at = None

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
            try:
                updated_pf = self.broker.get_portfolio_summary(enabled_markets=enabled_markets)
                self.db.record_portfolio_snapshot(updated_pf)
                self._portfolio_refresh_error_at = None
            except (KisApiError, KisAuthError) as exc:
                # A post-submission balance outage must not turn an accepted order into a reported failure.
                logger.warning("Post-submission portfolio snapshot skipped: %s", exc)
                self._portfolio_refresh_error_at = datetime.now(timezone.utc).isoformat()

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

    @staticmethod
    def _norm_odno(value: Any) -> str:
        s = str(value or "").strip()
        if not s:
            return ""
        return s.lstrip("0") or "0"

    def sync_order_executions(self, *, days: int = 7, market: str = "ALL") -> dict[str, Any]:
        """Synchronize DB orders with live KIS execution history (including modified/canceled chains)."""
        clamped_days = min(max(int(days), 1), 90)
        filt = market.strip().upper()
        markets = [Market(filt)] if filt in {"KR", "US"} else [Market.KR, Market.US]

        kis_rows = self.broker.get_order_executions(markets=markets, days=clamped_days)

        # Group KIS rows into root->child modification chains per (market, ord_dt)
        by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in kis_rows:
            bucket = (str(row.get("market", "")), str(row.get("ord_dt", "")))
            by_bucket.setdefault(bucket, []).append(row)

        chain_by_dated_key: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
        chain_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

        for (mkt_str, ord_dt), bucket_rows in by_bucket.items():
            parent_of: dict[str, str] = {}
            for row in bucket_rows:
                odno_k = self._norm_odno(row.get("odno"))
                orgn_k = self._norm_odno(row.get("orgn_odno"))
                if odno_k and orgn_k and orgn_k != odno_k:
                    parent_of[odno_k] = orgn_k

            def find_root(k: str) -> str:
                cur = k
                seen: set[str] = set()
                while cur in parent_of and cur not in seen:
                    seen.add(cur)
                    cur = parent_of[cur]
                return cur

            chains: dict[str, list[dict[str, Any]]] = {}
            for row in bucket_rows:
                odno_k = self._norm_odno(row.get("odno"))
                if not odno_k:
                    continue
                root_k = find_root(odno_k)
                chains.setdefault(root_k, []).append(row)

            for chain in chains.values():
                chain.sort(key=lambda r: (str(r.get("ord_dt", "")), str(r.get("ord_tmd", "")), str(r.get("odno", ""))))
                for r in chain:
                    sym = str(r.get("symbol", "")).upper()
                    for raw_no in (r.get("odno"), r.get("orgn_odno")):
                        nk = self._norm_odno(raw_no)
                        if nk:
                            chain_by_dated_key[(mkt_str, ord_dt, sym, nk)] = chain
                            chain_by_key[(mkt_str, sym, nk)] = chain

        db_orders = self.db.get_recent_orders(limit=100)
        updated_items: list[dict[str, Any]] = []
        checked = 0

        for order in db_orders:
            if order.get("dry_run") or order.get("status") in {"DRY_RUN", "REJECTED", "FAILED", "SKIPPED"}:
                continue
            mkt_str = str(order.get("market", "")).upper()
            if filt in {"KR", "US"} and mkt_str != filt:
                continue
            odno_k = self._norm_odno(order.get("kis_order_no"))
            if not odno_k:
                continue
            checked += 1

            sym = str(order.get("symbol", "")).upper()
            created_str = str(order.get("created_at") or "").strip()
            ord_dt_kst = ""
            if created_str:
                try:
                    iso = created_str[:-1] + "+00:00" if created_str.endswith("Z") else created_str
                    dt = datetime.fromisoformat(iso)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    ord_dt_kst = dt.astimezone(KST).strftime("%Y%m%d")
                except ValueError:
                    pass

            chain = (
                chain_by_dated_key.get((mkt_str, ord_dt_kst, sym, odno_k))
                or chain_by_key.get((mkt_str, sym, odno_k))
            )
            if not chain:
                continue

            root_row = chain[0]
            latest_row = chain[-1]
            was_modified = len(chain) > 1
            total_filled_qty = sum(int(r.get("filled_qty") or 0) for r in chain)
            total_filled_amt = sum(float(r.get("filled_amount") or 0.0) for r in chain)
            total_canceled_qty = sum(int(r.get("canceled_qty") or 0) for r in chain)
            has_cancel_flag = any(
                r.get("cncl_yn") == "Y" or "취소" in str(r.get("sll_buy_dvsn_name") or "")
                for r in chain
            )
            remaining_qty = int(latest_row.get("remaining_qty") or 0)
            ord_qty = int(latest_row.get("ord_qty") or 0) or int(order.get("quantity") or 0)
            new_order_type = str(latest_row.get("order_type") or order.get("order_type") or "LIMIT").upper()
            new_odno = str(latest_row.get("odno") or order.get("kis_order_no") or "").strip()
            currency = str(order.get("currency") or ("USD" if mkt_str == "US" else "KRW")).upper()

            if total_filled_qty > 0:
                avg_price = round(total_filled_amt / total_filled_qty, 2 if currency == "USD" else 0)
                new_qty = total_filled_qty if remaining_qty == 0 else ord_qty
                new_price = avg_price
                new_amount = round(total_filled_amt, 2)
                new_status = OrderStatus.PARTIAL.value if remaining_qty > 0 else OrderStatus.FILLED.value
            else:
                new_qty = ord_qty
                new_price = float(latest_row.get("ord_price") or order.get("price") or 0.0)
                new_amount = round(new_price * new_qty, 2)
                if total_canceled_qty > 0 or has_cancel_flag:
                    new_status = OrderStatus.CANCELED.value
                elif int(latest_row.get("rejected_qty") or 0) > 0:
                    new_status = OrderStatus.REJECTED.value
                else:
                    new_status = OrderStatus.SUBMITTED.value

            price_str = f"${new_price:,.2f}" if currency == "USD" else f"{round(new_price):,}원"
            type_label = "시장가" if new_order_type == "MARKET" else "지정가"
            prefix = f"정정({type_label})" if was_modified else type_label
            root_odno = str(root_row.get("odno") or "").strip()
            chain_suffix = f" (원주문 {root_odno} → {new_odno})" if (was_modified and root_odno and root_odno != new_odno) else ""

            if new_status == OrderStatus.FILLED.value:
                new_msg = f"한투 체결 동기화: {prefix} {total_filled_qty}주 체결 @ {price_str}{chain_suffix}"
            elif new_status == OrderStatus.PARTIAL.value:
                new_msg = f"한투 체결 동기화: {prefix} {total_filled_qty}/{ord_qty}주 부분체결 @ {price_str} (잔여 {remaining_qty}주){chain_suffix}"
            elif new_status == OrderStatus.CANCELED.value:
                new_msg = f"한투 체결 동기화: 주문 취소 완료{chain_suffix}"
            else:
                new_msg = f"한투 체결 동기화: {prefix} 미체결 대기중 (잔여 {remaining_qty or ord_qty}주){chain_suffix}"

            changed = (
                str(order.get("order_type", "")).upper() != new_order_type
                or int(order.get("quantity") or 0) != new_qty
                or abs(float(order.get("price") or 0.0) - new_price) > 1e-6
                or abs(float(order.get("amount") or 0.0) - new_amount) > 1e-6
                or str(order.get("status", "")).upper() != new_status
                or str(order.get("kis_order_no") or "").strip() != new_odno
                or str(order.get("message") or "") != new_msg
            )
            if not changed:
                continue

            updated = self.db.update_order(
                int(order["id"]),
                order_type=new_order_type,
                quantity=new_qty,
                price=new_price,
                amount=new_amount,
                status=new_status,
                kis_order_no=new_odno,
                message=new_msg,
                raw_response={"kis_sync_chain": [r.get("raw", r) for r in chain]},
            )
            dec_id = order.get("decision_id")
            if dec_id is not None:
                try:
                    self.db.update_decision_execution_status(int(dec_id), new_status)
                except Exception as exc:
                    logger.warning("Failed to update decision %s status: %s", dec_id, exc)
            if updated:
                updated_items.append(updated)

        return {
            "ok": True,
            "days": clamped_days,
            "kis_records_fetched": len(kis_rows),
            "db_orders_checked": checked,
            "updated_count": len(updated_items),
            "updated_orders": updated_items,
        }

    def update_order_record(
        self,
        order_id: int,
        *,
        order_type: str | None = None,
        quantity: int | None = None,
        price: float | None = None,
        status: str | None = None,
        kis_order_no: str | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        existing = self.db.get_order_by_id(order_id)
        if existing is None:
            raise ValueError(f"주문 ID {order_id}를 찾을 수 없습니다.")

        new_qty = int(quantity) if quantity is not None else int(existing.get("quantity") or 0)
        new_price = float(price) if price is not None else float(existing.get("price") or 0.0)
        if new_qty <= 0 or new_price < 0:
            raise ValueError("수량은 1 이상, 가격은 0 이상이어야 합니다.")

        new_amount = round(new_price * new_qty, 2)
        new_status = status.strip().upper() if status is not None else None
        if new_status is not None and new_status not in {s.value for s in OrderStatus}:
            raise ValueError(f"허용되지 않은 주문 상태입니다: {new_status}")

        new_type = order_type.strip().upper() if order_type is not None else None
        if new_type is not None and new_type not in {"LIMIT", "MARKET"}:
            raise ValueError(f"주문 유형은 LIMIT 또는 MARKET 이어야 합니다: {new_type}")

        updated = self.db.update_order(
            order_id,
            order_type=new_type,
            quantity=new_qty,
            price=new_price,
            amount=new_amount,
            status=new_status,
            kis_order_no=kis_order_no,
            message=message,
        )
        if updated and new_status and existing.get("decision_id") is not None:
            try:
                self.db.update_decision_execution_status(int(existing["decision_id"]), new_status)
            except Exception as exc:
                logger.warning("Failed to sync decision status for order %s: %s", order_id, exc)
        return {"ok": True, "order": updated}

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
