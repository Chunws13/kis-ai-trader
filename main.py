from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn  # noqa: E402

from kis_ai_trader.config import load_settings  # noqa: E402
from kis_ai_trader.dashboard.app import create_app  # noqa: E402
from kis_ai_trader.db import create_database  # noqa: E402
from kis_ai_trader.market.hours import get_all_market_statuses  # noqa: E402
from kis_ai_trader.tools_service import build_tool_service  # noqa: E402


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def cmd_serve(args: argparse.Namespace) -> int:
    settings = load_settings()
    _setup_logging(settings.log_level)

    public_url = args.public_url or settings.resolved_public_url
    host = args.host or settings.host
    env_port = os.environ.get("PORT")
    port = args.port or (int(env_port) if env_port and env_port.isdigit() else settings.port)

    app = create_app(settings=settings, public_url=public_url)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print("\n[KIS AI Trader] 서버 시작:")
    print(f"  - 바인딩 주소         : http://{host}:{port}")
    if public_url:
        pub = public_url.rstrip("/")
        print(f"  - 웹 대시보드         : {pub}/")
        print(f"  - Gemini MCP URL      : {pub}/mcp")
    else:
        print(f"  - 웹 대시보드         : http://{display_host}:{port}/")
        print(f"  - Streamable HTTP MCP : http://{display_host}:{port}/mcp")
    print(f"  - 헬스체크            : http://{display_host}:{port}/healthz")
    print(
        f"  - DB: SUPABASE | 모드: REAL | "
        f"DRY_RUN={settings.dry_run} | OAuth={'ON' if app.state.oauth_enabled else 'OFF'}"
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=settings.log_level.lower(),
    )
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    settings = load_settings()
    service = build_tool_service(settings)
    summary = service.refresh_portfolio_snapshot()
    payload = {
        "mode": "real",
        "dry_run": settings.dry_run,
        "db_backend": service.db.backend_name,
        "kill_switch": service.db.get_kill_switch_status(),
        "market_hours": get_all_market_statuses(),
        "portfolio": summary.model_dump(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_check_kis(_args: argparse.Namespace) -> int:
    settings = load_settings()
    _setup_logging(settings.log_level)
    service = build_tool_service(settings)
    result = service.broker.check_connection()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def cmd_check_db(_args: argparse.Namespace) -> int:
    settings = load_settings()
    _setup_logging(settings.log_level)
    db = create_database(settings)
    result = db.check_connection()
    result["watchlist_count"] = len(db.list_watchlist())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kis-ai-trader",
        description="한국투자증권 Open API + Supabase + OAuth 2.0 MCP & 대시보드 서버",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="통합 서버 실행 (웹 대시보드 + OAuth MCP + REST API)")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--public-url", default=None, help="배포된 공개 HTTPS 주소")
    p_serve.set_defaults(func=cmd_serve)

    p_status = sub.add_parser("status", help="현재 계좌 잔고, 장 상태, 리스크 설정 출력")
    p_status.set_defaults(func=cmd_status)

    p_check = sub.add_parser("check-kis", help="한국투자증권 API 토큰 발급 및 계좌 연결 점검")
    p_check.set_defaults(func=cmd_check_kis)

    p_check_db = sub.add_parser("check-db", help="Supabase 데이터베이스 연결 및 테이블 점검")
    p_check_db.set_defaults(func=cmd_check_db)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
