from __future__ import annotations

import os
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

KIS_REAL_BASE_URL = "https://openapi.koreainvestment.com:9443"
DEFAULT_USD_KRW_RATE = 1400.0
ENABLED_MARKETS = ("KR", "US")


class Settings(BaseSettings):
    """Minimal application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # 1. Dry-run toggle (true: 가상 기록만 저장, false: 실제 주문 전송)
    dry_run: bool = Field(default=True)

    # 2. KIS Real (실전투자) credentials
    kis_real_app_key: str = Field(default="")
    kis_real_app_secret: str = Field(default="")
    kis_real_cano: str = Field(default="")
    kis_real_acnt_prdt_cd: str = Field(default="01")

    # 3. Supabase PostgreSQL
    supabase_project_id: str = Field(default="")
    supabase_url: str = Field(default="")
    supabase_publishable_key: str = Field(default="")
    supabase_secret_key: str = Field(default="")

    # 4. Gemini Web OAuth 2.0 MCP
    mcp_public_url: str = Field(default="")
    mcp_oauth_client_id: str = Field(default="")
    mcp_oauth_client_secret: str = Field(default="")
    mcp_oauth_admin_password: str = Field(default="")

    # Internal server defaults (overridable via cloud env vars if needed)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    # Default initial watchlist (seeded only if Supabase watchlist is empty)
    default_watchlist: str = Field(
        default=(
            "KR:005930:KRX:삼성전자,"
            "KR:000660:KRX:SK하이닉스,"
            "KR:035420:KRX:NAVER,"
            "US:AAPL:NASD:Apple,"
            "US:NVDA:NASD:NVIDIA,"
            "US:MSFT:NASD:Microsoft"
        )
    )

    @property
    def kis_base_url(self) -> str:
        return KIS_REAL_BASE_URL

    @property
    def has_kis_credentials(self) -> bool:
        return bool(
            self.kis_real_app_key.strip()
            and self.kis_real_app_secret.strip()
            and self.kis_real_cano.strip()
            and self.kis_real_acnt_prdt_cd.strip()
        )

    @property
    def has_supabase_credentials(self) -> bool:
        return bool(self.supabase_url.strip() and self.supabase_secret_key.strip())

    @property
    def has_mcp_oauth(self) -> bool:
        return bool(
            self.mcp_oauth_client_id.strip()
            and self.mcp_oauth_client_secret.strip()
            and self.mcp_oauth_admin_password.strip()
        )

    @property
    def resolved_public_url(self) -> str:
        """Resolve public HTTPS URL from explicit MCP_PUBLIC_URL or cloud platform env vars."""
        explicit = self.mcp_public_url.strip().rstrip("/")
        if explicit:
            return explicit

        render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
        if render_url:
            return render_url

        railway_domain = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "").strip().strip("/")
        if railway_domain:
            return railway_domain if railway_domain.startswith("http") else f"https://{railway_domain}"

        fly_app = os.environ.get("FLY_APP_NAME", "").strip()
        if fly_app:
            return f"https://{fly_app}.fly.dev"

        return ""

    def parse_default_watchlist(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for raw in self.default_watchlist.split(","):
            entry = raw.strip()
            if not entry:
                continue
            parts = [p.strip() for p in entry.split(":")]
            if len(parts) < 2:
                continue
            market = parts[0].upper()
            if market not in {"KR", "US"}:
                continue
            symbol = parts[1].upper()
            exchange = (
                parts[2].upper()
                if len(parts) >= 3 and parts[2]
                else ("KRX" if market == "KR" else "NASD")
            )
            name = parts[3] if len(parts) >= 4 and parts[3] else symbol
            items.append({"market": market, "symbol": symbol, "exchange": exchange, "name": name})
        return items


def load_settings() -> Settings:
    return Settings()
