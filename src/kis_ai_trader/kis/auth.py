from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class KisAuthError(RuntimeError):
    """Raised when KIS OAuth2 token issuance or hashkey generation fails."""


class KisAuthManager:
    """Manages KIS OAuth2 access tokens persisted in Supabase `bot_state`."""

    TOKEN_REFRESH_BUFFER_SECONDS = 300  # Refresh 5 minutes before expiry

    def __init__(
        self,
        base_url: str,
        app_key: str,
        app_secret: str,
        http_client: httpx.Client | None = None,
        state_store: Any | None = None,
        state_key: str = "kis_oauth_token",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.app_key = app_key
        self.app_secret = app_secret
        self._http = http_client or httpx.Client(timeout=15.0)
        self._owns_client = http_client is None
        self._state_store = state_store
        self._state_key = state_key
        self._lock = threading.RLock()
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._load_cached_token()

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _load_cached_token(self, *, exclude_token: str | None = None) -> bool:
        if self._state_store is None:
            return False
        try:
            raw = self._state_store.get_state(self._state_key)
            if not raw:
                return False
            payload = json.loads(raw)
            if payload.get("base_url") != self.base_url or payload.get("app_key_prefix") != self.app_key[:8]:
                return False
            token = payload.get("access_token")
            if exclude_token and token == exclude_token:
                return False
            expires_at = float(payload.get("expires_at", 0.0))
            if token and expires_at > time.time() + self.TOKEN_REFRESH_BUFFER_SECONDS:
                self._access_token = token
                self._expires_at = expires_at
                logger.debug("Loaded cached KIS OAuth token from Supabase (expires in ~%ds)", int(expires_at - time.time()))
                return True
        except Exception as exc:
            logger.warning("Failed to load cached KIS token from Supabase: %s", exc)
        return False

    def _save_cached_token(self, token: str, expires_at: float) -> None:
        if self._state_store is None:
            return
        payload = {
            "base_url": self.base_url,
            "app_key_prefix": self.app_key[:8],
            "access_token": token,
            "expires_at": expires_at,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._state_store.set_state(self._state_key, json.dumps(payload, indent=2))
        except Exception as exc:
            logger.warning("Failed to persist KIS token to Supabase: %s", exc)

    def get_access_token(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.time()
            if (
                not force_refresh
                and self._access_token
                and self._expires_at > now + self.TOKEN_REFRESH_BUFFER_SECONDS
            ):
                return self._access_token

            if not self.app_key or not self.app_secret:
                raise KisAuthError("KIS APP_KEY 또는 APP_SECRET이 설정되지 않았습니다.")

            # Reuse a newer valid token persisted by another process/instance before hitting /oauth2/tokenP
            # (KIS enforces a 1-request-per-minute issuance limit: EGW00133).
            if self._load_cached_token(exclude_token=self._access_token if force_refresh else None):
                return str(self._access_token)

            url = f"{self.base_url}/oauth2/tokenP"
            body = {
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            }
            try:
                resp = self._http.post(url, json=body, headers={"content-type": "application/json"})
            except Exception as exc:
                raise KisAuthError(f"KIS 접근 토큰 발급 요청 실패: {exc}") from exc

            try:
                data = resp.json()
            except ValueError:
                data = {}

            if resp.status_code >= 400:
                code = str(data.get("error_code") or data.get("msg_cd") or resp.status_code)
                desc = str(data.get("error_description") or data.get("msg1") or resp.text[:200]).strip()
                raise KisAuthError(f"KIS 접근 토큰 발급 실패 [{code}] {desc}")

            token = data.get("access_token")
            if not token:
                raise KisAuthError(f"KIS 토큰 응답에 access_token이 없습니다: {data}")

            expires_in = int(data.get("expires_in", 86400))
            expires_at = time.time() + max(expires_in, 600)
            expired_str = data.get("access_token_token_expired")
            if expired_str:
                try:
                    kst = timezone(timedelta(hours=9))
                    parsed = datetime.strptime(expired_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=kst)
                    expires_at = min(expires_at, parsed.timestamp())
                except ValueError:
                    pass

            self._access_token = token
            self._expires_at = expires_at
            self._save_cached_token(token, expires_at)
            logger.info("Issued new KIS OAuth access token (expires in ~%ds)", int(expires_at - time.time()))
            return token

    def get_hashkey(self, payload: dict[str, Any]) -> str | None:
        """Request a KIS hashkey for POST order bodies."""
        url = f"{self.base_url}/uapi/hashkey"
        headers = {
            "content-type": "application/json; charset=utf-8",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }
        try:
            resp = self._http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json().get("HASH")
        except Exception as exc:
            logger.warning("KIS hashkey generation failed (continuing without hashkey): %s", exc)
            return None
