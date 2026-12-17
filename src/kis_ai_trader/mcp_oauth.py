from __future__ import annotations

import base64
import hmac
import html
import json
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlparse

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import InvalidRedirectUriError, OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

ACCESS_TOKEN_TTL_SECONDS = 86_400       # 24 hours
REFRESH_TOKEN_TTL_SECONDS = 2_592_000   # 30 days
AUTH_CODE_TTL_SECONDS = 300             # 5 minutes
PENDING_CONSENT_TTL_SECONDS = 300       # 5 minutes
MAX_DCR_CLIENTS = 20

DEFAULT_GOOGLE_REDIRECT_URIS = [
    "https://gemini.google.com/oauth/callback",
    "https://vertexaisearch.cloud.google.com/oauth-redirect",
]


def _is_trusted_redirect_uri(uri: AnyUrl, explicit_uris: list[AnyUrl]) -> bool:
    """Allow explicitly configured URIs, Google HTTPS callbacks, and localhost dev callbacks."""
    if uri in explicit_uris:
        return True
    parsed = urlparse(str(uri))
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and (
        host == "google.com"
        or host.endswith(".google.com")
        or host == "googleusercontent.com"
        or host.endswith(".googleusercontent.com")
    ):
        return True
    if parsed.scheme in {"http", "https"} and host in {"localhost", "127.0.0.1", "::1"}:
        return True
    return False


class TrustedOAuthClient(OAuthClientInformationFull):
    """OAuth client model accepting registered URIs plus trusted Google HTTPS callbacks."""

    def validate_redirect_uri(self, redirect_uri: AnyUrl | None) -> AnyUrl:
        if redirect_uri is None:
            if self.redirect_uris and len(self.redirect_uris) == 1:
                return self.redirect_uris[0]
            raise InvalidRedirectUriError("redirect_uri가 필요합니다.")
        if _is_trusted_redirect_uri(redirect_uri, list(self.redirect_uris or [])):
            return redirect_uri
        raise InvalidRedirectUriError(
            f"허용되지 않은 Redirect URI입니다: '{redirect_uri}'."
        )


@dataclass
class _PendingConsent:
    request_id: str
    client_id: str
    params: AuthorizationParams
    expires_at: float


class KisMcpOAuthProvider(
    OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]
):
    """Self-hosted OAuth 2.0 + PKCE provider protecting the remote KIS Streamable HTTP MCP server."""

    def __init__(
        self,
        *,
        issuer_url: str,
        resource_server_url: str,
        client_id: str,
        client_secret: str,
        admin_password: str,
        state_store: Any | None = None,
        state_key: str = "mcp_oauth_state",
        allow_dcr: bool = True,
    ) -> None:
        self.issuer_url = issuer_url.rstrip("/")
        self.resource_server_url = resource_server_url.rstrip("/")
        self.admin_password = admin_password
        self._state_store = state_store
        self._state_key = state_key
        self.allow_dcr = allow_dcr

        self._clients: dict[str, TrustedOAuthClient] = {}
        if client_id and client_secret:
            self._clients[client_id] = TrustedOAuthClient(
                client_id=client_id,
                client_secret=client_secret,
                client_name="KIS AI Trader (Gemini Web)",
                redirect_uris=[AnyUrl(u) for u in DEFAULT_GOOGLE_REDIRECT_URIS],
                grant_types=["authorization_code", "refresh_token"],
                response_types=["code"],
                token_endpoint_auth_method="client_secret_post",
                scope="kis:trade",
            )

        self._pending_consents: dict[str, _PendingConsent] = {}
        self._auth_codes: dict[str, AuthorizationCode] = {}
        self._access_tokens: dict[str, AccessToken] = {}
        self._refresh_tokens: dict[str, RefreshToken] = {}
        self._refresh_to_access: dict[str, str] = {}
        self._load_state()

    # ------------------------------------------------------------------
    # Persistence (tokens & DCR clients survive server restarts)
    # ------------------------------------------------------------------
    def _load_state(self) -> None:
        if self._state_store is None:
            return
        try:
            stored = self._state_store.get_state(self._state_key)
            if not stored:
                return
            raw = json.loads(stored)
            if not isinstance(raw, dict):
                return
            now = int(time.time())
            for item in raw.get("access_tokens", []):
                if item.get("expires_at") is None or int(item["expires_at"]) > now:
                    tok = AccessToken.model_validate(item)
                    self._access_tokens[tok.token] = tok
            for item in raw.get("refresh_tokens", []):
                if item.get("expires_at") is None or int(item["expires_at"]) > now:
                    rt = RefreshToken.model_validate(item)
                    self._refresh_tokens[rt.token] = rt
            for item in raw.get("dcr_clients", []):
                cli = TrustedOAuthClient.model_validate(item)
                if cli.client_id and cli.client_id not in self._clients:
                    self._clients[cli.client_id] = cli
        except Exception as exc:
            logger.warning("Failed to load MCP OAuth state from Supabase: %s", exc)

    def _save_state(self) -> None:
        if self._state_store is None:
            return
        now = int(time.time())
        serialized = json.dumps(
            {
                "access_tokens": [
                    t.model_dump(mode="json")
                    for t in self._access_tokens.values()
                    if t.expires_at is None or t.expires_at > now
                ],
                "refresh_tokens": [
                    t.model_dump(mode="json")
                    for t in self._refresh_tokens.values()
                    if t.expires_at is None or t.expires_at > now
                ],
                "dcr_clients": [
                    c.model_dump(mode="json")
                    for c in self._clients.values()
                    if c.client_name != "KIS AI Trader (Gemini Web)"
                ],
            },
            indent=2,
        )
        try:
            self._state_store.set_state(self._state_key, serialized)
        except Exception as exc:
            logger.warning("Failed to persist MCP OAuth state to Supabase: %s", exc)

    def _purge_expired(self) -> None:
        now = time.time()
        self._pending_consents = {k: v for k, v in self._pending_consents.items() if v.expires_at > now}
        self._auth_codes = {k: v for k, v in self._auth_codes.items() if v.expires_at > now}

    # ------------------------------------------------------------------
    # OAuthAuthorizationServerProvider methods
    # ------------------------------------------------------------------
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self._clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        if not self.allow_dcr:
            raise NotImplementedError("Dynamic client registration is disabled.")
        if len(self._clients) >= MAX_DCR_CLIENTS:
            # Evict oldest DCR client (never evict pre-configured primary client)
            for cid, cli in list(self._clients.items()):
                if cli.client_name != "KIS AI Trader (Gemini Web)":
                    self._clients.pop(cid, None)
                    break

        data = client_info.model_dump()
        # Normalize auth method so our Basic/Post normalization middleware handles both seamlessly
        if data.get("client_secret") and data.get("token_endpoint_auth_method") == "client_secret_basic":
            data["token_endpoint_auth_method"] = "client_secret_post"
        trusted = TrustedOAuthClient.model_validate(data)
        if trusted.client_id:
            self._clients[trusted.client_id] = trusted
            self._save_state()

    async def authorize(
        self,
        client: OAuthClientInformationFull,
        params: AuthorizationParams,
    ) -> str:
        self._purge_expired()
        req_id = secrets.token_urlsafe(32)
        self._pending_consents[req_id] = _PendingConsent(
            request_id=req_id,
            client_id=client.client_id or "",
            params=params,
            expires_at=time.time() + PENDING_CONSENT_TTL_SECONDS,
        )
        return f"{self.issuer_url}/oauth/consent?req={req_id}"

    async def load_authorization_code(
        self,
        client: OAuthClientInformationFull,
        authorization_code: str,
    ) -> AuthorizationCode | None:
        self._purge_expired()
        code_obj = self._auth_codes.get(authorization_code)
        if not code_obj or code_obj.client_id != client.client_id:
            return None
        return code_obj

    async def exchange_authorization_code(
        self,
        client: OAuthClientInformationFull,
        authorization_code: AuthorizationCode,
    ) -> OAuthToken:
        # Single-use authorization code
        if authorization_code.code not in self._auth_codes:
            raise TokenError(error="invalid_grant", error_description="Authorization code already used or expired.")
        self._auth_codes.pop(authorization_code.code, None)

        return self._mint_tokens(
            client_id=client.client_id or "",
            scopes=authorization_code.scopes or ["kis:trade"],
            resource=authorization_code.resource or self.resource_server_url,
        )

    async def load_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: str,
    ) -> RefreshToken | None:
        rt = self._refresh_tokens.get(refresh_token)
        if not rt or rt.client_id != client.client_id:
            return None
        if rt.expires_at is not None and rt.expires_at < int(time.time()):
            self._refresh_tokens.pop(refresh_token, None)
            self._save_state()
            return None
        return rt

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        # Rotate both refresh and previous access token
        self._refresh_tokens.pop(refresh_token.token, None)
        old_access = self._refresh_to_access.pop(refresh_token.token, None)
        if old_access:
            self._access_tokens.pop(old_access, None)

        granted_scopes = scopes or refresh_token.scopes or ["kis:trade"]
        return self._mint_tokens(
            client_id=client.client_id or "",
            scopes=granted_scopes,
            resource=self.resource_server_url,
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        at = self._access_tokens.get(token)
        if not at:
            return None
        if at.expires_at is not None and at.expires_at < int(time.time()):
            self._access_tokens.pop(token, None)
            self._save_state()
            return None
        return at

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        if isinstance(token, AccessToken):
            self._access_tokens.pop(token.token, None)
            for rt_key, at_val in list(self._refresh_to_access.items()):
                if at_val == token.token:
                    self._refresh_tokens.pop(rt_key, None)
                    self._refresh_to_access.pop(rt_key, None)
        else:
            self._refresh_tokens.pop(token.token, None)
            old_at = self._refresh_to_access.pop(token.token, None)
            if old_at:
                self._access_tokens.pop(old_at, None)
        self._save_state()

    def _mint_tokens(self, *, client_id: str, scopes: list[str], resource: str) -> OAuthToken:
        now = int(time.time())
        access_str = f"kis_at_{secrets.token_urlsafe(32)}"
        refresh_str = f"kis_rt_{secrets.token_urlsafe(32)}"

        self._access_tokens[access_str] = AccessToken(
            token=access_str,
            client_id=client_id,
            scopes=scopes,
            expires_at=now + ACCESS_TOKEN_TTL_SECONDS,
            resource=resource,
            subject="owner",
        )
        self._refresh_tokens[refresh_str] = RefreshToken(
            token=refresh_str,
            client_id=client_id,
            scopes=scopes,
            expires_at=now + REFRESH_TOKEN_TTL_SECONDS,
            subject="owner",
        )
        self._refresh_to_access[refresh_str] = access_str
        self._save_state()

        return OAuthToken(
            access_token=access_str,
            token_type="Bearer",
            expires_in=ACCESS_TOKEN_TTL_SECONDS,
            scope=" ".join(scopes),
            refresh_token=refresh_str,
        )

    # ------------------------------------------------------------------
    # Browser Consent Page (/oauth/consent)
    # ------------------------------------------------------------------
    def _render_consent_html(
        self,
        pending: _PendingConsent,
        *,
        error_msg: str = "",
    ) -> HTMLResponse:
        err_block = (
            f'<div class="err">{html.escape(error_msg)}</div>' if error_msg else ""
        )
        page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KIS AI Trader · MCP OAuth 연결 승인</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", sans-serif;
      background: #0b1020; color: #e6ecf8; display: grid; place-items: center;
      min-height: 100vh; margin: 0; padding: 20px;
    }}
    .card {{
      width: 100%; max-width: 440px; background: #131a2e;
      border: 1px solid #263354; border-radius: 14px; padding: 26px;
      box-shadow: 0 20px 50px rgba(0,0,0,.45);
    }}
    h1 {{ font-size: 19px; margin: 0 0 6px; }}
    .sub {{ color: #8fa0c4; font-size: 13px; margin-bottom: 18px; }}
    .meta {{
      background: #0d1427; border: 1px solid #263354; border-radius: 10px;
      padding: 12px; font-size: 12.5px; margin-bottom: 16px;
    }}
    .meta div {{ margin-bottom: 6px; word-break: break-all; }}
    .meta span {{ color: #8fa0c4; }}
    label {{ display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }}
    input[type="password"] {{
      width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px;
      border: 1px solid #263354; background: #0b1020; color: #fff; font-size: 14px;
      margin-bottom: 14px;
    }}
    .btns {{ display: flex; gap: 10px; }}
    button {{
      flex: 1; padding: 10px; border-radius: 8px; font-size: 14px; font-weight: 700;
      cursor: pointer; border: 1px solid #263354;
    }}
    .approve {{ background: #4f8cff; border-color: #4f8cff; color: #fff; }}
    .deny {{ background: #19223b; color: #fca5a5; border-color: rgba(239,68,68,.5); }}
    .err {{
      background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.5);
      color: #fca5a5; padding: 9px 11px; border-radius: 8px; font-size: 12.5px;
      margin-bottom: 14px;
    }}
  </style>
</head>
<body>
  <div class="card">
    <h1>KIS AI Trader MCP 연결 승인</h1>
    <div class="sub">외부 AI 에이전트(Gemini)가 한국투자증권 MCP 서버 접근을 요청합니다.</div>
    <div class="meta">
      <div><span>요청 클라이언트:</span> <strong>{html.escape(pending.client_id)}</strong></div>
      <div><span>콜백 주소:</span> {html.escape(str(pending.params.redirect_uri))}</div>
      <div><span>허용 권한:</span> 국내/미국 시세·지표·뉴스·잔고 조회 및 리스크 가드레일 내 매매</div>
    </div>
    {err_block}
    <form method="post" action="/oauth/consent">
      <input type="hidden" name="req" value="{html.escape(pending.request_id)}" />
      <label for="password">관리자 승인 비밀번호 (<code>MCP_OAUTH_ADMIN_PASSWORD</code>)</label>
      <input id="password" name="password" type="password" required autofocus placeholder=".env의 승인 비밀번호 입력" />
      <div class="btns">
        <button class="deny" type="submit" name="decision" value="deny" formnovalidate>거부</button>
        <button class="approve" type="submit" name="decision" value="approve">승인하고 연결</button>
      </div>
    </form>
  </div>
</body>
</html>"""
        return HTMLResponse(page)

    async def handle_consent_get(self, request: Request) -> Response:
        self._purge_expired()
        req_id = request.query_params.get("req", "")
        pending = self._pending_consents.get(req_id)
        if not pending:
            return HTMLResponse(
                "<h3>인증 요청이 만료되었거나 유효하지 않습니다. Gemini에서 다시 연결을 시도해 주세요.</h3>",
                status_code=400,
            )
        return self._render_consent_html(pending)

    async def handle_consent_post(self, request: Request) -> Response:
        self._purge_expired()
        form = await request.form()
        req_id = str(form.get("req", ""))
        decision = str(form.get("decision", "deny"))
        password = str(form.get("password", ""))

        pending = self._pending_consents.get(req_id)
        if not pending:
            return HTMLResponse(
                "<h3>인증 요청이 만료되었습니다. Gemini에서 다시 연결을 시도해 주세요.</h3>",
                status_code=400,
            )

        if decision != "approve":
            self._pending_consents.pop(req_id, None)
            deny_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                error="access_denied",
                error_description="User denied the MCP connection request.",
                state=pending.params.state,
            )
            return RedirectResponse(url=deny_url, status_code=302)

        if not self.admin_password or not hmac.compare_digest(password.encode("utf-8"), self.admin_password.encode("utf-8")):
            return self._render_consent_html(pending, error_msg="승인 비밀번호가 일치하지 않습니다.")

        self._pending_consents.pop(req_id, None)
        code = secrets.token_urlsafe(32)  # 256-bit entropy
        self._auth_codes[code] = AuthorizationCode(
            code=code,
            scopes=pending.params.scopes or ["kis:trade"],
            expires_at=time.time() + AUTH_CODE_TTL_SECONDS,
            client_id=pending.client_id,
            code_challenge=pending.params.code_challenge,
            redirect_uri=pending.params.redirect_uri,
            redirect_uri_provided_explicitly=pending.params.redirect_uri_provided_explicitly,
            resource=pending.params.resource or self.resource_server_url,
            subject="owner",
        )
        redirect_url = construct_redirect_uri(
            str(pending.params.redirect_uri),
            code=code,
            state=pending.params.state,
        )
        return RedirectResponse(url=redirect_url, status_code=302)


class OAuthBasicToPostMiddleware:
    """Normalizes HTTP Basic client auth on `/token` and `/revoke` into form body parameters.

    RFC 6749 §2.3.1 allows OAuth clients (including Google Gemini) to send client_id and
    client_secret in `Authorization: Basic ...` without repeating `client_id` in the form body.
    Converting Basic auth to form fields ensures both `client_secret_basic` and
    `client_secret_post` work smoothly with mcp's ClientAuthenticator.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method", "").upper() != "POST":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path not in {"/token", "/revoke"}:
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers", []))
        auth_val: str | None = None
        filtered_headers: list[tuple[bytes, bytes]] = []
        for k, v in headers:
            if k.lower() == b"authorization":
                auth_val = v.decode("latin-1")
            else:
                filtered_headers.append((k, v))

        if not auth_val or not auth_val.startswith("Basic "):
            await self.app(scope, receive, send)
            return

        try:
            decoded = base64.b64decode(auth_val[6:].strip()).decode("utf-8")
            raw_cid, raw_secret = decoded.split(":", 1)
            cid = unquote(raw_cid)
            secret = unquote(raw_secret)
        except Exception:
            await self.app(scope, receive, send)
            return

        # Read full request body
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw_body = b"".join(chunks).decode("utf-8", errors="ignore")
        pairs = parse_qsl(raw_body, keep_blank_values=True)
        keys = {k for k, _ in pairs}
        if "client_id" not in keys:
            pairs.append(("client_id", cid))
        if "client_secret" not in keys:
            pairs.append(("client_secret", secret))
        new_body = urlencode(pairs).encode("utf-8")

        updated_headers: list[tuple[bytes, bytes]] = []
        has_cl = False
        for k, v in filtered_headers:
            if k.lower() == b"content-length":
                updated_headers.append((k, str(len(new_body)).encode("ascii")))
                has_cl = True
            else:
                updated_headers.append((k, v))
        if not has_cl:
            updated_headers.append((b"content-length", str(len(new_body)).encode("ascii")))

        new_scope = dict(scope)
        new_scope["headers"] = updated_headers
        sent = False

        async def new_receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": new_body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(new_scope, new_receive, send)
