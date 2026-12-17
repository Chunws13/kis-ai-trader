from __future__ import annotations

import base64
import hashlib
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from kis_ai_trader.config import Settings
from kis_ai_trader.dashboard.app import create_app
from tests.fakes import build_test_service


def _pkce_pair() -> tuple[str, str]:
    verifier = "test-pkce-verifier-string-with-high-entropy-0123456789abcdef"
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def test_unified_cloud_server_oauth_mcp_and_open_dashboard() -> None:
    public_url = "https://kis-bot.up.railway.app"
    client_id = "kis-gemini-client"
    client_secret = "super-secret-value-123"
    admin_pw = "owner-approve-pass"

    cfg = Settings(
        _env_file=None,
        dry_run=True,
        mcp_public_url=public_url,
        mcp_oauth_client_id=client_id,
        mcp_oauth_client_secret=client_secret,
        mcp_oauth_admin_password=admin_pw,
    )
    service = build_test_service(cfg)
    app = create_app(settings=cfg, service=service)

    with TestClient(app, base_url=public_url, follow_redirects=False) as client:
        # 1. Healthcheck & Dashboard accessible directly without login
        r_hz = client.get("/healthz")
        assert r_hz.status_code == 200
        assert r_hz.json()["oauth_enabled"] is True
        assert client.get("/").status_code == 200
        assert client.get("/api/overview").status_code == 200

        # 2. Unauthenticated /mcp call is strictly rejected with 401
        r_unauth = client.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert r_unauth.status_code == 401

        # 3. OAuth discovery metadata (RFC 9728 & RFC 8414)
        assert client.get("/.well-known/oauth-protected-resource/mcp").json()["resource"] == f"{public_url}/mcp"
        assert client.get("/.well-known/oauth-protected-resource").status_code == 200
        meta = client.get("/.well-known/oauth-authorization-server").json()
        assert meta["authorization_endpoint"] == f"{public_url}/authorize"
        assert meta["token_endpoint"] == f"{public_url}/token"

        # 4. Open-redirect protection rejects arbitrary third-party callback
        verifier, challenge = _pkce_pair()
        assert (
            client.get(
                "/authorize",
                params={
                    "client_id": client_id,
                    "redirect_uri": "https://evil.example.com/steal",
                    "response_type": "code",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": "st-evil",
                },
            ).status_code
            == 400
        )

        # 5. Valid Gemini callback redirects to consent page
        gemini_callback = "https://gemini.google.com/oauth/callback"
        r_auth = client.get(
            "/authorize",
            params={
                "client_id": client_id,
                "redirect_uri": gemini_callback,
                "response_type": "code",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "scope": "kis:trade",
                "state": "st-ok-123",
            },
        )
        assert r_auth.status_code == 302
        req_id = parse_qs(urlparse(r_auth.headers["location"]).query)["req"][0]

        assert "KIS AI Trader MCP 연결 승인" in client.get(f"/oauth/consent?req={req_id}").text

        # 6. Wrong approval password stays on page
        r_bad = client.post("/oauth/consent", data={"req": req_id, "decision": "approve", "password": "wrong"})
        assert r_bad.status_code == 200
        assert "일치하지 않습니다" in r_bad.text

        # 7. Correct approval password issues code & redirects to Gemini callback
        r_ok = client.post("/oauth/consent", data={"req": req_id, "decision": "approve", "password": admin_pw})
        assert r_ok.status_code == 302
        cb_url = urlparse(r_ok.headers["location"])
        assert f"{cb_url.scheme}://{cb_url.netloc}{cb_url.path}" == gemini_callback
        auth_code = parse_qs(cb_url.query)["code"][0]

        # 8. Exchange code via HTTP Basic Auth -> middleware normalizes cleanly
        basic = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
        r_tok = client.post(
            "/token",
            headers={"Authorization": f"Basic {basic}"},
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "redirect_uri": gemini_callback,
                "code_verifier": verifier,
            },
        )
        assert r_tok.status_code == 200, r_tok.text
        tok_data = r_tok.json()
        access_token = tok_data["access_token"]
        refresh_token = tok_data["refresh_token"]

        # 9. Authenticated /mcp call succeeds
        r_mcp = client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert r_mcp.status_code == 200, r_mcp.text
        assert "execute_trade" in {t["name"] for t in r_mcp.json()["result"]["tools"]}

        # 10. Refresh token rotates token and persists in Supabase bot_state
        r_ref = client.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
            },
        )
        assert r_ref.status_code == 200
        assert r_ref.json()["access_token"] != access_token
        assert service.db.get_state("mcp_oauth_state") is not None
