# KIS AI Trader (한국투자증권 실전 Open API · Supabase · OAuth 2.0 MCP 서버)

한국투자증권 실전 Open API(국내 KRX + 미국 NASDAQ/NYSE/AMEX)와 **Supabase PostgreSQL**을 연결해, **Google Gemini 웹("MCP 서버에 연결")** 에서 안전하게 시세·지표·뉴스·잔고를 분석하고 리스크 가드레일 한도 내에서 매매할 수 있는 Docker 기반 단일 포트 서버입니다.

> **안전 안내**: 기본값은 `DRY_RUN=true`(실제 주문 미전송)입니다. 실제 주문을 허용하려면 `DRY_RUN=false`로 설정하세요.

---

## 엔드포인트 (단일 포트 · 100% Stateless)

- **`https://<도메인>/mcp`** — **OAuth 2.0 (PKCE + 브라우저 승인)** 으로 보호되는 Streamable HTTP MCP 서버 (12개 KIS 도구)
- **`https://<도메인>/`** — 웹 대시보드 (자산 추이, 보유종목, AI 판단 근거, 주문 이력, 관심종목, 리스크 한도 실시간 편집, Kill Switch)
- **`https://<도메인>/docs`** — REST Tool API Swagger 문서 (`/api/tools/*`)
- **`https://<도메인>/healthz`** — 클라우드 헬스체크 엔드포인트
- **Supabase PostgreSQL**: 매매·판단·리스크 한도(`risk_config`)와 **KIS 24시간 접근 토큰 · MCP OAuth 토큰**을 모두 `bot_state`에 영속 저장합니다.

---

## Docker 클라우드 배포 (Render · Railway · Fly.io · Cloud Run)

1. Git 저장소를 클라우드 플랫폼에 연결하면 [Dockerfile](Dockerfile)이 자동 빌드·실행됩니다 (`PORT` 자동 바인딩).
2. 클라우드 **Environment Variables**에 필수 변수만 등록합니다:
   - **주문 모드**: `DRY_RUN` (`true`: 가상 기록만, `false`: 실주문)
   - **한투 실전 키**: `KIS_REAL_APP_KEY`, `KIS_REAL_APP_SECRET`, `KIS_REAL_CANO`, `KIS_REAL_ACNT_PRDT_CD`
   - **Supabase**: `SUPABASE_PROJECT_ID`, `SUPABASE_URL`, `SUPABASE_SECRET_KEY`
   - **Gemini OAuth**: `MCP_OAUTH_CLIENT_ID`, `MCP_OAUTH_CLIENT_SECRET`, `MCP_OAUTH_ADMIN_PASSWORD`
   - *(Render · Railway · Fly.io는 공개 도메인을 자동 감지하므로 `MCP_PUBLIC_URL` 불필요; Cloud Run만 배포 후 생성된 `https://...` 주소를 `MCP_PUBLIC_URL`에 입력)*
3. **Gemini 웹 → 설정 → 연결된 앱 → MCP 서버에 연결**에 입력:
   - **MCP 서버 URL**: `https://<배포된-도메인>/mcp`
   - **클라이언트 ID**: `MCP_OAUTH_CLIENT_ID`
   - **클라이언트 비밀번호**: `MCP_OAUTH_CLIENT_SECRET`
4. 열리는 승인 페이지(`/oauth/consent`)에서 `MCP_OAUTH_ADMIN_PASSWORD`를 입력해 승인하면 연결 완료!

---

## 테스트 실행

```powershell
.\.venv\Scripts\pytest.exe -v
```
