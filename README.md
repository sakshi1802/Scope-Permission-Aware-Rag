# Scope: Permission-Aware RAG

Scope is a demo retrieval-augmented generation app for the fictional **Scope Permission-Aware Company**. It indexes Markdown documents with role metadata, retrieves passages for the signed-in demo identity, and asks Gemini to answer with citations.

Some handbook content is adapted from the GitLab Handbook. Those adapted documents are licensed under CC BY-SA 4.0 and attributed in [docs/_SOURCES.md](docs/_SOURCES.md). Original project code is MIT-licensed; see [LICENSE](LICENSE). The license for each adapted document remains CC BY-SA 4.0.

The confidential examples contain invented demo information, not real employee or company data.

## Architecture

```mermaid
flowchart LR
    Browser[Demo-user picker] -->|email| Login[POST /api/login]
    Login -->|look up demo user| Users[Demo identity store]
    Users -->|signed JWT: sub, role, exp| Browser
    Browser -->|Bearer token + question| Ask[POST /api/ask]
    Ask --> Verify[Verify signature and expiry]
    Verify -->|derive role from token subject| Role[Server-side role]
    Role -->|role predicate before ranking| SQL[(SQLite chunks and role map)]
    SQL -->|permitted chunks only| Rank[NumPy cosine similarity, top-k]
    Rank -->|thresholded context| Gemini[Gemini answer generation]
    Gemini --> Citations[Validate citation IDs; optional grounding check]
    Citations -->|answer and permitted citations| Browser
```

## Security model

### Enforced by the application

- `/api/ask` and `/api/docs` require a signed HS256 bearer token.
- The server looks up the token subject in its demo identity store and verifies that the token role matches that user's configured role.
- SQLite filters chunks by the server-derived role **before** similarity ranking. Only those retrieved chunks are inserted into the Gemini prompt.
- Answer citations must refer to IDs among the retrieved chunks.
- `/api/ask` has a per-user rate limit and an optional global daily request cap. Both counters are in memory.
- FastAPI's interactive API documentation is disabled unless `ENABLE_DOCS=true`.

### Not provided / not guaranteed

- **This is not real authentication.** The five demo identities are public and login requires only their email address. Anyone who can reach the app can select any demo identity, including finance and HR. Do not treat demo role separation as confidentiality control.
- There is no SSO, account verification, password, MFA, or production identity provider.
- Citation IDs are checked, but the answer is not guaranteed to be entailed by the cited text. `STRICT_GROUNDING=true` enables a second model call as a best-effort check; it is not a guarantee.
- Prompt instructions and delimiters reduce ambiguity but do not guarantee resistance to prompt injection.
- The rate limiter and daily request cap are process-local, reset on restart, and are not distributed abuse controls. The daily cap resets at UTC midnight.

## Limitations

- Document text is sent to Google's Gemini API for embeddings and answer generation. Use fictional data only unless external processing is explicitly approved for the data.
- The demo uses a hard-coded identity store and must not be used to protect real confidential information.
- Chunking is paragraph-based, with sentence-aware splitting only for oversized paragraphs; retrieval uses dense embeddings and a fixed score threshold.
- SQLite and the embedding cache are local. Multi-worker deployment, shared cache coordination, and operational persistence/backup are not implemented.

## Run locally

### Python backend

Create and activate a virtual environment, then install dependencies.

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` and a private, random `JWT_SECRET` in `.env`. Generate a secret locally with `python -c "import secrets; print(secrets.token_hex(32))"` and paste the result into `.env`; do not commit `.env`. `JWT_SECRET` is required unless `ENV=dev`, in which case a temporary random secret is generated for that process and all tokens expire when the process restarts.

Start the backend from the repository root; Uvicorn reads `.env` using `--env-file`:

```powershell
uvicorn app.main:app --reload --env-file .env
```

```sh
uvicorn app.main:app --reload --env-file .env
```

### Frontend

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

```sh
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to `http://localhost:8000`. To serve the built frontend from FastAPI instead, run `npm run build` in `frontend/`; FastAPI mounts `frontend/dist` when that directory exists.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `GEMINI_API_KEY` | unset | Required Google Gemini API key |
| `JWT_SECRET` | unset | Required signing secret, except in `ENV=dev` |
| `TOKEN_TTL_MINUTES` | `60` | Bearer token lifetime |
| `ENABLE_DOCS` | `false` | Enable `/docs`, `/redoc`, and `/openapi.json` only when `true` |
| `RATE_LIMIT_PER_MIN` | `20` | Per-user `/api/ask` limit per rolling minute |
| `GLOBAL_DAILY_REQUEST_CAP` | `0` | Process-wide daily `/api/ask` limit; `0` disables it |
| `TOP_K` | `4` | Retrieved passages (valid range 1–20) |
| `MIN_SCORE` | `0.55` | Similarity threshold (valid range 0–1) |
| `MAX_QUESTION_CHARS` | `500` | Question length after trimming (valid range 1–2000) |
| `GEMINI_TIMEOUT_MS` | `30000` | Gemini request timeout |
| `GEMINI_RETRY_ATTEMPTS` | `3` | Maximum attempts for transient/rate-limit/5xx failures |
| `GEMINI_RETRY_INITIAL_DELAY` | `0.5` | Initial retry delay in seconds |
| `GEMINI_RETRY_MAX_DELAY` | `4` | Maximum retry delay in seconds |
| `STRICT_GROUNDING` | `false` | Best-effort second-call answer grounding check |
| `CHUNK_DB_PATH` | `:memory:` | Optional local chunk database path |
| `EMBEDDING_CACHE_PATH` | `.cache/embeddings.sqlite3` | Local SHA-256-keyed embedding cache |

## Deploy to Render

1. In Render, choose **New → Blueprint** and connect this repository.
2. Review the `scope-permission-aware-rag` web service from `render.yaml` and create it.
3. In the service environment settings, enter your `GEMINI_API_KEY`. Render generates `JWT_SECRET` for the service.
4. Wait for the Docker build and deployment to finish.
5. Open the service URL shown by Render.

The container serves both FastAPI and the built React app from one web service. It requires `GEMINI_API_KEY` to embed the documents; if it is missing, startup logs a clear error and `/api/ask` and `/api/docs` return 503 until the index is available. `/api/health` is a liveness check and responds while document embeddings are being prepared.

### Before you make it public

- Set a Google AI Studio quota or budget cap. The app's request cap is not a substitute for provider-side spend controls.
- Use fictional data only; questions and document text are sent to Gemini.
- `RATE_LIMIT_PER_MIN` limits each demo user to requests per rolling minute. `GLOBAL_DAILY_REQUEST_CAP` limits `/api/ask` requests across the current process, resets at UTC midnight, and returns 429 when reached. It is in memory, resets on restart, and is not shared across instances.
- Free Render instances sleep when idle. On a cold start, the app re-embeds the documents; health responds immediately, but answering requests may be unavailable until indexing completes.

## Development and tests

Run backend tests from the repository root:

```powershell
pytest --cov=app --cov-report=term-missing --cov-fail-under=85 -q
```

```sh
pytest --cov=app --cov-report=term-missing --cov-fail-under=85 -q
```

The normal test suite is offline and uses synthetic documents and fake model
dependencies. The optional live Gemini check is skipped by default; run it
only when you intentionally want to make real Gemini requests and have already
set `GEMINI_API_KEY` in the process environment:

```powershell
$env:RUN_LIVE_EVAL = "true"
pytest -m live -q
```

```sh
RUN_LIVE_EVAL=true pytest -m live -q
```

Frontend checks:

```powershell
cd frontend
npm run lint
npm run build
```

```sh
cd frontend
npm run lint
npm run build
```
