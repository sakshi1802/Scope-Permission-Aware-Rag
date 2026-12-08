# Scope: Permission-Aware RAG

Scope is a full-stack retrieval-augmented generation demo for the fictional **Scope Permission-Aware Company**. It answers questions only from documents available to the selected role. It uses FastAPI, SQLite, NumPy, Gemini embeddings and generation, plus a React and TypeScript interface.

## Features

- Role-scoped document retrieval
- Strict answer abstention when context is missing
- Source citations for every supported answer
- FastAPI health, role, document, and ask endpoints
- Responsive role-selection and chat interface

The documents in `docs/` are fictional-company content: some are original, and the remote-work and communication guides are marked adaptations of GitLab Handbook pages. The confidential examples contain invented demo information, not real employee or company data.

**Role access is simulated, not authenticated.** The API accepts the selected role from the request, so do not use this demo to protect real confidential information. Production use requires authenticating users and deriving their allowed roles server-side. See [docs/_SOURCES.md](docs/_SOURCES.md) for source and licensing details.

## Run locally

1. Create a virtual environment and install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Copy the environment template and set `GEMINI_API_KEY`:

```powershell
Copy-Item .env.example .env
```

3. Install and build the frontend:

```powershell
cd frontend
npm install
npm run build
cd ..
```

4. Start the API:

```powershell
$env:GEMINI_API_KEY = "your-key"
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

## Development

Run the frontend separately on port 5173:

```powershell
cd frontend
npm run dev
```

Run backend tests:

```powershell
pytest
```