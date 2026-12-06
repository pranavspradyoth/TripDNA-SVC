# TripDNA-SVC

FastAPI backend for TripDNA.

## Run locally

```powershell
py -m pip install -r requirements.txt
py app.py
```

The API runs at `http://127.0.0.1:8000` with Swagger at `http://127.0.0.1:8000/docs`.

Data is stored in MongoDB. Itinerary generation uses Groq's OpenAI-compatible cloud API with an open-weight model. Set `MONGODB_URI`, `MONGODB_DB`, `TRIPDNA_SECRET`, `GROQ_BASE_URL`, `GROQ_MODEL`, and `GROQ_API_KEY` in the backend environment. Groq model availability and free-tier limits can change. Keep the provider key server-side; never put it in the Angular app. The latest 20 messages from each chat session are included as conversation context.

The backend loads variables from a `.env` file in `TripDNA-SVC` automatically. Copy `.env.example` to `.env`; environment variables already set in the shell take precedence.

For PowerShell, set the provider credentials before starting the API:

```powershell
$env:GROQ_API_KEY = "your-groq-api-key"
$env:GROQ_BASE_URL = "https://api.groq.com/openai/v1"
$env:GROQ_MODEL = "qwen/qwen3.8-27b"
py app.py
```

The backend streams Groq's response internally, validates the completed itinerary JSON, and then returns the structured itinerary to the UI. It returns a clear service error if the key is missing or Groq is unavailable; it does not silently substitute a local model.

Groq rate limits and free-tier usage quotas are provider-side and cannot be bypassed by the app. A 429 response preserves trip requirements and offers a retry action; retry after the provider limit resets or review the account's usage limits.

### Trip-planning workflow

Chat messages run through a bounded LangGraph workflow: update and persist trip requirements, ask for the next missing detail, calculate the per-day budget, generate and validate a plan with Groq, then return either an itinerary or a budget/duration adjustment prompt. Requirement extraction, routing, and budget arithmetic are handled by the backend rather than delegated to the model. Trip requirements remain in MongoDB; the graph runs per message and does not require a separate LangGraph checkpoint database.

### Start local MongoDB

With Docker Desktop:

```powershell
docker compose up -d mongodb
```

## Included MVP endpoints

- Authentication and protected user profile
- Chat session and message persistence
- Backend travel-requirement extraction
- Itinerary generation through Groq and an open-weight cloud model
- Itinerary history and ownership checks
- Google Maps search links
