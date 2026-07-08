# Meta-Agent

A FastAPI service that consults a panel of specialized LLM "sages" on a coding/architecture problem, then has an evaluator LLM score every proposal and return the single best solution. Designed to be called before implementing a module — including from Claude Code.

## Features

- **Panel of sages** — five role-specialized experts consult in parallel, each with its own system prompt and model:
  - **Архитектор** (Architect) — scalable, clean architecture
  - **Безопасник** (Security) — OWASP / secure-coding review
  - **Перформер** (Performance) — latency, memory, caching, async
  - **Практик** (Pragmatist) — simplest working, KISS solution
  - **Исследователь** (Researcher) — 2-3 alternative approaches with trade-offs
- **Evaluator LLM** — a "Technical Director" model scores each solution across 5 criteria (completeness, performance, security, simplicity, best practices), picks a winner (or combines the best parts) and returns structured JSON.
- **Multi-provider fallback** — each call cascades primary provider → Groq (Llama 4 Scout) → OpenRouter free, with automatic Groq multi-key rotation to survive rate limits.
- **Provider mix** — LiteLLM proxy (e.g. Claude Sonnet), Groq (gpt-oss-120b, qwen3-32b, llama-4-scout, llama-3.3-70b) and OpenRouter free tier.
- **Selective consultation** — restrict which sages are consulted per request.

## Tech stack

- Python 3.11+, `asyncio`
- FastAPI + Uvicorn, `GZipMiddleware`
- `httpx` (OpenAI-compatible calls to LiteLLM / Groq / OpenRouter)
- `pydantic`, `python-dotenv`

## Setup

```bash
pip install fastapi uvicorn httpx pydantic python-dotenv

cp .env.example .env   # fill in provider keys
```

Providers use the OpenAI-compatible chat-completions format. Configure at least Groq and/or OpenRouter; the LiteLLM proxy is optional (expected at `http://127.0.0.1:4000`).

Run it:

```bash
python main.py
```

Listens on port `8890` by default (`PORT`).

## API

### `POST /api/v1/suggest`

Request:

```json
{
  "problem_description": "Design a rate limiter for a public API",
  "sages": ["Архитектор", "Перформер"]
}
```

`sages` is optional — omit it to consult all five.

Response (`SuggestResponse`): `winner`, `reasoning`, `best_solution`, `improvements`, `scores`, `all_solutions` (each sage's raw solution), `elapsed_seconds`.

Example:

```bash
curl -s -X POST http://127.0.0.1:8890/api/v1/suggest \
  -H "Content-Type: application/json" \
  -d '{"problem_description": "Design a rate limiter for a public API"}'
```

### Other endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/sages` | List configured sages (name, provider, model) |
| `GET` | `/health` | Status + provider availability (litellm, groq key count, openrouter) |

## Notes

- `.env` is loaded from `/root/meta-agent/.env` and `/root/claudeclaw/.env` — adjust these paths in `main.py` for your environment.
- The LiteLLM proxy (`http://127.0.0.1:4000`) is an internal, optional dependency; without it the panel still runs on Groq/OpenRouter.
- Requires Groq and/or OpenRouter accounts. Model IDs are defined in `main.py` (`SAGES`) and reflect free/low-cost tiers.
