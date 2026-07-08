"""
Meta-Agent — интеллектуальный помощник для Claude Code.
Консультируется с несколькими LLM через "мудрецов",
оценивает варианты и выбирает лучший подход.

Провайдеры (26.04.2026, после смерти OpenAI quota и Gemini suspend):
- LiteLLM proxy (claude-sonnet) — для архитектуры/evaluator
- Groq (llama-3.3-70b, llama-4-scout, gpt-oss-120b) — основная масса
- OpenRouter free (gpt-oss-120b:free) — резерв

API: POST /api/v1/suggest — отправить задачу, получить лучшее решение.
"""

import os
import json
import time
import asyncio
import logging
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')
logger = logging.getLogger('meta-agent')

# Загружаем .env на уровне модуля
try:
    from dotenv import load_dotenv
    load_dotenv('/root/meta-agent/.env')
    load_dotenv('/root/claudeclaw/.env')
except Exception:
    pass

# Config
LITELLM_URL = "http://127.0.0.1:4000/v1/chat/completions"
LITELLM_KEY = os.getenv("LITELLM_KEY", "")

GROQ_KEYS = [k for k in [
    os.environ.get('GROQ_API_KEY', ''),
    os.environ.get('GROQ_API_KEY_2', ''),
] if k]
OPENROUTER_KEY = os.environ.get('OPENROUTER_API_KEY', '')

app = FastAPI(title="Meta-Agent", version="1.0")
app.add_middleware(GZipMiddleware, minimum_size=500)

# --- Sages ---

SAGES = [
    {
        "name": "Архитектор",
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "system": (
            "Ты — старший software architect с 15+ лет опыта. "
            "Предложи масштабируемую, чистую архитектуру решения. "
            "Фокус: структура, паттерны, разделение ответственности, расширяемость. "
            "Давай конкретный код и файловую структуру."
        ),
    },
    {
        "name": "Безопасник",
        "provider": "groq",
        "model": "qwen/qwen3-32b",
        "system": (
            "Ты — эксперт по кибербезопасности и secure coding. "
            "Проанализируй задачу на уязвимости (OWASP Top 10, injection, auth, data leaks). "
            "Предложи безопасную реализацию с конкретными мерами защиты. "
            "Давай код с учётом security best practices."
        ),
    },
    {
        "name": "Перформер",
        "provider": "groq",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "system": (
            "Ты — эксперт по производительности и оптимизации. "
            "Предложи самое быстрое и эффективное решение. "
            "Фокус: минимальный latency, оптимальное использование памяти, кэширование, "
            "асинхронность, batch операции. Давай конкретный оптимизированный код."
        ),
    },
    {
        "name": "Практик",
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "system": (
            "Ты — pragmatic senior developer. "
            "Предложи простейшее рабочее решение — минимум абстракций, максимум результата. "
            "KISS принцип. Не overengineer. Код должен быть понятен джуниору. "
            "Давай готовый к копипасте код."
        ),
    },
    {
        "name": "Исследователь",
        "provider": "openrouter",
        "model": "openai/gpt-oss-120b:free",
        "system": (
            "Ты — tech researcher, знающий ВСЕ библиотеки, фреймворки и подходы. "
            "Предложи 2-3 РАЗНЫХ варианта реализации с разными технологиями. "
            "Для каждого: плюсы, минусы, когда использовать. "
            "Укажи конкретные библиотеки с версиями и примерами кода."
        ),
    },
]

EVALUATOR_SYSTEM = """Ты — Technical Director, который оценивает предложения от команды экспертов.

Тебе дано описание задачи и решения от нескольких экспертов.

Оцени каждое решение по 5 критериям (1-10):
1. Полнота — решает ли задачу целиком
2. Производительность — скорость, эффективность
3. Безопасность — защита от уязвимостей
4. Простота — легко внедрить и поддерживать
5. Best practices — соответствие стандартам

Выбери ЛУЧШЕЕ решение или скомбинируй лучшие части из разных.

Формат ответа (строго JSON):
{
  "winner": "имя мудреца",
  "scores": {"имя": {"completeness": N, "performance": N, "security": N, "simplicity": N, "best_practices": N, "total": N}},
  "reasoning": "почему это лучшее",
  "best_solution": "финальное решение — полный код и инструкции",
  "improvements": "что взято из других решений"
}"""


# --- LLM calls (бесплатные провайдеры: LiteLLM/Claude, Groq, OpenRouter) ---

async def _call_openai_compat(url: str, key: str, model: str, system: str, prompt: str, label: str) -> Optional[str]:
    """OpenAI-compatible API call (LiteLLM, Groq, OpenRouter все используют тот же формат)."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 4000,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        t = time.time()
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, json=payload, headers=headers)
        elapsed = time.time() - t
        if r.status_code != 200:
            logger.warning(f"{label} {model} → HTTP {r.status_code}: {r.text[:200]}")
            return None
        data = r.json()
        result = data["choices"][0]["message"]["content"]
        logger.info(f"{label} {model}: {len(result)} chars in {elapsed:.1f}s")
        return result
    except Exception as e:
        logger.error(f"{label} {model} exception: {e}")
        return None


async def call_litellm(prompt: str, system: str, model: str = "claude-sonnet-4-6-20250514") -> Optional[str]:
    return await _call_openai_compat(LITELLM_URL, LITELLM_KEY, model, system, prompt, "litellm")


async def call_groq(prompt: str, system: str, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> Optional[str]:
    """Groq с fallback по ключам (если первый ключ rate-limited)."""
    for key in GROQ_KEYS:
        result = await _call_openai_compat(
            "https://api.groq.com/openai/v1/chat/completions", key, model, system, prompt, "groq"
        )
        if result:
            return result
    return None


async def call_openrouter(prompt: str, system: str, model: str = "openai/gpt-oss-120b:free") -> Optional[str]:
    return await _call_openai_compat(
        "https://openrouter.ai/api/v1/chat/completions", OPENROUTER_KEY, model, system, prompt, "openrouter"
    )


async def call_with_fallback(provider: str, model: str, system: str, prompt: str) -> Optional[str]:
    """Универсальный вызов мудреца с fallback chain: основной → Groq llama-4-scout → OpenRouter free."""
    primary = None
    if provider == "litellm":
        primary = await call_litellm(prompt, system, model)
    elif provider == "groq":
        primary = await call_groq(prompt, system, model)
    elif provider == "openrouter":
        primary = await call_openrouter(prompt, system, model)
    if primary:
        return primary
    # Fallback 1: Groq llama-4-scout (компактная, низкий TPD impact)
    logger.warning(f"{provider}/{model} failed → fallback Groq llama-4-scout")
    fb1 = await call_groq(prompt, system, "meta-llama/llama-4-scout-17b-16e-instruct")
    if fb1:
        return fb1
    # Fallback 2: OpenRouter gpt-oss-120b free
    logger.warning("Groq fallback failed → OpenRouter gpt-oss-120b:free")
    return await call_openrouter(prompt, system, "openai/gpt-oss-120b:free")


async def consult_sage(sage: dict, problem: str) -> dict:
    """Ask one sage for their solution."""
    logger.info(f"Consulting {sage['name']} via {sage['provider']}/{sage['model']}...")
    result = await call_with_fallback(sage["provider"], sage["model"], sage["system"], problem)
    return {
        "name": sage["name"],
        "provider": sage["provider"],
        "model": sage.get("model", ""),
        "solution": result or "(не ответил)",
    }


async def evaluate_solutions(problem: str, solutions: list[dict]) -> dict:
    """Use evaluator LLM to pick the best solution."""
    solutions_text = ""
    for s in solutions:
        solutions_text += f"\n\n### {s['name']} ({s['provider']}/{s['model']})\n{s['solution']}"

    eval_prompt = f"""## Задача
{problem}

## Решения экспертов
{solutions_text}

Оцени и выбери лучшее. Ответь строго в JSON."""

    # Evaluator: Groq gpt-oss-120b (самая большая бесплатная модель, не дублирует sage models в случае TPD limit)
    logger.info("Evaluating with Groq gpt-oss-120b...")
    raw = await call_groq(eval_prompt, EVALUATOR_SYSTEM, "openai/gpt-oss-120b")
    if not raw:
        logger.warning("Groq evaluator failed → OpenRouter gpt-oss-120b:free")
        raw = await call_openrouter(eval_prompt, EVALUATOR_SYSTEM, "openai/gpt-oss-120b:free")

    if not raw:
        # Fallback — return first non-empty solution
        for s in solutions:
            if s["solution"] != "(не ответил)":
                return {
                    "winner": s["name"],
                    "scores": {},
                    "reasoning": "Evaluator unavailable, returning first valid solution",
                    "best_solution": s["solution"],
                    "improvements": "",
                }
        return {"winner": "none", "scores": {}, "reasoning": "No solutions", "best_solution": "", "improvements": ""}

    # Parse JSON from response
    try:
        # Extract JSON from markdown code block if present
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "winner": "evaluator",
            "scores": {},
            "reasoning": "Could not parse structured response",
            "best_solution": raw,
            "improvements": "",
        }


# --- API ---

class SuggestRequest(BaseModel):
    problem_description: str
    sages: Optional[list[str]] = None  # filter specific sages by name


class SageResult(BaseModel):
    name: str
    provider: str
    model: str
    solution: str


class SuggestResponse(BaseModel):
    winner: str
    reasoning: str
    best_solution: str
    improvements: str
    scores: dict
    all_solutions: list[SageResult]
    elapsed_seconds: float


@app.post("/api/v1/suggest", response_model=SuggestResponse)
async def suggest_implementation(req: SuggestRequest):
    if not req.problem_description.strip():
        raise HTTPException(400, "problem_description is required")

    t0 = time.time()
    problem = req.problem_description

    # Filter sages if requested
    active_sages = SAGES
    if req.sages:
        names = [s.lower() for s in req.sages]
        active_sages = [s for s in SAGES if s["name"].lower() in names]
        if not active_sages:
            active_sages = SAGES

    # Consult all sages in parallel
    logger.info(f"Starting consultation with {len(active_sages)} sages...")
    tasks = [consult_sage(s, problem) for s in active_sages]
    solutions = await asyncio.gather(*tasks)

    # Evaluate
    evaluation = await evaluate_solutions(problem, solutions)

    elapsed = time.time() - t0
    logger.info(f"Done in {elapsed:.1f}s. Winner: {evaluation.get('winner')}")

    return SuggestResponse(
        winner=evaluation.get("winner", ""),
        reasoning=evaluation.get("reasoning", ""),
        best_solution=evaluation.get("best_solution", ""),
        improvements=evaluation.get("improvements", ""),
        scores=evaluation.get("scores", {}),
        all_solutions=[SageResult(**s) for s in solutions],
        elapsed_seconds=round(elapsed, 1),
    )


@app.get("/api/v1/sages")
async def list_sages():
    return {"sages": [{"name": s["name"], "provider": s["provider"], "model": s["model"]} for s in SAGES]}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "sages": len(SAGES),
        "providers": {
            "litellm": True,
            "groq_keys": len(GROQ_KEYS),
            "openrouter": bool(OPENROUTER_KEY),
        },
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8890))
    uvicorn.run(app, host="0.0.0.0", port=port)
