"""Settings: the AI model providers Olympia can use, the default model, and a prompt to try a connection.

Provider calls made here (Try it) are network requests with the user's key, not user code, so they run in the
API process like Test connection does.
"""
from __future__ import annotations

import time
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from olympia.connectors.store import ConnectionError_, get_connection
from olympia.llm import PROVIDERS, LLMError, complete, connect
from olympia.llm import cache as answer_cache
from olympia.plugins import load_plugins
from olympia.storage import settings as store

load_plugins()
router = APIRouter(prefix="/api/settings")


class AiIn(BaseModel):
    connection: str = ""
    model: str = ""


class TryIn(BaseModel):
    connection: str
    model: str = ""
    prompt: str = Field(min_length=1, max_length=4000)


def _bad(message: str, code: str) -> HTTPException:
    return HTTPException(400, detail={"detail": message, "code": code})


@router.get("/ai")
async def get_ai() -> dict[str, Any]:
    providers = [{"key": p.key, "connector": f"llm_{p.key}", "label": p.label, "description": p.description,
                  "needs_key": p.needs_key, "key_url": p.key_url, "model_hint": p.model_hint} for p in PROVIDERS.values()]
    return {**store.get_ai(), "providers": providers, "answer_cache": answer_cache.info()}


@router.put("/ai")
async def put_ai(body: AiIn) -> dict[str, Any]:
    name = body.connection.strip()
    if name:
        try:
            conn_type = str(get_connection(name)["type"])
        except ConnectionError_ as exc:
            raise _bad(str(exc), "CONNECTION_NOT_FOUND") from exc
        if not conn_type.startswith("llm_"):
            raise _bad(f"{name!r} isn't an AI model connection", "CONNECTION_INVALID")
    return store.set_ai(name, body.model.strip())


@router.post("/ai/try")
async def try_ai(body: TryIn) -> dict[str, Any]:
    def run() -> dict[str, Any]:
        ep, default = connect(body.connection)
        model = body.model.strip() or default
        start = time.monotonic()
        reply = complete(ep, model, [{"role": "user", "content": body.prompt}], max_tokens=400, retries=0, timeout=60)
        return {"text": reply.text, "model": reply.model, "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens, "seconds": round(time.monotonic() - start, 2)}
    try:
        return await anyio.to_thread.run_sync(run)
    except ConnectionError_ as exc:
        raise _bad(str(exc), "CONNECTION_NOT_FOUND") from exc
    except LLMError as exc:
        raise _bad(str(exc), "LLM_FAILED") from exc


@router.delete("/ai/cache")
async def clear_answers() -> dict[str, Any]:
    """Forget every saved model answer (the LLM nodes ask the model again next time)."""
    return await anyio.to_thread.run_sync(answer_cache.clear)
