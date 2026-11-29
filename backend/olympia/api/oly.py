"""Oly, the workflow assistant: ``POST /api/oly/chat``.

The model call runs in the API process like Test connection and Try it: a network request with the user's key,
not user code. Only the conversation, the workflow and the node catalogue are sent, never data.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from olympia.llm import LLMError
from olympia.oly.assistant import respond
from olympia.plugins import load_plugins
from olympia.schemas.pipeline import PipelineSpec

load_plugins()
router = APIRouter(prefix="/api/oly")


class Message(BaseModel):
    role: str
    content: str = Field(max_length=20_000)


class ChatIn(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=100)
    spec: PipelineSpec
    connection: str = ""
    model: str = ""


@router.post("/chat")
async def chat(body: ChatIn) -> dict[str, Any]:
    spec = body.spec.model_dump(mode="json")
    messages = [m.model_dump() for m in body.messages]
    try:
        reply = await anyio.to_thread.run_sync(respond, messages, spec, body.connection, body.model)
    except LLMError as exc:
        raise HTTPException(400, detail={"detail": str(exc), "code": "LLM_FAILED"}) from exc
    except ValueError as exc:
        raise HTTPException(400, detail={"detail": str(exc), "code": "OLY_NOT_READY"}) from exc
    return asdict(reply)
