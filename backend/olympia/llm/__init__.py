"""Language models as tools: provider presets, a protocol client, and saved connections to them.

    from olympia.llm import connect
    ep, model = connect("claude")          # a saved LLM connection (Settings -> AI models)
    reply = complete(ep, model, [{"role": "user", "content": "Hi"}])
"""
from __future__ import annotations

from typing import Any

from olympia.llm.client import Completion, Endpoint, LLMError, complete, list_models
from olympia.llm.providers import PROVIDERS, Provider

__all__ = ["PROVIDERS", "Completion", "Endpoint", "LLMError", "Provider", "complete", "connect", "endpoint", "list_models"]


def endpoint(provider_key: str, cfg: Any) -> Endpoint:
    """An Endpoint from a provider and a connection Config (secrets resolved)."""
    provider = PROVIDERS[provider_key]
    key = getattr(cfg, "api_key", None)
    secret = key.get_secret_value() if key is not None else ""
    if provider.needs_key and not secret:
        raise LLMError(f"Set the API key in the {provider.label} connection (get one at {provider.key_url})")
    return Endpoint(provider, str(getattr(cfg, "base_url", "") or provider.base_url).strip(), secret)


def connect(name: str) -> tuple[Endpoint, str]:
    """(endpoint, default model) for a saved LLM connection."""
    from olympia.connectors.store import get_connection, resolve_connection
    record = get_connection(name)
    conn_type = str(record["type"]) if record else ""
    if not conn_type.startswith("llm_") or conn_type[4:] not in PROVIDERS:
        raise LLMError(f"{name!r} isn't an AI model connection; add one under Settings -> AI models")
    _, cfg = resolve_connection(name)
    return endpoint(conn_type[4:], cfg), str(getattr(cfg, "model", "")).strip()
