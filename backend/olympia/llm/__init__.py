"""Language models as tools: provider presets, a protocol client, and saved connections to them.

    from olympia.llm import connect
    ep, model = connect("claude")          # a saved LLM connection (Settings -> AI models)
    reply = complete(ep, model, [{"role": "user", "content": "Hi"}])
"""
from __future__ import annotations

from typing import Any

from olympia.llm.client import Completion, Endpoint, LLMError, complete, list_models
from olympia.llm.providers import PROVIDERS, Provider

__all__ = ["PROVIDERS", "Completion", "Endpoint", "LLMError", "Provider", "complete", "connect", "endpoint", "list_models", "prices", "resolve"]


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


def prices(name: str, ep: Endpoint, model: str) -> tuple[float, float] | None:
    """(input, output) USD per million tokens for a connection's model: the prices set on the connection, else
    OpenRouter's published ones; None when unknown. Olympia hard-codes no prices: they change too often."""
    from olympia.connectors.store import resolve_connection
    from olympia.llm.client import openrouter_prices
    _, cfg = resolve_connection(name)
    given = float(getattr(cfg, "input_price", 0) or 0), float(getattr(cfg, "output_price", 0) or 0)
    if any(given):
        return given
    return openrouter_prices(ep, model) if ep.provider.key == "openrouter" else None


def cost(tokens_in: int, tokens_out: int, price: tuple[float, float] | None) -> float | None:
    """Estimated USD for these tokens, or None without prices."""
    return None if price is None else (tokens_in * price[0] + tokens_out * price[1]) / 1e6


def resolve(connection: str, model: str) -> tuple[Endpoint, str, str]:
    """(endpoint, model, connection name) for a connection and model chosen by a node or Oly; empty values fall back
    to the default in Settings, then to the connection's default model. Raises ValueError with what to do."""
    from olympia.storage.settings import get_ai
    name, chosen = connection.strip(), model.strip()
    if not name:
        default = get_ai()
        name = default["connection"]
        chosen = chosen or default["model"]
        if not name:
            raise ValueError("Choose an AI model connection, or set a default model in Settings -> AI models")
    try:
        ep, connection_model = connect(name)
    except LLMError as exc:
        raise ValueError(str(exc)) from exc
    model_id = chosen or connection_model
    if not model_id:
        raise ValueError(f"Pick a model, or set a default model in the {name!r} connection")
    return ep, model_id, name
