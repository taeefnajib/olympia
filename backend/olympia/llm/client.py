"""A small client for the two LLM wire protocols (providers.py), on httpx: list models and complete a chat.

No provider SDKs: the base install stays lean and every provider behaves the same way. Errors become
``LLMError`` with a message a user can act on; rate limits and server errors are retried with backoff.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from olympia.llm.providers import Provider

ANTHROPIC_VERSION = "2023-06-01"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class LLMError(RuntimeError):
    """A provider call failed; the message says why and what to do."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Endpoint:
    """A provider plus where and how to reach it (from a saved connection)."""

    provider: Provider
    base_url: str
    api_key: str = ""

    def url(self, path: str) -> str:
        return f"{(self.base_url or self.provider.base_url).rstrip('/')}/{path.lstrip('/')}"

    def headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self.provider.protocol == "anthropic":
            h["anthropic-version"] = ANTHROPIC_VERSION
            if self.api_key:
                h["x-api-key"] = self.api_key
        elif self.api_key:
            h["authorization"] = f"Bearer {self.api_key}"
        return h


def _message(resp: httpx.Response) -> str:
    """The provider's own error text, whatever shape it comes in."""
    try:
        body = resp.json()
    except ValueError:
        return resp.text.strip()[:300] or resp.reason_phrase
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("msg") or err)[:300]
        if err:
            return str(err)[:300]
        return str(body.get("message") or body)[:300]
    return str(body)[:300]


def _request(ep: Endpoint, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    label = ep.provider.label
    try:
        resp = httpx.request(method, ep.url(path), headers=ep.headers(), json=body, timeout=timeout)
    except httpx.ConnectError as exc:
        hint = " Is Ollama running? Start it with `ollama serve`." if ep.provider.key == "ollama" else " Check the base URL and your network."
        raise LLMError(f"Couldn't reach {label} at {ep.url('')}.{hint}", retryable=True) from exc
    except httpx.TimeoutException as exc:
        raise LLMError(f"{label} didn't answer within {timeout:g} s", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Calling {label} failed: {exc}", retryable=True) from exc
    if resp.status_code in (401, 403):
        raise LLMError(f"{label} rejected the API key ({_message(resp)})", resp.status_code)
    if resp.status_code == 404:
        raise LLMError(f"{label} says not found ({_message(resp)}): check the model name and the base URL", 404)
    if resp.status_code == 429:
        raise LLMError(f"{label} rate-limited the request or the account is out of credit ({_message(resp)})", 429, retryable=True)
    if resp.status_code >= 400:
        raise LLMError(f"{label} returned {resp.status_code}: {_message(resp)}", resp.status_code, retryable=resp.status_code in RETRY_STATUS)
    try:
        data = resp.json()
    except ValueError as exc:
        raise LLMError(f"{label} returned something that isn't JSON: {resp.text[:200]}") from exc
    return data if isinstance(data, dict) else {"data": data}


def check_key(ep: Endpoint, timeout: float = 20.0) -> None:
    """Raise LLMError unless the provider accepts the connection's key (or, without a key, answers at all)."""
    _request(ep, "GET", ep.provider.test_path, timeout=timeout)


def list_models(ep: Endpoint, timeout: float = 20.0) -> list[str]:
    """The model ids the connection can use, sorted."""
    ids: list[str] = []
    after: str | None = None
    for _ in range(20):  # Anthropic pages its list; the others return it whole
        query = "models?limit=1000" + (f"&after_id={after}" if after else "") if ep.provider.protocol == "anthropic" else "models"
        data = _request(ep, "GET", query, timeout=timeout)
        items = data.get("data", data.get("models", []))
        ids += [str(m.get("id") or m.get("name")) for m in items if isinstance(m, dict) and (m.get("id") or m.get("name"))]
        if not data.get("has_more") or not data.get("last_id"):
            break
        after = str(data["last_id"])
    return sorted(set(ids))


def openrouter_prices(ep: Endpoint, model: str, timeout: float = 20.0) -> tuple[float, float] | None:
    """OpenRouter publishes each model's price in its model list (USD per token): per million tokens, or None."""
    try:
        data = _request(ep, "GET", "models", timeout=timeout)
    except LLMError:
        return None
    for item in data.get("data", []):
        if isinstance(item, dict) and item.get("id") == model:
            pricing = item.get("pricing") or {}
            try:
                return float(pricing.get("prompt", 0)) * 1e6, float(pricing.get("completion", 0)) * 1e6
            except (TypeError, ValueError):
                return None
    return None


def complete(ep: Endpoint, model: str, messages: list[dict[str, str]], system: str = "", temperature: float | None = None,
             max_tokens: int = 1024, timeout: float = 120.0, retries: int = 2) -> Completion:
    """One chat completion. ``messages`` are ``{"role": "user" | "assistant", "content": "..."}``."""
    if not model.strip():
        raise LLMError(f"No model chosen: set a default model in the {ep.provider.label} connection, or pick one")
    attempt = 0
    while True:
        try:
            return _anthropic(ep, model, messages, system, temperature, max_tokens, timeout) if ep.provider.protocol == "anthropic" \
                else _openai(ep, model, messages, system, temperature, max_tokens, timeout)
        except LLMError as exc:
            if not exc.retryable or attempt >= retries:
                raise
            time.sleep(min(30.0, 2.0 * 2 ** attempt))
            attempt += 1


def _anthropic(ep: Endpoint, model: str, messages: list[dict[str, str]], system: str, temperature: float | None,
               max_tokens: int, timeout: float) -> Completion:
    body: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system:
        body["system"] = system
    if temperature is not None:
        body["temperature"] = temperature
    data = _request(ep, "POST", "messages", body, timeout)
    text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
    usage = data.get("usage") or {}
    return Completion(text, str(data.get("model", model)), usage.get("input_tokens"), usage.get("output_tokens"),
                      data.get("stop_reason"), data)


def _openai(ep: Endpoint, model: str, messages: list[dict[str, str]], system: str, temperature: float | None,
            max_tokens: int, timeout: float) -> Completion:
    body: dict[str, Any] = {"model": model, "messages": ([{"role": "system", "content": system}] if system else []) + messages,
                            ep.provider.max_tokens_param: max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    data = _request(ep, "POST", "chat/completions", body, timeout)
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"{ep.provider.label} returned no answer: {str(data)[:200]}")
    content = (choices[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):  # some providers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    usage = data.get("usage") or {}
    return Completion(str(content), str(data.get("model", model)), usage.get("prompt_tokens"), usage.get("completion_tokens"),
                      choices[0].get("finish_reason"), data)
