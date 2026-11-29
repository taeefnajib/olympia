"""AI model connections (``llm_<provider>``), one connector per provider in ``olympia/llm/providers.py``.

Each asks only for what its provider needs (an API key, except Ollama), tests the key, and lists the models it
can use. The LLM nodes and Oly use a connection by name through ``olympia.llm.connect``.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, SecretStr, create_model

from olympia.llm import PROVIDERS, LLMError, Provider, complete, endpoint, list_models
from olympia.llm.client import check_key
from olympia.sdk.connector import ConnectorBase, Resource, TestResult, connector
from olympia.sdk.node import ui

LLM_TYPES = ",".join(f"llm_{key}" for key in PROVIDERS)
"""Connector types a node's connection widget accepts for "any AI model"."""


def config_model(p: Provider) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    if p.needs_key:
        fields["api_key"] = (SecretStr, SecretStr(""))
    fields["base_url"] = (str, p.base_url)
    fields["model"] = (str, "")
    fields["input_price"] = (float, 0.0)   # USD per million tokens, for cost estimates; 0 = unknown
    fields["output_price"] = (float, 0.0)
    return create_model(f"{p.key.capitalize()}LlmConfig", **fields)


def make_connector(p: Provider) -> type[ConnectorBase]:
    class LlmConnector(ConnectorBase):
        Config = config_model(p)

        def test(self, cfg: Any) -> TestResult:
            try:
                ep = endpoint(p.key, cfg)
                if p.test_path != "models":  # OpenRouter: the model list is public, so check the key itself
                    check_key(ep)
                models = list_models(ep)
            except LLMError as exc:
                if exc.status in (404, 405) and str(cfg.model).strip():  # no model list: try the model itself
                    return self._ping(cfg)
                return TestResult(False, str(exc))
            chosen = str(cfg.model).strip()
            message = f"Connected to {p.label}: {len(models)} model{'s' if len(models) != 1 else ''} available"
            if chosen and models and chosen not in models:
                message += f", but {chosen!r} isn't one of them"
            elif not chosen and models:
                message += ". Pick a default model"
            return TestResult(True, message, {"models": models[:500]})

        def _ping(self, cfg: Any) -> TestResult:
            try:
                reply = complete(endpoint(p.key, cfg), str(cfg.model).strip(), [{"role": "user", "content": "Say OK."}],
                                 max_tokens=5, retries=0)
            except LLMError as exc:
                return TestResult(False, str(exc))
            return TestResult(True, f"Connected to {p.label}: {reply.model} answered", {"models": [str(cfg.model).strip()]})

        def list(self, cfg: Any, path: str | None = None) -> list[Resource]:
            try:
                return [Resource(path=m, name=m, kind="model") for m in list_models(endpoint(p.key, cfg))]
            except LLMError as exc:
                if exc.status in (404, 405) and str(cfg.model).strip():
                    return [Resource(path=str(cfg.model).strip(), name=str(cfg.model).strip(), kind="model")]
                raise

    LlmConnector.__name__ = f"{p.key.capitalize()}LlmConnector"
    fields = {"api_key": ui("API key", help=f"Create one at {p.key_url}. Stored in your OS keychain (or env://VAR)")} if p.needs_key else {}
    fields["model"] = ui("Default model", help=(p.model_hint + ". " if p.model_hint else "")
                         + "Used when a node or Oly doesn't pick one; Test connection lists the models you can use")
    fields["base_url"] = ui("API base URL", help=p.base_url_help or "Change it only for a proxy or a compatible gateway")
    price_help = ("OpenRouter's own prices are used when empty. " if p.key == "openrouter" else "") +         "Your price per million tokens (USD), for the cost estimates the LLM nodes log; 0 = unknown"
    fields["input_price"] = ui("Input price / 1M tokens", min=0, step=0.01, help=price_help)
    fields["output_price"] = ui("Output price / 1M tokens", min=0, step=0.01)
    return connector(f"llm_{p.key}", label=p.label, category="model_provider",
                     description=f"{p.description} Data goes to {p.label} only when a node or Oly uses this connection."
                     if p.needs_key else p.description,
                     library="httpx", license="BSD-3-Clause (httpx)", fields=fields)(LlmConnector)


CONNECTORS = {key: make_connector(p) for key, p in PROVIDERS.items()}
