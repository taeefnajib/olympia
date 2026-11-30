"""Where lineage goes: an ``openlineage`` connection to Marquez, OpenMetadata, any OpenLineage HTTP collector, or a
local JSON Lines file. Events are POSTed as plain JSON over httpx (no client library)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, SecretStr

from olympia.config import settings
from olympia.sdk.connector import ConnectorBase, TestResult, connector
from olympia.sdk.node import ui

ENDPOINTS = {"marquez": "/api/v1/lineage", "openmetadata": "/api/v1/openlineage/lineage", "http": "/api/v1/lineage"}
HEALTH = {"marquez": "/api/v1/namespaces", "openmetadata": "/api/v1/system/version"}


class LineageConfig(BaseModel):
    target: Literal["marquez", "openmetadata", "http", "file"] = "marquez"
    url: str = "http://localhost:5000"
    endpoint: str = ""
    api_key: SecretStr = SecretStr("")
    namespace: str = "olympia"
    file_path: str = ""


class LineageError(RuntimeError):
    """Sending lineage failed; the message says where and why."""


def default_file() -> Path:
    return Path(settings.data_dir) / "lineage" / "events.jsonl"


def events_file(cfg: LineageConfig) -> Path:
    return Path(os.path.expanduser(cfg.file_path)) if cfg.file_path.strip() else default_file()


def _headers(cfg: LineageConfig) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if cfg.api_key.get_secret_value():
        headers["authorization"] = f"Bearer {cfg.api_key.get_secret_value()}"
    return headers


def send(cfg: LineageConfig, event: dict[str, Any], timeout: float = 10.0) -> None:
    """Deliver one event to the connection's target."""
    if cfg.target == "file":
        path = events_file(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return
    url = cfg.url.rstrip("/") + (cfg.endpoint.strip() or ENDPOINTS[cfg.target])
    try:
        resp = httpx.post(url, json=event, headers=_headers(cfg), timeout=timeout)
    except httpx.HTTPError as exc:
        raise LineageError(f"Couldn't reach the lineage server at {url}: {exc}") from exc
    if resp.status_code >= 300:
        raise LineageError(f"The lineage server at {url} answered {resp.status_code}: {resp.text[:300]}")


@connector(
    "openlineage", label="OpenLineage (lineage)", category="tracking",
    description="Send each run's lineage as OpenLineage events to Marquez, OpenMetadata, any OpenLineage collector, or a local file.",
    library="httpx", license="BSD-3-Clause (httpx); OpenLineage is an open standard (Apache-2.0)",
    fields={
        "target": ui("Send to", help="marquez and openmetadata fill in the endpoint; http is any OpenLineage collector; "
                                     "file appends JSON Lines on this machine"),
        "url": ui("Server URL", help="e.g. http://localhost:5000 (Marquez API) or http://localhost:8585 (OpenMetadata)"),
        "endpoint": ui("Endpoint path", help="Empty = the target's: /api/v1/lineage (Marquez, http), "
                                             "/api/v1/openlineage/lineage (OpenMetadata)"),
        "api_key": ui("API key / token", help="Sent as a Bearer token (OpenMetadata: a bot's JWT). Stored in your OS keychain (or env://VAR)"),
        "namespace": ui("Namespace", help="The OpenLineage namespace Olympia's jobs and in-pipeline datasets go in"),
        "file_path": ui("File", help="For file: where to append events. Empty = ~/.olympia/lineage/events.jsonl"),
    },
)
class OpenLineageConnector(ConnectorBase):
    Config = LineageConfig

    def test(self, cfg: LineageConfig) -> TestResult:
        if cfg.target == "file":
            path = events_file(cfg)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8"):
                    pass
            except OSError as exc:
                return TestResult(False, f"Can't write {path}: {exc}")
            return TestResult(True, f"Events will be appended to {path}")
        base = cfg.url.rstrip("/")
        probe = base + HEALTH.get(cfg.target, "")
        try:
            resp = httpx.get(probe, headers=_headers(cfg), timeout=10.0)
        except httpx.HTTPError as exc:
            return TestResult(False, f"Couldn't reach {probe}: {exc}")
        if resp.status_code in (401, 403):
            return TestResult(False, f"{probe} refused the token ({resp.status_code})")
        if cfg.target in HEALTH and resp.status_code >= 300:
            return TestResult(False, f"{probe} answered {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 500:
            return TestResult(False, f"{probe} answered {resp.status_code}")
        endpoint = cfg.endpoint.strip() or ENDPOINTS[cfg.target]
        return TestResult(True, f"Reached {cfg.target} at {base}; events go to {endpoint} in namespace {cfg.namespace or 'olympia'}")
