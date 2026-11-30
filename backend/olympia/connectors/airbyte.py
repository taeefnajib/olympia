"""Airbyte sources (hundreds of APIs, databases and SaaS apps) through PyAirbyte, in Airbyte's own environment.

PyAirbyte pins pandas < 3 and older DuckDB and pyarrow, so it never runs in Olympia's environment (see
``olympia.isolated``). A connection holds the source's name, its settings (JSON) and its credentials (a secret JSON,
merged in at run time), so tokens stay in the OS keychain and out of nodes and exports.
"""
from __future__ import annotations

import inspect
import json
from typing import Any

from pydantic import BaseModel, SecretStr

from olympia.sdk.connector import ConnectorBase, Resource, TestResult, connector
from olympia.sdk.node import ui


class AirbyteConfig(BaseModel):
    source: str = "source-faker"
    config: str = "{}"
    secrets: SecretStr = SecretStr("")
    version: str = ""
    python: str = ""
    airbyte_package: str = "airbyte"


def _object(text: str, what: str) -> dict[str, Any]:
    try:
        value = json.loads(text.strip() or "{}")
    except ValueError as exc:
        raise ValueError(f"{what} must be a JSON object: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a JSON object, like {{\"key\": \"value\"}}")  # noqa: TRY004  (a user's input: ValueError by convention)
    return value


def source_config(cfg: AirbyteConfig) -> dict[str, Any]:
    """The source's settings with the credentials merged in (credentials win)."""
    if not cfg.source.strip().startswith(("source-", "destination-")):
        raise ValueError("The source is an Airbyte connector name, like source-github or source-faker")
    return {**_object(cfg.config, "Settings"), **_object(cfg.secrets.get_secret_value(), "Credentials")}


def run_action(cfg: AirbyteConfig, action: str, log: Any = None, cancelled: Any = None, **extra: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the Airbyte job (``nodes/airbyte_core.py``) for a connection."""
    from olympia.isolated.env import job_script, resolve_python, run_job
    from olympia.nodes.airbyte_core import _olympia_airbyte_job, _olympia_airbyte_read
    say = log or (lambda msg: None)
    stop = cancelled or (lambda: False)
    python = resolve_python("airbyte", cfg.python, [cfg.airbyte_package.strip() or "airbyte"], say, stop)
    script = job_script(inspect.getsource(_olympia_airbyte_read), inspect.getsource(_olympia_airbyte_job), entry="_olympia_airbyte_job")
    args = {"action": action, "source": cfg.source.strip(), "config": source_config(cfg), "version": cfg.version.strip(), **extra}
    return run_job(python, script, args, {}, say, stop)


def ready(cfg: AirbyteConfig) -> bool:
    from olympia.isolated.env import env_ready
    return env_ready("airbyte", cfg.python, [cfg.airbyte_package.strip() or "airbyte"])


NOT_SET_UP = ("The settings are valid, but Airbyte isn't set up on this machine yet, so the connection isn't checked. "
              "Olympia creates its Airbyte environment on the first run of an Airbyte Source node (this needs the internet "
              "once); test again after that. Or give the Python of an environment with PyAirbyte installed")


@connector(
    "airbyte", label="Airbyte source", category="api",
    description="Any of Airbyte's sources (APIs, SaaS apps, databases) through PyAirbyte, in its own Python environment.",
    library="PyAirbyte", license="MIT (PyAirbyte); each Airbyte connector has its own license (most are MIT or ELv2)",
    fields={
        "source": ui("Source", help="The Airbyte connector, e.g. source-github, source-hubspot, source-faker. "
                                    "Catalogue: https://docs.airbyte.com/integrations/"),
        "config": ui("Settings (JSON)", widget="textarea", mono=True,
                     help="The source's settings except credentials, e.g. {\"repositories\": [\"org/repo\"], \"start_date\": \"2026-01-01T00:00:00Z\"}"),
        "secrets": ui("Credentials (JSON)", help="The source's secret settings as a JSON object, e.g. {\"credentials\": "
                                                 "{\"personal_access_token\": \"...\"}}. Merged into the settings when it runs. "
                                                 "Stored in your OS keychain (or env://VAR)"),
        "version": ui("Connector version", help="Empty = the latest"),
        "python": ui("Python with PyAirbyte", help="An environment with PyAirbyte installed (python executable or virtualenv folder). "
                                                   "Empty = one Olympia creates on first use (needs the internet once)"),
        "airbyte_package": ui("PyAirbyte package", help="What Olympia's own environment installs, e.g. airbyte==0.30.0"),
    },
)
class AirbyteConnector(ConnectorBase):
    Config = AirbyteConfig

    def test(self, cfg: AirbyteConfig) -> TestResult:
        try:
            source_config(cfg)
        except ValueError as exc:
            return TestResult(False, str(exc))
        if not ready(cfg):
            return TestResult(True, NOT_SET_UP, {"checked": False})
        try:
            _, result = run_action(cfg, "check")
        except Exception as exc:  # noqa: BLE001  (the connector's own error is the message to show)
            return TestResult(False, str(exc)[:500])
        streams = result.get("streams", [])
        return TestResult(True, f"Connected to {cfg.source.strip()}: {len(streams)} streams", {"checked": True, "streams": streams[:200]})

    def list(self, cfg: AirbyteConfig, path: str | None = None) -> list[Resource]:
        if not ready(cfg):
            return []  # the node's stream field falls back to a text box
        _, result = run_action(cfg, "streams")
        return [Resource(s, s, "stream") for s in result.get("streams", [])]
