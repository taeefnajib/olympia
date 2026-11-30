"""Export template: Airbyte Source. ``_olympia_airbyte_read`` is copied into the script; run it where PyAirbyte is
installed. Credentials come from OLYMPIA_<CONNECTION>_SECRETS (the connection's credentials JSON), never from Olympia."""
from __future__ import annotations

import json
from typing import Any

from olympia.nodes.export.common import Template, lines

V = dict[str, Any]


def airbyte_source(v: V) -> str:
    source, config, version = "source-faker", "{}", ""
    if v["connection"]:
        from olympia.connectors.store import ConnectionError_, get_connection
        try:
            saved = get_connection(v["connection"])["config"]
        except ConnectionError_:  # a deleted connection exports with the defaults and the variable to set
            saved = {}
        source, config, version = str(saved.get("source", source)), str(saved.get("config") or "{}"), str(saved.get("version") or "")
    env = "OLYMPIA_" + "".join(c if c.isalnum() else "_" for c in (v["connection"] or "airbyte")).upper() + "_SECRETS"
    settings = json.dumps(json.loads(config or "{}")) if config.strip() else "{}"
    return lines(
        "import json", "import os",
        f"# Airbyte: run this script where PyAirbyte is installed (pip install airbyte). Set {env} to the connection's credentials JSON.",
        f"_airbyte_config_{v['var']} = {{**json.loads({settings!r}), **json.loads(os.environ.get({env!r}, '{{}}'))}}",
        f"{v['out_dataset']} = _olympia_airbyte_read({source!r}, _airbyte_config_{v['var']}, {v['stream']!r}, "
        f"version={version!r}, max_records={int(v['max_records'])})")


EXPORT: dict[str, Template] = {"airbyte_source": airbyte_source}
