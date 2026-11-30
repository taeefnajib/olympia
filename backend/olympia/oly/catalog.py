"""What Oly knows about Olympia: a compact catalogue of the available nodes, and the saved connections' names.

The catalogue comes from the node registry (the same specs the library is built from), so Oly can only use node
types that exist, with their real ports and settings. Connections are listed by name and type, never secrets.
"""
from __future__ import annotations

import json
from typing import Any

from olympia.core.registry import CATEGORIES, NODE_META
from olympia.sdk.node import node_spec


def _setting(field: dict[str, Any]) -> str:
    default = json.dumps(field.get("default"), default=str)
    if field.get("type") == "select" and field.get("options"):
        return f"{field['id']} in {'|'.join(str(o) for o in field['options'])} = {default}"
    kind = {"number": "number", "toggle": "bool", "connection": "connection name", "resource": "name"}.get(str(field.get("type")), "text")
    return f"{field['id']} ({kind}) = {default}"


def node_catalogue() -> str:
    """One block per available node type, grouped by category, as the system prompt shows them."""
    lines: list[str] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    for meta in NODE_META.values():
        if not meta.available or meta.type == "subflow":
            continue
        by_category.setdefault(meta.category, []).append(node_spec(meta))
    for category, specs in by_category.items():
        lines.append(f"## {CATEGORIES.get(category, {}).get('label', category)}")
        for spec in specs:
            ins = ", ".join(f"{p['name']}:{p['type']}" + ("?" if p.get("optional") else "") for p in spec["inputs"]) or "none"
            outs = ", ".join(f"{p['name']}:{p['type']}" for p in spec["outputs"]) or "none"
            settings = "; ".join(_setting(f) for f in spec["config"]) or "none"
            lines.append(f"- {spec['type']}: {spec['label']}. {spec['description']}\n  in: {ins} | out: {outs}\n  settings: {settings}")
    return "\n".join(lines)


def connections_summary() -> str:
    """The user's saved connections as "name (type)", for nodes that take a connection."""
    from olympia.connectors.store import list_connections
    items = [f"{c['name']} ({c['type']})" for c in list_connections()]
    return ", ".join(items) if items else "none"
