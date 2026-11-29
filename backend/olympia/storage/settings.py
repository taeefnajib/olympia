"""User settings in ``<data_dir>/settings.json``. Today: the default AI model (the connection and model Oly uses)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from olympia.config import settings

_lock = threading.Lock()


def _path() -> Path:
    return Path(settings.data_dir) / "settings.json"


def _read() -> dict[str, Any]:
    p = _path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}  # a damaged file is treated as no settings, never as a crash
    return data if isinstance(data, dict) else {}


def _write(data: dict[str, Any]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def get_ai() -> dict[str, str]:
    with _lock:
        ai = _read().get("ai", {})
    return {"connection": str(ai.get("connection", "")), "model": str(ai.get("model", ""))}


def set_ai(connection: str, model: str) -> dict[str, str]:
    with _lock:
        data = _read()
        data["ai"] = {"connection": connection, "model": model}
        _write(data)
    return get_ai()
