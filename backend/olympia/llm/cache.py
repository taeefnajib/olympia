"""Saved model answers, so a re-run asks the model only about rows (or batches) it hasn't answered before.

A small SQLite file, ``<data_dir>/llm_answers.sqlite``, keyed by a hash of everything that shapes an answer: the
provider, base URL, model, temperature, max tokens, seed, instructions and the exact prompt. It holds prompts,
which contain your data, on your own disk only; Settings shows its size and clears it.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from olympia.config import settings

Call = Callable[..., tuple[str, int, int]]
_lock = threading.Lock()


def path() -> Path:
    return Path(settings.data_dir) / "llm_answers.sqlite"


def _connect() -> sqlite3.Connection:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(p, timeout=30, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")    # readers don't block the writer; a lost last answer just gets asked again
    db.execute("PRAGMA synchronous=NORMAL")  # no disk flush per answer
    db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, text TEXT NOT NULL, created REAL DEFAULT (julianday('now')))")
    return db


def cached(call: Call, scope: dict[str, Any], stats: dict[str, int]) -> Call:
    """``call`` that answers from the cache when the same question was asked before (``stats["cached"]`` counts
    those; they cost no tokens). ``scope`` is everything besides the prompt that shapes an answer."""
    base = json.dumps(scope, sort_keys=True, default=str)
    stats.setdefault("cached", 0)

    def ask(system: str, user: str, seed: int | None = None) -> tuple[str, int, int]:
        key = hashlib.sha256(json.dumps([base, system, user, seed]).encode()).hexdigest()
        with _lock, closing(_connect()) as db:  # short-lived: the file is never held open between calls
            row = db.execute("SELECT text FROM answers WHERE key = ?", (key,)).fetchone()
            if row is not None:
                stats["cached"] += 1
                return str(row[0]), 0, 0
        text, tokens_in, tokens_out = call(system, user, seed=seed)  # outside the lock: requests run in parallel
        with _lock, closing(_connect()) as db:
            db.execute("INSERT OR REPLACE INTO answers (key, text) VALUES (?, ?)", (key, text))
            db.commit()
        return text, tokens_in, tokens_out

    return ask


def info() -> dict[str, Any]:
    p = path()
    if not p.exists():
        return {"entries": 0, "size_kb": 0.0}
    with _lock, closing(_connect()) as db:
        entries = int(db.execute("SELECT COUNT(*) FROM answers").fetchone()[0])
    return {"entries": entries, "size_kb": round(p.stat().st_size / 1024, 1)}


def clear() -> dict[str, Any]:
    with _lock, closing(_connect()) as db:
        db.execute("DELETE FROM answers")
        db.commit()
        db.execute("VACUUM")
    return info()
