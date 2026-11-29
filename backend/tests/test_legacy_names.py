"""Olympia was called Athena: what was saved under the old name keeps working."""
import json
import pickle
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient

from olympia import config
from olympia.config import settings
from olympia.core.handler import HandlerResult


def test_athena_imports_are_the_olympia_modules():
    import athena.core.handler
    import athena.nodes.stats

    import olympia.nodes.stats
    assert athena.core.handler.HandlerResult is HandlerResult
    assert athena.nodes.stats is olympia.nodes.stats


def test_pickles_made_before_the_rename_load():
    old = pickle.dumps(HandlerResult(outputs=[1, 2]), protocol=0).replace(  # protocol 0: names as text lines, safe to swap
       b"olympia.core.handler", b"athena.core.handler")
    assert b"athena.core.handler" in old
    loaded = pickle.loads(old)
    assert type(loaded) is HandlerResult and loaded.outputs == [1, 2]


def test_old_environment_variables(monkeypatch):
    monkeypatch.setenv("ATHENA_NODE_TIMEOUT_S", "42")
    monkeypatch.setenv("ATHENA_SCHEDULER", "false")
    monkeypatch.setenv("OLYMPIA_SCHEDULER", "true")  # the new name wins
    monkeypatch.delenv("OLYMPIA_NODE_TIMEOUT_S", raising=False)
    config.adopt_legacy_env()
    s = config.Settings()
    assert s.node_timeout_s == 42 and s.scheduler is True


def test_an_existing_athena_folder_keeps_being_used(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(config, "LEGACY_DATA_DIR", tmp_path / ".athena")
    assert config.default_data_dir() == tmp_path / ".olympia"  # nothing yet: the new folder
    (tmp_path / ".athena").mkdir()
    assert config.default_data_dir() == tmp_path / ".athena"  # only the old one: keep using it
    (tmp_path / ".olympia").mkdir()
    assert config.default_data_dir() == tmp_path / ".olympia"  # both: the new one


def test_secrets_saved_under_athena_are_read(monkeypatch):
    saved = {("athena", "conn/pw"): "s3cret"}
    fake = types.SimpleNamespace(get_password=lambda service, key: saved.get((service, key)))
    monkeypatch.setitem(sys.modules, "keyring", fake)  # never the real keychain
    from olympia.connectors.secrets import KeyringStore
    assert KeyringStore().get("conn/pw") == "s3cret"
    saved[("olympia", "conn/pw")] = "newer"
    assert KeyringStore().get("conn/pw") == "newer"


def test_athena_pipeline_files_are_listed(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    lib = tmp_path / "pipelines"
    lib.mkdir()
    spec = {"version": 2, "nodes": [], "edges": [], "name": "x"}
    (lib / "old.athena").write_text(json.dumps(spec), encoding="utf-8")
    (lib / "new.olympia").write_text(json.dumps(spec), encoding="utf-8")
    from olympia.main import app
    names = sorted(f["name"] for f in TestClient(app).get("/api/pipelines/library").json()["files"])
    assert names == ["new", "old"]
