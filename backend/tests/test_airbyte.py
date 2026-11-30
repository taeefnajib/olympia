"""Airbyte connections and the Airbyte Source node, in Airbyte's own environment. Jobs are real subprocesses with
Olympia's Python and a stand-in `airbyte` package (tests/stubs/airbyte); nothing is downloaded."""
import sys
from pathlib import Path

import pytest
import structlog
from fastapi.testclient import TestClient

from olympia.connectors import secrets
from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.isolated import env as isolated
from olympia.main import app
from olympia.nodes.airbyte import AirbyteSourceHandler
from olympia.schemas.pipeline import PipelineSpec

STUBS = str(Path(__file__).parent / "stubs")
client = TestClient(app)


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(isolated, "EXTRA_PYTHONPATH", [STUBS])
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    yield
    secrets.set_store(old)


def _connect(name: str = "stub", python: str = sys.executable, **config: object) -> None:
    body = {"source": "source-stub", "config": '{"count": 5}', "secrets": '{"token": "good"}', "python": python, **config}
    res = client.put("/api/connections", json={"name": name, "type": "airbyte", "config": body})
    assert res.status_code == 200, res.text


def _read(config: dict, cancelled: bool = False):
    ctx = ExecutionContext(node_id="a", node_type="airbyte_source", config=config, inputs=[], run_id="r", cache_dir=Path("."),
                           logger=structlog.get_logger(), _cancelled=lambda: cancelled)
    return AirbyteSourceHandler()(ctx)


def test_the_node_reads_a_stream_without_airbytes_bookkeeping_columns():
    _connect()
    res = _read({"connection": "stub", "stream": "users"})
    df = res.outputs[0]
    assert list(df.columns) == ["id", "name"] and len(df) == 5  # count came from the settings
    assert _read({"connection": "stub", "stream": "users", "max_records": 2}).outputs[0]["name"].tolist() == ["user0", "user1"]


def test_credentials_are_secret_and_merged_in():
    _connect()
    saved = client.get("/api/connections/stub").json()
    assert saved["secrets"]["secrets"]["set"] and "good" not in str(saved)
    res = client.post("/api/connections/test", json={"type": "airbyte", "name": "stub", "config": {
        "source": "source-stub", "config": "{}", "secrets": "", "python": sys.executable}}).json()
    assert res["ok"] and res["message"] == "Connected to source-stub: 2 streams" and res["details"]["checked"]
    bad = client.post("/api/connections/test", json={"type": "airbyte", "config": {
        "source": "source-stub", "secrets": '{"token": "bad"}', "python": sys.executable}}).json()
    assert not bad["ok"] and "401 Unauthorized" in bad["message"]
    streams = client.get("/api/connections/stub/resources").json()["resources"]
    assert [s["name"] for s in streams] == ["users", "orders"]


def test_before_airbyte_is_set_up_test_connection_says_so(tmp_path, monkeypatch):
    from olympia.config import settings
    monkeypatch.setattr(settings, "data_dir", tmp_path)  # no environment created yet
    res = client.post("/api/connections/test", json={"type": "airbyte", "config": {"source": "source-github", "config": '{"a": 1}'}}).json()
    assert res["ok"] and not res["details"]["checked"] and "isn't set up on this machine yet" in res["message"]
    assert client.post("/api/connections/test", json={"type": "airbyte", "config": {"source": "github"}}).json()["message"].startswith(
        "The source is an Airbyte connector name")
    assert "must be a JSON object" in client.post("/api/connections/test", json={"type": "airbyte", "config": {
        "source": "source-github", "config": "[1]"}}).json()["message"]


def test_errors_and_stop():
    _connect()
    with pytest.raises(isolated.JobError, match="no stream 'invoices'; its streams: users, orders"):
        _read({"connection": "stub", "stream": "invoices"})
    with pytest.raises(ValueError, match="Name the stream"):
        _read({"connection": "stub"})
    with pytest.raises(RuntimeError, match="cancelled"):
        _read({"connection": "stub", "stream": "users"}, cancelled=True)


def test_export_reads_credentials_from_the_environment(monkeypatch):
    _connect()
    spec = PipelineSpec.model_validate({"nodes": [{"id": "a", "type": "airbyte_source", "position": {"x": 0, "y": 0},
                                                   "config": {"connection": "stub", "stream": "users", "max_records": 3}}], "edges": []})
    code = pipeline_to_python(spec)
    assert "def _olympia_airbyte_read(" in code and "from olympia" not in code and "good" not in code
    assert "os.environ.get('OLYMPIA_STUB_SECRETS', '{}')" in code
    monkeypatch.setenv("OLYMPIA_STUB_SECRETS", '{"token": "good"}')
    monkeypatch.syspath_prepend(STUBS)  # the script runs where PyAirbyte is installed: here, the stand-in
    ns: dict = {"__name__": "__main__"}
    exec(compile(code, "pipeline.py", "exec"), ns)  # noqa: S102 - the export under test
    assert ns["df_a"].to_dict("list") == _read({"connection": "stub", "stream": "users", "max_records": 3}).outputs[0].to_dict("list")
