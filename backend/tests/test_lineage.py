"""Lineage: OpenLineage events from real runs (the engine with metadata.lineage on), to a local file or a mock
collector standing in for Marquez / OpenMetadata. No real lineage server is contacted."""
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from olympia.connectors import secrets
from olympia.main import app
from olympia.runtime.engine import run_spec
from olympia.schemas.pipeline import PipelineSpec

BACKEND = Path(__file__).parents[1]
TOKEN = "om-bot-token"
client = TestClient(app)


class Collector(BaseHTTPRequestHandler):
    events: ClassVar[list[dict]] = []
    down: ClassVar[bool] = False

    def log_message(self, *args: object) -> None:
        pass

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        return not self.path.startswith("/om/") or self.headers.get("authorization") == f"Bearer {TOKEN}"

    def do_GET(self) -> None:
        if not self._authorized():
            return self._reply(401, {"message": "Not authorized"})
        if self.path.endswith(("/api/v1/namespaces", "/api/v1/system/version")):
            return self._reply(200, {"ok": True})
        return self._reply(404, {"message": "no"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if Collector.down:
            return self._reply(503, {"message": "maintenance"})
        if not self._authorized():
            return self._reply(401, {"message": "Not authorized"})
        Collector.events.append({"path": self.path, "event": body})
        return self._reply(201, {})


@pytest.fixture(scope="module")
def collector():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def memory_secrets():
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    Collector.events.clear()
    Collector.down = False
    yield
    secrets.set_store(old)


def _spec(tmp_path: Path, lineage: dict, extra_nodes: list | None = None, extra_edges: list | None = None) -> PipelineSpec:
    n = lambda nid, t, **c: {"id": nid, "type": t, "position": {"x": 0, "y": 0}, "config": c}
    e = lambda i, s, t, sp=0, tp=0: {"id": i, "source": s, "target": t, "source_port": sp, "target_port": tp}
    nodes = [n("csv", "csv_loader", path=str(BACKEND / "data.csv")), n("imp", "imputer", strategy="median"),
             n("out", "csv_export", path=str(tmp_path / "clean.csv"))]
    edges = [e("a", "csv", "imp"), e("b", "imp", "out")]
    return PipelineSpec.model_validate({"name": "churn", "description": "Clean the churn data", "metadata": {"lineage": lineage},
                                        "nodes": nodes + (extra_nodes or []), "edges": edges + (extra_edges or [])})


def _run(spec: PipelineSpec, tmp_path: Path, cancel_after: str | None = None) -> tuple[str, list[dict], str]:
    events: list[dict] = []
    stop = {"now": False}

    def emit(ev: dict) -> None:
        events.append(ev)
        if cancel_after and ev.get("type") == "node_finish" and ev.get("node_id") == cancel_after:
            stop["now"] = True
    run_id = str(uuid.uuid4())
    status = run_spec(spec, run_id, emit, lambda: stop["now"], tmp_path / "cache" / run_id)
    return status, events, run_id


def test_a_run_writes_openlineage_events_to_the_local_file(tmp_path):
    status, _, run_id = _run(_spec(tmp_path, {"enabled": True}), tmp_path)
    assert status == "completed"
    from olympia.lineage.connector import default_file
    lines = [json.loads(line) for line in default_file().read_text(encoding="utf-8").splitlines()]
    assert [(e["eventType"], e["job"]["name"]) for e in lines] == [
        ("START", "churn"), ("COMPLETE", "churn.csv"), ("COMPLETE", "churn.imp"), ("COMPLETE", "churn.out"), ("COMPLETE", "churn")]
    start, csv, imp, out, end = lines
    assert start["run"]["runId"] == run_id == end["run"]["runId"] and start["schemaURL"].endswith("RunEvent")
    assert start["job"]["facets"]["jobType"]["jobType"] == "DAG" and start["job"]["facets"]["documentation"]["description"].startswith("churn: Clean")
    assert csv["run"]["facets"]["parent"]["run"]["runId"] == run_id and uuid.UUID(csv["run"]["runId"])
    assert csv["inputs"] == [{"namespace": "file", "name": str(BACKEND / "data.csv").replace("\\", "/"), "facets": {}}]
    produced = csv["outputs"][0]
    assert produced["namespace"] == "olympia://churn" and produced["name"] == "csv.dataset"
    assert [f["name"] for f in produced["facets"]["schema"]["fields"]][:2] == ["feature_1", "feature_2"]
    assert produced["outputFacets"]["outputStatistics"]["rowCount"] == 300
    assert imp["inputs"] == [{"namespace": "olympia://churn", "name": "csv.dataset", "facets": {}}]  # nodes are linked
    assert "SimpleImputer" in imp["job"]["facets"]["sourceCode"]["sourceCode"] and imp["job"]["facets"]["jobType"]["jobType"] == "TASK"
    assert out["outputs"] == [{"namespace": "file", "name": str(tmp_path / "clean.csv").replace("\\", "/"), "facets": {}}]


def test_events_go_to_marquez_and_openmetadata_with_the_token(tmp_path, collector):
    client.put("/api/connections", json={"name": "marquez", "type": "openlineage", "config": {"target": "marquez", "url": collector, "namespace": "ml"}}).raise_for_status()
    status, events, _ = _run(_spec(tmp_path, {"enabled": True, "connection": "marquez"}), tmp_path)
    assert status == "completed" and len(Collector.events) == 5
    assert {c["path"] for c in Collector.events} == {"/api/v1/lineage"} and Collector.events[0]["event"]["job"]["namespace"] == "ml"
    assert any("Lineage: sending OpenLineage events (marquez, namespace ml)" in str(ev.get("message")) for ev in events)
    Collector.events.clear()
    client.put("/api/connections", json={"name": "om", "type": "openlineage", "config": {
        "target": "openmetadata", "url": f"{collector}/om", "api_key": TOKEN}}).raise_for_status()
    assert _run(_spec(tmp_path, {"enabled": True, "connection": "om"}), tmp_path)[0] == "completed"
    assert {c["path"] for c in Collector.events} == {"/om/api/v1/openlineage/lineage"} and len(Collector.events) == 5


def test_test_connection(collector, tmp_path):
    def check(**config):
        return client.post("/api/connections/test", json={"type": "openlineage", "config": config}).json()
    assert check(target="marquez", url=collector)["ok"]
    assert check(target="openmetadata", url=f"{collector}/om", api_key=TOKEN)["message"].endswith("events go to /api/v1/openlineage/lineage in namespace olympia")
    assert "refused the token (401)" in check(target="openmetadata", url=f"{collector}/om", api_key="wrong")["message"]
    assert not check(target="marquez", url="http://127.0.0.1:9")["ok"]
    assert check(target="file", file_path=str(tmp_path / "ol" / "events.jsonl"))["message"].startswith("Events will be appended to")


def test_failures_and_stops_end_the_pipeline_run_and_a_broken_server_never_fails_it(tmp_path, collector):
    client.put("/api/connections", json={"name": "marquez", "type": "openlineage", "config": {"target": "marquez", "url": collector}}).raise_for_status()
    bad = _spec(tmp_path, {"enabled": True, "connection": "marquez"})
    bad.nodes[0].config["path"] = str(tmp_path / "missing.csv")
    assert _run(bad, tmp_path)[0] == "error"
    assert [c["event"]["eventType"] for c in Collector.events] == ["START", "FAIL"]
    Collector.events.clear()
    assert _run(_spec(tmp_path, {"enabled": True, "connection": "marquez"}), tmp_path, cancel_after="csv")[0] == "cancelled"
    assert [c["event"]["eventType"] for c in Collector.events] == ["START", "COMPLETE", "ABORT"]
    Collector.down = True
    status, events, _ = _run(_spec(tmp_path, {"enabled": True, "connection": "marquez"}), tmp_path)
    assert status == "completed"  # lineage problems are warnings
    assert any("Lineage stopped" in str(ev.get("warning")) and "503" in str(ev.get("warning")) for ev in events)


def test_sql_sources_carry_the_query_and_lineage_is_off_by_default(tmp_path):
    db = tmp_path / "shop.sqlite"
    import sqlite3
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER, total REAL)")
        conn.execute("INSERT INTO orders VALUES (1, 9.5), (2, 20.0)")
    client.put("/api/connections", json={"name": "shop", "type": "sql", "config": {"dialect": "sqlite", "database": str(db)}}).raise_for_status()
    query = {"id": "q", "type": "db_connector", "position": {"x": 0, "y": 0}, "config": {"connection": "shop", "query": "SELECT * FROM orders"}}
    status, _, _ = _run(_spec(tmp_path, {"enabled": True}, [query]), tmp_path)
    assert status == "completed"
    from olympia.lineage.connector import default_file
    q = next(json.loads(line) for line in default_file().read_text(encoding="utf-8").splitlines() if '"churn.q"' in line)
    assert q["inputs"][0]["namespace"] == "sql://shop" and q["inputs"][0]["name"].startswith("query/")
    assert q["job"]["facets"]["sql"]["query"] == "SELECT * FROM orders"
    default_file().unlink()
    assert _run(_spec(tmp_path, {}), tmp_path)[0] == "completed" and not default_file().exists()
