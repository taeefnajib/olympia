"""Oly: the catalogue, the checks every proposal must pass, and the chat loop (answers, repairs, giving up), against
the local mock provider playing the model (tests/llm_mock.py). Never calls a real provider."""
import json

import pytest
from fastapi.testclient import TestClient

from olympia.connectors import secrets
from olympia.main import app
from olympia.oly.assistant import describe_workflow, extract_json
from olympia.oly.catalog import node_catalogue
from olympia.oly.validate import check
from tests import llm_mock

client = TestClient(app)
CURRENT = {"nodes": [
    {"id": "n1", "type": "csv_loader", "config": {"path": "sales.csv", "sep": ",", "header": True, "encoding": "utf-8"}},
    {"id": "n2", "type": "imputer", "config": {"strategy": "median", "fill_value": "0", "cols": ""}},
], "edges": [{"source": "n1", "target": "n2", "source_port": 0, "target_port": 0}]}

CLASSIFIER = {"nodes": [
    {"id": "n1", "type": "csv_loader", "config": {}},
    {"id": "n2", "type": "imputer", "config": {}},
    {"id": "new1", "type": "train_test", "config": {"test_size": 0.25}},
    {"id": "new2", "type": "rf", "config": {"n_estimators": 300}},
    {"id": "new3", "type": "metrics", "config": {}},
], "edges": [
    {"from": "n1", "from_port": "dataset", "to": "n2", "to_port": "dataset"},
    {"from": "n2", "from_port": "dataset", "to": "new1", "to_port": "dataset"},
    {"from": "new1", "from_port": "X_train", "to": "new2", "to_port": "X_train"},
    {"from": "new1", "from_port": "y_train", "to": "new2", "to_port": "y_train"},
    {"from": "new2", "from_port": "model", "to": "new3", "to_port": "model"},
    {"from": "new1", "from_port": "X_test", "to": "new3", "to_port": "X_test"},
    {"from": "new1", "from_port": "y_test", "to": "new3", "to_port": "y_test"},
]}


@pytest.fixture(scope="module")
def mock_url():
    url, srv = llm_mock.start()
    yield url
    srv.shutdown()


@pytest.fixture(autouse=True)
def memory_secrets():
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    llm_mock.reset()
    yield
    secrets.set_store(old)


def _connect(url: str) -> None:
    client.put("/api/connections", json={"name": "mock", "type": "llm_openai", "config": {
        "api_key": llm_mock.KEY, "base_url": f"{url}/openai", "model": "mock-1"}}).raise_for_status()
    client.put("/api/settings/ai", json={"connection": "mock", "model": ""}).raise_for_status()


def _spec(nodes: list[dict], edges: list[dict]) -> dict:
    return {"nodes": [{**n, "position": {"x": 0, "y": 0}} for n in nodes],
            "edges": [{"id": f"e{i}", **e} for i, e in enumerate(edges)]}


def test_the_catalogue_lists_available_nodes_with_ports_and_settings():
    text = node_catalogue()
    assert "- rf: Random Forest." in text and "in: X_train:X_train, y_train:y_train, X_val:X_val?" in text
    assert "max_features in sqrt|log2 = \"sqrt\"" in text
    assert "- blending:" not in text and "- subflow:" not in text  # not implemented / not for Oly


def test_a_valid_proposal_becomes_a_spec():
    out = check(CLASSIFIER, CURRENT)
    assert out.problems == [] and out.warnings == []
    nodes = {n["id"]: n for n in out.nodes}
    assert nodes["n1"]["config"] == CURRENT["nodes"][0]["config"]  # kept as it was
    assert nodes["new2"]["config"]["n_estimators"] == 300 and nodes["new2"]["config"]["max_features"] == "sqrt"  # defaults filled
    assert {"source": "new1", "target": "new3", "source_port": 3, "target_port": 2} in out.edges  # names became indices


@pytest.mark.parametrize(("change", "problem"), [
    (lambda p: p["nodes"].append({"id": "x", "type": "quantum_forest"}), "there is no node type 'quantum_forest'"),
    (lambda p: p["nodes"][3]["config"].update(trees=5), "new2 (rf) has no setting 'trees'"),
    (lambda p: p["nodes"][3]["config"].update(max_features="all"), "new2 (rf): max_features"),
    (lambda p: p["nodes"].__setitem__(1, {"id": "n2", "type": "scaler"}), "n2 is a imputer node"),
    (lambda p: p["edges"][2].update(from_port="X_tr"), "new1 (train_test) has no output 'X_tr'"),
    (lambda p: p["edges"].append({"from": "new2", "from_port": "model", "to": "new1", "to_port": "dataset"}), "can't connect"),
    (lambda p: p["edges"].append({"from": "n1", "from_port": "dataset", "to": "new1", "to_port": "dataset"}), "two incoming connections"),
    (lambda p: p["edges"].append({"from": "ghost", "from_port": "x", "to": "n2", "to_port": "dataset"}), "'ghost', which isn't a node"),
    (lambda p: p["nodes"].append({"id": "s1", "type": "subflow"}), "can't create subflows"),
])
def test_proposals_that_break_the_rules_are_refused(change, problem):
    proposal = json.loads(json.dumps(CLASSIFIER))
    change(proposal)
    assert any(problem in p for p in check(proposal, CURRENT).problems), check(proposal, CURRENT).problems


def test_cycles_are_refused_and_loose_inputs_are_warned():
    cyc = {"nodes": [{"id": "a", "type": "imputer"}, {"id": "b", "type": "scaler"}],
           "edges": [{"from": "a", "from_port": "dataset", "to": "b", "to_port": "dataset"},
                     {"from": "b", "from_port": "dataset", "to": "a", "to_port": "dataset"}]}
    assert check(cyc, {"nodes": [], "edges": []}).problems == ["The connections make a cycle; a workflow must flow one way"]
    loose = check({"nodes": [{"id": "m", "type": "rf"}], "edges": []}, {"nodes": [], "edges": []})
    assert loose.problems == [] and "m (rf) has nothing connected to its X_train input" in loose.warnings


def test_the_prompt_shows_the_workflow_compactly():
    text = describe_workflow(CURRENT)
    assert '"config":{"path":"sales.csv"}' in text and '"strategy":"median"' in text and "fill_value" not in text
    assert '{"from":"n1","from_port":"dataset","to":"n2","to_port":"dataset"}' in text
    assert describe_workflow({"nodes": [], "edges": []}) == "The canvas is empty."
    assert extract_json('Sure!\n```json\n{"reply": "ok", "workflow": null}\n```') == {"reply": "ok", "workflow": None}
    assert extract_json("no json here") is None


def _chat(spec: dict, text: str, history: list | None = None) -> dict:
    res = client.post("/api/oly/chat", json={"messages": [*(history or []), {"role": "user", "content": text}], "spec": spec})
    assert res.status_code == 200, res.text
    return res.json()


def test_oly_builds_a_workflow(mock_url):
    _connect(mock_url)
    llm_mock.MockLlm.scripted.append(json.dumps({"reply": "Added a split, a random forest and metrics.", "workflow": CLASSIFIER}))
    out = _chat(_spec(CURRENT["nodes"], CURRENT["edges"]), "Train a classifier on this")
    assert out["reply"].startswith("Added a split") and out["attempts"] == 1 and out["connection"] == "mock"
    assert {n["id"] for n in out["workflow"]["nodes"]} == {"n1", "n2", "new1", "new2", "new3"}
    call = llm_mock.MockLlm.calls[-1]
    assert "You are Oly" in call["system"] and "- rf: Random Forest." in call["system"] and "sales.csv" in call["system"]
    assert "mock (llm_openai)" in call["system"] and call["body"]["temperature"] == 0.2
    assert call["body"]["messages"][-1] == {"role": "user", "content": "Train a classifier on this"}


def test_oly_repairs_a_bad_proposal_then_gives_up(mock_url):
    _connect(mock_url)
    bad = json.loads(json.dumps(CLASSIFIER))
    bad["nodes"][3]["type"] = "quantum_forest"
    llm_mock.MockLlm.scripted += [json.dumps({"reply": "x", "workflow": bad}), json.dumps({"reply": "Fixed.", "workflow": CLASSIFIER})]
    out = _chat(_spec(CURRENT["nodes"], CURRENT["edges"]), "Train a classifier")
    assert out["attempts"] == 2 and out["reply"] == "Fixed." and out["workflow"] is not None
    assert "there is no node type 'quantum_forest'" in llm_mock.MockLlm.calls[-1]["user"]  # the problem went back
    llm_mock.MockLlm.scripted += ["I think you should use a forest.", json.dumps({"reply": "x", "workflow": bad}), json.dumps({"reply": "x", "workflow": bad})]
    out = _chat(_spec(CURRENT["nodes"], CURRENT["edges"]), "Train a classifier")
    assert out["workflow"] is None and out["attempts"] == 3 and out["reply"].startswith("I couldn't build a valid workflow")


def test_questions_change_nothing_and_history_is_sent(mock_url):
    _connect(mock_url)
    llm_mock.MockLlm.scripted.append(json.dumps({"reply": "The imputer fills missing values with the median.", "workflow": None}))
    history = [{"role": "assistant", "content": "Hi! I'm Oly."}, {"role": "user", "content": "Hello"},
               {"role": "assistant", "content": "What shall we build?"}]
    out = _chat(_spec(CURRENT["nodes"], CURRENT["edges"]), "What does n2 do?", history)
    assert out["workflow"] is None and "median" in out["reply"]
    sent = llm_mock.MockLlm.calls[-1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]  # leading greeting dropped, roles alternate


def test_oly_needs_a_model(mock_url):
    res = client.post("/api/oly/chat", json={"messages": [{"role": "user", "content": "hi"}], "spec": {"nodes": [], "edges": []}})
    assert res.status_code == 400 and res.json()["detail"]["code"] == "OLY_NOT_READY"
    assert "Settings -> AI models" in res.json()["detail"]["detail"]
