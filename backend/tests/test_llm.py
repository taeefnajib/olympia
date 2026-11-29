"""AI model connections: both wire protocols against a local mock provider (no real API is called), errors and
retries, every provider's connector, and the Settings API (default model, Try it)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from olympia.connectors import secrets
from olympia.llm import PROVIDERS, Endpoint, LLMError, complete, connect, list_models
from olympia.main import app

KEY = "sk-test-123"
client = TestClient(app)


class MockProvider(BaseHTTPRequestHandler):
    """/<mode>/... speaks the OpenAI-compatible API; /anthropic/... speaks Anthropic's. Modes: ok, nolist, flaky, down."""

    requests: ClassVar[list[dict]] = []
    failures: ClassVar[dict[str, int]] = {}

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        if self.path.startswith("/anthropic/"):
            return self.headers.get("x-api-key") == KEY and self.headers.get("anthropic-version") == "2023-06-01"
        if self.path.startswith("/local/"):
            return "authorization" not in self.headers  # Ollama: no key is sent
        return self.headers.get("authorization") == f"Bearer {KEY}"

    def do_GET(self) -> None:
        MockProvider.requests.append({"method": "GET", "path": self.path})
        if not self._authorized():
            return self._send(401, {"error": {"message": "Invalid API key"}})
        if self.path.startswith("/anthropic/models"):
            if "after_id=claude-b" in self.path:
                return self._send(200, {"data": [{"id": "claude-c"}], "has_more": False, "last_id": "claude-c"})
            return self._send(200, {"data": [{"id": "claude-a"}, {"id": "claude-b"}], "has_more": True, "last_id": "claude-b"})
        if self.path.startswith("/nolist/"):
            return self._send(404, {"error": "Not Found"})
        if self.path.endswith("/key"):
            return self._send(200, {"data": {"label": "test"}})
        if self.path.endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": "model-b"}, {"id": "model-a"}]})
        return self._send(404, {"error": {"message": "no such path"}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        MockProvider.requests.append({"method": "POST", "path": self.path, "body": body})
        if not self._authorized():
            return self._send(401, {"error": {"message": "Invalid API key"}})
        if self.path.startswith("/flaky/") and MockProvider.failures.get("flaky", 0) > 0:
            MockProvider.failures["flaky"] -= 1
            return self._send(429, {"error": {"message": "Rate limit reached"}})
        if self.path.startswith("/broken/"):
            return self._send(500, {"error": {"message": "upstream exploded"}})
        last = body["messages"][-1]["content"]
        if self.path.startswith("/anthropic/messages"):
            return self._send(200, {"model": body["model"], "content": [{"type": "text", "text": f"echo: {last}"}],
                                    "usage": {"input_tokens": 7, "output_tokens": 3}, "stop_reason": "end_turn"})
        if self.path.endswith("/chat/completions"):
            return self._send(200, {"model": body["model"], "choices": [{"message": {"content": f"echo: {last}"}, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
        return self._send(404, {"error": {"message": "no such path"}})


@pytest.fixture(scope="module")
def url():
    srv = HTTPServer(("127.0.0.1", 0), MockProvider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def memory_secrets():
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    MockProvider.requests.clear()
    yield
    secrets.set_store(old)


def _ep(provider: str, url: str, mode: str, key: str = KEY) -> Endpoint:
    return Endpoint(PROVIDERS[provider], f"{url}/{mode}", key)


def test_openai_protocol(url):
    ep = _ep("openai", url, "ok")
    assert list_models(ep) == ["model-a", "model-b"]
    reply = complete(ep, "model-a", [{"role": "user", "content": "hi"}], system="Be brief.", temperature=0.2, max_tokens=50)
    assert (reply.text, reply.model, reply.input_tokens, reply.output_tokens) == ("echo: hi", "model-a", 5, 2)
    sent = MockProvider.requests[-1]["body"]
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."} and sent["temperature"] == 0.2
    assert sent["max_completion_tokens"] == 50 and "max_tokens" not in sent  # OpenAI's newer parameter name
    complete(_ep("deepseek", url, "ok"), "model-a", [{"role": "user", "content": "hi"}], max_tokens=9)
    assert MockProvider.requests[-1]["body"]["max_tokens"] == 9  # everyone else


def test_anthropic_protocol(url):
    ep = _ep("anthropic", url, "anthropic")
    assert list_models(ep) == ["claude-a", "claude-b", "claude-c"]  # paged
    reply = complete(ep, "claude-a", [{"role": "user", "content": "hi"}], system="Be brief.")
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.finish_reason) == ("echo: hi", 7, 3, "end_turn")
    sent = MockProvider.requests[-1]["body"]
    assert sent["system"] == "Be brief." and sent["messages"] == [{"role": "user", "content": "hi"}]


def test_errors_are_explained_and_retried(url, monkeypatch):
    monkeypatch.setattr("olympia.llm.client.time.sleep", lambda s: None)
    with pytest.raises(LLMError, match="rejected the API key"):
        list_models(_ep("openai", url, "ok", key="wrong"))
    with pytest.raises(LLMError, match="Is Ollama running"):
        list_models(Endpoint(PROVIDERS["ollama"], "http://127.0.0.1:9/v1"))
    with pytest.raises(LLMError, match="No model chosen"):
        complete(_ep("openai", url, "ok"), " ", [{"role": "user", "content": "hi"}])
    MockProvider.failures["flaky"] = 2
    assert complete(_ep("openai", url, "flaky"), "m", [{"role": "user", "content": "x"}]).text == "echo: x"  # two 429s, then OK
    MockProvider.failures["flaky"] = 5
    with pytest.raises(LLMError, match="rate-limited"):
        complete(_ep("openai", url, "flaky"), "m", [{"role": "user", "content": "x"}], retries=1)
    with pytest.raises(LLMError, match="returned 500: upstream exploded"):
        complete(_ep("openai", url, "broken"), "m", [{"role": "user", "content": "x"}], retries=0)


def _save(name: str, conn_type: str, **config: object) -> dict:
    res = client.put("/api/connections", json={"name": name, "type": conn_type, "config": config})
    assert res.status_code == 200, res.text
    return res.json()


def test_every_provider_is_a_connector_with_only_what_it_needs():
    specs = {c["type"]: c for c in client.get("/api/connectors").json()["connectors"]}
    for key, p in PROVIDERS.items():
        spec = specs[f"llm_{key}"]
        assert spec["category"] == "model_provider" and spec["category_label"] == "Model providers"
        assert [f["id"] for f in spec["config"]] == (["api_key"] if p.needs_key else []) + ["model", "base_url", "input_price", "output_price"]
        assert spec["secret_fields"] == (["api_key"] if p.needs_key else [])
    assert not PROVIDERS["ollama"].needs_key and len(PROVIDERS) == 8


def test_connection_test_lists_models_and_keeps_the_key_secret(url):
    saved = _save("claude", "llm_anthropic", api_key=KEY, base_url=f"{url}/anthropic", model="claude-b")
    assert saved["secrets"]["api_key"]["set"] and KEY not in json.dumps(saved)
    res = client.post("/api/connections/test", json={"type": "llm_anthropic", "name": "claude", "config": {"api_key": "", "base_url": f"{url}/anthropic", "model": "claude-b"}}).json()
    assert res["ok"] and res["message"] == "Connected to Claude (Anthropic): 3 models available"
    assert res["details"]["models"] == ["claude-a", "claude-b", "claude-c"]
    res = client.post("/api/connections/test", json={"type": "llm_openai", "config": {"api_key": KEY, "base_url": f"{url}/ok", "model": "gpt-x"}}).json()
    assert res["ok"] and "but 'gpt-x' isn't one of them" in res["message"]
    res = client.post("/api/connections/test", json={"type": "llm_openai", "config": {"api_key": "bad", "base_url": f"{url}/ok"}}).json()
    assert not res["ok"] and "rejected the API key" in res["message"]
    res = client.post("/api/connections/test", json={"type": "llm_openai", "config": {"base_url": f"{url}/ok"}}).json()
    assert not res["ok"] and "Set the API key" in res["message"] and "platform.openai.com" in res["message"]
    resources = client.get("/api/connections/claude/resources").json()
    assert [r["name"] for r in resources["resources"]] == ["claude-a", "claude-b", "claude-c"]


def test_openrouter_checks_the_key_and_glm_without_a_model_list_pings_the_model(url):
    res = client.post("/api/connections/test", json={"type": "llm_openrouter", "config": {"api_key": KEY, "base_url": f"{url}/ok"}}).json()
    assert res["ok"] and any(r["path"].endswith("/ok/key") for r in MockProvider.requests)
    res = client.post("/api/connections/test", json={"type": "llm_glm", "config": {"api_key": KEY, "base_url": f"{url}/nolist", "model": "glm-x"}}).json()
    assert res["ok"] and res["message"] == "Connected to GLM (Zhipu / Z.ai): glm-x answered"
    res = client.post("/api/connections/test", json={"type": "llm_glm", "config": {"api_key": KEY, "base_url": f"{url}/nolist"}}).json()
    assert not res["ok"] and "not found" in res["message"]


def test_ollama_sends_no_key(url):
    _save("local", "llm_ollama", base_url=f"{url}/local", model="llama-x")
    ep, model = connect("local")
    assert model == "llama-x" and ep.api_key == ""
    assert complete(ep, model, [{"role": "user", "content": "hi"}]).text == "echo: hi"


def test_settings_default_model_and_try_it(url):
    body = client.get("/api/settings/ai").json()
    assert body["connection"] == "" and [p["key"] for p in body["providers"]] == list(PROVIDERS)
    _save("gpt", "llm_openai", api_key=KEY, base_url=f"{url}/ok", model="model-a")
    _save("db", "sql", dialect="sqlite", database=":memory:")
    assert client.put("/api/settings/ai", json={"connection": "gpt", "model": "model-b"}).json() == {"connection": "gpt", "model": "model-b"}
    assert client.get("/api/settings/ai").json()["model"] == "model-b"
    assert client.put("/api/settings/ai", json={"connection": "db"}).json()["detail"]["code"] == "CONNECTION_INVALID"
    assert client.put("/api/settings/ai", json={"connection": "nope"}).json()["detail"]["code"] == "CONNECTION_NOT_FOUND"
    tried = client.post("/api/settings/ai/try", json={"connection": "gpt", "prompt": "Say hi"}).json()
    assert tried["text"] == "echo: Say hi" and tried["model"] == "model-a" and tried["output_tokens"] == 2
    assert client.post("/api/settings/ai/try", json={"connection": "gpt", "model": "model-b", "prompt": "x"}).json()["model"] == "model-b"
    bad = client.post("/api/settings/ai/try", json={"connection": "db", "prompt": "x"})
    assert bad.status_code == 400 and bad.json()["detail"]["code"] == "LLM_FAILED"
    assert client.put("/api/settings/ai", json={"connection": ""}).json() == {"connection": "", "model": ""}
