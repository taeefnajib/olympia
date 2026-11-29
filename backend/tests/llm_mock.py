"""A local stand-in for an LLM provider (OpenAI-compatible under /openai, Anthropic under /anthropic), with
deterministic answers, for the LLM node tests. Never call real providers in tests.

Text prompts are echoed (``echo: <prompt>``). When the system prompt asks for JSON, the answer reads the prompt:
"great"/"good"/"loved" -> positive with score 0.9, else negative with 0.1; a prompt containing ONCE gets one
invalid answer before a valid one, BROKEN always gets an invalid one, CAPS gets "POSITIVE" (an option in the
wrong case).
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import ClassVar

KEY = "sk-mock-key"


class MockLlm(BaseHTTPRequestHandler):
    calls: ClassVar[list[dict]] = []
    seen: ClassVar[set[str]] = set()
    scripted: ClassVar[list[str]] = []  # answers to give in order (Oly tests play the model with these)
    lock = threading.Lock()

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # the model list, for Test connection
        self._send(200, {"data": [{"id": "mock-1", "pricing": {"prompt": "0.000002", "completion": "0.000008"}}, {"id": "mock-2"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        anthropic = self.path.startswith("/anthropic/")
        key_ok = (self.headers.get("x-api-key") if anthropic else self.headers.get("authorization", "").removeprefix("Bearer ")) == KEY
        if not key_ok:
            return self._send(401, {"error": {"message": "bad key"}})
        if anthropic:
            system, user = body.get("system", ""), body["messages"][-1]["content"]
        else:
            msgs = body["messages"]
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            user = msgs[-1]["content"]
        with MockLlm.lock:
            MockLlm.calls.append({"path": self.path, "system": system, "user": user, "body": body})
            first_time = user not in MockLlm.seen
            MockLlm.seen.add(user)
        text = self.answer(system, user, first_time)
        if anthropic:
            return self._send(200, {"model": body["model"], "content": [{"type": "text", "text": text}],
                                    "usage": {"input_tokens": 10, "output_tokens": 4}, "stop_reason": "end_turn"})
        return self._send(200, {"model": body["model"], "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 4}})

    @staticmethod
    def answer(system: str, user: str, first_time: bool) -> str:
        with MockLlm.lock:
            if MockLlm.scripted:
                return MockLlm.scripted.pop(0)
        if "JSON array" in system:  # LLM Synthetic Data
            import re
            size, batch = (int(x) for x in re.search(r"Write (\d+) rows \(batch (\d+)\)", user).groups())
            tag = 0 if "DUPES" in user else batch
            rows = [{"name": f"p{tag}-{i}", "age": 20 + i, "plan": "pro" if i % 2 else "free", "spend": 10.5 * i, "active": i % 2 == 0}
                    for i in range(size)]
            if "DIRTY" in user and size >= 3:
                rows[0]["age"] = "old"     # not a number: rejected
                rows[-1]["plan"] = "gold"  # not an option: rejected
            return "Here are the rows:\n" + json.dumps(rows)
        if "JSON object" not in system:
            return f"echo: {user}"
        if "BROKEN" in user or ("ONCE" in user and first_time and "rejected" not in user):
            return "Sure! Here you go: not json"
        positive = any(w in user.lower() for w in ("great", "good", "loved"))
        sentiment = "POSITIVE" if "CAPS" in user else ("positive" if positive else "negative")
        return "```json\n" + json.dumps({"sentiment": sentiment, "score": 0.9 if positive else 0.1, "is_short": len(user) < 80}) + "\n```"


def start() -> tuple[str, HTTPServer]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockLlm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}", srv


def reset() -> None:
    MockLlm.calls.clear()
    MockLlm.seen.clear()
    MockLlm.scripted.clear()
