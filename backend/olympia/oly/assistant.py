"""Oly, the workflow assistant: turn a chat request into a checked workflow (or an answer).

Oly sees the node catalogue, the saved connections' names and the current workflow, never any data. It answers
with a short explanation and, when something should change, the complete updated workflow. The proposal goes
through ``validate.check``; if it doesn't pass, the problems go back to the model (up to twice) before Oly gives up
and changes nothing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel

from olympia.core.registry import NODE_META
from olympia.llm import complete, resolve
from olympia.oly.catalog import connections_summary, node_catalogue
from olympia.oly.validate import _ports, check

MAX_HISTORY = 12
REPAIRS = 2

RULES = """You are Oly, the assistant inside Olympia, a visual machine learning platform. People build workflows on a
canvas: nodes (data loaders, cleaning, features, splits, models, evaluation, deployment, ...) connected port to port.
You build new workflows and change existing ones when asked, and answer questions about them.

How workflows work:
- A node has typed input and output ports. Connect an output to an input of the same type; a "dataset" output also
  connects to split-typed inputs (X_train, y_test, ...) and the other way round. An input takes one connection;
  inputs marked "?" are optional.
- A typical supervised workflow: a loader -> cleaning (imputer, encoders, scaler) -> train_test split -> a model
  (X_train, y_train from the split) -> metrics (model, X_test, y_test). Prefer the simplest workflow that does
  what was asked, and settings that work out of the box.
- Use only node types and settings from the catalogue below. Never invent file paths, column names or connection
  names: keep the defaults or the user's words, and say in your reply what the user should fill in.

Answer with ONE JSON object and nothing else:
{"reply": "<what you did or your answer, in a few plain sentences; mention settings the user must fill in>",
 "workflow": null or {"nodes": [{"id": "...", "type": "...", "config": {...}}],
                      "edges": [{"from": "<node id>", "from_port": "<output name>", "to": "<node id>", "to_port": "<input name>"}]}}
- "workflow": null when nothing on the canvas should change (a question, or a request you can't do).
- Otherwise give the COMPLETE workflow after the change: every node and edge that should exist. Nodes you leave out
  are removed, so keep every existing node unless removing it was asked for or is needed.
- Keep existing node ids. Give new nodes new short ids such as "new1", "new2".
- For an existing node, "config" holds only the settings you change; the others keep their values. For a new node,
  give the settings that differ from the defaults.
"""


@dataclass
class OlyReply:
    reply: str
    workflow: dict[str, Any] | None
    warnings: list[str] = field(default_factory=list)
    model: str = ""
    connection: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1


def describe_workflow(spec: dict[str, Any]) -> str:
    """The current canvas for the prompt: nodes with their non-default settings, edges with named ports."""
    nodes, by_id = [], {}
    for n in spec.get("nodes", []):
        by_id[n["id"]] = n
        config = n.get("config") or {}
        if n["type"] == "subflow":
            nodes.append({"id": n["id"], "type": "subflow", "name": config.get("name", ""),
                          "note": "a group of nodes; keep it as it is (you may connect to its ports)"})
            continue
        meta = NODE_META.get(n["type"])
        model = cast("type[BaseModel] | None", meta.config if meta else None)
        defaults = model().model_dump(mode="json") if model else {}
        changed = {k: v for k, v in config.items() if defaults.get(k, object()) != v}
        nodes.append({"id": n["id"], "type": n["type"], "config": changed})
    edges = []
    for e in spec.get("edges", []):
        src, dst = by_id.get(e["source"]), by_id.get(e["target"])
        if src is None or dst is None or (src["type"] not in NODE_META and src["type"] != "subflow") \
                or (dst["type"] not in NODE_META and dst["type"] != "subflow"):
            continue
        outs, ins = _ports(src)[1], _ports(dst)[0]
        sp, tp = int(e.get("source_port", 0)), int(e.get("target_port", 0))
        if sp < len(outs) and tp < len(ins):
            edges.append({"from": e["source"], "from_port": outs[sp]["name"], "to": e["target"], "to_port": ins[tp]["name"]})
    if not nodes:
        return "The canvas is empty."
    return json.dumps({"nodes": nodes, "edges": edges}, separators=(",", ":"))


def system_prompt(spec: dict[str, Any]) -> str:
    return (f"{RULES}\n# Node catalogue (type: label. description / ports / settings with defaults)\n{node_catalogue()}\n\n"
            f"# Saved connections (name and type), for nodes with a connection setting\n{connections_summary()}\n\n"
            f"# The current workflow (settings not listed are at their defaults)\n{describe_workflow(spec)}\n")


def extract_json(text: str) -> dict[str, Any] | None:
    """The first JSON object in the answer that looks like Oly's reply (fences and chatter around it are fine)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict) and ("reply" in value or "workflow" in value):
            return value
        start = text.find("{", start + 1)
    return None


def _history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The last turns, alternating and starting with the user (as every provider accepts)."""
    turns = [{"role": m["role"], "content": str(m["content"])} for m in messages
             if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()][-MAX_HISTORY:]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    merged: list[dict[str, str]] = []
    for t in turns:
        if merged and merged[-1]["role"] == t["role"]:
            merged[-1] = {"role": t["role"], "content": merged[-1]["content"] + "\n\n" + t["content"]}
        else:
            merged.append(t)
    if not merged or merged[-1]["role"] != "user":
        raise ValueError("Send a message for Oly")
    return merged


def respond(messages: list[dict[str, str]], spec: dict[str, Any], connection: str = "", model: str = "") -> OlyReply:
    ep, model_id, name = resolve(connection, model)
    system = system_prompt(spec)
    convo = _history(messages)
    tokens_in = tokens_out = 0
    problems: list[str] = []
    for attempt in range(1, REPAIRS + 2):
        answer = complete(ep, model_id, convo, system=system, temperature=0.2, max_tokens=8000, timeout=180)
        tokens_in += answer.input_tokens or 0
        tokens_out += answer.output_tokens or 0
        parsed = extract_json(answer.text)
        if parsed is None:
            problems = ['Your answer wasn\'t the JSON object described: {"reply": ..., "workflow": ...}']
        else:
            reply = str(parsed.get("reply") or "").strip() or "Done."
            proposal = parsed.get("workflow")
            if proposal is None:
                return OlyReply(reply, None, [], model_id, name, tokens_in, tokens_out, attempt)
            checked = check(proposal if isinstance(proposal, dict) else {}, spec)
            if not checked.problems:
                return OlyReply(reply, {"nodes": checked.nodes, "edges": checked.edges}, checked.warnings,
                                model_id, name, tokens_in, tokens_out, attempt)
            problems = checked.problems
        convo = [*convo, {"role": "assistant", "content": answer.text},
                 {"role": "user", "content": "That workflow can't be used:\n- " + "\n- ".join(problems[:15])
                  + "\nFix these and answer again with the complete JSON object."}]
    return OlyReply("I couldn't build a valid workflow for that, so I changed nothing. The problems: "
                    + "; ".join(problems[:4]) + ". Try rephrasing, or make the change by hand.",
                    None, [], model_id, name, tokens_in, tokens_out, REPAIRS + 1)
