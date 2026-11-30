"""Turn a workflow Oly proposes into a checked PipelineSpec-shaped dict, or a list of problems to send back.

Oly writes ``{"nodes": [{"id", "type", "config"}], "edges": [{"from", "from_port", "to", "to_port"}]}`` with ports
named, not numbered. For a node that already exists, ``config`` holds only what changes (the rest is kept); a
new node's omitted settings take their defaults. The checks are the ones a hand-built workflow must pass: known,
available node types, known settings with valid values, edges between existing ports of compatible types, no
duplicate connections into one input, and no cycles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from olympia.core.dag import topo_sort
from olympia.core.ports import ports_compatible
from olympia.core.registry import NODE_META


@dataclass
class Checked:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _ports(node: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(inputs, outputs) as [{name, type, optional}]: a subflow's come from its own config."""
    if node["type"] == "subflow":
        cfg = node.get("config") or {}
        return ([{"name": p.get("name"), "type": p.get("type"), "optional": False} for p in cfg.get("inputs", [])],
                [{"name": p.get("name"), "type": p.get("type")} for p in cfg.get("outputs", [])])
    meta = NODE_META[node["type"]]
    return ([{"name": p.name, "type": p.type, "optional": p.optional} for p in meta.inputs],
            [{"name": p.name, "type": p.type} for p in meta.outputs])


def _port_index(ports: list[dict[str, Any]], ref: Any) -> int | None:
    """A port by name (or, leniently, by index)."""
    for i, p in enumerate(ports):
        if p["name"] == ref:
            return i
    if isinstance(ref, int) and 0 <= ref < len(ports):
        return ref
    if isinstance(ref, str) and ref.isdigit() and int(ref) < len(ports):
        return int(ref)
    return None


def check(proposal: dict[str, Any], current: dict[str, Any]) -> Checked:
    """``current`` is the canvas's PipelineSpec (nodes with id/type/config, edges with numbered ports)."""
    out = Checked()
    existing = {n["id"]: n for n in current.get("nodes", [])}
    raw_nodes = proposal.get("nodes")
    raw_edges = proposal.get("edges", [])
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        out.problems.append('The workflow needs "nodes" and "edges" lists')
        return out
    seen: set[str] = set()
    for raw in raw_nodes:
        if not isinstance(raw, dict) or not str(raw.get("id", "")).strip():
            out.problems.append(f"Every node needs an id: {str(raw)[:80]}")
            continue
        nid, ntype = str(raw["id"]).strip(), str(raw.get("type", "")).strip()
        if nid in seen:
            out.problems.append(f"Two nodes have the id {nid!r}")
            continue
        seen.add(nid)
        given = raw.get("config") or {}
        if not isinstance(given, dict):
            out.problems.append(f"{nid}: config must be an object")
            continue
        old = existing.get(nid)
        if old is not None and ntype and ntype != old["type"]:
            out.problems.append(f"{nid} is a {old['type']} node; to use {ntype}, remove it and add a new node with a new id")
            continue
        ntype = ntype or (old["type"] if old else "")
        if ntype == "subflow":
            if old is None:
                out.problems.append(f"{nid}: Oly can't create subflows; use regular nodes")
            else:
                out.nodes.append({"id": nid, "type": "subflow", "config": old["config"]})  # kept exactly as it is
            continue
        meta = NODE_META.get(ntype)
        if meta is None or not meta.available:
            out.problems.append(f"{nid}: there is no node type {ntype!r}; use one from the catalogue")
            continue
        model = cast("type[BaseModel] | None", meta.config)  # NodeMeta's field named "type" hides the builtin from mypy
        known = set(model.model_fields) if model else set()
        unknown = [k for k in given if k not in known]
        if unknown:
            out.problems.append(f"{nid} ({ntype}) has no setting {unknown[0]!r}; its settings are: {', '.join(sorted(known)) or 'none'}")
            continue
        config = {**(old["config"] if old else {}), **given}
        try:
            validated = model(**config) if model else None
        except ValidationError as exc:
            err = exc.errors()[0]
            where = ".".join(str(p) for p in err.get("loc", ())) or "config"
            out.problems.append(f"{nid} ({ntype}): {where}: {err.get('msg')}")
            continue
        if old is None and validated is not None:  # a new node gets every setting, like a node dropped on the canvas
            config = {**validated.model_dump(mode="json"), **given}
        out.nodes.append({"id": nid, "type": ntype, "config": config})

    by_id = {n["id"]: n for n in out.nodes}
    taken: set[tuple[str, int]] = set()
    for raw in raw_edges:
        if not isinstance(raw, dict):
            out.problems.append(f"An edge isn't an object: {str(raw)[:80]}")
            continue
        src, dst = str(raw.get("from", raw.get("source", ""))), str(raw.get("to", raw.get("target", "")))
        if src not in by_id or dst not in by_id:
            missing = src if src not in by_id else dst
            out.problems.append(f"An edge uses {missing!r}, which isn't a node in the workflow")
            continue
        outs = _ports(by_id[src])[1]
        ins = _ports(by_id[dst])[0]
        sp = _port_index(outs, raw.get("from_port", raw.get("source_port", 0)))
        tp = _port_index(ins, raw.get("to_port", raw.get("target_port", 0)))
        if sp is None:
            out.problems.append(f"{src} ({by_id[src]['type']}) has no output {raw.get('from_port')!r}; outputs: {[p['name'] for p in outs]}")
            continue
        if tp is None:
            out.problems.append(f"{dst} ({by_id[dst]['type']}) has no input {raw.get('to_port')!r}; inputs: {[p['name'] for p in ins]}")
            continue
        if not ports_compatible(outs[sp]["type"], ins[tp]["type"]):
            out.problems.append(f"{src}.{outs[sp]['name']} ({outs[sp]['type']}) can't connect to {dst}.{ins[tp]['name']} ({ins[tp]['type']})")
            continue
        if (dst, tp) in taken:
            out.problems.append(f"{dst}.{ins[tp]['name']} has two incoming connections; an input takes one")
            continue
        taken.add((dst, tp))
        out.edges.append({"source": src, "target": dst, "source_port": sp, "target_port": tp})

    if not out.problems:
        try:
            topo_sort([{"id": n["id"]} for n in out.nodes], out.edges)
        except ValueError:
            out.problems.append("The connections make a cycle; a workflow must flow one way")
    for n in out.nodes:
        for i, p in enumerate(_ports(n)[0]):
            if not p.get("optional") and (n["id"], i) not in taken:
                out.warnings.append(f"{n['id']} ({n['type']}) has nothing connected to its {p['name']} input")
    return out
