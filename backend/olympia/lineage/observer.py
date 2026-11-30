"""The lineage observer: OpenLineage events for every run of a pipeline with ``metadata.lineage.enabled``.

The pipeline run is START at the beginning and COMPLETE / FAIL / ABORT at the end; each node that finishes sends a
COMPLETE for its own child job, with its inputs and outputs. Delivery problems become a ``run_info`` warning (the
engine drops the observer); they never fail the run.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from olympia.lineage import events
from olympia.lineage.connector import LineageConfig, send
from olympia.runtime.observers import Emit, register_observer_factory

if TYPE_CHECKING:
    from olympia.core.handler import HandlerResult
    from olympia.schemas.pipeline import NodeSpec, PipelineSpec
    from olympia.sdk.node import NodeMeta

END = {"completed": "COMPLETE", "error": "FAIL", "cancelled": "ABORT"}


class LineageSettings(BaseModel):
    """``spec.metadata["lineage"]``: travels with the pipeline, refers to a connection by name only."""
    enabled: bool = False
    connection: str = ""  # "" = a local JSON Lines file (~/.olympia/lineage/events.jsonl)


def lineage_settings(spec: PipelineSpec) -> LineageSettings:
    return LineageSettings.model_validate(spec.metadata.get("lineage") or {})


def destination(settings_: LineageSettings) -> LineageConfig:
    if not settings_.connection:
        return LineageConfig(target="file")
    from olympia.connectors.store import resolve_connection
    _, cfg = resolve_connection(settings_.connection)
    if not isinstance(cfg, LineageConfig):
        raise ValueError(f"{settings_.connection!r} isn't an OpenLineage connection")  # noqa: TRY004  (a user's setting: ValueError by convention)
    return cfg


class LineageObserver:
    name = "Lineage"

    def __init__(self, cfg: LineageConfig) -> None:
        self.cfg = cfg
        self.namespace = cfg.namespace.strip() or "olympia"
        self.job = "pipeline"
        self.run_id = ""
        self.code: dict[str, str] = {}
        self.edges: list[Any] = []
        self.port_names: dict[str, list[str]] = {}

    def on_run_start(self, spec: PipelineSpec, run_id: str, emit: Emit) -> None:
        from olympia.core.registry import NODE_META
        self.job = spec.name or "untitled"
        self.run_id = events.run_uuid(run_id)
        self.edges = list(spec.edges)
        for n in spec.nodes:
            meta = NODE_META.get(n.type)
            self.port_names[n.id] = [p.name for p in meta.outputs] if meta else []
        try:  # each node's exported Python, for the sourceCode facet (transparency); optional
            from olympia.core.codegen import build_sections
            self.code = {s.node_id: s.code for s in build_sections(spec) if s.exported}
        except Exception as exc:  # noqa: BLE001  (lineage without source code is still lineage)
            emit({"type": "run_info", "warning": f"Lineage: no source code facets ({exc})"})
        facets = events.job_facets(self.job, spec.description or "An Olympia pipeline", None, None, "DAG")
        send(self.cfg, events.run_event("START", self.run_id, self.namespace, self.job, job_facets_=facets))
        emit({"type": "run_info", "message": f"Lineage: sending OpenLineage events ({self.cfg.target}, namespace {self.namespace})"})

    def _internal(self, node_id: str, port: int) -> str:
        names = self.port_names.get(node_id, [])
        return f"{node_id}.{names[port] if port < len(names) else port}"

    def on_node_finish(self, node: NodeSpec, meta: NodeMeta, result: HandlerResult) -> None:
        ns = f"olympia://{self.job}"
        inputs = [events.dataset(ns, self._internal(e.source, e.source_port)) for e in self.edges if e.target == node.id]
        outputs = []
        for port, value in enumerate(result.outputs):
            facets, output_facets = events.table_facets(value)
            outputs.append(events.dataset(ns, self._internal(node.id, port), facets, output_facets))
        ext_in, ext_out = events.external_datasets(node.type, dict(node.config))
        sql = str(node.config.get("query") or "") if node.type in events.SQL_NODES else None
        facets = events.job_facets(meta.label, meta.description, self.code.get(node.id), sql, "TASK")
        send(self.cfg, events.run_event(
            "COMPLETE", events.node_run_id(self.run_id, node.id), self.namespace, f"{self.job}.{node.id}",
            inputs=[*ext_in, *inputs], outputs=[*outputs, *ext_out], job_facets_=facets, parent=(self.run_id, self.job)))

    def on_run_finish(self, status: str) -> None:
        send(self.cfg, events.run_event(END.get(status, "COMPLETE"), self.run_id, self.namespace, self.job))
    # No abandon(): when delivery breaks, the observer just stops. Sending FAIL would tell the lineage server the
    # pipeline failed when only lineage did.


def _factory(spec: PipelineSpec) -> LineageObserver | None:
    settings_ = lineage_settings(spec)
    return LineageObserver(destination(settings_)) if settings_.enabled else None


register_observer_factory(_factory)
