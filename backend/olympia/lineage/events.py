"""OpenLineage events for Olympia runs, as plain JSON (no client library): pure builders and the dataset mapping.

A pipeline run is a parent job (``<pipeline>``); each node is a child job (``<pipeline>.<node id>``) whose run
carries a ``parent`` facet. Datasets are the real sources and sinks (files, SQL connections, cloud storage, APIs,
Airbyte streams, saved models) plus each node output, named ``<node id>.<port>`` in the pipeline's namespace, so
a lineage UI draws the workflow as connected jobs. Tables carry their schema and row count; each node job carries
its exported Python (``sourceCode``) and, for SQL nodes, the query.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

PRODUCER = "https://github.com/taeefnajib/olympia"
SPEC = "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent"
FACETS = "https://openlineage.io/spec/facets"

FILE_SOURCES = {"csv_loader", "excel_loader", "json_loader", "parquet_loader", "model_loader", "transformer_load"}
FILE_SINKS = {"csv_export", "model_saver", "onnx_export", "transformer_save", "report_gen"}
SQL_NODES = {"db_connector", "duckdb_sql"}


def _facet(name: str, version: str, **body: Any) -> dict[str, Any]:
    return {"_producer": PRODUCER, "_schemaURL": f"{FACETS}/{version}/{name}.json#/$defs/{name}", **body}


def now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def node_run_id(run_id: str, node_id: str) -> str:
    """A stable UUID for one node's run inside a pipeline run (OpenLineage run ids are UUIDs)."""
    base = uuid.UUID(run_id) if _is_uuid(run_id) else uuid.uuid5(uuid.NAMESPACE_URL, run_id)
    return str(uuid.uuid5(base, node_id))


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def run_uuid(run_id: str) -> str:
    return run_id if _is_uuid(run_id) else str(uuid.uuid5(uuid.NAMESPACE_URL, run_id))


def dataset(namespace: str, name: str, facets: dict[str, Any] | None = None, output_facets: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"namespace": namespace, "name": name, "facets": facets or {}}
    if output_facets:
        out["outputFacets"] = output_facets
    return out


def table_facets(df: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """(dataset facets: the schema; output facets: the row count) for a DataFrame, else empty."""
    import pandas as pd
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if not isinstance(df, pd.DataFrame):
        return {}, {}
    fields = [{"name": str(c), "type": str(t)} for c, t in df.dtypes.items()]
    return ({"schema": _facet("SchemaDatasetFacet", "1-1-1", fields=fields)},
            {"outputStatistics": _facet("OutputStatisticsOutputDatasetFacet", "1-0-2", rowCount=len(df))})


def file_dataset(path: str) -> dict[str, Any]:
    """A local file or a URL (s3://bucket/key -> namespace s3://bucket, name key), per OpenLineage's naming."""
    text = str(path).strip()
    if "://" in text:
        parts = urlsplit(text)
        return dataset(f"{parts.scheme}://{parts.netloc}", parts.path.lstrip("/") or "/")
    return dataset("file", os.path.abspath(os.path.expanduser(text)).replace("\\", "/"))


def _connection_type(name: str) -> str:
    from olympia.connectors.store import ConnectionError_, get_connection
    try:
        return str(get_connection(name)["type"]) if name else "connection"
    except ConnectionError_:
        return "connection"


def external_datasets(node_type: str, config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(inputs, outputs) outside the pipeline for one node, from its config."""
    c = {k: v for k, v in config.items() if isinstance(v, (str, int, float, bool))}
    path = str(c.get("path") or "").strip()
    conn = str(c.get("connection") or "").strip()
    if node_type in FILE_SOURCES and path:
        return [file_dataset(path)], []
    if node_type in FILE_SINKS and path:
        return [], [file_dataset(path)]
    if node_type == "dataset_snapshot":
        return [], [file_dataset(os.path.join(str(c.get("folder") or "."), str(c.get("name") or "snapshot")))]
    if node_type == "storage_loader" and path:
        return [file_dataset(path) if "://" in path else dataset(f"storage://{conn or 'connection'}", path)], []
    if node_type == "db_connector":
        query = str(c.get("query") or "")
        return [dataset(f"{_connection_type(conn)}://{conn or 'connection'}", f"query/{hashlib.sha256(query.encode()).hexdigest()[:12]}")], []
    if node_type == "api_fetch":
        return [dataset(f"http_api://{conn or 'connection'}", path or "/")], []
    if node_type == "saas_fetch":
        return [dataset(f"{_connection_type(conn)}://{conn or 'connection'}", str(c.get("resource") or "resource"))], []
    if node_type == "airbyte_source":
        return [dataset(f"airbyte://{conn or 'connection'}", str(c.get("stream") or "stream"))], []
    if node_type == "feast_features":
        repo = str(c.get("repo_path") or "")
        wanted = str(c.get("feature_service") or "") or str(c.get("features") or "")
        return [dataset(f"feast://{os.path.abspath(repo).replace(chr(92), '/')}", wanted or "features")], []
    if node_type in ("batch_predict", "endpoint_requests"):
        return [dataset("olympia-model://local", str(c.get("model") or "model"))], []
    return [], []


def job_facets(label: str, description: str, code: str | None, sql: str | None, kind: str) -> dict[str, Any]:
    facets: dict[str, Any] = {
        "jobType": _facet("JobTypeJobFacet", "2-0-3", processingType="BATCH", integration="OLYMPIA", jobType=kind),
        "documentation": _facet("DocumentationJobFacet", "1-0-1", description=f"{label}: {description}" if description else label),
    }
    if code:
        facets["sourceCode"] = _facet("SourceCodeJobFacet", "1-0-1", language="python", sourceCode=code)
    if sql:
        facets["sql"] = _facet("SQLJobFacet", "1-0-1", query=sql)
    return facets


def run_event(event_type: str, run_id: str, namespace: str, job: str, *, inputs: list[dict[str, Any]] | None = None,
              outputs: list[dict[str, Any]] | None = None, job_facets_: dict[str, Any] | None = None,
              parent: tuple[str, str] | None = None, event_time: str | None = None) -> dict[str, Any]:
    """One OpenLineage RunEvent. ``parent`` is (parent run id, parent job name) in the same namespace."""
    run_facets: dict[str, Any] = {}
    if parent:
        run_facets["parent"] = _facet("ParentRunFacet", "1-0-1", run={"runId": parent[0]}, job={"namespace": namespace, "name": parent[1]})
    return {
        "eventType": event_type, "eventTime": event_time or now(), "producer": PRODUCER, "schemaURL": SPEC,
        "run": {"runId": run_id, "facets": run_facets},
        "job": {"namespace": namespace, "name": job, "facets": job_facets_ or {}},
        "inputs": inputs or [], "outputs": outputs or [],
    }
