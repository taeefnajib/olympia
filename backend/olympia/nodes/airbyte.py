"""Airbyte Source: one stream of any Airbyte source as a table, through an `airbyte` connection.

PyAirbyte runs in Airbyte's own environment (``olympia.isolated``); ``_olympia_airbyte_read`` in
``nodes/airbyte_core.py`` is the job and the export.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.export import EXPORT
from olympia.sdk import Port, node, ui
from olympia.utils.dataframes import preview_dataframe


@node(
    "airbyte_source", reusable=False, label="Airbyte Source", category="data",
    description="Read a stream from any Airbyte source (APIs, SaaS apps, databases) through an Airbyte connection",
    outputs=[Port("dataset", "dataset")],
    fields={
        "connection": ui("Connection", widget="connection", connector="airbyte"),
        "stream": ui("Stream", widget="resource", connection_field="connection",
                     help="The source's streams are listed once Airbyte is set up; until then, type the stream's name"),
        "max_records": ui("Max records", min=0, help="Keep at most this many rows. 0 = all"),
    },
    code=EXPORT["airbyte_source"],
    timeout_s=1800,
)
class AirbyteSourceHandler:
    class Config(BaseModel):
        connection: str = ""
        stream: str = ""
        max_records: int = Field(0, ge=0)

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        from olympia.connectors.airbyte import AirbyteConfig, run_action
        from olympia.connectors.store import resolve_connection
        cfg = self.Config(**ctx.config)
        if not cfg.connection:
            raise ValueError("Choose an Airbyte connection (create one under Connections → APIs & SaaS)")
        if not cfg.stream.strip():
            raise ValueError("Name the stream to read")
        _, conn = resolve_connection(cfg.connection)
        if not isinstance(conn, AirbyteConfig):
            raise ValueError(f"{cfg.connection!r} isn't an Airbyte connection")  # noqa: TRY004  (a user error: ValueError by convention)
        ctx.logger.info(f"{conn.source} via {cfg.connection!r}: reading {cfg.stream.strip()} (PyAirbyte installs the connector on first use)")
        outputs, result = run_action(conn, "read", ctx.logger.info, ctx.cancelled, stream=cfg.stream.strip(), max_records=cfg.max_records)
        df = outputs["dataset"]
        ctx.logger.info(f"{len(df):,} rows, {len(df.columns)} columns in {result.get('seconds', 0)} s")
        return HandlerResult(outputs=[df], preview=preview_dataframe(df), metrics={"rows": float(len(df))})
