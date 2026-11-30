"""Export templates for the built-in nodes, keyed by node type. Node definitions pick theirs with
``code=EXPORT["<type>"]`` so the export decision stays declared on the node itself.

Templates are pure functions of the node's values (see olympia/core/codegen.py for what they receive) and
mirror the node's handler: the exported script must compute what Olympia computed.
"""
from olympia.nodes.export import airbyte_io, batch, calibration, feast_io, data, drift, evaluate, gates, io, models, llm_io, neural, onnx_io, series, stats, text
from olympia.nodes.export.common import Template

EXPORT: dict[str, Template] = {**data.EXPORT, **models.EXPORT, **evaluate.EXPORT, **io.EXPORT, **calibration.EXPORT, **stats.EXPORT, **neural.EXPORT, **text.EXPORT, **onnx_io.EXPORT, **llm_io.EXPORT, **series.EXPORT, **gates.EXPORT, **drift.EXPORT, **batch.EXPORT, **feast_io.EXPORT, **airbyte_io.EXPORT}

__all__ = ["EXPORT", "Template"]
