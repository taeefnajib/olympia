"""Export template: ONNX Export. ``_olympia_onnx_export`` is copied verbatim into the script by codegen, so the
script writes the same file and runs the same check."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines

V = dict[str, Any]


def onnx_export(v: V) -> str:
    r = v["out_report"]
    return lines(
        f"{r} = _olympia_onnx_export({v['in_model']}, {v['in_features']}, {v['path']!r}, rows={int(v['rows'])}, tolerance={v['tolerance']})",
        f"print({r})")


EXPORT: dict[str, Template] = {"onnx_export": onnx_export}
