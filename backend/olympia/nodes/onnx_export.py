"""ONNX Export node (optional extra ``olympia-backend[onnx]``): write a trained model as ONNX and prove the file
predicts what the model predicts. The work is in ``nodes/onnx_core.py`` (copied verbatim into exports)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from pydantic import BaseModel, Field

from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.export import EXPORT
from olympia.nodes.onnx_core import _olympia_onnx_export
from olympia.schemas.artifacts import MetricsPreview
from olympia.sdk import Port, node, ui

INSTALL_HINT = "ONNX export needs skl2onnx and ONNX Runtime. Run: pip install 'olympia-backend[onnx]' (in backend/: uv sync --extra onnx)"


@node(
    "onnx_export", reusable=False, label="ONNX Export", category="deploy",
    description="Save a trained model as ONNX for any runtime (C#, Java, JavaScript, mobile, ONNX Runtime) and check it",
    inputs=[Port("model", "model"), Port("features", "dataset")], outputs=[Port("report", "report")],
    fields={
        "path": ui("Save path"),
        "rows": ui("Rows to check", min=1, help="Rows of the connected features run through the ONNX file and the model"),
        "tolerance": ui("Tolerance", min=0, step=0.00001,
                        help="Largest difference allowed (absolute for probabilities, relative for regression) for verified = 1"),
    },
    code=EXPORT["onnx_export"],
)
class OnnxExportHandler:
    class Config(BaseModel):
        path: str = Field("model.onnx", min_length=1)
        rows: int = Field(200, ge=1, le=1_000_000)
        tolerance: float = Field(1e-4, ge=0)

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        if importlib.util.find_spec("skl2onnx") is None or importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError(INSTALL_HINT)
        cfg = self.Config(**ctx.config)
        model = ctx.inputs[0] if ctx.inputs else None
        X = ctx.inputs[1] if len(ctx.inputs) > 1 else None
        if model is None or X is None:
            raise ValueError("Connect a trained model and the features it takes (X_test from a split works)")
        ctx.logger.info(f"Converting {type(model).__name__} to ONNX")
        report = _olympia_onnx_export(model, X, cfg.path, cfg.rows, cfg.tolerance)
        where = Path(cfg.path).resolve()
        ctx.logger.info(f"Saved {where} ({report['size_kb']:g} KB): input 'input' with {int(report['features'])} features")
        if report["verified"]:
            ctx.logger.info(f"Checked on {int(report['rows_checked'])} rows: largest difference {report['max_difference']:.2e}")
        else:
            ctx.logger.warning(f"The ONNX file differs from the model by up to {report['max_difference']:.2e} "
                               f"(tolerance {cfg.tolerance:g}) on {int(report['rows_checked'])} rows")
        if report.get("label_agreement", 1.0) < 1.0:
            ctx.logger.warning(f"Predicted labels agree on {report['label_agreement']:.1%} of the rows (ties at a class boundary)")
        return HandlerResult(outputs=[report], preview=MetricsPreview(values=report), metrics=report)
