"""Hugging Face Transformers nodes (optional extra ``olympia-backend[transformers]``): Text Embeddings.

The work is done by the self-contained helpers in ``nodes/hf_core.py`` (copied verbatim into exports); this
module adds the config, progress logs and cancellation.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Literal

from pydantic import BaseModel, Field

from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.export import EXPORT
from olympia.nodes.hf_core import _olympia_embedding_table
from olympia.sdk import Port, node, ui
from olympia.utils.dataframes import preview_dataframe

INSTALL_HINT = ("Hugging Face Transformers isn't installed. Run: pip install 'olympia-backend[transformers]' "
                "(in backend/: uv sync --extra transformers)")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def require() -> None:
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
        raise RuntimeError(INSTALL_HINT)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()  # the node logs its own progress; bars would only clutter the worker's stderr


@node(
    "embedding", label="Text Embeddings", category="feature",
    description="Turn a text column into embedding vectors with a Hugging Face model (MiniLM, BGE, E5, ...)",
    inputs=[Port("dataset", "dataset")], outputs=[Port("dataset", "dataset")],
    fields={
        "col": ui("Text column"),
        "model": ui("Model", mono=True, help="A Hugging Face Hub id or a local folder. The first use downloads it to "
                                              "~/.cache/huggingface; private or gated models read HF_TOKEN from the environment"),
        "revision": ui("Revision", mono=True, help="A commit hash, tag or branch of the Hub model. Pin one so results "
                                                    "can't change when the model is updated. Empty = latest"),
        "pooling": ui("Pooling", help="mean averages the token vectors (right for sentence-transformers models); "
                                      "cls takes the first token's"),
        "normalize": ui("Normalize", help="Scale each vector to length 1, so dot products are cosine similarities"),
        "max_length": ui("Max tokens", min=8, help="Longer texts are truncated"),
        "batch_size": ui("Batch size", min=1),
        "prefix": ui("Column prefix", help="Columns are named <prefix>_0, <prefix>_1, ..."),
        "keep_text": ui("Keep text column"),
        "device": ui("Device", help="auto uses a GPU when PyTorch sees one"),
    },
    code=EXPORT["embedding"],
)
class EmbeddingHandler:
    class Config(BaseModel):
        col: str = "text"
        model: str = DEFAULT_MODEL
        revision: str = ""
        pooling: Literal["mean", "cls"] = "mean"
        normalize: bool = True
        max_length: int = Field(256, ge=8, le=8192)
        batch_size: int = Field(32, ge=1, le=4096)
        prefix: str = Field("emb", min_length=1)
        keep_text: bool = False
        device: Literal["cpu", "auto", "cuda"] = "cpu"

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        require()
        cfg = self.Config(**ctx.config)
        df = ctx.inputs[0]
        if df is None:
            raise ValueError("Connect a dataset with a text column")
        if cfg.col in df.columns and (missing := int(df[cfg.col].isna().sum())):
            ctx.logger.warning(f"{missing} rows have no text; they are embedded as empty strings")
        ctx.logger.info(f"Loading {cfg.model}" + (f" at {cfg.revision}" if cfg.revision else "")
                        + " (the first use downloads it from the Hugging Face Hub)")
        step = max(cfg.batch_size, len(df) // 10)
        shown = {"next": step}

        def on_batch(done: int, total: int) -> None:
            if ctx.cancelled():
                raise RuntimeError(f"Embedding stopped after {done} of {total} rows: the run was cancelled")
            if done >= shown["next"] or done == total:
                ctx.logger.info(f"Embedded {done:,} of {total:,} rows")
                shown["next"] = done + step

        out = _olympia_embedding_table(df, cfg.col, cfg.model, cfg.revision, cfg.pooling, cfg.normalize, cfg.batch_size,
                                       cfg.max_length, cfg.device, cfg.prefix, cfg.keep_text, on_batch)
        dim = len(out.columns) - len(df.columns) + (0 if cfg.keep_text else 1)
        ctx.logger.info(f"{dim} dimensions per text")
        return HandlerResult(outputs=[out], preview=preview_dataframe(out), metrics={"rows": float(len(out)), "dimensions": float(dim)})
