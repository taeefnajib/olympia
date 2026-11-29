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


# ---- fine-tuning ---------------------------------------------------------------------------------------

FINETUNE_INPUTS = [Port("X_train", "X_train"), Port("y_train", "y_train"), Port("X_val", "X_val", optional=True),
                   Port("y_val", "y_val", optional=True)]


@node(
    "hf_text_classifier", label="Fine-tune Text Classifier", category="model",
    description="Fine-tune a Hugging Face transformer (DistilBERT, BERT, RoBERTa, ...) to classify a text column",
    inputs=FINETUNE_INPUTS, outputs=[Port("model", "model")],
    fields={
        "text_col": ui("Text column", help="The column of X the model reads; other columns are ignored"),
        "model": ui("Base model", mono=True, help="A Hugging Face Hub id or a local folder. The first use downloads it to "
                                                   "~/.cache/huggingface; private or gated models read HF_TOKEN from the environment"),
        "revision": ui("Revision", mono=True, help="A commit hash, tag or branch of the Hub model. Empty = latest"),
        "epochs": ui("Epochs", min=1, help="Passes over the training texts (2-4 is typical)"),
        "batch_size": ui("Batch size", min=1),
        "learning_rate": ui("Learning rate", min=1e-7, step=1e-5, help="2e-5 to 5e-5 is typical for fine-tuning"),
        "weight_decay": ui("Weight decay", min=0, step=0.01),
        "warmup_ratio": ui("Warmup", min=0, max=0.5, step=0.05, help="Fraction of the steps over which the learning rate ramps up"),
        "max_length": ui("Max tokens", min=8, help="Longer texts are truncated; shorter is much faster"),
        "early_stopping_rounds": ui("Early stopping rounds", min=0,
                                    help="Stop when the loss on the connected X_val/y_val hasn't improved for this many epochs, "
                                         "and keep the best epoch's weights. 0 = off"),
        "device": ui("Device", help="auto uses a GPU when PyTorch sees one: much faster. Only cpu runs are reproducible bit for bit"),
        "random_state": ui("Random seed"),
    },
    code=EXPORT["hf_text_classifier"],
    timeout_s=3600,
)
class TextClassifierHandler:
    class Config(BaseModel):
        text_col: str = "text"
        model: str = "distilbert/distilbert-base-uncased"
        revision: str = ""
        epochs: int = Field(3, ge=1, le=100)
        batch_size: int = Field(16, ge=1, le=1024)
        learning_rate: float = Field(2e-5, gt=0)
        weight_decay: float = Field(0.01, ge=0)
        warmup_ratio: float = Field(0.1, ge=0, le=0.5)
        max_length: int = Field(128, ge=8, le=8192)
        early_stopping_rounds: int = Field(0, ge=0)
        device: Literal["cpu", "auto", "cuda"] = "cpu"
        random_state: int = 42

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        from olympia.nodes.boosting import _fit
        from olympia.nodes.hf_finetune_core import _HFTextClassifier
        from olympia.schemas.artifacts import ModelPreview
        require()
        cfg = self.Config(**ctx.config)
        X = ctx.inputs[0] if ctx.inputs else None
        if X is not None and (others := [str(c) for c in X.columns if c != cfg.text_col]):
            ctx.logger.warning(f"Only {cfg.text_col!r} is used; ignoring {len(others)} other column(s): {', '.join(others[:5])}")
        model = _HFTextClassifier(text_col=cfg.text_col, model_name=cfg.model, revision=cfg.revision, epochs=cfg.epochs,
                                  batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
                                  warmup_ratio=cfg.warmup_ratio, max_length=cfg.max_length, patience=cfg.early_stopping_rounds,
                                  device=cfg.device, random_state=cfg.random_state)
        ctx.logger.info(f"Loading {cfg.model}" + (f" at {cfg.revision}" if cfg.revision else "")
                        + " (the first use downloads it from the Hugging Face Hub). A new classification head is added "
                          "and trained along with the pretrained weights")
        shown = {"next": 0.0}

        def on_step(record: dict[str, float]) -> bool:
            if "train_loss" in record:
                extra = (f", val loss {record['val_loss']:.4f}, val accuracy {record['val_accuracy']:.3f}"
                         if "val_loss" in record else "")
                ctx.logger.info(f"Epoch {int(record['epoch'])}: train loss {record['train_loss']:.4f}{extra}")
            elif record["step"] / record["steps"] >= shown["next"]:
                ctx.logger.info(f"Step {int(record['step'])} of {int(record['steps'])} (epoch {int(record['epoch'])})")
                shown["next"] = record["step"] / record["steps"] + 0.05
            return not ctx.cancelled()

        model._on_step = on_step  # not a parameter: clone() and pickling drop it
        try:
            fitted, _ = _fit(ctx, model, cfg.early_stopping_rounds, lambda m, X, y, Xv, yv, r: m.fit(X, y, eval_set=(Xv, yv)))
        finally:
            model.__dict__.pop("_on_step", None)
        history = fitted.history_
        last = history[-1]
        metrics = {"epochs_trained": float(len(history)), "train_loss": float(last["train_loss"])}
        lines = [f"Fine-tuned {cfg.model} for {len(history)} of {cfg.epochs} epochs; final train loss {last['train_loss']:.4f}",
                 f"Classes: {', '.join(str(c) for c in fitted.classes_[:10])}"]
        if "val_loss" in last:
            metrics.update(val_loss=float(last["val_loss"]), val_accuracy=float(last["val_accuracy"]))
        if fitted.best_epoch_ is not None:
            best = history[fitted.best_epoch_ - 1]
            metrics.update(best_epoch=float(fitted.best_epoch_), best_val_loss=float(best["val_loss"]))
            lines.append(f"Early stopping kept epoch {fitted.best_epoch_} (validation loss {best['val_loss']:.4f})")
        n_params = sum(int(p.numel()) for p in fitted.model_.parameters())
        lines.append(f"{type(fitted.model_).__name__}: {n_params:,} parameters")
        return HandlerResult(outputs=[fitted], preview=ModelPreview(summary="\n".join(lines)), metrics=metrics)
