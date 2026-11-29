"""PyTorch neural network nodes (optional extra ``olympia-backend[torch]``): a classifier and a regressor.

The estimators live in ``nodes/neural_core.py`` (copied verbatim into exports). This module adds the config,
the live per-epoch logs, cancellation and the summary.
"""
from __future__ import annotations

import importlib.util
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.boosting import MODEL_INPUTS, _fit
from olympia.nodes.export import EXPORT
from olympia.nodes.neural_core import _TorchMLP, _TorchMLPClassifier, _TorchMLPRegressor
from olympia.schemas.artifacts import ModelPreview
from olympia.sdk import Port, node, ui

INSTALL_HINT = "PyTorch isn't installed. Run: pip install 'olympia-backend[torch]' (in backend/: uv sync --extra torch)"


class TorchConfig(BaseModel):
    hidden_layers: str = "64,32"
    activation: Literal["relu", "gelu", "tanh", "leaky_relu"] = "relu"
    dropout: float = Field(0.0, ge=0, lt=1)
    epochs: int = Field(100, ge=1, le=100_000)
    batch_size: int = Field(64, ge=1)
    learning_rate: float = Field(0.001, gt=0)
    weight_decay: float = Field(0.0, ge=0)
    optimizer: Literal["adam", "adamw", "sgd"] = "adam"
    early_stopping_rounds: int = Field(0, ge=0)
    standardize: bool = True
    device: Literal["cpu", "auto", "cuda"] = "cpu"
    random_state: int = 42

    @field_validator("hidden_layers")
    @classmethod
    def _layers(cls, v: str) -> str:
        sizes = [s.strip() for s in v.split(",") if s.strip()]
        if not sizes or not all(s.isdigit() and int(s) > 0 for s in sizes):
            raise ValueError("Hidden layers must be positive whole numbers separated by commas, like 64,32")
        return ",".join(sizes)


FIELDS = {
    "hidden_layers": ui("Hidden layers", help="Units per hidden layer, comma-separated (64,32 = two layers)"),
    "activation": ui("Activation"),
    "dropout": ui("Dropout", min=0, max=0.95, step=0.05, help="Fraction of units dropped during training (0 = off)"),
    "epochs": ui("Epochs", min=1, help="Passes over the training data"),
    "batch_size": ui("Batch size", min=1),
    "learning_rate": ui("Learning rate", min=0.000001, step=0.0005),
    "weight_decay": ui("Weight decay", min=0, step=0.0001, help="L2 penalty on the weights"),
    "optimizer": ui("Optimizer", help="SGD uses momentum 0.9"),
    "early_stopping_rounds": ui("Early stopping rounds", min=0,
                                help="Stop when the loss on the connected X_val/y_val hasn't improved for this many epochs, "
                                     "and keep the best weights. 0 = off"),
    "standardize": ui("Standardize features", help="Scale features with the training mean and standard deviation; "
                                                   "networks train poorly on unscaled inputs"),
    "device": ui("Device", help="auto uses a GPU when PyTorch sees one. Only cpu runs are reproducible bit for bit"),
    "random_state": ui("Random seed"),
}


def _estimator(cfg: TorchConfig, cls: type[_TorchMLP]) -> _TorchMLP:
    return cls(hidden_layers=cfg.hidden_layers, activation=cfg.activation, dropout=cfg.dropout, epochs=cfg.epochs,
               batch_size=cfg.batch_size, learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
               optimizer=cfg.optimizer, patience=cfg.early_stopping_rounds, standardize=cfg.standardize,
               device=cfg.device, random_state=cfg.random_state)


def _eval_fit(model: Any, X: Any, y: Any, Xv: Any, yv: Any, rounds: int) -> None:
    model.fit(X, y, eval_set=(Xv, yv))


def _train(ctx: ExecutionContext, cfg: TorchConfig, cls: type[_TorchMLP]) -> HandlerResult:
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(INSTALL_HINT)
    model = _estimator(cfg, cls)
    every = max(1, cfg.epochs // 10)

    def on_epoch(record: dict[str, float]) -> bool:
        epoch = int(record["epoch"])
        if epoch == 1 or epoch % every == 0 or epoch == cfg.epochs:
            val = f", val loss {record['val_loss']:.5f}" if "val_loss" in record else ""
            ctx.logger.info(f"Epoch {epoch}/{cfg.epochs}: train loss {record['train_loss']:.5f}{val}")
        return not ctx.cancelled()

    model._on_epoch = on_epoch  # type: ignore[attr-defined]  # not a parameter: clone() and pickling drop it
    try:
        fitted, preview = _fit(ctx, model, cfg.early_stopping_rounds, _eval_fit)
    finally:
        model.__dict__.pop("_on_epoch", None)
    history = fitted.history_  # tuned: the search's best estimator, refitted (without live logs)
    last = history[-1]
    metrics = {"epochs_trained": float(len(history)), "train_loss": float(last["train_loss"])}
    lines = [f"Trained {len(history)} of {cfg.epochs} epochs; final train loss {last['train_loss']:.5f}"]
    if "val_loss" in last:
        metrics["val_loss"] = float(last["val_loss"])
        lines.append(f"Final validation loss {last['val_loss']:.5f}")
    if fitted.best_epoch_ is not None:
        best = history[fitted.best_epoch_ - 1]
        metrics.update(best_epoch=float(fitted.best_epoch_), best_val_loss=float(best["val_loss"]))
        lines.append(f"Early stopping kept epoch {fitted.best_epoch_} (validation loss {best['val_loss']:.5f})")
        ctx.logger.info(lines[-1])
    n_params = sum(int(p.numel()) for p in fitted.module_.parameters())
    lines.append(f"Network: {fitted.module_} ({n_params:,} parameters)")
    return HandlerResult(outputs=[fitted], preview=ModelPreview(summary="\n".join(lines) + f"\n\n{preview.summary}"), metrics=metrics)


@node("torch_mlp", label="Neural Network (PyTorch)", category="model",
      description="Feed-forward neural network trained with PyTorch: dropout, AdamW, early stopping, GPU (classification)",
      inputs=MODEL_INPUTS, outputs=[Port("model", "model")], fields=FIELDS, code=EXPORT["torch_mlp"])
class TorchClassifierNode:
    Config = TorchConfig

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        return _train(ctx, self.Config(**ctx.config), _TorchMLPClassifier)


@node("torch_mlp_reg", label="Neural Network Regressor (PyTorch)", category="model",
      description="Feed-forward neural network trained with PyTorch: dropout, AdamW, early stopping, GPU (regression)",
      inputs=MODEL_INPUTS, outputs=[Port("model", "model")], fields=FIELDS, code=EXPORT["torch_mlp_reg"])
class TorchRegressorNode:
    Config = TorchConfig

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        return _train(ctx, self.Config(**ctx.config), _TorchMLPRegressor)
