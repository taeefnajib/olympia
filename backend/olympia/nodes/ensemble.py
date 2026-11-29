from pydantic import BaseModel
from typing import Literal
import numpy as np
import pandas as pd

from olympia.nodes.export import EXPORT
from olympia.sdk import Port, node, ui
from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.schemas.artifacts import ModelPreview


class _VotingEnsemble:
    """Wraps pre-fitted estimators for soft/hard voting."""
    def __init__(self, estimators: list, voting: str = "soft", weights: list | None = None):
        self.estimators = estimators
        self.voting = voting
        self.weights = weights

    @property
    def classes_(self) -> np.ndarray | None:
        """The members' classes (they must agree, which the node checks); None for members without classes."""
        classes = getattr(self.estimators[0], "classes_", None)
        return None if classes is None else np.asarray(classes)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        classes = self.classes_
        if self.voting == "soft" and all(hasattr(e, "predict_proba") for e in self.estimators):
            best = np.argmax(self.predict_proba(X), axis=1)
            return best if classes is None else classes[best]
        preds = np.array([e.predict(X) for e in self.estimators])
        if classes is None:  # members without classes: integer labels, as before
            return np.apply_along_axis(lambda col: np.bincount(col.astype(int)).argmax(), axis=0, arr=preds)
        # majority vote per sample (ties: the first class), for any label type
        votes = (preds[:, :, None] == classes[None, None, :]).sum(axis=0)
        return classes[np.argmax(votes, axis=1)]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probas = np.array([e.predict_proba(X) for e in self.estimators])
        if self.weights:
            w = np.array(self.weights[:len(self.estimators)], dtype=float)
            w /= w.sum()
            return np.average(probas, axis=0, weights=w)
        return probas.mean(axis=0)

    def __repr__(self) -> str:
        names = [type(e).__name__ for e in self.estimators]
        return f"VotingEnsemble(models={names}, voting={self.voting})"


@node(
    "voting", label="Voting Classifier", category="ensemble",
    description="Combine up to 5 models by voting — connect at least 2, unused inputs are ignored",
    inputs=[Port("model_1", "model"), Port("model_2", "model"), Port("model_3", "model", optional=True), Port("model_4", "model", optional=True), Port("model_5", "model", optional=True)],
    outputs=[Port("model", "model")],
    fields={
        "voting": ui(),
        "weights": ui("Weights (comma-sep, one per connected model)"),
    },
    code=EXPORT["voting"],
)
class VotingHandler:
    class Config(BaseModel):
        voting: Literal["hard", "soft"] = "soft"
        weights: str = ""

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        cfg = self.Config(**ctx.config)
        models = [ctx.inputs[i] for i in range(min(5, len(ctx.inputs))) if ctx.inputs[i] is not None]
        if len(models) < 2:
            raise ValueError("Voting ensemble requires at least 2 connected model inputs")
        weights = [float(w) for w in cfg.weights.split(",") if w.strip()] if cfg.weights.strip() else None
        labels = [list(getattr(m, "classes_", [])) for m in models]
        if any(lab != labels[0] for lab in labels):
            raise ValueError(f"The models were trained on different classes ({[lab[:5] for lab in labels]}); "
                             "connect models trained on the same target")
        ensemble = _VotingEnsemble(models, voting=cfg.voting, weights=weights)
        ctx.logger.info("Voting ensemble created", voting=cfg.voting, n_models=len(models))
        return HandlerResult(outputs=[ensemble], preview=ModelPreview(summary=repr(ensemble)))


class _StackingEnsemble:
    """Stacking ensemble: base models predict, meta-learner combines their outputs."""
    def __init__(self, base_models: list, meta_model):
        self.base_models = base_models
        self.meta_model = meta_model
        self._fitted = False

    @property
    def classes_(self) -> np.ndarray | None:
        classes = getattr(self.meta_model, "classes_", None)
        return None if classes is None else np.asarray(classes)

    def _meta_features(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        for m in self.base_models:
            if hasattr(m, "predict_proba"):
                parts.append(m.predict_proba(X))
            else:
                parts.append(m.predict(X).reshape(-1, 1))
        return np.hstack(parts)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_StackingEnsemble":
        meta_X = self._meta_features(X)
        self.meta_model.fit(meta_X, y)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise ValueError(
                "Stacking meta-learner is not fitted — connect X_train and y_train to the Stacking node."
            )
        return self.meta_model.predict(self._meta_features(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise ValueError(
                "Stacking meta-learner is not fitted — connect X_train and y_train to the Stacking node."
            )
        if hasattr(self.meta_model, "predict_proba"):
            return self.meta_model.predict_proba(self._meta_features(X))
        raise AttributeError("meta_model does not support predict_proba")

    def __repr__(self) -> str:
        names = [type(m).__name__ for m in self.base_models]
        status = "fitted" if self._fitted else "unfitted"
        return f"StackingEnsemble(base={names}, meta={type(self.meta_model).__name__}, {status})"


@node(
    "stacking", label="Stacking Ensemble", category="ensemble",
    description="Stack up to 5 base models with a meta-learner — connect at least 2 models plus X_train and y_train to fit the meta-learner",
    inputs=[Port("model_1", "model"), Port("model_2", "model"), Port("model_3", "model", optional=True), Port("model_4", "model", optional=True), Port("model_5", "model", optional=True), Port("X_train", "X_train"), Port("y_train", "y_train")],
    outputs=[Port("model", "model")],
    fields={
        "meta": ui("Meta Learner"),
        "cv": ui("CV Folds"),
    },
    code=EXPORT["stacking"],
)
class StackingHandler:
    class Config(BaseModel):
        meta: Literal["LogisticRegression", "LinearRegression"] = "LogisticRegression"
        cv: int = 5

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        cfg = self.Config(**ctx.config)
        # Ports 0-4: base models (some may be None/unconnected)
        models = [ctx.inputs[i] for i in range(min(5, len(ctx.inputs))) if ctx.inputs[i] is not None]
        if len(models) < 2:
            raise ValueError("Stacking ensemble requires at least 2 connected model inputs")

        # Ports 5 and 6: X_train and y_train — required to fit the meta-learner
        X_train = ctx.inputs[5] if len(ctx.inputs) > 5 else None
        y_train = ctx.inputs[6] if len(ctx.inputs) > 6 else None
        if X_train is None or y_train is None:
            raise ValueError(
                "Stacking requires X_train (port 6) and y_train (port 7) to fit the meta-learner. "
                "Connect them from your split node."
            )

        if cfg.meta == "LogisticRegression":
            from sklearn.linear_model import LogisticRegression
            meta = LogisticRegression(max_iter=200)
        else:
            from sklearn.linear_model import LinearRegression
            meta = LinearRegression()

        ensemble = _StackingEnsemble(models, meta)
        ctx.logger.info("Fitting stacking meta-learner", meta=cfg.meta, samples=len(X_train), n_models=len(models))
        ensemble.fit(X_train, y_train)
        ctx.logger.info("Stacking ensemble ready", n_models=len(models))
        return HandlerResult(outputs=[ensemble], preview=ModelPreview(summary=repr(ensemble)))


@node(
    "blending", label="Blending Node", category="ensemble",
    description="Blend predictions from up to 5 models — connect at least 2, unused inputs are ignored",
    inputs=[Port("model_1", "model"), Port("model_2", "model"), Port("model_3", "model", optional=True), Port("model_4", "model", optional=True), Port("model_5", "model", optional=True)],
    outputs=[Port("model", "model")],
    fields={
        "method": ui(widget="select", options=["mean", "weighted_mean", "rank_avg"]),
    },
    export_note="Not implemented yet.",
    available=False, unavailable_reason="Not implemented yet (roadmap phase 1).",
)
class BlendingHandler:
    class Config(BaseModel):
        method: str = 'mean'

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        raise NotImplementedError("Not implemented yet (roadmap phase 1).")

