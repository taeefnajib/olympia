"""PyTorch neural network nodes: learning, early stopping, reproducibility, validation, cancellation, pickling, export."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import structlog

from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.nodes.neural import TorchClassifierNode, TorchConfig, TorchRegressorNode
from olympia.nodes.neural_core import _TorchMLPClassifier, _TorchMLPRegressor
from olympia.schemas.pipeline import PipelineSpec

torch = pytest.importorskip("torch")


def _ctx(config: dict, inputs: list, cancelled: bool = False) -> ExecutionContext:
    return ExecutionContext(node_id="m1", node_type="t", config=config, inputs=inputs, run_id="r",
                            cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)


def _data(n: int = 500):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 3)) * [1, 50, 0.01] + [0, 1000, 0], columns=["a", "b", "c"])  # unscaled on purpose
    y_clf = pd.Series(np.where(X["a"] + (X["b"] - 1000) / 50 > 0, "yes", "no"))
    y_reg = X["a"] * 3 + (X["b"] - 1000) / 25 + 100
    return X.iloc[:400], X.iloc[400:], y_clf.iloc[:400], y_clf.iloc[400:], y_reg.iloc[:400], y_reg.iloc[400:]


def test_classifier_learns_and_keeps_labels():
    Xtr, Xte, ytr, yte, *_ = _data()
    res = TorchClassifierNode()(_ctx({"epochs": 60}, [Xtr, ytr, None, None, None]))
    model = res.outputs[0]
    assert list(model.classes_) == ["no", "yes"]
    assert (model.predict(Xte) == yte.to_numpy()).mean() > 0.9
    proba = model.predict_proba(Xte)
    assert proba.shape == (100, 2) and np.allclose(proba.sum(axis=1), 1)
    assert res.metrics["epochs_trained"] == 60 and "Trained 60 of 60 epochs" in res.preview.summary


def test_regressor_learns_on_an_unscaled_target():
    Xtr, Xte, *_, rtr, rte = _data()
    model = TorchRegressorNode()(_ctx({"epochs": 150, "hidden_layers": "32"}, [Xtr, rtr, None, None, None])).outputs[0]
    pred = model.predict(Xte)
    assert pred.shape == (100,) and np.corrcoef(pred, rte)[0, 1] > 0.95
    assert abs(pred.mean() - rte.mean()) < 1.0


def test_early_stopping_restores_the_best_epoch():
    Xtr, Xte, ytr, yte, *_ = _data()
    res = TorchClassifierNode()(_ctx({"epochs": 2000, "learning_rate": 0.01, "early_stopping_rounds": 5},
                                     [Xtr, ytr, Xte, yte, None]))
    model = res.outputs[0]
    assert model.n_epochs_ < 2000 and model.n_epochs_ == model.best_epoch_ + 5
    best = min(h["val_loss"] for h in model.history_)
    assert res.metrics["best_val_loss"] == pytest.approx(best)
    yv = np.searchsorted(model.classes_, yte.to_numpy())
    loss = torch.nn.functional.cross_entropy(torch.tensor(np.log(model.predict_proba(Xte))), torch.tensor(yv))
    assert float(loss) == pytest.approx(best, rel=1e-4)  # the weights are the best epoch's, not the last


def test_training_is_reproducible_and_leaves_global_rng_alone():
    Xtr, Xte, ytr, *_ = _data()
    state = torch.get_rng_state()
    a = _TorchMLPClassifier(epochs=20, dropout=0.2).fit(Xtr, ytr)
    b = _TorchMLPClassifier(epochs=20, dropout=0.2).fit(Xtr, ytr)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(a.predict_proba(Xte), b.predict_proba(Xte))
    c = _TorchMLPClassifier(epochs=20, dropout=0.2, random_state=7).fit(Xtr, ytr)
    assert not np.array_equal(a.predict_proba(Xte), c.predict_proba(Xte))


def test_clean_errors_for_bad_inputs():
    Xtr, _, ytr, *_ = _data()
    with pytest.raises(ValueError, match="numeric features"):
        _TorchMLPClassifier(epochs=1).fit(Xtr.assign(city="x"), ytr)
    with pytest.raises(ValueError, match="missing values"):
        _TorchMLPClassifier(epochs=1).fit(Xtr.assign(a=np.nan), ytr)
    with pytest.raises(ValueError, match="single class"):
        _TorchMLPClassifier(epochs=1).fit(Xtr, ytr.map(lambda _: "no"))
    with pytest.raises(ValueError, match="Hidden layers"):
        TorchConfig(hidden_layers="64,abc")
    with pytest.raises(ValueError, match="diverged"):
        _TorchMLPRegressor(epochs=5, learning_rate=1e6, optimizer="sgd").fit(Xtr, Xtr["a"] * 1e3)


def test_cancellation_stops_training_and_is_not_a_result():
    Xtr, _, ytr, *_ = _data()
    with pytest.raises(RuntimeError, match="cancelled"):
        TorchClassifierNode()(_ctx({"epochs": 1000}, [Xtr, ytr, None, None, None], cancelled=True))


def test_models_pickle_clone_and_cross_validate():
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    from olympia.serving.bundle import requirements_for
    Xtr, Xte, ytr, *_ = _data()
    model = TorchClassifierNode()(_ctx({"epochs": 10}, [Xtr, ytr, None, None, None])).outputs[0]
    assert "_on_epoch" not in model.__dict__
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_proba(Xte), model.predict_proba(Xte))
    assert clone(model).get_params()["epochs"] == 10
    assert cross_val_score(_TorchMLPClassifier(epochs=5), Xtr, ytr, cv=2).mean() > 0.5
    reqs, needs_olympia = requirements_for(model)
    assert any(r.startswith("torch==") for r in reqs) and needs_olympia


def test_missing_torch_gives_the_install_hint(monkeypatch):
    import olympia.nodes.neural as neural
    monkeypatch.setattr(neural.importlib.util, "find_spec", lambda name: None)
    Xtr, _, ytr, *_ = _data()
    with pytest.raises(RuntimeError, match=r"olympia-backend\[torch\]"):
        TorchClassifierNode()(_ctx({}, [Xtr, ytr, None, None, None]))


def test_export_is_self_contained():
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "s", "type": "train_val_test", "position": {"x": 0, "y": 0}, "config": {}},
        {"id": "m", "type": "torch_mlp_reg", "position": {"x": 1, "y": 0}, "config": {"early_stopping_rounds": 3}},
    ], "edges": [{"id": f"e{p}", "source": "s", "target": "m", "source_port": p, "target_port": p} for p in range(4)]})
    code = pipeline_to_python(spec)
    assert "class _TorchMLP(BaseEstimator):" in code and "class _TorchMLPRegressor(RegressorMixin, _TorchMLP):" in code
    assert "_TorchMLPClassifier" not in code and "import olympia" not in code and "from olympia" not in code
    assert "model_m.fit(X_train_s, y_train_s, eval_set=(X_val_s, y_val_s))" in code and "patience=3" in code
