"""Fine-tune Text Classifier: learning from raw text, early stopping, reproducibility, errors, cancellation,
pickling and bundles, the node's default timeout, export. Uses the tiny local model (conftest), no download."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import structlog

from olympia.config import settings
from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.core.registry import NODE_META, node_timeout
from olympia.schemas.pipeline import PipelineSpec
from olympia.sdk.node import node_spec

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from olympia.nodes.hf import TextClassifierHandler
from olympia.nodes.hf_finetune_core import _HFTextClassifier

GOOD = ["good", "great", "fun", "loved", "brilliant", "wonderful", "best"]
BAD = ["bad", "awful", "boring", "hated", "terrible", "worst", "dull"]
FAST = {"epochs": 8, "learning_rate": 5e-3, "batch_size": 8, "warmup_ratio": 0.0}


def _reviews(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n):
        positive = i % 2 == 0
        rows.append({"review": f"the movie was {' '.join(rng.choice(GOOD if positive else BAD, 2))}", "stars": i % 5})
        labels.append("pos" if positive else "neg")
    return pd.DataFrame(rows), pd.Series(labels)


def _ctx(config: dict, inputs: list, cancelled: bool = False) -> ExecutionContext:
    return ExecutionContext(node_id="ft", node_type="hf_text_classifier", config=config, inputs=inputs, run_id="r",
                            cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)


def _cfg(model: Path, **extra: object) -> dict:
    return {"text_col": "review", "model": str(model), **FAST, **extra}


def test_learns_from_raw_text(tiny_text_model):
    Xtr, ytr = _reviews(80, 1)
    Xte, yte = _reviews(40, 2)
    res = TextClassifierHandler()(_ctx(_cfg(tiny_text_model), [Xtr, ytr, None, None]))
    model = res.outputs[0]
    assert list(model.classes_) == ["neg", "pos"]
    assert (model.predict(Xte) == yte.to_numpy()).mean() > 0.9
    assert np.allclose(model.predict_proba(Xte).sum(axis=1), 1)
    assert res.metrics["epochs_trained"] == 8 and "Classes: neg, pos" in res.preview.summary


def test_early_stopping_keeps_the_best_epoch(tiny_text_model):
    Xtr, ytr = _reviews(80, 1)
    Xv, yv = _reviews(30, 3)
    res = TextClassifierHandler()(_ctx(_cfg(tiny_text_model, epochs=30, early_stopping_rounds=2), [Xtr, ytr, Xv, yv]))
    model = res.outputs[0]
    best = min(h["val_loss"] for h in model.history_)
    assert model.n_epochs_ == model.best_epoch_ + 2 < 30
    loss = torch.nn.functional.cross_entropy(torch.tensor(np.log(model.predict_proba(Xv))),
                                             torch.tensor(np.searchsorted(model.classes_, yv.to_numpy())))
    assert float(loss) == pytest.approx(best, rel=1e-4) and res.metrics["best_val_loss"] == pytest.approx(best)


def test_reproducible_and_leaves_global_rng_alone(tiny_text_model):
    Xtr, ytr = _reviews(40, 1)
    state = torch.get_rng_state()
    a = _HFTextClassifier("review", str(tiny_text_model), epochs=2, learning_rate=5e-3).fit(Xtr, ytr)
    b = _HFTextClassifier("review", str(tiny_text_model), epochs=2, learning_rate=5e-3).fit(Xtr, ytr)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(a.predict_proba(Xtr), b.predict_proba(Xtr))


def test_clean_errors(tiny_text_model, tmp_path):
    Xtr, ytr = _reviews(20, 1)
    with pytest.raises(ValueError, match="Text column 'text' isn't in the features"):
        _HFTextClassifier(model_name=str(tiny_text_model), epochs=1).fit(Xtr, ytr)
    with pytest.raises(ValueError, match="single class"):
        _HFTextClassifier("review", str(tiny_text_model), epochs=1).fit(Xtr, ytr.map(lambda _: "pos"))
    with pytest.raises(ValueError, match="classes the training target lacks"):
        _HFTextClassifier("review", str(tiny_text_model), epochs=1).fit(Xtr, ytr, eval_set=(Xtr, ytr.replace("pos", "meh")))
    with pytest.raises(ValueError, match="Couldn't load the model"):
        _HFTextClassifier("review", str(tmp_path / "nowhere"), epochs=1).fit(Xtr, ytr)


def test_stop_interrupts_fine_tuning(tiny_text_model):
    Xtr, ytr = _reviews(40, 1)
    with pytest.raises(RuntimeError, match="cancelled"):
        TextClassifierHandler()(_ctx(_cfg(tiny_text_model), [Xtr, ytr, None, None], cancelled=True))


def test_pickles_saves_and_bundles_need_transformers(tiny_text_model, tmp_path):
    from transformers import AutoModelForSequenceClassification

    from olympia.serving.bundle import feature_schema, requirements_for
    Xtr, ytr = _reviews(40, 1)
    model = TextClassifierHandler()(_ctx(_cfg(tiny_text_model, epochs=2), [Xtr, ytr, None, None])).outputs[0]
    assert "_on_step" not in model.__dict__
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_proba(Xtr), model.predict_proba(Xtr))
    reqs, needs_olympia = requirements_for(model)
    names = {r.split("==")[0].lower() for r in reqs}
    assert {"torch", "transformers"} <= names and needs_olympia
    model.save_pretrained(tmp_path / "hf")
    assert AutoModelForSequenceClassification.from_pretrained(tmp_path / "hf").config.id2label == {0: "neg", 1: "pos"}
    schema = {f["name"]: f for f in feature_schema(_reviews(60, 4)[0])}
    assert schema["review"]["kind"] == "text" and schema["review"]["example"] == "Example text"  # never a real review
    assert schema["stars"]["kind"] == "number"


def test_slow_nodes_declare_a_longer_default_timeout(monkeypatch):
    monkeypatch.setattr(settings, "node_timeout_s", 300)
    assert node_timeout("hf_text_classifier", None) == 3600
    assert node_timeout("hf_text_classifier", 60) == 60  # the node's own setting wins
    assert node_timeout("imputer", None) == 300 and node_timeout("not_a_node", None) == 300
    assert node_spec(NODE_META["hf_text_classifier"])["timeout_s"] == 3600
    assert node_spec(NODE_META["imputer"])["timeout_s"] is None


def test_export_is_self_contained():
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "s", "type": "train_val_test", "position": {"x": 0, "y": 0}, "config": {}},
        {"id": "m", "type": "hf_text_classifier", "position": {"x": 1, "y": 0}, "config": {"text_col": "review", "early_stopping_rounds": 1}},
    ], "edges": [{"id": f"e{p}", "source": "s", "target": "m", "source_port": p, "target_port": p} for p in range(4)]})
    code = pipeline_to_python(spec)
    assert "class _HFTextClassifier(ClassifierMixin, BaseEstimator):" in code and "from olympia" not in code
    assert "model_m.fit(X_train_s, y_train_s, eval_set=(X_val_s, y_val_s))" in code
    assert "model_name='distilbert/distilbert-base-uncased'" in code and "patience=1" in code


def test_a_deployed_fine_tuned_model_takes_raw_text(tiny_text_model, tmp_path, monkeypatch):
    import uuid

    from fastapi.testclient import TestClient

    from olympia.main import app
    from olympia.runtime.engine import run_spec
    from olympia.serving import endpoints
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    X, y = _reviews(60, 5)
    X.assign(label=y).to_csv(tmp_path / "reviews.csv", index=False)
    spec = PipelineSpec.model_validate({"name": "sentiment", "nodes": [
        {"id": "csv", "type": "csv_loader", "position": {"x": 0, "y": 0}, "config": {"path": str(tmp_path / "reviews.csv")}},
        {"id": "sel", "type": "col_selector", "position": {"x": 0, "y": 0}, "config": {"cols": "review,label", "mode": "include"}},
        {"id": "tt", "type": "train_test", "position": {"x": 0, "y": 0}, "config": {"target_col": "label"}},
        {"id": "ft", "type": "hf_text_classifier", "position": {"x": 0, "y": 0}, "config": _cfg(tiny_text_model)},
    ], "edges": [{"id": "a", "source": "csv", "target": "sel"}, {"id": "b", "source": "sel", "target": "tt"},
                 {"id": "c", "source": "tt", "target": "ft"}, {"id": "d", "source": "tt", "target": "ft", "source_port": 1, "target_port": 1}]})
    run_id, events = str(uuid.uuid4()), []
    assert run_spec(spec, run_id, events.append, lambda: False, tmp_path / "cache" / run_id) == "completed", events[-3:]
    client = TestClient(app)
    try:
        b = client.post("/api/serving/bundles", json={"name": "sentiment", "spec": spec.model_dump(), "run_id": run_id, "node_id": "ft"})
        assert b.status_code == 200, b.text
        b = b.json()
        # requests are raw CSV rows: the Column Selector is replayed, then the model reads the review text
        assert [(f["name"], f["kind"]) for f in b["features"]] == [("review", "text"), ("stars", "number")] and b["needs_olympia"]
        assert b["preprocessing_replayed"] == ["Column Selector"] and b["preprocessing_verified"]
        assert client.post(f"/api/serving/endpoints/{b['slug']}").json()["running"]
        rows = [{"review": "the movie was brilliant fun", "stars": 4}, {"review": "the movie was awful and dull", "stars": 1}]
        res = client.post(f"/api/serving/endpoints/{b['slug']}/predict", json={"rows": rows}).json()
        assert res["status"] == 200, res
        assert res["response"]["predictions"] == ["pos", "neg"]
    finally:
        endpoints.stop_all()
