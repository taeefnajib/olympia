"""ONNX Export: every supported model family converts, and the file predicts what the model predicts; one
interface for all files; unsupported models and inputs fail with a clear message; export."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import structlog

from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.schemas.pipeline import PipelineSpec

pytest.importorskip("skl2onnx")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from olympia.nodes.onnx_export import OnnxExportHandler


def _ctx(config: dict, inputs: list) -> ExecutionContext:
    return ExecutionContext(node_id="ox", node_type="onnx_export", config=config, inputs=inputs, run_id="r",
                            cache_dir=Path("."), logger=structlog.get_logger())


def _data(labels=(0, 1)):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)) * [1, 10, 100, 0.1] + [0, 50, 0, 0], columns=["a", "b", "c", "d"])
    y_clf = pd.Series(np.where(X["a"] + (X["b"] - 50) / 10 > 0, labels[1], labels[0]))
    y_reg = X["a"] * 3 + X["c"] / 20 + 500
    return X, y_clf, y_reg


def _classifiers():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    from olympia.nodes.neural_core import _TorchMLPClassifier
    return {
        "log_reg": LogisticRegression(), "rf": RandomForestClassifier(30, random_state=0),
        "xgb": XGBClassifier(n_estimators=30), "lgbm": LGBMClassifier(n_estimators=30, verbose=-1),
        "catboost": CatBoostClassifier(iterations=30, verbose=False, allow_writing_files=False),
        "calibrated": CalibratedClassifierCV(RandomForestClassifier(10, random_state=0), cv=3),
        "pipeline": make_pipeline(StandardScaler(), LogisticRegression()),
        "torch_mlp": _TorchMLPClassifier(epochs=10),
    }


def _regressors():
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor

    from olympia.nodes.neural_core import _TorchMLPRegressor
    return {"ridge": Ridge(), "gb_reg": GradientBoostingRegressor(n_estimators=30, random_state=0),
            "xgb_reg": XGBRegressor(n_estimators=30), "lgbm_reg": LGBMRegressor(n_estimators=30, verbose=-1),
            "catboost_reg": CatBoostRegressor(iterations=30, verbose=False, allow_writing_files=False),
            "torch_mlp_reg": _TorchMLPRegressor(epochs=20)}


@pytest.mark.parametrize("name", list(_classifiers()))
def test_classifiers_convert_and_match(name, tmp_path):
    pytest.importorskip("torch") if name == "torch_mlp" else None
    X, y, _ = _data()
    model = _classifiers()[name].fit(X, y)
    path = tmp_path / f"{name}.onnx"
    res = OnnxExportHandler()(_ctx({"path": str(path)}, [model, X]))
    report = res.outputs[0]
    assert report["verified"] == 1.0 and report["max_difference"] < 1e-4 and report["rows_checked"] == 200
    assert report.get("label_agreement", 1.0) > 0.99
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["input"]
    assert [o.name for o in session.get_outputs()] == ["label", "probabilities"]
    _, proba = session.run(None, {"input": X.tail(5).to_numpy(np.float32)})
    np.testing.assert_allclose(proba, model.predict_proba(X.tail(5)), atol=1e-4)
    if name == "xgb":
        assert model.get_booster().feature_names == ["a", "b", "c", "d"]  # converted as a copy: the model is untouched
    meta = {p.key: json.loads(p.value) for p in onnx.load(str(path)).metadata_props if p.key in ("feature_names", "classes", "producer")}
    assert meta["feature_names"] == ["a", "b", "c", "d"] and meta["classes"] == [0, 1] and meta["producer"] == "Olympia"


@pytest.mark.parametrize("name", list(_regressors()))
def test_regressors_convert_and_match(name, tmp_path):
    pytest.importorskip("torch") if name == "torch_mlp_reg" else None
    X, _, y = _data()
    model = _regressors()[name].fit(X, y)
    path = tmp_path / f"{name}.onnx"
    report = OnnxExportHandler()(_ctx({"path": str(path)}, [model, X])).outputs[0]
    assert report["verified"] == 1.0 and "label_agreement" not in report
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == ["variable"]


def test_text_labels(tmp_path):
    from sklearn.ensemble import RandomForestClassifier
    X, y, _ = _data(labels=("no", "yes"))
    model = RandomForestClassifier(20, random_state=0).fit(X, y)
    report = OnnxExportHandler()(_ctx({"path": str(tmp_path / "rf.onnx")}, [model, X])).outputs[0]
    assert report["verified"] == 1.0 and report["label_agreement"] == 1.0
    label, _ = ort.InferenceSession(str(tmp_path / "rf.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": X.head(3).to_numpy(np.float32)})
    assert set(label) <= {"no", "yes"}
    torch = pytest.importorskip("torch")  # noqa: F841
    from olympia.nodes.neural_core import _TorchMLPClassifier
    net = _TorchMLPClassifier(epochs=5).fit(X, y)
    report = OnnxExportHandler()(_ctx({"path": str(tmp_path / "nn.onnx")}, [net, X])).outputs[0]
    outputs = [o.name for o in ort.InferenceSession(str(tmp_path / "nn.onnx"), providers=["CPUExecutionProvider"]).get_outputs()]
    assert report["verified"] == 1.0 and report["label_agreement"] == 1.0 and outputs == ["label", "probabilities"]


def test_clean_errors(tmp_path):
    from sklearn.linear_model import LogisticRegression

    from olympia.nodes.ensemble import _VotingEnsemble
    X, y, _ = _data()
    lr = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="numeric features"):
        OnnxExportHandler()(_ctx({"path": str(tmp_path / "m.onnx")}, [lr, X.assign(city="x")]))
    with pytest.raises(ValueError, match="empty"):
        OnnxExportHandler()(_ctx({"path": str(tmp_path / "m.onnx")}, [lr, X.head(0)]))
    with pytest.raises(ValueError, match="Connect a trained model"):
        OnnxExportHandler()(_ctx({"path": str(tmp_path / "m.onnx")}, [lr, None]))
    from sklearn.feature_selection import SelectKBest
    with pytest.raises(ValueError, match="isn't a trained model"):
        OnnxExportHandler()(_ctx({"path": str(tmp_path / "s.onnx")}, [SelectKBest(k=2).fit(X, y), X]))
    voting = _VotingEnsemble([lr, SelectKBest(k=2).fit(X, y)], "soft")
    with pytest.raises(ValueError, match="needs every model to predict probabilities"):
        OnnxExportHandler()(_ctx({"path": str(tmp_path / "v.onnx")}, [voting, X]))


def test_a_mismatch_is_reported_not_hidden(tmp_path):
    from sklearn.linear_model import LogisticRegression
    X, y, _ = _data()
    report = OnnxExportHandler()(_ctx({"path": str(tmp_path / "m.onnx"), "tolerance": 0.0},
                                      [LogisticRegression().fit(X, y), X])).outputs[0]
    assert report["verified"] == (1.0 if report["max_difference"] == 0 else 0.0)


def test_missing_extra_gives_the_install_hint(monkeypatch):
    from olympia.nodes import onnx_export
    monkeypatch.setattr(onnx_export.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match=r"olympia-backend\[onnx\]"):
        OnnxExportHandler()(_ctx({}, [None, None]))


def test_export_is_self_contained():
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "s", "type": "train_test", "position": {"x": 0, "y": 0}, "config": {}},
        {"id": "m", "type": "rf", "position": {"x": 0, "y": 0}, "config": {}},
        {"id": "o", "type": "onnx_export", "position": {"x": 0, "y": 0}, "config": {"path": "out/rf.onnx", "rows": 50}},
    ], "edges": [{"id": "a", "source": "s", "target": "m"}, {"id": "b", "source": "s", "target": "m", "source_port": 1, "target_port": 1},
                 {"id": "c", "source": "m", "target": "o"}, {"id": "d", "source": "s", "target": "o", "source_port": 2, "target_port": 1}]})
    code = pipeline_to_python(spec)
    assert "def _olympia_onnx_export(" in code and "from olympia" not in code
    assert "report_o = _olympia_onnx_export(model_m, X_test_s, 'out/rf.onnx', rows=50, tolerance=0.0001)" in code


@pytest.mark.parametrize("labels", [(0, 1), ("no", "yes")])
def test_olympia_calibration_and_decision_threshold_wrappers(labels, tmp_path):
    """Probability Calibration (FrozenEstimator on a validation set) and Decision Threshold convert too; the
    threshold is rebuilt in the graph, so labels follow it rather than the inner model's 0.5."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.frozen import FrozenEstimator
    from sklearn.model_selection import FixedThresholdClassifier
    X, y, _ = _data(labels)
    rf = RandomForestClassifier(20, random_state=0).fit(X, y)
    calibrated = CalibratedClassifierCV(FrozenEstimator(rf)).fit(X, y)
    assert OnnxExportHandler()(_ctx({"path": str(tmp_path / "cal.onnx")}, [calibrated, X])).outputs[0]["verified"] == 1.0
    tuned = FixedThresholdClassifier(FrozenEstimator(rf), threshold=0.2).fit(X, y)
    assert (tuned.predict(X) != rf.predict(X)).any()  # the threshold matters on this data
    report = OnnxExportHandler()(_ctx({"path": str(tmp_path / "thr.onnx")}, [tuned, X])).outputs[0]
    assert report["verified"] == 1.0 and report["label_agreement"] == 1.0


def _check(model, X, tmp_path, name):
    report = OnnxExportHandler()(_ctx({"path": str(tmp_path / f"{name}.onnx")}, [model, X])).outputs[0]
    assert report["verified"] == 1.0, report
    assert report.get("label_agreement", 1.0) == 1.0, report
    return report


def test_statsmodels(tmp_path):
    pytest.importorskip("statsmodels")
    from olympia.nodes.stats import _StatsLogit, _StatsOLS
    X, y, r = _data()
    _check(_StatsOLS(cov_type="HC3").fit(X, r), X, tmp_path, "ols")
    _check(_StatsOLS(add_constant=False).fit(X, r), X, tmp_path, "ols_noconst")
    _check(_StatsLogit().fit(X[["a", "b"]], y), X[["a", "b"]], tmp_path, "logit")


@pytest.mark.parametrize("estimator", ["lgbm", "xgboost", "rf", "extra_tree", "lrl1"])
def test_automl(estimator, tmp_path):
    pytest.importorskip("flaml")
    from flaml import AutoML
    X, y, r = _data(labels=("no", "yes"))
    clf = AutoML()
    clf.fit(X, y, task="classification", time_budget=2, estimator_list=[estimator], verbose=0, mlflow_logging=False, seed=0)
    _check(clf, X, tmp_path, f"automl_{estimator}")
    if estimator == "lgbm":
        reg = AutoML()
        reg.fit(X, r, task="regression", time_budget=2, estimator_list=["lgbm"], verbose=0, mlflow_logging=False, seed=0)
        _check(reg, X, tmp_path, "automl_reg")


@pytest.mark.parametrize(("voting", "weights"), [("soft", None), ("soft", [3, 1, 1]), ("hard", None)])
@pytest.mark.parametrize("labels", [(0, 1), ("no", "yes")])
def test_voting(voting, weights, labels, tmp_path):
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    from olympia.nodes.ensemble import _VotingEnsemble
    X, y, _ = _data(labels)
    members = [LogisticRegression().fit(X, y), DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y),
               LGBMClassifier(n_estimators=10, verbose=-1).fit(X, y)]
    ensemble = _VotingEnsemble(members, voting=voting, weights=weights)
    assert set(ensemble.predict(X)) <= set(labels)  # class values, not positions
    _check(ensemble, X, tmp_path, f"vote_{voting}")


def test_stacking(tmp_path):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

    from olympia.nodes.ensemble import _StackingEnsemble
    X, y, r = _data(labels=("no", "yes"))
    clf = _StackingEnsemble([RandomForestClassifier(10, random_state=0).fit(X, y), LogisticRegression().fit(X, y)],
                            LogisticRegression(max_iter=200)).fit(X, y)
    _check(clf, X, tmp_path, "stack_clf")
    reg = _StackingEnsemble([RandomForestRegressor(10, random_state=0).fit(X, r), Ridge().fit(X, r)], LinearRegression()).fit(X, r)
    _check(reg, X, tmp_path, "stack_reg")


def test_fine_tuned_text_classifier(tiny_text_model, tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from olympia.nodes.hf_finetune_core import _HFTextClassifier
    rng = np.random.default_rng(0)
    good, bad = ["good", "great", "fun", "loved"], ["bad", "awful", "boring", "dull"]
    X = pd.DataFrame({"review": [f"the movie was {rng.choice(good if i % 2 else bad)}" for i in range(40)], "n": range(40)})
    y = np.where(np.arange(40) % 2, "pos", "neg")
    model = _HFTextClassifier("review", str(tiny_text_model), epochs=2, learning_rate=5e-3).fit(X, y)
    report = _check(model, X, tmp_path, "text")
    assert report["features"] == 1.0 and (tmp_path / "text_tokenizer" / "tokenizer.json").exists()
    session = ort.InferenceSession(str(tmp_path / "text.onnx"), providers=["CPUExecutionProvider"])
    inputs = json.loads(session.get_modelmeta().custom_metadata_map["inputs"])
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / "text_tokenizer")
    # every training text has the same length, so nothing here was padded: the graph must still use the mask
    texts = ["great", "the movie was great fun and the plot was not boring", "awful"]
    for batch in ([texts[0]], [texts[1]], texts):
        enc = tokenizer(batch, padding=True, return_tensors="np")
        label, proba = session.run(None, {k: enc[k].astype(np.int64) for k in inputs})
        np.testing.assert_allclose(proba, model.predict_proba(pd.DataFrame({"review": batch})), atol=1e-5)
        assert list(label) == list(model.predict(pd.DataFrame({"review": batch})))


def test_voting_node_rejects_models_with_different_classes():
    from sklearn.linear_model import LogisticRegression

    from olympia.nodes.ensemble import VotingHandler
    X, y, _ = _data()
    a, b = LogisticRegression().fit(X, y), LogisticRegression().fit(X, y.map({0: "no", 1: "yes"}))
    with pytest.raises(ValueError, match="different classes"):
        VotingHandler()(ExecutionContext(node_id="v", node_type="voting", config={}, inputs=[a, b], run_id="r",
                                         cache_dir=Path("."), logger=structlog.get_logger()))
