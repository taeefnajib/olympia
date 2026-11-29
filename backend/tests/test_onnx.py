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
    assert report["verified"] == 1.0 and outputs == ["probabilities"]  # text labels can't be a PyTorch tensor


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
    voting = _VotingEnsemble([lr, LogisticRegression(C=0.1).fit(X, y)], "soft")
    with pytest.raises(ValueError, match="doesn't support _VotingEnsemble"):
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
