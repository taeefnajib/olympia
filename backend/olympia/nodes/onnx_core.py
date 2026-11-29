"""ONNX export (optional extra ``olympia-backend[onnx]``).

``_olympia_onnx_export`` is copied verbatim into exported scripts (``core/export_helpers.py``), so the script
writes the same file and runs the same check. Keep it self-contained: standard imports only, inside the body.
"""
from __future__ import annotations


def _olympia_onnx_export(model, X, path, rows=200, tolerance=1e-4):
    """Write a fitted model to ``path`` as ONNX, then run the file with ONNX Runtime on up to ``rows`` rows of
    ``X`` and compare with the model. Returns a report of numbers (``verified`` is 1 when the largest difference
    is within ``tolerance``: absolute for probabilities, relative for regression predictions).

    Every file has the same interface: one float input ``input`` of shape (rows, features) in ``X``'s column
    order, and the outputs ``label`` (class values; regression: ``variable``) and ``probabilities`` (one column
    per class, in ``classes`` order). The feature names and classes are stored in the file's metadata.
    """
    import io
    import json
    import os

    import numpy as np
    import onnx
    import onnxruntime as ort
    import pandas as pd

    X = pd.DataFrame(X)
    bad = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    if bad:
        raise ValueError(f"ONNX export needs numeric features; encode {bad[:5]} first (One-Hot or Label Encoder)")
    if X.empty:
        raise ValueError("Connect the features the model takes (e.g. X_test) so the export can be checked; this table is empty")
    n_features = X.shape[1]
    sample = X.head(int(rows)).to_numpy(dtype=np.float32)
    is_classifier = hasattr(model, "predict_proba") and hasattr(model, "classes_")
    classes = [c.item() if hasattr(c, "item") else c for c in getattr(model, "classes_", [])] if is_classifier else []
    name = type(model).__name__
    threshold = None
    if name == "FixedThresholdClassifier":  # Decision Threshold: the inner model's probabilities, another cut-off
        if len(classes) != 2 or model.response_method not in ("auto", "predict_proba"):
            raise ValueError("ONNX export supports decision thresholds on predicted probabilities of two classes")
        positive = model.pos_label if model.pos_label is not None else classes[1]
        threshold = (float(model.threshold), classes.index(positive), next(c for c in classes if c != positive), positive)

    def rename(proto, old, new):
        for node in proto.graph.node:
            node.input[:] = [new if i == old else i for i in node.input]
            node.output[:] = [new if o == old else o for o in node.output]
        for value in list(proto.graph.input) + list(proto.graph.output):
            if value.name == old:
                value.name = new

    def without_zipmap(proto):
        """CatBoost returns probabilities as a list of dicts (ZipMap): expose the tensor before it instead."""
        for node in list(proto.graph.node):
            if node.op_type == "ZipMap":
                tensor, mapped = node.input[0], node.output[0]
                proto.graph.node.remove(node)
                for out in list(proto.graph.output):
                    if out.name == mapped:
                        proto.graph.output.remove(out)
                proto.graph.node.append(onnx.helper.make_node("Identity", [tensor], ["probabilities"]))
                proto.graph.output.append(onnx.helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [None, len(classes)]))
        return proto

    if hasattr(model, "module_") and hasattr(model, "mean_"):  # Olympia's PyTorch networks (_TorchMLP...)
        import torch

        class Exported(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = model.module_
                self.register_buffer("mean", torch.tensor(model.mean_, dtype=torch.float32))
                self.register_buffer("scale", torch.tensor(model.scale_, dtype=torch.float32))
                numeric = is_classifier and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in classes)
                self.labels = torch.tensor(classes) if numeric else None
                self.y = (float(getattr(model, "y_mean_", 0.0)), float(getattr(model, "y_scale_", 1.0)))

            def forward(self, x):
                out = self.net((x - self.mean) / self.scale)
                if not is_classifier:
                    return out[:, 0] * self.y[1] + self.y[0]
                proba = torch.softmax(out, dim=1)
                if self.labels is None:  # text labels can't live in a PyTorch graph: probabilities only
                    return proba
                return self.labels[torch.argmax(proba, dim=1)], proba

        wrapper = Exported().eval()
        outputs = (["label", "probabilities"] if wrapper.labels is not None else ["probabilities"]) if is_classifier else ["variable"]
        buf = io.BytesIO()
        torch.onnx.export(wrapper, (torch.zeros(1, n_features),), buf, input_names=["input"], output_names=outputs,
                          dynamic_axes={k: {0: "rows"} for k in ["input", *outputs]}, opset_version=17, dynamo=False)
        proto = onnx.load_from_string(buf.getvalue())
    elif type(model).__module__.startswith("catboost"):
        tmp = f"{path}.catboost.tmp"
        model.save_model(tmp, format="onnx")
        proto = onnx.load(tmp)
        os.remove(tmp)
        rename(proto, proto.graph.input[0].name, "input")
        if is_classifier:
            proto = without_zipmap(proto)
        else:
            rename(proto, proto.graph.output[0].name, "variable")
    else:
        from skl2onnx import convert_sklearn, update_registered_converter
        from skl2onnx.common.data_types import FloatTensorType
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes,
            calculate_linear_regressor_output_shapes,
        )
        options = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
            from onnxmltools.convert.lightgbm.operator_converters.LightGbm import (
                convert_lightgbm,
            )
            from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
                convert_xgboost,
            )
            from xgboost import XGBClassifier, XGBRegressor
            update_registered_converter(XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes, convert_xgboost, options=options)
            update_registered_converter(XGBRegressor, "XGBoostXGBRegressor", calculate_linear_regressor_output_shapes, convert_xgboost)
            update_registered_converter(LGBMClassifier, "LightGbmLGBMClassifier", calculate_linear_classifier_output_shapes, convert_lightgbm, options=options)
            update_registered_converter(LGBMRegressor, "LightGbmLGBMRegressor", calculate_linear_regressor_output_shapes, convert_lightgbm, options={"split": None})
        except ImportError:  # without them, XGBoost and LightGBM models fail below with skl2onnx's message
            pass
        import copy

        from sklearn.base import is_classifier as sk_is_classifier
        converted = copy.deepcopy(model.estimator if threshold else model)  # a copy: the steps below must not change the model

        def unfrozen(est):  # FrozenEstimator only marks an estimator as fitted (Calibration, Decision Threshold)
            return est.estimator if type(est).__name__ == "FrozenEstimator" else est

        converted = unfrozen(converted)
        for calibrated in getattr(converted, "calibrated_classifiers_", []):
            calibrated.estimator = unfrozen(calibrated.estimator)
        parts = [converted, *[step for _, step in getattr(converted, "steps", [])], getattr(converted, "estimator", None)]
        parts += [getattr(c, "estimator", None) for c in getattr(converted, "calibrated_classifiers_", [])]
        parts = [p for p in parts if p is not None]
        for part in parts:  # the XGBoost converter only reads boosters with generic feature names (f0, f1, ...)
            if hasattr(part, "get_booster"):
                part.get_booster().feature_names = None
        # every classifier in the model (a pipeline's last step, a calibrated base model) returns a tensor, not ZipMap
        settings = {id(p): {"zipmap": False} for p in parts if is_classifier and sk_is_classifier(p)}
        try:
            proto = convert_sklearn(converted, initial_types=[("input", FloatTensorType([None, n_features]))],
                                    options=settings or None, target_opset={"": 17, "ai.onnx.ml": 3})
        except Exception as exc:  # skl2onnx raises many types; the message says what isn't supported
            raise ValueError(f"ONNX export doesn't support {name} ({str(exc).splitlines()[0][:200]}). Supported: scikit-learn "
                             "models, pipelines and calibrated models of them, XGBoost, LightGBM, CatBoost and Olympia's "
                             "PyTorch networks") from exc

    if threshold:  # label = positive class where its probability reaches the threshold, as scikit-learn decides
        cut, column, negative, positive = threshold
        labels = onnx.helper.make_tensor("olympia_labels", onnx.TensorProto.STRING if isinstance(positive, str) else onnx.TensorProto.INT64,
                                         [2], [str(negative).encode(), str(positive).encode()] if isinstance(positive, str) else [negative, positive])
        for out in list(proto.graph.output):
            if out.name == "label":
                proto.graph.output.remove(out)
        for node in proto.graph.node:
            node.output[:] = ["olympia_inner_label" if o == "label" else o for o in node.output]
        proto.graph.initializer.extend([
            labels, onnx.helper.make_tensor("olympia_column", onnx.TensorProto.INT64, [], [column]),
            onnx.helper.make_tensor("olympia_threshold", onnx.TensorProto.FLOAT, [], [cut])])
        proto.graph.node.extend([
            onnx.helper.make_node("Gather", ["probabilities", "olympia_column"], ["olympia_positive"], axis=1),
            onnx.helper.make_node("GreaterOrEqual", ["olympia_positive", "olympia_threshold"], ["olympia_above"]),
            onnx.helper.make_node("Cast", ["olympia_above"], ["olympia_index"], to=onnx.TensorProto.INT64),
            onnx.helper.make_node("Gather", ["olympia_labels", "olympia_index"], ["label"], axis=0)])
        proto.graph.output.insert(0, onnx.helper.make_tensor_value_info("label", labels.data_type, [None]))
    meta = {"feature_names": [str(c) for c in X.columns], "classes": classes, "producer": "Olympia", "model": name}
    for key, value in meta.items():
        proto.metadata_props.append(onnx.StringStringEntryProto(key=key, value=json.dumps(value, default=str)))
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    onnx.save(proto, path)

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = dict(zip([o.name for o in session.get_outputs()], session.run(None, {"input": sample})))
    report = {"rows_checked": float(len(sample)), "features": float(n_features), "size_kb": round(os.path.getsize(path) / 1024, 1)}
    if is_classifier:
        diff = float(np.abs(np.asarray(got["probabilities"], dtype=np.float64) - model.predict_proba(X.head(int(rows)))).max())
        if "label" in got:
            expected = np.asarray(model.predict(X.head(int(rows))))
            report["label_agreement"] = float((np.asarray(got["label"]).ravel().astype(expected.dtype) == expected).mean())
    else:
        expected = np.asarray(model.predict(X.head(int(rows))), dtype=np.float64).ravel()
        diff = float((np.abs(np.asarray(got["variable"], dtype=np.float64).ravel() - expected) / np.maximum(1.0, np.abs(expected))).max())
    report["max_difference"] = diff
    report["verified"] = float(diff <= float(tolerance))
    return report
