"""ONNX export (optional extra ``olympia-backend[onnx]``).

The ``_olympia_onnx_*`` functions are copied verbatim into exported scripts (``core/export_helpers.py``), so the
script writes the same file and runs the same check. Keep them self-contained: standard imports only, inside.
"""
from __future__ import annotations


def _olympia_onnx_relabel(proto, labels):
    """Make the graph's ``label`` output ``labels[argmax(probabilities)]``: class values for graphs that only
    know class positions (encoded labels, PyTorch, ensembles)."""
    import numpy as np
    from onnx import TensorProto, helper
    if all(isinstance(c, str) for c in labels):
        tensor = helper.make_tensor("olympia_classes", TensorProto.STRING, [len(labels)], [c.encode() for c in labels])
    elif all(isinstance(c, (bool, int, np.integer)) for c in labels):
        tensor = helper.make_tensor("olympia_classes", TensorProto.INT64, [len(labels)], [int(c) for c in labels])
    else:
        tensor = helper.make_tensor("olympia_classes", TensorProto.FLOAT, [len(labels)], [float(c) for c in labels])
    for out in list(proto.graph.output):
        if out.name == "label":
            proto.graph.output.remove(out)
    for node in proto.graph.node:  # an inner label output stays in the graph, unused
        node.output[:] = ["olympia_inner_label" if o == "label" else o for o in node.output]
    proto.graph.initializer.append(tensor)
    proto.graph.node.extend([helper.make_node("ArgMax", ["probabilities"], ["olympia_argmax"], axis=1, keepdims=0),
                             helper.make_node("Gather", ["olympia_classes", "olympia_argmax"], ["label"], axis=0)])
    proto.graph.output.insert(0, helper.make_tensor_value_info("label", tensor.data_type, [None]))
    return proto


def _olympia_onnx_graph(model, n_features):
    """The model as an ONNX graph with Olympia's interface: one float input ``input`` (rows x ``n_features``)
    and the outputs ``label`` + ``probabilities`` (classifiers; one column per class, in ``classes_`` order) or
    ``variable`` (regressors). Wrappers, AutoML and ensembles are converted through the models inside them."""
    import copy
    import io
    import os
    import tempfile

    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    name = type(model).__name__
    raw = getattr(model, "classes_", None)
    classes = [c.item() if hasattr(c, "item") else c for c in (list(raw) if raw is not None else [])]
    is_classifier = hasattr(model, "predict_proba") and bool(classes)

    def part(proto, prefix, source="input"):
        """``proto`` with every name prefixed, reading ``source`` instead of its input, to share one graph."""
        proto = onnx.compose.add_prefix(proto, prefix)
        for node in proto.graph.node:
            node.input[:] = [source if i == prefix + "input" else i for i in node.input]
        return proto

    def assemble(parts, nodes, initializers, outputs):
        opsets = {}
        for p in parts:
            for o in p.opset_import:
                opsets[o.domain] = max(opsets.get(o.domain, 0), o.version)
        graph = helper.make_graph([n for p in parts for n in p.graph.node] + nodes, "olympia",
                                  [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])], outputs,
                                  [t for p in parts for t in p.graph.initializer] + initializers)
        proto = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()])
        proto.ir_version = max(p.ir_version for p in parts)
        return proto

    def member_graphs(members):
        graphs = []
        for i, member in enumerate(members):
            try:
                graphs.append(part(_olympia_onnx_graph(member, n_features), f"m{i}_"))
            except ValueError as exc:
                raise ValueError(f"Model {i + 1} of the ensemble ({type(member).__name__}) can't be converted: {exc}") from exc
        return graphs

    if name == "FrozenEstimator":  # only marks an estimator as fitted (Calibration, Decision Threshold)
        return _olympia_onnx_graph(model.estimator, n_features)

    if name == "FixedThresholdClassifier":  # Decision Threshold: the inner model's probabilities, another cut-off
        if len(classes) != 2 or model.response_method not in ("auto", "predict_proba"):
            raise ValueError("ONNX export supports decision thresholds on predicted probabilities of two classes")
        proto = _olympia_onnx_graph(model.estimator, n_features)
        positive = model.pos_label if model.pos_label is not None else classes[1]
        negative = next(c for c in classes if c != positive)
        proto = _olympia_onnx_relabel(proto, [negative, positive])
        # olympia_classes is [negative, positive]: replace the argmax by "positive probability >= threshold"
        proto.graph.node.remove(next(n for n in proto.graph.node if n.output[0] == "olympia_argmax"))
        proto.graph.initializer.extend([helper.make_tensor("olympia_column", TensorProto.INT64, [], [classes.index(positive)]),
                                        helper.make_tensor("olympia_threshold", TensorProto.FLOAT, [], [float(model.threshold)])])
        proto.graph.node.extend([
            helper.make_node("Gather", ["probabilities", "olympia_column"], ["olympia_positive"], axis=1),
            helper.make_node("GreaterOrEqual", ["olympia_positive", "olympia_threshold"], ["olympia_above"]),
            helper.make_node("Cast", ["olympia_above"], ["olympia_argmax"], to=TensorProto.INT64)])
        return proto

    if name in ("_StatsOLS", "_StatsLogit"):  # statsmodels: the same linear model, as scikit-learn would hold it
        from sklearn.linear_model import LinearRegression, LogisticRegression
        if name == "_StatsOLS":
            shell = LinearRegression()
            shell.coef_, shell.intercept_ = np.asarray(model.coef_, dtype=float), float(model.intercept_)
        else:
            shell = LogisticRegression()
            shell.coef_, shell.intercept_, shell.classes_ = model.coef_, model.intercept_, model.classes_
        shell.n_features_in_ = n_features
        return _olympia_onnx_graph(shell, n_features)

    if type(model).__module__.startswith("flaml"):  # AutoML: the best model it found (it works on encoded labels)
        inner = getattr(getattr(model, "model", None), "estimator", None)
        if inner is None:
            raise ValueError("This AutoML search has no trained model")
        proto = _olympia_onnx_graph(inner, n_features)
        return _olympia_onnx_relabel(proto, classes) if is_classifier else proto

    if name == "_VotingEnsemble":
        members = list(model.estimators)
        if not all(hasattr(m, "predict_proba") for m in members):
            raise ValueError("ONNX export of a Voting ensemble needs every model to predict probabilities")
        graphs = member_graphs(members)
        weights = np.asarray(model.weights[:len(members)] if model.weights else [1.0] * len(members), dtype=float)
        weights = weights / weights.sum()
        nodes, inits = [], []
        for i, w in enumerate(weights):
            inits.append(helper.make_tensor(f"olympia_w{i}", TensorProto.FLOAT, [], [float(w)]))
            nodes.append(helper.make_node("Mul", [f"m{i}_probabilities", f"olympia_w{i}"], [f"olympia_p{i}"]))
        nodes.append(helper.make_node("Sum", [f"olympia_p{i}" for i in range(len(members))], ["probabilities"]))
        outputs = [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, len(classes)])]
        proto = _olympia_onnx_relabel(assemble(graphs, nodes, inits, outputs), classes)
        if model.voting != "soft":  # hard voting: the class most models predict (ties: the first class)
            proto.graph.node.remove(next(n for n in proto.graph.node if n.output[0] == "olympia_argmax"))
            text = all(isinstance(c, str) for c in classes)
            proto.graph.initializer.extend([helper.make_tensor("olympia_axis", TensorProto.INT64, [1], [1]),
                                            helper.make_tensor("olympia_positions", TensorProto.INT64, [len(classes)], range(len(classes)))])
            if text and not any(o.domain == "ai.onnx.ml" for o in proto.opset_import):
                proto.opset_import.append(helper.make_opsetid("ai.onnx.ml", 2))
            for i in range(len(members)):
                if text:  # Equal can't compare strings: each model's label -> its class position first
                    proto.graph.node.append(helper.make_node(
                        "LabelEncoder", [f"m{i}_label"], [f"olympia_c{i}"], domain="ai.onnx.ml",
                        keys_strings=list(classes), values_int64s=list(range(len(classes))), default_int64=-1))
                    compare = [f"olympia_l{i}", "olympia_positions"]
                    source = f"olympia_c{i}"
                else:
                    compare, source = [f"olympia_l{i}", "olympia_classes"], f"m{i}_label"
                proto.graph.node.extend([
                    helper.make_node("Unsqueeze", [source, "olympia_axis"], [f"olympia_l{i}"]),
                    helper.make_node("Equal", compare, [f"olympia_e{i}"]),
                    helper.make_node("Cast", [f"olympia_e{i}"], [f"olympia_v{i}"], to=TensorProto.FLOAT)])
            proto.graph.node.extend([helper.make_node("Sum", [f"olympia_v{i}" for i in range(len(members))], ["olympia_votes"]),
                                     helper.make_node("ArgMax", ["olympia_votes"], ["olympia_argmax"], axis=1, keepdims=0)])
        return proto

    if name == "_StackingEnsemble":  # base models' outputs, side by side, are the meta-model's features
        members = list(model.base_models)
        graphs = member_graphs(members)
        inits = [helper.make_tensor("olympia_column_shape", TensorProto.INT64, [2], [-1, 1])]
        nodes, width = [], 0
        for i, member in enumerate(members):
            if hasattr(member, "predict_proba"):
                nodes.append(helper.make_node("Cast", [f"m{i}_probabilities"], [f"olympia_f{i}"], to=TensorProto.FLOAT))
                width += len(getattr(member, "classes_", []))
            else:
                nodes += [helper.make_node("Reshape", [f"m{i}_variable", "olympia_column_shape"], [f"olympia_r{i}"]),
                          helper.make_node("Cast", [f"olympia_r{i}"], [f"olympia_f{i}"], to=TensorProto.FLOAT)]
                width += 1
        nodes.append(helper.make_node("Concat", [f"olympia_f{i}" for i in range(len(members))], ["olympia_meta"], axis=1))
        meta = part(_olympia_onnx_graph(model.meta_model, width), "meta_", source="olympia_meta")
        wanted = ["label", "probabilities"] if is_classifier else ["variable"]
        nodes += [helper.make_node("Identity", [f"meta_{o}"], [o]) for o in wanted]
        outputs = [helper.make_tensor_value_info(o.name[len("meta_"):], o.type.tensor_type.elem_type, None)
                   for o in meta.graph.output if o.name[len("meta_"):] in wanted]
        return assemble([*graphs, meta], nodes, inits, outputs)

    if hasattr(model, "module_") and hasattr(model, "mean_"):  # Olympia's PyTorch networks (_TorchMLP...)
        import torch

        class Exported(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = model.module_
                self.register_buffer("mean", torch.tensor(model.mean_, dtype=torch.float32))
                self.register_buffer("scale", torch.tensor(model.scale_, dtype=torch.float32))
                self.y = (float(getattr(model, "y_mean_", 0.0)), float(getattr(model, "y_scale_", 1.0)))

            def forward(self, x):
                out = self.net((x - self.mean) / self.scale)
                return torch.softmax(out, dim=1) if is_classifier else out[:, 0] * self.y[1] + self.y[0]

        outputs = ["probabilities"] if is_classifier else ["variable"]
        buf = io.BytesIO()
        torch.onnx.export(Exported().eval(), (torch.zeros(1, n_features),), buf, input_names=["input"], output_names=outputs,
                          dynamic_axes={k: {0: "rows"} for k in ["input", *outputs]}, opset_version=17, dynamo=False)
        proto = onnx.load_from_string(buf.getvalue())
        return _olympia_onnx_relabel(proto, classes) if is_classifier else proto

    if type(model).__module__.startswith("catboost"):
        folder = tempfile.mkdtemp()
        try:
            model.save_model(os.path.join(folder, "m.onnx"), format="onnx")
            proto = onnx.load(os.path.join(folder, "m.onnx"))
        finally:
            for f in os.listdir(folder):
                os.remove(os.path.join(folder, f))
            os.rmdir(folder)
        renames = {proto.graph.input[0].name: "input"}
        if not is_classifier:
            renames[proto.graph.output[0].name] = "variable"
        for node in proto.graph.node:
            node.input[:] = [renames.get(i, i) for i in node.input]
            node.output[:] = [renames.get(o, o) for o in node.output]
        for value in list(proto.graph.input) + list(proto.graph.output):
            value.name = renames.get(value.name, value.name)
        if is_classifier:  # CatBoost returns probabilities as a list of dicts (ZipMap): use the tensor before it
            zipmap = next(n for n in proto.graph.node if n.op_type == "ZipMap")
            proto.graph.node.remove(zipmap)
            for out in list(proto.graph.output):
                if out.name == zipmap.output[0]:
                    proto.graph.output.remove(out)
            proto.graph.node.append(helper.make_node("Identity", [zipmap.input[0]], ["probabilities"]))
            proto.graph.output.append(helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, len(classes)]))
            proto = _olympia_onnx_relabel(proto, classes)
        return proto

    from skl2onnx import convert_sklearn, update_registered_converter
    from skl2onnx.common.data_types import FloatTensorType
    from skl2onnx.common.shape_calculator import (
        calculate_linear_classifier_output_shapes,
        calculate_linear_regressor_output_shapes,
    )
    from sklearn.base import is_classifier as sk_is_classifier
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
    converted = copy.deepcopy(model)  # a copy: the steps below must not change the user's model
    for calibrated in getattr(converted, "calibrated_classifiers_", []):
        if type(calibrated.estimator).__name__ == "FrozenEstimator":
            calibrated.estimator = calibrated.estimator.estimator
    parts = [converted, *[step for _, step in getattr(converted, "steps", [])], getattr(converted, "estimator", None)]
    parts += [getattr(c, "estimator", None) for c in getattr(converted, "calibrated_classifiers_", [])]
    parts = [p for p in parts if p is not None]
    for p in parts:  # the XGBoost converter only reads boosters with generic feature names (f0, f1, ...)
        if hasattr(p, "get_booster"):
            p.get_booster().feature_names = None
    # every classifier in the model (a pipeline's last step, a calibrated base model) returns a tensor, not ZipMap
    settings = {id(p): {"zipmap": False} for p in parts if is_classifier and sk_is_classifier(p)}
    try:
        return convert_sklearn(converted, initial_types=[("input", FloatTensorType([None, n_features]))],
                               options=settings or None, target_opset={"": 17, "ai.onnx.ml": 3})
    except Exception as exc:  # skl2onnx raises many types; the message says what isn't supported
        raise ValueError(f"ONNX export doesn't support {name} ({str(exc).splitlines()[0][:200]}). Supported: scikit-learn "
                         "models and the wrappers Olympia puts around them, XGBoost, LightGBM, CatBoost, statsmodels, "
                         "AutoML, Voting and Stacking ensembles, and Olympia's neural networks") from exc


def _olympia_onnx_text_graph(model, texts):
    """A fine-tuned text classifier (``_HFTextClassifier``) as ONNX. Tokenising stays outside the graph: its
    inputs are the tokenizer's ``input_ids`` and ``attention_mask`` (and ``token_type_ids`` when the model uses
    them), and it outputs ``label`` + ``probabilities``. Returns (proto, input names)."""
    import inspect
    import io

    import onnx
    import torch
    # Traced with padding in the batch: transformers decides in Python whether the attention mask matters, so a
    # trace without padding could leave the mask out of the graph (wrong results for padded batches).
    longest = max(texts, key=len) if texts and max(texts, key=len) else "a"
    sample = model.tokenizer_(["", longest], padding=True, truncation=True, max_length=int(model.max_length), return_tensors="pt")
    net = model.model_.eval()
    accepted = inspect.signature(net.forward).parameters  # DistilBERT's tokenizer returns token_type_ids it never reads
    names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in sample and k in accepted]
    if hasattr(net, "set_attn_implementation"):
        try:  # fused attention doesn't trace into ONNX on every version
            net.set_attn_implementation("eager")
        except (ValueError, TypeError):
            pass

    class Exported(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, *inputs):
            return torch.softmax(self.net(**dict(zip(names, inputs))).logits, dim=1)

    buf = io.BytesIO()
    axes = {k: {0: "rows", 1: "tokens"} for k in names}
    axes["probabilities"] = {0: "rows"}
    torch.onnx.export(Exported().eval(), tuple(sample[k] for k in names), buf, input_names=names, output_names=["probabilities"],
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    classes = [c.item() if hasattr(c, "item") else c for c in model.classes_]
    proto = onnx.load_from_string(buf.getvalue())
    return _olympia_onnx_relabel(proto, classes), [i.name for i in proto.graph.input]


def _olympia_onnx_export(model, X, path, rows=200, tolerance=1e-4):
    """Write a fitted model to ``path`` as ONNX, then run the file with ONNX Runtime on up to ``rows`` rows of
    ``X`` and compare with the model. Returns a report of numbers (``verified`` is 1 when the largest difference
    is within ``tolerance``: absolute for probabilities, relative for regression predictions).

    Files take one float input ``input`` (rows x features, in ``X``'s column order) and output ``label`` +
    ``probabilities`` (classifiers) or ``variable`` (regressors). A fine-tuned text classifier takes token ids
    instead; its tokenizer is saved next to the file (``<name>_tokenizer``). Feature names, classes and the
    inputs to feed are in the file's metadata.
    """
    import json
    import os

    import numpy as np
    import onnx
    import onnxruntime as ort
    import pandas as pd

    if not hasattr(model, "predict"):
        raise ValueError(f"{type(model).__name__} isn't a trained model (it can't predict): connect a model output")
    X = pd.DataFrame(X)
    if X.empty:
        raise ValueError("Connect the features the model takes (e.g. X_test) so the export can be checked; this table is empty")
    head = X.head(int(rows))
    is_classifier = hasattr(model, "predict_proba") and getattr(model, "classes_", None) is not None
    classes = [c.item() if hasattr(c, "item") else c for c in getattr(model, "classes_", [])] if is_classifier else []
    meta = {"feature_names": [str(c) for c in X.columns], "classes": classes, "producer": "Olympia", "model": type(model).__name__}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if hasattr(model, "tokenizer_") and hasattr(model, "model_"):  # a fine-tuned Hugging Face text classifier
        texts = model._texts(head)
        proto, names = _olympia_onnx_text_graph(model, texts)
        tokenizer_dir = os.path.splitext(os.path.abspath(path))[0] + "_tokenizer"
        model.tokenizer_.save_pretrained(tokenizer_dir)
        meta.update(feature_names=[model.text_col], inputs=names, tokenizer=os.path.basename(tokenizer_dir),
                    max_length=int(model.max_length))
        enc = model.tokenizer_(texts, padding=True, truncation=True, max_length=int(model.max_length), return_tensors="np")
        feed = {k: enc[k].astype(np.int64) for k in names}
        n_features = 1
    else:
        bad = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        if bad:
            raise ValueError(f"ONNX export needs numeric features; encode {bad[:5]} first (One-Hot or Label Encoder)")
        n_features = X.shape[1]
        proto = _olympia_onnx_graph(model, n_features)
        meta["inputs"] = ["input"]
        feed = {"input": head.to_numpy(dtype=np.float32)}
    for key, value in meta.items():
        proto.metadata_props.append(onnx.StringStringEntryProto(key=key, value=json.dumps(value, default=str)))
    onnx.save(proto, path)

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = dict(zip([o.name for o in session.get_outputs()], session.run(None, feed)))
    report = {"rows_checked": float(len(head)), "features": float(n_features), "size_kb": round(os.path.getsize(path) / 1024, 1)}
    if is_classifier:
        diff = float(np.abs(np.asarray(got["probabilities"], dtype=np.float64) - model.predict_proba(head)).max())
        expected = np.asarray(model.predict(head))
        report["label_agreement"] = float((np.asarray(got["label"]).ravel().astype(expected.dtype) == expected).mean())
    else:
        expected = np.asarray(model.predict(head), dtype=np.float64).ravel()
        diff = float((np.abs(np.asarray(got["variable"], dtype=np.float64).ravel() - expected) / np.maximum(1.0, np.abs(expected))).max())
    report["max_difference"] = diff
    report["verified"] = float(diff <= float(tolerance))
    return report
