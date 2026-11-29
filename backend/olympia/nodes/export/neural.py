"""Export templates: PyTorch neural networks. The estimators (``_TorchMLPClassifier``, ``_TorchMLPRegressor`` and
their base ``_TorchMLP``) are copied verbatim into the script by codegen, so the exported network trains exactly
like Olympia's (on the CPU, with the same seed)."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines
from olympia.nodes.export.models import _early, _fit

V = dict[str, Any]


def torch_mlp(cls: str) -> Template:
    def render(v: V) -> str:
        m, X, y = v["out_model"], v["in_X_train"], v["in_y_train"]
        ctor = (f"{cls}(hidden_layers={str(v['hidden_layers'])!r}, activation={v['activation']!r}, dropout={v['dropout']}, "
                f"epochs={v['epochs']}, batch_size={v['batch_size']}, learning_rate={v['learning_rate']}, "
                f"weight_decay={v['weight_decay']}, optimizer={v['optimizer']!r}, patience={v['early_stopping_rounds']}, "
                f"standardize={bool(v['standardize'])}, device={v['device']!r}, random_state={v['random_state']})")
        fit = f"{m}.fit({X}, {y}, eval_set=({v['in_X_val']}, {v['in_y_val']}))" if _early(v) else _fit(v)
        return lines(f"{m} = {ctor}", fit,
                     f"print(f\"Trained {{{m}.n_epochs_}} epochs; final train loss {{{m}.history_[-1]['train_loss']:.5f}}\")")
    return render


EXPORT: dict[str, Template] = {"torch_mlp": torch_mlp("_TorchMLPClassifier"), "torch_mlp_reg": torch_mlp("_TorchMLPRegressor")}
