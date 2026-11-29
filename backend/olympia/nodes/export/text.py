"""Export templates: Hugging Face Transformers. ``_olympia_embedding_table`` and ``_olympia_embed`` are copied
verbatim into the script by codegen, so the script embeds exactly as Olympia does."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines
from olympia.nodes.export.models import _early

V = dict[str, Any]


def embedding(v: V) -> str:
    return lines(
        f"{v['out_dataset']} = _olympia_embedding_table({v['in_dataset']}, {v['col']!r}, {v['model']!r}, "
        f"revision={v['revision']!r}, pooling={v['pooling']!r}, normalize={bool(v['normalize'])}, "
        f"batch_size={int(v['batch_size'])}, max_length={int(v['max_length'])}, device={v['device']!r}, "
        f"prefix={v['prefix']!r}, keep_text={bool(v['keep_text'])})")


def hf_text_classifier(v: V) -> str:
    m, X, y = v["out_model"], v["in_X_train"], v["in_y_train"]
    ctor = (f"_HFTextClassifier(text_col={v['text_col']!r}, model_name={v['model']!r}, revision={v['revision']!r}, "
            f"epochs={int(v['epochs'])}, batch_size={int(v['batch_size'])}, learning_rate={v['learning_rate']}, "
            f"weight_decay={v['weight_decay']}, warmup_ratio={v['warmup_ratio']}, max_length={int(v['max_length'])}, "
            f"patience={int(v['early_stopping_rounds'])}, device={v['device']!r}, random_state={int(v['random_state'])})")
    fit = f"{m}.fit({X}, {y}, eval_set=({v['in_X_val']}, {v['in_y_val']}))" if _early(v) else f"{m}.fit({X}, {y})"
    return lines(f"{m} = {ctor}", fit, f"# {m}.save_pretrained('fine_tuned_model')  # a Hugging Face folder, loadable with from_pretrained")


EXPORT: dict[str, Template] = {"embedding": embedding, "hf_text_classifier": hf_text_classifier}
