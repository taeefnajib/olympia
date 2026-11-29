"""Export templates: Hugging Face Transformers. ``_olympia_embedding_table`` and ``_olympia_embed`` are copied
verbatim into the script by codegen, so the script embeds exactly as Olympia does."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines

V = dict[str, Any]


def embedding(v: V) -> str:
    return lines(
        f"{v['out_dataset']} = _olympia_embedding_table({v['in_dataset']}, {v['col']!r}, {v['model']!r}, "
        f"revision={v['revision']!r}, pooling={v['pooling']!r}, normalize={bool(v['normalize'])}, "
        f"batch_size={int(v['batch_size'])}, max_length={int(v['max_length'])}, device={v['device']!r}, "
        f"prefix={v['prefix']!r}, keep_text={bool(v['keep_text'])})")


EXPORT: dict[str, Template] = {"embedding": embedding}
