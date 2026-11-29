"""Export templates: LLM nodes. The script reaches the same provider with the same settings; the API key comes
from the provider's usual environment variable (``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, ...), never from Olympia.
``_olympia_llm_caller`` / ``_olympia_llm_transform`` are copied verbatim into the script by codegen."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import lines

V = dict[str, Any]


def llm_setup(v: V) -> tuple[str, str, bool]:
    """(code that defines ``_llm_<var>``, the call function, or raises; a comment naming the source; whether the
    provider takes a seed)."""
    from olympia.connectors.store import ConnectionError_, get_connection
    from olympia.llm import PROVIDERS
    from olympia.storage.settings import get_ai
    name, model = str(v["connection"]).strip(), str(v["model"]).strip()
    if not name:
        default = get_ai()
        name, model = default["connection"], model or default["model"]
    fn = f"_llm_{v['var']}"
    if not name:
        return f"raise RuntimeError('Choose an AI model connection for node {v['id']} before exporting')", "", False
    try:
        record = get_connection(name)
    except ConnectionError_:
        return f"raise RuntimeError({f'The AI model connection {name!r} no longer exists'!r})", "", False
    provider = PROVIDERS.get(str(record["type"]).removeprefix("llm_"))
    if provider is None:
        return f"raise RuntimeError({f'{name!r} is not an AI model connection'!r})", "", False
    config = record["config"]
    model = model or str(config.get("model", ""))
    key = f"os.environ.get({provider.env_key!r}, '')" if provider.env_key else "''"
    code = (f"{fn} = _olympia_llm_caller({provider.protocol!r}, {str(config.get('base_url') or provider.base_url)!r}, {key}, "
            f"{model!r}, temperature={float(v['temperature'])}, max_tokens={int(v['max_tokens'])}, "
            f"max_tokens_param={provider.max_tokens_param!r})")
    note = f"# {provider.label}, model {model}" + (f"; set {provider.env_key} before running" if provider.env_key else "")
    return code, note, provider.supports_seed


def llm_transform(v: V) -> str:
    setup, note, _ = llm_setup(v)
    out, stats = v["out_dataset"], f"_llm_stats_{v['var']}"
    return lines(
        "import os", note, setup,
        f"{out}, {stats} = _olympia_llm_transform({v['in_dataset']}, _llm_{v['var']}, {v['prompt']!r}, output={v['output']!r}, "
        f"column={v['column']!r}, fields={v['fields']!r}, system={v['system']!r}, concurrency={int(v['concurrency'])}, "
        f"on_error={v['on_error']!r})",
        f"print('LLM Transform:', {{k: {stats}[k] for k in ('rows', 'failed', 'input_tokens', 'output_tokens')}})")


def llm_synthetic(v: V) -> str:
    setup, note, takes_seed = llm_setup(v)
    seed = int(v.get("seed") or 0) if takes_seed else 0
    out, stats = v["out_dataset"], f"_llm_stats_{v['var']}"
    return lines(
        "import os", note, setup,
        f"{out}, {stats} = _olympia_llm_synthesize(_llm_{v['var']}, {v['description']!r}, {v['columns']!r}, rows={int(v['rows'])}, "
        f"batch_size={int(v['batch_size'])}, concurrency={int(v['concurrency'])}, unique={bool(v['unique'])}"
        + (f", seed={seed})" if seed else ")"),
        f"print('LLM Synthetic Data:', {stats})")


EXPORT = {"llm_transform": llm_transform, "llm_synthetic": llm_synthetic}
