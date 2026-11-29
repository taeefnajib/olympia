"""Hugging Face Text Embeddings node: pooling, normalisation, columns, errors, cancellation, export. Uses a tiny
local model (conftest ``tiny_text_model``), so nothing is downloaded."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import structlog

from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.nodes.hf import EmbeddingHandler
from olympia.nodes.hf_core import _olympia_embed
from olympia.schemas.pipeline import PipelineSpec

pytest.importorskip("transformers")

TEXTS = ["a great movie", "the plot was boring and the acting was awful", None, "loved it , brilliant"]


def _ctx(config: dict, df: pd.DataFrame, cancelled: bool = False) -> ExecutionContext:
    return ExecutionContext(node_id="e1", node_type="embedding", config=config, inputs=[df], run_id="r",
                            cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)


def _df() -> pd.DataFrame:
    return pd.DataFrame({"review": TEXTS, "stars": [5, 1, 3, 5]}, index=[10, 11, 12, 13])


def test_embeds_each_text_into_columns(tiny_text_model):
    res = EmbeddingHandler()(_ctx({"col": "review", "model": str(tiny_text_model)}, _df()))
    out = res.outputs[0]
    assert list(out.columns) == ["stars"] + [f"emb_{i}" for i in range(16)]
    assert list(out.index) == [10, 11, 12, 13] and res.metrics == {"rows": 4.0, "dimensions": 16.0}
    vectors = out.filter(like="emb_").to_numpy()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)  # normalised
    assert not np.allclose(vectors[0], vectors[1])


def test_keep_text_prefix_and_raw_vectors(tiny_text_model):
    out = EmbeddingHandler()(_ctx({"col": "review", "model": str(tiny_text_model), "keep_text": True, "prefix": "v",
                                   "normalize": False, "pooling": "cls"}, _df())).outputs[0]
    assert list(out.columns[:3]) == ["review", "stars", "v_0"]
    assert not np.allclose(np.linalg.norm(out.filter(like="v_").to_numpy(), axis=1), 1)


def test_mean_pooling_ignores_padding(tiny_text_model):
    alone = _olympia_embed(["a great movie"], str(tiny_text_model))
    padded = _olympia_embed(["a great movie", "the plot was boring and the acting was awful , not good"], str(tiny_text_model))
    np.testing.assert_allclose(alone[0], padded[0], atol=1e-5)
    batched = _olympia_embed(TEXTS[:2] * 3, str(tiny_text_model), batch_size=2)
    np.testing.assert_allclose(batched[0], batched[2], atol=1e-6)


def test_clean_errors(tiny_text_model, tmp_path):
    with pytest.raises(ValueError, match="Text column 'text' isn't in the data"):
        EmbeddingHandler()(_ctx({"model": str(tiny_text_model)}, _df()))
    with pytest.raises(ValueError, match="Couldn't load the model"):
        EmbeddingHandler()(_ctx({"col": "review", "model": str(tmp_path / "nowhere")}, _df()))
    with pytest.raises(ValueError, match="another prefix"):
        EmbeddingHandler()(_ctx({"col": "review", "model": str(tiny_text_model)}, _df().assign(emb_0=1)))


def test_cancellation_between_batches(tiny_text_model):
    with pytest.raises(RuntimeError, match="stopped after 1 of 4 rows"):
        EmbeddingHandler()(_ctx({"col": "review", "model": str(tiny_text_model), "batch_size": 1}, _df(), cancelled=True))


def test_missing_extra_gives_the_install_hint(monkeypatch):
    from olympia.nodes import hf
    monkeypatch.setattr(hf.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match=r"olympia-backend\[transformers\]"):
        EmbeddingHandler()(_ctx({"col": "review"}, _df()))


def test_export_is_self_contained():
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "c", "type": "csv_loader", "position": {"x": 0, "y": 0}, "config": {"path": "reviews.csv"}},
        {"id": "e", "type": "embedding", "position": {"x": 1, "y": 0}, "config": {"col": "review", "revision": "abc123"}},
    ], "edges": [{"id": "a", "source": "c", "target": "e"}]})
    code = pipeline_to_python(spec)
    assert "def _olympia_embed(" in code and "def _olympia_embedding_table(" in code
    assert ("df_e = _olympia_embedding_table(df_c, 'review', 'sentence-transformers/all-MiniLM-L6-v2', revision='abc123'"
            in code) and "from olympia" not in code
