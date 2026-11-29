"""LLM Transform: text and field answers, retries and failures, the row guard, the Settings default, prompts,
Stop, both protocols, export. Against a local mock provider (llm_mock.py)."""
from pathlib import Path

import pandas as pd
import pytest
import structlog
from fastapi.testclient import TestClient

from olympia.connectors import secrets
from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.main import app
from olympia.nodes.llm import LlmTransformHandler
from olympia.nodes.llm_core import _olympia_llm_fields, _olympia_llm_render
from olympia.schemas.pipeline import PipelineSpec
from tests import llm_mock

client = TestClient(app)
REVIEWS = pd.DataFrame({"review": ["a great film", "boring and long", "loved it", "awful"], "stars": [5, 1, 5, 1]}, index=[7, 8, 9, 10])
FIELDS = "sentiment: positive|negative, score: number, is_short: boolean"


@pytest.fixture(scope="module")
def mock_url():
    url, srv = llm_mock.start()
    yield url
    srv.shutdown()


@pytest.fixture(autouse=True)
def memory_secrets():
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    llm_mock.reset()
    yield
    secrets.set_store(old)


def _connect(url: str, name: str = "mock", conn_type: str = "llm_openai", path: str = "openai", model: str = "mock-1") -> None:
    res = client.put("/api/connections", json={"name": name, "type": conn_type,
                                               "config": {"api_key": llm_mock.KEY, "base_url": f"{url}/{path}", "model": model}})
    assert res.status_code == 200, res.text


def _ctx(config: dict, df: pd.DataFrame, cancelled: bool = False) -> ExecutionContext:
    return ExecutionContext(node_id="t", node_type="llm_transform", config=config, inputs=[df], run_id="r",
                            cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)


def test_text_answers_in_order(mock_url):
    _connect(mock_url)
    res = LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "Summarise: {review} ({stars} stars)", "concurrency": 3}, REVIEWS))
    out = res.outputs[0]
    assert list(out.index) == [7, 8, 9, 10] and list(out.columns) == ["review", "stars", "llm_output"]
    assert out["llm_output"].tolist() == [f"echo: Summarise: {r} ({s} stars)" for r, s in zip(REVIEWS.review, REVIEWS.stars)]
    assert res.metrics == {"rows": 4.0, "failed": 0.0, "input_tokens": 40.0, "output_tokens": 16.0}
    call = llm_mock.MockLlm.calls[0]["body"]
    assert call["model"] == "mock-1" and call["temperature"] == 0.0 and call["max_completion_tokens"] == 512  # OpenAI's name


def test_field_answers_are_typed_and_checked(mock_url):
    _connect(mock_url)
    df = pd.DataFrame({"review": ["a great film", "awful ONCE", "good CAPS", "BROKEN great"]})
    res = LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}", "output": "fields", "fields": FIELDS}, df))
    out = res.outputs[0]
    assert out["sentiment"].tolist()[:3] == ["positive", "negative", "positive"]  # CAPS answer matched the option
    assert out["score"].tolist()[:3] == [0.9, 0.1, 0.9]
    assert out["is_short"].tolist()[:3] == [True, False, True]  # row 2's answer came from the (longer) retry prompt
    assert pd.isna(out.loc[3, "sentiment"]) and res.metrics["failed"] == 1.0  # BROKEN: asked twice, then left empty
    system = llm_mock.MockLlm.calls[0]["system"]
    assert '"sentiment": "positive" or "negative"' in system and '"score": a number' in system
    assert sum("ONCE" in c["user"] for c in llm_mock.MockLlm.calls) == 2  # retried once, then fine
    with pytest.raises(ValueError, match="Row 4: the answer has no JSON object"):
        LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}", "output": "fields", "fields": FIELDS, "on_error": "fail"}, df))


def test_the_row_guard_stops_before_any_call(mock_url):
    _connect(mock_url)
    big = pd.DataFrame({"review": ["x"] * 30})
    with pytest.raises(ValueError, match="30 rows, more than Max rows \\(10\\)"):
        LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}", "max_rows": 10}, big))
    assert llm_mock.MockLlm.calls == []
    assert len(LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}", "max_rows": 0}, big)).outputs[0]) == 30


def test_settings_default_and_anthropic(mock_url):
    with pytest.raises(ValueError, match="set a default model in Settings"):
        LlmTransformHandler()(_ctx({"prompt": "{review}"}, REVIEWS))
    _connect(mock_url, "claude", "llm_anthropic", "anthropic", model="claude-x")
    assert client.put("/api/settings/ai", json={"connection": "claude", "model": "claude-y"}).status_code == 200
    out = LlmTransformHandler()(_ctx({"prompt": "Hi {review}", "system": "Be nice"}, REVIEWS.head(1))).outputs[0]
    assert out["llm_output"].iloc[0] == "echo: Hi a great film"
    call = llm_mock.MockLlm.calls[-1]
    assert call["path"] == "/anthropic/messages" and call["body"]["model"] == "claude-y" and call["system"] == "Be nice"


def test_prompts_fields_and_stop(mock_url):
    assert _olympia_llm_render("{a} {{literal}} {b}", {"a": 1, "b": None}) == "1 {literal} "
    with pytest.raises(ValueError, match=r"\{nope\}, which isn't a column"):
        _olympia_llm_render("{nope}", {"a": 1})
    assert _olympia_llm_fields("a: x|y, b: p|q, c, d: int") == [("a", "options", ["x", "y"]), ("b", "options", ["p", "q"]),
                                                                ("c", "text", None), ("d", "integer", None)]
    with pytest.raises(ValueError, match="Unknown type 'date'"):
        _olympia_llm_fields("when: date")
    _connect(mock_url)
    with pytest.raises(ValueError, match="already has columns named \\['stars'\\]"):
        LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}", "column": "stars"}, REVIEWS))
    with pytest.raises(RuntimeError, match="cancelled"):
        LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "{review}"}, REVIEWS, cancelled=True))
    with pytest.raises(ValueError, match="No saved connection named 'gone'"):
        LlmTransformHandler()(_ctx({"connection": "gone", "prompt": "{review}"}, REVIEWS))


def test_export_reads_the_key_from_the_environment(mock_url):
    _connect(mock_url)
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "c", "type": "csv_loader", "position": {"x": 0, "y": 0}, "config": {"path": "reviews.csv"}},
        {"id": "t", "type": "llm_transform", "position": {"x": 0, "y": 0}, "config": {"connection": "mock", "prompt": "{review}"}},
    ], "edges": [{"id": "a", "source": "c", "target": "t"}]})
    code = pipeline_to_python(spec)
    assert f"_olympia_llm_caller('openai', '{mock_url}/openai', os.environ.get('OPENAI_API_KEY', ''), 'mock-1'" in code
    assert llm_mock.KEY not in code and "from olympia" not in code and "# OpenAI, model mock-1; set OPENAI_API_KEY" in code
    spec.nodes[1].config["connection"] = "gone"
    assert "raise RuntimeError(\"The AI model connection 'gone' no longer exists\")" in pipeline_to_python(spec)


# ---- LLM Synthetic Data ------------------------------------------------------------------------------------

COLUMNS = "name: text, age: integer, plan: free|pro, spend: number, active: boolean"


def _synth(config: dict, cancelled: bool = False):
    from olympia.nodes.llm import LlmSyntheticHandler
    ctx = ExecutionContext(node_id="s", node_type="llm_synthetic", config=config, inputs=[], run_id="r",
                           cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)
    return LlmSyntheticHandler()(ctx)


def test_synthetic_rows_are_typed_batched_and_in_order(mock_url):
    _connect(mock_url)
    res = _synth({"connection": "mock", "description": "Gym members", "columns": COLUMNS, "rows": 23, "batch_size": 10})
    df = res.outputs[0]
    assert list(df.columns) == ["name", "age", "plan", "spend", "active"] and len(df) == 23
    assert df["name"].tolist()[:3] == ["p1-0", "p1-1", "p1-2"] and df["name"].iloc[20] == "p3-0"  # batch order, not timing
    assert df["age"].dtype.kind == "i" and df["active"].dtype == bool and set(df["plan"]) == {"free", "pro"}
    assert res.metrics["requests"] == 3 and res.metrics["rejected"] == 0
    first = llm_mock.MockLlm.calls[0]
    assert "JSON array" in first["system"] and '"plan": "free" or "pro"' in first["system"] and first["body"]["temperature"] == 0.9


def test_invalid_and_duplicate_rows_are_dropped_and_topped_up(mock_url):
    _connect(mock_url)
    dirty = _synth({"connection": "mock", "description": "DIRTY", "columns": COLUMNS, "rows": 12, "batch_size": 5})
    assert len(dirty.outputs[0]) == 12 and dirty.metrics["rejected"] >= 6  # 2 bad rows per batch; extra rounds top up
    assert "old" not in dirty.outputs[0]["age"].astype(str).tolist() and "gold" not in set(dirty.outputs[0]["plan"])
    dupes = _synth({"connection": "mock", "description": "DUPES", "columns": COLUMNS, "rows": 20, "batch_size": 5})
    assert len(dupes.outputs[0]) == 5 and dupes.metrics["duplicates"] > 0  # every batch repeats itself: it stops early
    kept = _synth({"connection": "mock", "description": "DUPES", "columns": COLUMNS, "rows": 10, "batch_size": 5, "unique": False})
    assert len(kept.outputs[0]) == 10


def test_synthetic_errors_and_stop(mock_url):
    _connect(mock_url)
    with pytest.raises(ValueError, match="Declare the columns"):
        _synth({"connection": "mock", "columns": " "})
    with pytest.raises(RuntimeError, match="cancelled"):
        _synth({"connection": "mock", "columns": COLUMNS, "rows": 30, "batch_size": 10}, cancelled=True)
    with pytest.raises(ValueError, match="set a default model in Settings"):
        _synth({"columns": COLUMNS})


# ---- saved answers, cost estimates, seeds ------------------------------------------------------------------

def test_saved_answers_mean_only_new_rows_cost_tokens(mock_url):
    _connect(mock_url)
    config = {"connection": "mock", "prompt": "Summarise: {review}"}
    first = LlmTransformHandler()(_ctx(config, REVIEWS))
    assert len(llm_mock.MockLlm.calls) == 4 and "answers_reused" not in first.metrics
    again = LlmTransformHandler()(_ctx(config, REVIEWS))
    assert len(llm_mock.MockLlm.calls) == 4 and again.metrics["answers_reused"] == 4.0 and again.metrics["input_tokens"] == 0
    pd.testing.assert_frame_equal(again.outputs[0], first.outputs[0])
    edited = pd.concat([REVIEWS, pd.DataFrame({"review": ["a new one"], "stars": [3]}, index=[11])])
    res = LlmTransformHandler()(_ctx(config, edited))
    assert len(llm_mock.MockLlm.calls) == 5 and res.metrics["answers_reused"] == 4.0  # only the new row was asked
    LlmTransformHandler()(_ctx({**config, "temperature": 0.5}, REVIEWS))  # another setting: other answers
    assert len(llm_mock.MockLlm.calls) == 9
    LlmTransformHandler()(_ctx({**config, "reuse_answers": False}, REVIEWS))
    assert len(llm_mock.MockLlm.calls) == 13
    info = client.get("/api/settings/ai").json()["answer_cache"]
    assert info["entries"] == 9 and info["size_kb"] > 0
    assert client.delete("/api/settings/ai/cache").json()["entries"] == 0
    LlmTransformHandler()(_ctx(config, REVIEWS))
    assert len(llm_mock.MockLlm.calls) == 17


def test_cost_estimates_use_your_prices_or_openrouters(mock_url):
    res = client.put("/api/connections", json={"name": "priced", "type": "llm_openai", "config": {
        "api_key": llm_mock.KEY, "base_url": f"{mock_url}/openai", "model": "mock-1", "input_price": 3.0, "output_price": 15.0}})
    assert res.status_code == 200
    out = LlmTransformHandler()(_ctx({"connection": "priced", "prompt": "{review}"}, REVIEWS))
    assert out.metrics["estimated_cost_usd"] == pytest.approx((40 * 3.0 + 16 * 15.0) / 1e6)
    _connect(mock_url)  # no prices: no estimate
    assert "estimated_cost_usd" not in LlmTransformHandler()(_ctx({"connection": "mock", "prompt": "x {review}"}, REVIEWS)).metrics
    _connect(mock_url, "router", "llm_openrouter", "openai")  # OpenRouter publishes prices in its model list
    routed = LlmTransformHandler()(_ctx({"connection": "router", "prompt": "y {review}"}, REVIEWS))
    assert routed.metrics["estimated_cost_usd"] == pytest.approx((40 * 2.0 + 16 * 8.0) / 1e6)


def test_seeds_go_to_providers_that_take_them(mock_url):
    _connect(mock_url)
    _synth({"connection": "mock", "description": "Seeded", "columns": COLUMNS, "rows": 10, "batch_size": 5, "seed": 100})
    assert sorted(c["body"]["seed"] for c in llm_mock.MockLlm.calls) == [101, 102]  # a different seed per batch
    _synth({"connection": "mock", "description": "Unseeded", "columns": COLUMNS, "rows": 5, "batch_size": 5})
    assert "seed" not in llm_mock.MockLlm.calls[-1]["body"]
    _connect(mock_url, "claude", "llm_anthropic", "anthropic")
    _synth({"connection": "claude", "description": "Claude", "columns": COLUMNS, "rows": 5, "batch_size": 5, "seed": 7})
    assert "seed" not in llm_mock.MockLlm.calls[-1]["body"]  # Anthropic's API takes no seed
