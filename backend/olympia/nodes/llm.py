"""LLM nodes (no extra install: the providers are reached over httpx): LLM Transform and LLM Synthetic Data.

The work is in ``nodes/llm_core.py`` (copied verbatim into exports). This module resolves the connection,
guards the number of calls, logs progress and tokens, and handles Stop.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from olympia.connectors.llm import LLM_TYPES
from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.export import EXPORT
from olympia.nodes.llm_core import (
    _olympia_llm_caller,
    _olympia_llm_synthesize,
    _olympia_llm_transform,
)
from olympia.sdk import Port, node, ui
from olympia.utils.dataframes import preview_dataframe

CONNECTION_HELP = "An AI model connection (Settings -> AI models). Empty = the default model chosen in Settings"


def resolve_model(connection: str, model: str) -> tuple[Any, str, str]:
    """(endpoint, model, connection name) from a node's settings, falling back to the Settings default."""
    from olympia.llm import LLMError, connect
    from olympia.storage.settings import get_ai
    name, chosen = connection.strip(), model.strip()
    if not name:
        default = get_ai()
        name = default["connection"]
        chosen = chosen or default["model"]
        if not name:
            raise ValueError("Choose an AI model connection, or set a default model in Settings -> AI models")
    try:
        ep, connection_model = connect(name)
    except LLMError as exc:
        raise ValueError(str(exc)) from exc
    model_id = chosen or connection_model
    if not model_id:
        raise ValueError(f"Pick a model, or set a default model in the {name!r} connection")
    return ep, model_id, name


REUSE_HELP = ("Answer rows (or batches) asked before from the saved answers instead of calling the model again: after an "
              "edit to the table only new or changed rows cost tokens. Settings -> AI models shows and clears them")


def caller(ep: Any, model: str, temperature: float, max_tokens: int, reuse: bool, stats: dict[str, int]) -> Any:
    """The node's call function: the shared protocol client, answered from saved answers when ``reuse``."""
    from olympia.llm.cache import cached
    call = _olympia_llm_caller(ep.provider.protocol, ep.url(""), ep.api_key, model, temperature, max_tokens,
                               ep.provider.max_tokens_param)
    if not reuse:
        return call
    scope = {"provider": ep.provider.key, "base_url": ep.url(""), "model": model, "temperature": temperature, "max_tokens": max_tokens}
    return cached(call, scope, stats)


def log_cost(ctx: ExecutionContext, price: tuple[float, float] | None, tokens_in: int, tokens_out: int, metrics: dict[str, float]) -> None:
    """Tokens, and the estimated cost when the connection's prices are known (Olympia hard-codes none)."""
    from olympia.llm import cost
    usd = cost(tokens_in, tokens_out, price)
    line = f"Tokens: {tokens_in:,} in, {tokens_out:,} out"
    if usd is not None:
        metrics["estimated_cost_usd"] = round(usd, 6)
        line += f"; estimated cost ${usd:,.4f}"
    ctx.logger.info(line)


def model_prices(name: str, ep: Any, model: str) -> tuple[float, float] | None:
    from olympia.llm import prices
    return prices(name, ep, model)


@node(
    "llm_transform", label="LLM Transform", category="llm",
    description="Run a prompt on every row with a language model and add the answers as columns (classify, extract, summarise, clean)",
    inputs=[Port("dataset", "dataset")], outputs=[Port("dataset", "dataset")],
    fields={
        "connection": ui("AI model", widget="connection", connector=LLM_TYPES, empty_label="Default model (Settings)", help=CONNECTION_HELP),
        "model": ui("Model", widget="resource", connection_field="connection", empty_label="The connection's default model",
                    help="Empty = the connection's default model"),
        "prompt": ui("Prompt", widget="textarea", help="Put column values in with {column}. {{ and }} are literal braces"),
        "output": ui("Output", help="text: one column with the answer. fields: a JSON answer with the fields below, one column each"),
        "column": ui("Output column", help="For text output"),
        "fields": ui("Fields", help="For fields output, comma-separated name: type. Types: text, number, integer, boolean, "
                                    "or options a|b|c. e.g. sentiment: positive|negative|neutral, score: number"),
        "system": ui("Instructions", widget="textarea", help="Optional system prompt: role, tone, rules"),
        "temperature": ui("Temperature", min=0, max=2, step=0.1, help="0 = the most repeatable answers"),
        "max_tokens": ui("Max answer tokens", min=1),
        "concurrency": ui("Parallel requests", min=1, max=32, help="Lower it if the provider rate-limits you"),
        "max_rows": ui("Max rows", min=0, help="The node refuses to start on more rows than this, so a big table can't "
                                               "run up a bill by accident. 0 = no limit"),
        "on_error": ui("When an answer doesn't fit", help="empty: leave that row's fields empty and carry on (each row is "
                                                          "asked twice first). fail: stop the run"),
        "reuse_answers": ui("Reuse saved answers", help=REUSE_HELP),
    },
    code=EXPORT["llm_transform"],
    timeout_s=3600,
)
class LlmTransformHandler:
    class Config(BaseModel):
        connection: str = ""
        model: str = ""
        prompt: str = "Classify the sentiment of this review as positive, negative or neutral:\n\n{text}"
        output: Literal["text", "fields"] = "text"
        column: str = Field("llm_output", min_length=1)
        fields: str = ""
        system: str = ""
        temperature: float = Field(0.0, ge=0, le=2)
        max_tokens: int = Field(512, ge=1, le=64_000)
        concurrency: int = Field(4, ge=1, le=32)
        max_rows: int = Field(500, ge=0)
        on_error: Literal["empty", "fail"] = "empty"
        reuse_answers: bool = True

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        from olympia.llm import cost
        from olympia.nodes.llm_core import _olympia_llm_render
        cfg = self.Config(**ctx.config)
        df = ctx.inputs[0] if ctx.inputs else None
        if df is None:
            raise ValueError("Connect a dataset")
        if not cfg.prompt.strip():
            raise ValueError("Write a prompt")
        if cfg.max_rows and len(df) > cfg.max_rows:
            raise ValueError(f"The data has {len(df):,} rows, more than Max rows ({cfg.max_rows:,}): that's {len(df):,} model "
                             "calls. Raise Max rows (0 = no limit) or sample the data first")
        ep, model, name = resolve_model(cfg.connection, cfg.model)
        price = model_prices(name, ep, model)
        ctx.logger.info(f"Sending {len(df):,} rows to {ep.provider.label} ({model}) through {name!r}, {cfg.concurrency} at a time")
        if price is not None and len(df):  # roughly 4 characters a token; answers at most Max answer tokens
            sample = [_olympia_llm_render(cfg.prompt, r) for r in df.head(50).to_dict("records")]
            per_row = (len(cfg.system) + sum(map(len, sample)) / len(sample)) / 4 + (60 if cfg.output == "fields" else 0)
            prompts_usd = cost(int(per_row * len(df)), 0, price) or 0.0
            answers_usd = cost(0, cfg.max_tokens * len(df), price) or 0.0
            ctx.logger.info(f"Estimated cost before saved answers: about ${prompts_usd:,.4f} for the prompts "
                            f"plus at most ${answers_usd:,.4f} for the answers")
        step = max(1, len(df) // 10)

        def on_progress(done: int, total: int) -> bool:
            if done % step == 0 or done == total:
                ctx.logger.info(f"{done:,} of {total:,} rows answered")
            return not ctx.cancelled()

        reused: dict[str, int] = {}
        call = caller(ep, model, cfg.temperature, cfg.max_tokens, cfg.reuse_answers, reused)
        out, stats = _olympia_llm_transform(df, call, cfg.prompt, cfg.output, cfg.column, cfg.fields, cfg.system,
                                            cfg.concurrency, cfg.on_error, on_progress)
        metrics = {k: float(stats[k]) for k in ("rows", "failed", "input_tokens", "output_tokens")}
        if reused.get("cached"):
            metrics["answers_reused"] = float(reused["cached"])
            ctx.logger.info(f"{reused['cached']:,} answer(s) came from saved answers (no tokens)")
        log_cost(ctx, price, stats["input_tokens"], stats["output_tokens"], metrics)
        if stats["failed"]:
            ctx.logger.warning(f"{stats['failed']} row(s) got answers that didn't fit the fields and were left empty")
            for err in stats["errors"][:5]:
                ctx.logger.warning(err)
        return HandlerResult(outputs=[out], preview=preview_dataframe(out), metrics=metrics)


@node(
    "llm_synthetic", label="LLM Synthetic Data", category="llm",
    description="Generate a realistic table with a language model from a description and typed columns",
    outputs=[Port("dataset", "dataset")],
    fields={
        "connection": ui("AI model", widget="connection", connector=LLM_TYPES, empty_label="Default model (Settings)", help=CONNECTION_HELP),
        "model": ui("Model", widget="resource", connection_field="connection", empty_label="The connection's default model",
                    help="Empty = the connection's default model"),
        "description": ui("Describe the data", widget="textarea",
                          help="What each row is and what's realistic: ranges, proportions, relationships between columns"),
        "columns": ui("Columns", help="Comma-separated name: type. Types: text, number, integer, boolean, or options a|b|c. "
                                      "e.g. name: text, age: integer, plan: free|pro|team, monthly_spend: number, churned: boolean"),
        "rows": ui("Rows", min=1, max=10000),
        "batch_size": ui("Rows per request", min=1, max=200, help="Smaller batches are more reliable; larger ones use fewer requests"),
        "concurrency": ui("Parallel requests", min=1, max=32),
        "temperature": ui("Temperature", min=0, max=2, step=0.1, help="Higher = more varied rows"),
        "max_tokens": ui("Max answer tokens", min=256, help="Per request; raise it for many or long columns"),
        "unique": ui("Drop duplicate rows"),
        "seed": ui("Seed", min=0, help="Sent to providers that take one (OpenAI, Grok, OpenRouter, Ollama), different for "
                                       "each batch, for repeatable rows. 0 = none. Saved answers keep a result stable anyway"),
        "reuse_answers": ui("Reuse saved answers", help=REUSE_HELP),
    },
    code=EXPORT["llm_synthetic"],
    timeout_s=3600,
)
class LlmSyntheticHandler:
    class Config(BaseModel):
        connection: str = ""
        model: str = ""
        description: str = "Customers of a subscription software company, from small shops to large firms."
        columns: str = "company: text, employees: integer, plan: free|pro|enterprise, monthly_spend: number, churned: boolean"
        rows: int = Field(100, ge=1, le=10_000)
        batch_size: int = Field(25, ge=1, le=200)
        concurrency: int = Field(4, ge=1, le=32)
        temperature: float = Field(0.9, ge=0, le=2)
        max_tokens: int = Field(4096, ge=256, le=64_000)
        unique: bool = True
        seed: int = Field(0, ge=0)
        reuse_answers: bool = True

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        cfg = self.Config(**ctx.config)
        if not cfg.description.strip():
            raise ValueError("Describe the data to generate")
        ep, model, name = resolve_model(cfg.connection, cfg.model)
        ctx.logger.info(f"Asking {ep.provider.label} ({model}) through {name!r} for {cfg.rows:,} rows, {cfg.batch_size} per request")

        def on_progress(done: int, total: int) -> bool:
            ctx.logger.info(f"{done:,} of {total:,} rows")
            return not ctx.cancelled()

        seed = cfg.seed or None
        if seed is not None and not ep.provider.supports_seed:
            ctx.logger.info(f"{ep.provider.label} doesn't take a seed; saved answers keep the result stable instead")
            seed = None
        reused: dict[str, int] = {}
        call = caller(ep, model, cfg.temperature, cfg.max_tokens, cfg.reuse_answers, reused)
        df, stats = _olympia_llm_synthesize(call, cfg.description, cfg.columns, cfg.rows, cfg.batch_size, cfg.concurrency,
                                            cfg.unique, on_progress=on_progress, seed=seed)
        metrics = {k: float(stats[k]) for k in ("rows", "requests", "rejected", "duplicates", "input_tokens", "output_tokens")}
        ctx.logger.info(f"{stats['requests']} requests" + (f", {reused['cached']} answered from saved answers" if reused.get("cached") else ""))
        if reused.get("cached"):
            metrics["answers_reused"] = float(reused["cached"])
        log_cost(ctx, model_prices(name, ep, model), stats["input_tokens"], stats["output_tokens"], metrics)
        if stats["rejected"] or stats["duplicates"]:
            ctx.logger.info(f"Dropped {stats['rejected']} row(s) that didn't fit the columns and {stats['duplicates']} duplicate(s)")
        if len(df) < cfg.rows:
            ctx.logger.warning(f"Got {len(df):,} of {cfg.rows:,} rows: the model stopped producing new valid rows. "
                               "Try smaller batches, a higher temperature or a more detailed description")
        if df.empty:
            raise ValueError("The model returned no rows that fit the columns")
        return HandlerResult(outputs=[df], preview=preview_dataframe(df), metrics=metrics)
