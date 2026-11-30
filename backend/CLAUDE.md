# Backend — `backend/CLAUDE.md`

> Read the root `CLAUDE.md` first. This file covers the Python execution engine only.

## 1. Mandate

The backend is the **brain** of Olympia. It owns:

1. The canonical node registry — the actual ML logic.
2. DAG validation, topological scheduling, and execution.
3. Artifact lifecycle: produce, cache, preview, expose for download.
4. Code generation: pipeline → standalone Python script / notebook.
5. Pipeline persistence: save/load/autosave to the local filesystem.

The backend serves a single user on `localhost`. It is not multi-tenant. There is no auth. CORS is open to `http://localhost:5173` and the same origin only.

---

## 2. Stack

- **Python 3.11+** (use `match` statements, structural typing freely)
- **FastAPI** + **uvicorn[standard]**
- **Pydantic v2** for all request/response/config schemas
- **pandas**, **numpy**, **scikit-learn** as the ML core
- **xgboost**, **imbalanced-learn**, **shap**, **lime**, **joblib** for the heavier nodes
- **matplotlib** (Agg backend) for plots — convert to base64 PNGs server-side
- **structlog** for structured logging
- **pytest** + **pytest-asyncio** for tests
- **ruff** + **mypy** (strict) for linting and typing
- **uv** for package management; lockfile committed

Avoid: Flask, Django, Celery (overkill for single-user), tensorflow (PyTorch is the deep learning library, as the optional extra `torch`), seaborn (matplotlib is enough).

---

## 3. Directory layout

```
backend/olympia/
├── __init__.py
├── main.py                   # FastAPI app: include_router, CORS, startup/shutdown
├── config.py                 # Settings via pydantic-settings; reads OLYMPIA_* env vars
│
├── api/
│   ├── __init__.py
│   ├── pipelines.py          # POST /run, /save, /load, /export, /code (per-node code view), /autosave
│   ├── subflows.py           # GET/PUT /api/subflows, DELETE /api/subflows/{name} (the subflow library)
│   ├── runs.py               # GET /runs/{id}, POST /runs/{id}/cancel, GET artifacts, profiles and documents (HTML reports)
│   ├── ws.py                 # WS /ws/runs/{id} — per-run event stream
│   └── nodes.py              # GET /nodes — registry metadata for the frontend (debug aid)
│
├── core/
│   ├── __init__.py
│   ├── registry.py           # NODE_REGISTRY: type -> NodeHandler
│   ├── handler.py            # NodeHandler protocol, ExecutionContext dataclass
│   ├── executor.py           # async DAG executor with cancellation + cache
│   ├── dag.py                # topo sort, cycle detection (canonical impl)
│   ├── cache.py              # content-addressed artifact cache (per-run + persistent)
│   ├── codegen.py            # PipelineSpec -> python script | notebook | json
│   └── events.py             # event broker pattern: executor publishes, WS subscribes
│
├── nodes/
│   ├── __init__.py           # imports all categories so they self-register
│   ├── data.py               # csv/excel/json/db/api/synth/merge/sample
│   ├── quality.py            # imputer/dup/outlier/type/validator
│   ├── feature.py            # selector/ohe/label/scaler/featgen/tfidf/date/featimpsel/pca
│   ├── hf.py / hf_core.py    # Hugging Face: Text Embeddings (extra transformers)
│   ├── neural.py / neural_core.py  # PyTorch neural networks (extra torch)
│   ├── balance.py            # smote/under/over/classweight
│   ├── split.py              # train_test/train_val_test/cv
│   ├── model.py              # lin_reg/log_reg/dtree/rf/xgb/svm/knn/nb/mlp
│   ├── advanced.py           # automl/hp_tuner/pipeline_wrap/custom_code
│   ├── ensemble.py           # voting/stacking/blending
│   ├── eval.py               # metrics/conf_matrix/roc/feat_imp_viz/residual
│   ├── interp.py             # shap/lime/debugger
│   ├── deploy.py             # predict/api_gen/csv_export/model_saver/report_gen
│   ├── batch.py              # Batch Predict: score a table with a packaged model (Serving bundle)
│   ├── monitor.py            # drift/perf (built-in KS/PSI)
│   ├── drift.py              # Evidently: data drift, prediction drift, data quality
│   └── traffic.py            # Endpoint Requests (a local endpoint's request log)
│
├── schemas/
│   ├── __init__.py
│   ├── pipeline.py           # PipelineSpec, NodeSpec, EdgeSpec — root §4.1 mirror
│   ├── events.py             # WS event Pydantic models
│   └── artifacts.py          # ArtifactPreview discriminated union
│
├── storage/
│   ├── __init__.py
│   ├── files.py              # save/load .olympia files
│   ├── schedules.py          # schedules.json: cron schedules of saved pipelines + run history
│   └── autosave.py           # autosave dir at ~/.olympia/autosave/
│
├── scheduling/
│   └── scheduler.py          # the asyncio loop that starts due schedules
│
└── utils/
    ├── plotting.py           # matplotlib -> base64 PNG helper
    ├── dataframes.py         # safe preview, dtype JSON-ification
    └── tracing.py            # structlog setup, per-run trace ids
```

---

## 4. The handler contract

Every node is a function with this shape, registered against the `NODE_REGISTRY` by `type`:

```python
# core/handler.py
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
import pandas as pd

@dataclass
class ExecutionContext:
    node_id: str
    node_type: str
    config: dict[str, Any]
    inputs: list[Any]              # ordered, same length as registry inputs
    run_id: str
    cache_dir: Path
    logger: structlog.BoundLogger  # logger.info(...) -> emits node_log WS event

@dataclass
class HandlerResult:
    outputs: list[Any]                       # ordered, same length as registry outputs
    preview: ArtifactPreview | None = None   # what to send in node_finish
    metrics: dict[str, float] = field(default_factory=dict)

class NodeHandler(Protocol):
    inputs: list[PortSpec]
    outputs: list[PortSpec]
    config_schema: type[BaseModel]           # Pydantic model for validating config

    def __call__(self, ctx: ExecutionContext) -> HandlerResult: ...
```

A handler is a callable class defined once with the node SDK (`olympia.sdk`). The `@node` decorator holds everything the frontend needs (label, category, ports, form hints, export template), so there is no second registry:

```python
# nodes/quality.py
from olympia.sdk import Port, node, ui

@node(
    "imputer", label="Missing Value Imputer", category="quality",
    description="Fill missing values",
    inputs=[Port("dataset", "dataset")], outputs=[Port("dataset", "dataset")],
    fields={"strategy": ui("Strategy"), "fill_value": ui("Fill Value")},   # labels/widgets; options come from Literal
    code=_CODE_IMPUTER,                    # export template, or export_note="why it can't be exported"
)
class ImputerHandler:
    class Config(BaseModel):
        strategy: Literal["mean", "median", "mode", "constant", "knn"] = "mean"
        fill_value: str = "0"
        cols: str = ""

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        cfg = self.Config(**ctx.config)
        df: pd.DataFrame = ctx.inputs[0]
        # ... real sklearn logic ...
        return HandlerResult(
            outputs=[df_imputed],
            preview=preview_dataframe(df_imputed),
            metrics={"rows": len(df_imputed), "missing_filled": n_filled},
        )
```

**Replay steps (serving).** A preprocessing handler also returns `replay=`: a plain dict (`{"kind": ..., ...}`) holding what it learned (fitted scikit-learn objects, column lists) that `serving/replay_core.py` can redo on new rows, so deployed models take raw data. Row filters and balancing return `{"kind": "skip"}` (training only). A node that changes values but returns no replay step cuts the chain: requests then start after it. Keep replay steps free of Olympia classes (bundles must run without Olympia) and add the kind to `replay_core.py` if you need a new one. A node with several data inputs can still be replayed by naming the input requests arrive on (`"follow_port"`): Data Merge does, as a `lookup` that left-joins requests with the right table it saw in training (only for inner/left joins with unique keys on the right). An optional `"note"` is appended to the step's label in the Serving window.

**Rules for handlers:**
- Validate config via the Pydantic schema; raise `ValueError` with a clean message on bad input. The executor catches and converts to a `node_finish: error` event.
- Don't print. Use `ctx.logger`. Each call becomes a `node_log` WS event.
- Return artifacts in the **declared output order**. Downstream nodes index by port number.
- For long operations, periodically check `ctx.cancelled()` (provided by executor) and return early to enable graceful stops.
- Don't keep references to inputs after returning — let them be freed.

---

## 5. Executor

Two parts, single-pipeline-at-a-time:

- **`runtime/engine.py`** walks the DAG and calls handlers. It is synchronous and runs **only inside a worker process** (`runtime/worker.py`), one fresh process per run. A warm standby worker has already imported the nodes, so runs start fast.
- **`core/executor.py`** is the supervisor inside the API server. It hands the run to a worker, relays the worker's events (sent over a `Pipe`, so they survive the worker dying) to the broker, and enforces per-node timeouts (`OLYMPIA_NODE_TIMEOUT_S`), hard cancellation after a grace period, and crash reporting.

The sketch below shows the engine's logic; the real code lives in `runtime/engine.py`.

```python
async def execute(spec: PipelineSpec, run_id: str, broker: EventBroker,
                  start_from: list[str] | None = None) -> RunResult:
    order = topo_sort(spec.nodes, spec.edges)        # raises on cycle
    artifacts: dict[tuple[str, int], Any] = {}       # (node_id, port_idx) -> artifact

    for node_id in order:
        if cancelled(run_id):
            await broker.publish(run_id, RunFinish(status="cancelled"))
            return

        node = spec.node(node_id)
        if start_from and not is_descendant_of(node_id, start_from, spec):
            # reuse cached artifacts; skip handler
            continue

        await broker.publish(run_id, NodeStart(node_id=node_id))
        ctx = build_context(node, artifacts, spec.edges, run_id, broker)
        cache_key = compute_cache_key(node, ctx.inputs)

        try:
            cached = cache.get(cache_key)
            if cached is not None:
                result = cached
            else:
                result = await run_in_threadpool(handler_for(node.type), ctx)
                cache.set(cache_key, result)

            for i, art in enumerate(result.outputs):
                artifacts[(node_id, i)] = art

            await broker.publish(run_id, NodeFinish(
                node_id=node_id, status="success",
                preview=result.preview, metrics=result.metrics,
                duration_ms=...,
            ))
        except Exception as exc:
            await broker.publish(run_id, NodeFinish(
                node_id=node_id, status="error",
                error=ErrorPayload(message=str(exc), traceback=traceback.format_exc()),
            ))
            await broker.publish(run_id, RunFinish(status="error"))
            return

    await broker.publish(run_id, RunFinish(status="completed"))
```

Key requirements:
- **Node code never runs in the API process.** Handlers, `custom_code` included, run in the worker. Don't import or call handlers from API routes.
- **Cancellation** is cooperative first: the worker checks a flag between nodes, and handlers can poll `ctx.cancelled()`. If the in-flight node hasn't finished `CANCEL_GRACE_S` after Stop, the supervisor kills the worker and reports the node as cancelled. A result that comes back after Stop is discarded, never cached (a handler that stops early may return a partial result), and a handler that raises because of Stop ends the run `cancelled`, not `error`, without retries.
- **Timeouts and crashes are user-visible errors**: a node over `OLYMPIA_NODE_TIMEOUT_S`, or a worker that dies (segfault, `os._exit`, out of memory), becomes `node_finish: error` + `run_finish: error`, and the run slot is freed.
- **Logs**: `ctx.logger` is a `NodeLogger`; every call becomes a `node_log` WS event.
- **Single run at a time.** A second `POST /run` while one is active returns 409.
- **Cache key** = SHA256 of `(node.type, canonical_json(node.config), [parent_cache_keys], fingerprint of local paths in the config)`, shared across runs (`core/cache.py`, store in `cache/store/`, per-run `index.json`). Skip the handler if the key hits and the node is reusable (`node.cache` and `@node(reusable=True)`, the default). `reusable=False` nodes (file writers, model registration, SQL/API/cloud sources, custom code) always execute and are keyed by a content digest of their outputs (no path fingerprint: their paths are outputs), so downstream reuse follows the data.
- **Errors are user errors by default.** Wrap each handler call. Internal executor exceptions (KeyError, etc.) surface as 5xx and a different WS close code so the frontend can distinguish.

---

## 6. WebSocket protocol

`api/ws.py` exposes `WS /ws/runs/{run_id}`. The connection subscribes to the broker for that run id. All messages are JSON, one event per message. Pydantic models in `schemas/events.py`:

```python
class NodeStart(BaseModel):
    type: Literal["node_start"] = "node_start"
    node_id: str

class NodeLog(BaseModel):
    type: Literal["node_log"] = "node_log"
    node_id: str
    level: Literal["debug", "info", "warn", "error"]
    msg: str
    ts: datetime

class NodeFinish(BaseModel):
    type: Literal["node_finish"] = "node_finish"
    node_id: str
    status: Literal["success", "error"]
    duration_ms: int
    preview: ArtifactPreview | None = None
    metrics: dict[str, float] = {}
    error: ErrorPayload | None = None

class RunFinish(BaseModel):
    type: Literal["run_finish"] = "run_finish"
    status: Literal["completed", "error", "cancelled"]
```

If a client connects after the run has already finished, send the buffered final state and close. Buffer the last 200 events per run for ~10 minutes.

---

## 7. The node registry

`@node` (in `olympia/sdk/node.py`) registers into `core/registry.py`: `NODE_REGISTRY` (type → handler instance), `NODE_META` (type → `NodeMeta`) and `CATEGORIES`. Built-in nodes register when `olympia.nodes` is imported; plugins register through the `olympia.nodes` entry point (see Plugins below). A plugin that introduces a category calls `register_category()` first.

`GET /api/nodes` serves `node_spec()` for every node plus the categories. **The frontend builds its library and inspector forms from this response**; it has no node definitions of its own.

Rules:
- Labels, widgets and options: put them in `fields={...: ui(...)}`. Prefer `Literal[...]` types so options come from the type and validation matches the form.
- `available=False, unavailable_reason=...` hides a not-yet-implemented node from the library while keeping old pipelines loadable. Prefer not adding stubs at all.
- `tests/test_node_specs.py` checks every node: UI hints match `Config`, select defaults are among the options, ports are unique, and export templates fill from defaults.

`custom_code` executes user-supplied Python. It runs in the worker like every handler, and is refused when `OLYMPIA_ALLOW_CUSTOM_CODE=false`.

### Plugins

`olympia/plugins.py: load_plugins()` imports the built-ins (`olympia.nodes`, `olympia.connectors`) and every package declaring the `olympia.nodes` / `olympia.connectors` entry points. It runs once per process: in the API server (at import of `main`, `api/nodes`, `codegen`) and in each worker. A plugin that fails to import is recorded (`GET /api/plugins`) and skipped. The authoring guide is `docs/PLUGINS.md`.

### Connectors and connections

- **Connector** (`olympia/sdk/connector.py`, `@connector`): a type of external system. It declares a Pydantic `Config` (`SecretStr` fields are secrets) and implements `test`, `list` and `read`. Built-in: `sql` (`connectors/sql.py`, SQLAlchemy; DB drivers are optional extras `postgres`, `mysql`, `duckdb`, `mssql`).
- **Connection** (`connectors/store.py`): a user's saved, named configuration in `<data_dir>/connections.json`. Secret fields hold only a marker there; the values live in the OS keychain (`connectors/secrets.py`, `keyring`) or are `env://VAR` references resolved at use time.
- Nodes take a connection by **name** (`ui(widget="connection", connector="sql")`) and resolve it in the worker with `resolve_connection(name)`. Never put credentials in node config, specs, logs, previews or exported code; exports read them from environment variables.
- API: `GET /api/connectors`, `GET/PUT /api/connections`, `GET/DELETE /api/connections/{name}`, `POST /api/connections/test`, `GET /api/connections/{name}/resources`. Secrets are write-only: responses say only whether one is set (and show `env://` references).
- Tests use `secrets.set_store(MemoryStore())`; never touch the real keychain in tests.
- **Warehouses** (`connectors/warehouse.py`, category `warehouse`): `snowflake`, `bigquery`, `databricks`, `redshift`, each on the `Warehouse` base (an `engine(cfg)` plus the SQL connector's shared `sql_test` / `sql_list` / `sql_read`). Drivers are extras (`snowflake-sqlalchemy`, `sqlalchemy-bigquery`, `databricks-sqlalchemy`; Redshift uses psycopg, the PostgreSQL protocol). Snowflake builds its URL with `snowflake.sqlalchemy.URL` (escapes the password) and a 30 s login timeout; BigQuery takes a service-account key's JSON as `credentials_info`, else Application Default Credentials (a missing ADC becomes a clear error at engine creation); Databricks uses `token` as the user; Redshift gets `sslmode` and `connect_timeout=15`. `SQL_TYPES` is what the SQL Query node's connection widget accepts; `export_url_hint` gives exports each warehouse's URL shape without secrets. Tests build real engines without connecting and swap the engine for SQLite to test reading (`tests/test_warehouses.py`).

### Experiment tracking and the model registry (MLflow)

- `olympia/tracking/` (optional extra `olympia-backend[mlflow]`; MLflow is imported lazily, so Olympia runs without it).
- **Destination:** `session.mlflow_session(connection)` points MLflow at a saved `mlflow` connection or, for `""`, the local store (`<data_dir>/mlflow/mlflow.db` + `artifacts/`). MLflow state is process-global: always go through the session, which restores it.
- **Observer:** `runtime/observers.py` is the generic hook (`on_run_start`, `on_node_finish`, `on_run_finish`, optional `abandon`). `tracking/observer.py` logs a tracked run: params `<node_id>.<field>`, metrics `<node_id>.<metric>`, `olympia/pipeline.json` + `olympia/pipeline.py`, and every `model` output (cloudpickle, pinned pip requirements). Observer errors become `run_info` warnings and close the MLflow run as FAILED; they never fail the pipeline. If the supervisor kills a worker, it marks the tracked run KILLED/FAILED.
- **Nodes:** `mlflow_register` (into the tracking destination, reusing the model the run already logged; local store when untracked) and `mlflow_load` (by alias or version, from any destination).
- **API:** `GET /api/tracking/status`, `POST /api/tracking/local/init` (the one-time ~20 s store creation), `GET /api/tracking/experiments`, `GET /api/tracking/runs`.
- Tests use the `mlflow_local_store` fixture (conftest): one template store per session, copied per test; creating a store costs ~20 s.

### Data, storage and boosting

- `nodes/files.py`: Parquet Loader, SQL Transform (DuckDB, a private in-memory connection per run; inputs registered as `in1`/`in2`), Cloud File Loader. `connectors/storage.py`: the `storage` connector (fsspec; drivers are extras `s3`, `gcs`, `azure`). `read_frame` is the one place that turns a path + format into a DataFrame.
- Base dependencies include `pyarrow`, `duckdb`, `fsspec` and `lightgbm` (all lean). CatBoost and Optuna are extras.
- `nodes/boosting.py`: LightGBM and CatBoost nodes share `_fit`: early stopping on X_val/y_val when connected, otherwise the common fit/tune path. Optuna lives in `nodes/model.py` (`_optuna_search`) as a method of the HP Tuning Config node.
- Export functions that need connection details read only non-secret settings (`store.get_connection`); credentials always come from environment variables in exported code.

### REST APIs (dlt)

- `connectors/http_api.py` (extra `olympia-backend[api]`): the `http_api` connector and `fetch_frame`, which runs dlt's declarative REST source into a DuckDB file in a short-lived temp folder (dlt's paths are deep; Windows caps paths at 260 characters) and reads the root table back with DuckDB. `nodes/api.py` is the API Fetch node.
- **No telemetry:** the module sets `RUNTIME__DLTHUB_TELEMETRY=false` before dlt loads; codegen's `PRELUDE` does the same at the top of any exported script that imports dlt.
- Tests use a local mock API (`tests/test_api_ingestion.py`) covering every pagination style and auth method; never call real APIs in tests.
- **SaaS apps:** `connectors/saas_presets.py` is data (base URL, auth, paginator, resources per app); `connectors/saas.py` generates one connector per preset (`saas_<app>`, only that app's credentials) and builds the dlt config; `nodes/api.py: saas_fetch` reads it. Stripe and Zendesk page with "has more + cursor/last id", which `connectors/saas_paginator.py: _OlympiaHasMorePaginator` handles (imported only when fetching; copied verbatim into exports). Add an app by adding a preset and a mock in `tests/test_saas.py` that is strict where the real API is.
- Widgets: `connection` takes `connector="a,b"` (any of several types); `resource` with `connection_field=` lists the chosen connection's `list()` (GET `/api/connections/{name}/resources`); `code` with `language="python"|"sql"` is a code editor (Custom Code, SQL Query, SQL Transform).

### Subflows

- `core/subflows.py`: `SubflowConfig` (inner `nodes`/`edges`, `inputs`/`outputs` mapping to inner ports) and `expand(spec, start_from)`, which replaces each subflow by its inner nodes (`<subflow>.<inner>`, nested ones too, up to 8 levels) and rewires boundary edges. It runs in the run endpoint (before the cycle check), in `run_spec` (a no-op when already expanded) and in `codegen.build_sections`; nothing downstream knows subflows exist.
- `storage/subflows.py`: the library in `<data_dir>/subflows/<slug>.json` (validated on save; a broken file is skipped in listings).

### Serving

- `serving/bundle.py`: `bundle_from_run(name, spec, run_id, node_id, port)` loads the model from the run (`core/artifacts.py`), finds its training features by following model inputs back to an `X_train` input (`training_source`), builds the preprocessing chain (`serving/chain.py`) and writes `<data_dir>/models/<slug>/` (with `preprocessing.joblib` and `preprocess.py`, a verbatim copy of `serving/replay_core.py`).
- `serving/chain.py`: walks upstream from the training input to the data source collecting `HandlerResult.replay` steps (splits drop the target; `skip` steps are training-only; the first node without a step, or with several data inputs, cuts the chain), ends with the model's feature order, then verifies: replayed on the raw training rows the chain must reproduce the split's `X_train` exactly, otherwise it falls back to model-ready features and says why. Requirements come from the modules the model's pickle actually references (a recording `Unpickler`), mapped to installed distributions and pinned; `needs_olympia` flags models pickled with Olympia's own classes. Example values are medians / modes, never real rows.
- `serving/templates.py`: the standalone `service.py` (FastAPI), BentoML service, bentofile, Dockerfile and README. Keep them free of Olympia imports.
- `serving/kserve.py`: `manifest` (an InferenceService: the bundle image as `kserve-container` on port 8000 with a `/health` readiness probe, replicas, resources, the connection's service account and pull secret), `to_yaml`, and `deploy` / `status` / `undeploy` through a Kubernetes connection's `CustomObjectsApi` (`connectors/kubernetes.py: custom_objects`, the seam tests replace). Deploy creates, or on 409 replaces with the current `resourceVersion`; where it went is saved in `<bundle>/kserve.json`. `service.py` answers KServe's V1 protocol (`/v1/models/<name>` and `:predict` with `instances`, objects or lists in feature order), measured like `/predict`. Builds take an image name (`IMAGE_RE`) and a `push` target (default: the last built image).
- **Batch:** `nodes/batch.py: batch_predict` (`reusable=False`: a bundle can be re-packaged under the same name) scores a table with a bundle through `_olympia_bundle_predict`, which loads the bundle's own `preprocess.py` (so a bundle keeps working with the preprocessing it was made with) and is copied verbatim into exports. `service.py --predict-file IN --output OUT` is the same outside Olympia; tests check the two agree.
- `serving/builds.py`: *Build* runs the user's own `docker build -t <slug>:latest .` or `bentoml build -f bentofile.yaml .` in the bundle folder as a background process (one per bundle; output in `build.log`, the last result in `build.json`; stopped at shutdown and when the bundle is deleted). `tools()` only checks the commands exist; a stopped Docker daemon shows up in the log. API: `GET /api/serving/tools`, `POST/GET/DELETE /api/serving/bundles/{slug}/build`. Tests use `TOOL_OVERRIDES` with a stand-in script, never real Docker.
- `serving/endpoints.py`: each endpoint is `python service.py --exit-with-parent` in its own process on a free 127.0.0.1 port (user models never load in the API process). Its stdin is a pipe Olympia holds, so the service exits when Olympia does, even after a crash; `stop_all()` runs at shutdown too. API: `api/serving.py` (`/api/serving/bundles`, `/api/serving/endpoints/{slug}`, `.../predict` for the test console).

### Quality gates, fairness, model cards

- `nodes/gates.py`: `quality_gate` (inputs: up to three reports and an optional model; outputs: the model, passed through, and a report) and `fairness_check`. `_olympia_check_rules` / `_olympia_fairness` are self-contained and copied into exports. A failing gate with `on_fail="stop"` raises, so the engine halts everything downstream of it: that is the enforcement.
- `serving/card.py`: `gather_evidence` collects, from the run, the reports of nodes that consumed the deployed model and the Quality Gates that checked it (a gate without a saved result failed or didn't run: reported as `passed: null`, never as a pass); `model_card` writes `MODEL_CARD.md`.
- Workers and the API server write UTF-8 (`utils/tracing.utf8_output`): a legacy Windows code page would otherwise turn a log line containing ✓ or "São Paulo" into a node crash.

### Monitoring (Evidently)

- `nodes/drift.py` (extra `olympia-backend[monitoring]`; Evidently is imported only when a node runs): `evidently_drift`, `prediction_drift`, `data_quality`. Each returns a report (numbers for Quality Gates), a per-column table and `HandlerResult.documents={"report.html": ...}`. The helpers `_olympia_evidently_drift` / `_olympia_prediction_drift` / `_olympia_data_quality` are self-contained and copied into exports.
- Per-column drift comes from Evidently's own tests (`include_tests=True`, status FAIL), never from comparing scores ourselves: p-value tests drift *below* their threshold, distances *above* it. Numeric-only tests (Wasserstein, K-S…) go in `num_method`, categorical ones in `cat_method`: Evidently refuses a numeric test on a categorical column.
- `missing_share` is missing cells / all cells. Evidently's dataset "share" divides by rows (it can pass 1), so it isn't used.
- **Documents:** `HandlerResult.documents` (name -> HTML) is cached with the result; `node_finish.documents` lists the names; `GET /api/runs/{run}/documents/{node}/{name}` serves one with `Content-Security-Policy: sandbox allow-scripts` (Evidently's charts run, in an opaque origin that can't call the API). The MLflow observer logs them as `olympia/reports/<node>/<name>`. Results cached before the field existed lack it: read it with `getattr(result, "documents", None)`.
- **Endpoints:** `service.py` keeps in-process counters and serves `/metrics` (Prometheus text format, no dependency); with `--log-requests FILE` it appends each predicted row (features after type coercion, before preprocessing; `prediction`; `timestamp`) as JSON Lines and rotates to `*.1.jsonl` at 50 MB. Logging never fails a prediction. `serving/endpoints.py` passes `--log-requests <bundle>/logs/requests.jsonl` only to services that support it (bundles made earlier don't); `GET /api/serving/endpoints/{slug}/metrics` proxies the metrics, and bundle listings carry `monitoring: {logs_requests, requests_logged, request_log}`.
- `nodes/traffic.py`: `endpoint_requests` (`reusable=False`) reads a bundle's log by model name through `_olympia_endpoint_requests` (rotated file first; a half-written last line is skipped).

### Scheduling

- `core/cron.py`: a dependency-free cron parser (`parse`, `next_after`, `next_times`, `describe`): five fields, ranges, steps, lists, names, macros; day-of-month and day-of-week OR'ed when both are set, as in cron. Times are naive local wall-clock times on purpose (cron semantics; no DST offset arithmetic).
- `storage/schedules.py`: `<data_dir>/schedules.json` (atomic writes, a lock). A schedule = name, saved pipeline path, cron, enabled, `next_run`, and the last 50 `RunRecord`s (trigger, status, failing node, gates that skipped).
- `scheduling/scheduler.py`: an asyncio loop started in the app lifespan when `settings.scheduler` (`OLYMPIA_SCHEDULER`), ticking every 15 s. `catch_up()` at startup moves past fire times to the future (no catch-up runs). `tick()` advances `next_run` *before* starting, so a late schedule runs once; a busy run slot leaves it due for a later tick. `start_run()` re-reads the file each time, runs it through `core/executor.execute` (the same worker path as the UI) and summarises the broker events into the history. Tests call `tick(now, broker)` directly.
- API `api/schedules.py`: `GET/PUT /api/schedules`, `DELETE /api/schedules/{name}`, `POST .../{name}/run`, `GET .../{name}/export?target=airflow|dagster`, `GET /api/schedules/preview?cron=`.
- **Skipping:** `HandlerResult.halt` (a reason) makes the engine skip all descendants of that node without failing the run; `node_finish.halted` says so. Only the Quality Gate uses it (`on_fail="skip"`); its optional `dataset` input/output (port 4 / port 2) lets data be gated, not just models. In exported scripts a skip ends the script (`SystemExit(0)`).
- `core/orchestrators.py` + `core/orchestrator_steps.py`: Airflow / Dagster zips with one task per node. `pipeline_to_steps` reuses `build_sections` / `_header`: each node's exported code becomes a function that loads its input variables from the run's artifact folder (pickle per variable, `OLYMPIA_ARTIFACTS`) and saves its outputs; `run_step(node, run_id)` returns False when a gate skipped (`SystemExit(0)`), which the DAG turns into `AirflowSkipException` and the Dagster op into a missing optional output (downstream skipped). The full script `pipeline_to_python` is still in the zip. Tests run the files against stub `airflow` / `dagster` modules that execute tasks in dependency order, and check the steps reproduce the script's outputs.

### Execution runtimes (Ray, Kubernetes)

- `runtime/adapters.py`: a node's `runtime` (`None`/`"python"`, `"ray"`, `"ray:<connection>"`) is checked before it runs (`check`, `RuntimeUnavailable` -> a clean node error) and dispatched by `run_node`. Caching, retries, timeouts, cancellation and events stay in the engine, so the runtime isn't part of the cache key: the computation is the same wherever it runs.
- `runtime/ray_runtime.py` (extra `olympia-backend[ray]`): the worker connects once per run (`ray.init`: a local cluster it starts, or the connection's address; for `ray://` it can ship Olympia's package with `py_modules`, plus `pip` packages). The handler runs in `run_in_ray_task` with a capturing logger (lines replayed when it returns), resources as Ray options, and `joblib.parallel_backend("ray")`. A handler error comes back as `RemoteNodeError` with the remote traceback. Custom Code is refused before submitting when disabled (a remote cluster can't see the setting). When the supervisor kills a worker (Stop, timeout), the local cluster goes with it.
- `connectors/ray_cluster.py`: the `ray` connector (category `compute`); `test` probes the cluster from a short-lived subprocess so the API server never joins a cluster. `GET /api/runtimes` lists what the inspector's *Runs on* offers.
- Tests (`tests/test_runtimes.py`) start one local cluster per module and check Ray and local runs give identical results.
- `runtime/remote.py`: what every remote runtime shares: `execute` (the handler with a `CapturingLogger`, returning `(result, lines, error)` instead of raising) and `finish` (in the worker: replay the lines, return or raise `RemoteNodeError` with the remote traceback).
- `runtime/k8s_runtime.py` (extra `olympia-backend[k8s]`): `k8s:<connection>` pickles the payload to the connection's artifact store (`ArtifactStore`: an fsspec URL, or a saved storage connection), creates a Job (`job_manifest`: `backoffLimit: 0` since Olympia retries, `activeDeadlineSeconds` = node timeout, `ttlSecondsAfterFinished`, resources as requests/limits, `envFrom` the connection's Secret) whose pod runs `python -c BOOTSTRAP` (unpacks Olympia's code zip, uploaded once per run, when `ship_olympia`) and `runtime/k8s_entry.py`. The worker polls every 2 s, checks the pod each time (an image error never fails a Job by itself, so it fails fast and deletes it), deletes the Job on Stop (`ctx.cancelled()`), and on success reads the outcome and removes the Job and the node's artifacts.
- `olympia/runner/` (`olympia-runner`, a `[project.scripts]` entry): a FastAPI server for another machine. Every request needs the bearer token (compared with `hmac.compare_digest`; the CLI generates one on loopback and refuses a non-loopback host without one you chose). `POST /jobs` takes the pickled payload; jobs run one per process (`python -m olympia.runner.job <dir>`, at most `--max-jobs`, the rest queued) and append log lines to `log.jsonl` as they happen (`remote.execute(sink=...)`); `GET /jobs/{id}?since=N` returns new lines; `DELETE` forgets the job first (so the scheduler thread never reads files being deleted), kills its process tree, removes its folder.
- `runtime/runner_runtime.py`: `runner:<connection>` POSTs the payload, polls every second showing new lines live, deletes the job on Stop and when done, and passes `already_shown` to `remote.finish` so streamed lines aren't replayed. Tests start a real runner process (`tests/test_runtime_runner.py`).
- `connectors/kubernetes.py`: the `kubernetes` connector (kubeconfig context or in-cluster; no secrets stored); `clients(cfg)` is the seam tests replace with a stand-in cluster that runs each pod's real command as a local process (`tests/test_runtime_k8s.py`).

### Run outputs and profiling

- The worker pickles every node's result into the run's cache folder (`<data_dir>/cache/<run_id>/`) and records `node_id -> cache key` in `index.json`, whether or not `node.cache` is on (that flag only decides whether a cached result is *reused*). `core/artifacts.py: load_output()` reads them back in the API process; it deserialises results, never runs handlers.
- `GET /api/runs/{run}/artifacts/{node}/{port}?format=csv|parquet`: tables as CSV/Parquet, reports as JSON, models/transformers as joblib. `GET /api/runs/{run}/profile/{node}/{port}?target=`: the profile. Both 404 with `ARTIFACT_NOT_FOUND` once the run's folder is gone.
- `olympia/profiling.py` is pure pandas/sklearn: column kinds, statistics and histograms, insights (`severity`, `code`, `column`, `message`) and mutual information with the target. It samples frames over 100,000 rows (20,000 for mutual information) and returns strictly JSON-safe values (no NaN/inf).

### Calibration and decision thresholds

- `nodes/calibration.py`: Probability Calibration (`CalibratedClassifierCV`; `FrozenEstimator` on the validation set, else a clone over stratified k-fold on train), Calibration Curve, and Decision Threshold (wraps the fitted model in `FixedThresholdClassifier(FrozenEstimator(model))`, so probabilities are unchanged).
- `_olympia_tuning_scores` and `_olympia_threshold` are self-contained functions that codegen copies verbatim into exports (`core/export_helpers.py`), so the search is identical in Olympia and the script. Ties take the middle of the tied threshold range; precision is 0 where nothing is predicted positive.
- Tuning never touches the test set. Without `X_val`/`y_val`, scores are out-of-fold predictions on the training set.

### statsmodels and PR-AUC

- `nodes/stats.py` (extra `olympia-backend[stats]`): `sm_ols` and `sm_logit`. `_StatsOLS` / `_StatsLogit` (on `_StatsBase(BaseEstimator)`) are real scikit-learn estimators, so `clone()`, Metrics, Calibration and Decision Threshold work with them. They're self-contained and copied verbatim into exports; `HELPER_DEPS` in `core/export_helpers.py` pulls in a helper's base class.
- PR-AUC is `average_precision_score` for the second class (binary) or the macro average over classes; the Metrics node and `pr_curve` (in `nodes/calibration.py`) agree.

### Neural networks (PyTorch)

- `nodes/neural.py` (extra `olympia-backend[torch]`): `torch_mlp` and `torch_mlp_reg`. The estimators are in `nodes/neural_core.py`: `_TorchMLP` (on `BaseEstimator`) with `_TorchMLPClassifier` / `_TorchMLPRegressor`, self-contained (torch imported inside methods) and copied verbatim into exports, so `clone()`, HP tuning, Metrics, Calibration and Serving work with them.
- Training runs inside `torch.random.fork_rng`, seeded by `random_state`, so it is reproducible on the CPU and never moves PyTorch's global random state. Features are standardised with the training statistics; the regressor also standardises its target internally. The fitted network is kept on the CPU (`module_`) so it pickles and predicts anywhere.
- Early stopping reuses the boosting nodes' `_fit` (X_val/y_val through `fit(..., eval_set=...)`; `patience` = *Early stopping rounds*) and restores the best epoch's weights.
- Live logs and cancellation go through an `_on_epoch` attribute the handler sets for the fit and removes afterwards (it isn't a parameter, so `clone()` drops it and it is never pickled). On Stop it raises instead of returning a half-trained model, which the engine would otherwise cache.

### Hugging Face Transformers

- `nodes/hf.py` (extra `olympia-backend[transformers]`, which includes torch): `embedding` (Text Embeddings; the type id of the old stub, so old files load). The work is in `nodes/hf_core.py`: `_olympia_embed` (tokenize in batches, `AutoModel` last hidden state, mean pooling with the padding masked out or the first token, optional L2 normalisation) and `_olympia_embedding_table` (one `<prefix>_<i>` column per dimension in place of the text column). Both are self-contained and copied verbatim into exports; the handler passes `on_batch` for progress and raises on Stop.
- `HF_HUB_DISABLE_TELEMETRY=1` is set (setdefault) before transformers loads, in the worker and in exported scripts. Models download to the user's Hugging Face cache; a local folder is fingerprinted by the cache like any input path. Tokens come from `HF_TOKEN` in the environment, never from node config.
- Tests never download: the session fixture `tiny_text_model` (conftest) saves a random 16-dimension BERT and a tokenizer built from a word list. In transformers 5 the vocabulary is `BertTokenizer(vocab=...)`; `vocab_file=` is silently ignored (every token becomes `[UNK]`), which the fixture asserts against.
- No replay step yet: a deployed model trained on embeddings expects the `emb_*` columns.
- `hf_text_classifier` (Fine-tune Text Classifier, in `nodes/hf.py`): `_HFTextClassifier` in `nodes/hf_finetune_core.py` (self-contained, copied into exports) is a scikit-learn classifier whose `X` is a table it reads one text column from, so it fits the usual split → model → Metrics wiring and a deployed bundle takes raw text. A plain PyTorch loop, not `Trainer` (no accelerate dependency; seeding, Stop and logs stay simple): AdamW, linear warmup/decay, the whole fit inside `torch.random.fork_rng`. Live logs and Stop go through an `_on_step` attribute set for the fit (step dicts, then an epoch record with `train_loss`), as in the PyTorch nodes. Early stopping reuses the boosting nodes' `_fit`. The model pickles as the transformers module + tokenizer, so bundles pin `torch` and `transformers`.
- `@node(timeout_s=...)` (`NodeMeta.timeout_s`, served in the node spec) is a node type's default timeout; `core/registry.node_timeout(type, explicit)` is the one place that resolves node setting → type default → `OLYMPIA_NODE_TIMEOUT_S` (the supervisor and the Kubernetes Job deadline use it). Fine-tuning declares 3600.
- `serving/bundle.feature_schema` marks free text (mostly distinct values, or a median length of 40+ characters) as kind `text` with the example `"Example text"`: the "most frequent value" of prose is somebody's real text.

### ONNX export

- `nodes/onnx_export.py` (extra `olympia-backend[onnx]`: skl2onnx, onnxmltools, onnxruntime): `onnx_export` (`reusable=False`, it writes a file) takes a model and the features it takes and returns a report. The work is `_olympia_onnx_export` in `nodes/onnx_core.py`, self-contained and copied verbatim into exports.
- One interface for every file: float input `input` (rows × features, `X`'s column order); outputs `label` + `probabilities` (classifiers, ZipMap off) or `variable`; `feature_names`, `classes`, `producer`, `model` as JSON in `metadata_props`.
- Paths: Olympia's PyTorch networks through the legacy `torch.onnx.export(dynamo=False)` (standardisation, softmax and numeric labels in the graph; text labels give `probabilities` only), CatBoost through its own `save_model(format="onnx")` (input renamed, ZipMap removed), everything else through `skl2onnx.convert_sklearn` with the onnxmltools XGBoost/LightGBM converters registered and `target_opset={"": 17, "ai.onnx.ml": 3}` (onnxmltools can't write ai.onnx.ml 5).
- The model is converted as a deep copy: `FrozenEstimator` is unwrapped (Calibration on a validation set, Decision Threshold), XGBoost boosters lose their feature names (the converter only reads `f0, f1, ...`). `FixedThresholdClassifier` converts its inner model and rebuilds `label` in the graph (`Gather` the positive column, `GreaterOrEqual` threshold, `Gather` the two labels), as scikit-learn decides.
- `_olympia_onnx_graph(model, n_features)` is recursive: wrappers convert what they wrap (FrozenEstimator; Decision Threshold rebuilds `label`; statsmodels `_StatsOLS`/`_StatsLogit` become `LinearRegression`/`LogisticRegression` shells with their coefficients; FLAML AutoML converts `model.model.estimator`, which works on encoded labels), and ensembles convert each member, prefix it (`onnx.compose.add_prefix`, `m<i>_`), and combine in one graph: Voting averages (weighted) probabilities, hard voting counts each member's label (text labels go through ai.onnx.ml `LabelEncoder` first: ONNX Runtime's `Equal` refuses strings); Stacking concatenates member probabilities (or predictions as a column) into the meta-model's input. `_olympia_onnx_relabel` makes `label` = classes[argmax(probabilities)] for graphs that only know positions (PyTorch, AutoML, ensembles).
- The fine-tuned text classifier (`_olympia_onnx_text_graph`) is traced with token-id inputs (only those `forward` accepts: DistilBERT's tokenizer also returns `token_type_ids`), eager attention, and a padded sample batch; its tokenizer is saved as `<name>_tokenizer/` and the inputs are listed in the metadata.
- `_VotingEnsemble` has `classes_` (from its members, which the node checks agree) and predicts class values for soft and hard voting; before, soft voting returned class positions and hard voting needed integer labels. `_StackingEnsemble.classes_` is the meta-model's.
- The check runs the saved file in ONNX Runtime on up to `rows` rows: absolute difference for probabilities, relative (to max(1, |y|)) for regression, label agreement, `verified`. A mismatch is reported (and logged), not raised, so a Quality Gate decides.

### AI models (LLM connections)

- `llm/providers.py` is data: one `Provider` per service (protocol `anthropic` or `openai`, default base URL, where to get a key, `max_tokens_param`: OpenAI wants `max_completion_tokens`, `test_path`: OpenRouter's model list is public, so its key is checked at `key`). `llm/client.py` speaks both protocols over httpx (`check_key`, `list_models` (Anthropic pages), `complete` → `Completion` with tokens) and turns failures into `LLMError` with an actionable message (rejected key, rate limit/credit, model not found, Ollama not running); 429/5xx/timeouts are retried with backoff. No provider SDKs: the base install stays lean.
- `connectors/llm.py` generates `llm_<provider>` connectors (category `model_provider`; `api_key` secret except Ollama, `model`, `base_url`). `test` lists models (falling back to a 5-token completion when a provider has no list), `list` returns them as `kind="model"` resources. `LLM_TYPES` is the comma list for a node's connection widget.
- `olympia.llm.connect(name)` → `(Endpoint, default model)` for a saved connection: the one way nodes and Oly reach a model. Keys never leave the connection store; they aren't logged or put in specs or exports.
- `storage/settings.py`: `<data_dir>/settings.json` (atomic writes; a damaged file reads as empty) with the default AI model. `api/settings.py`: `GET/PUT /api/settings/ai` (the default must be an `llm_*` connection; `GET` also lists the providers) and `POST /api/settings/ai/try` (one prompt, in the API process like Test connection: a network call with the user's key, not user code).
- Tests use a local mock provider speaking both protocols (`tests/test_llm.py`); never call real APIs.
- **LLM Transform** (`nodes/llm.py`, category `llm` "AI (LLM)"): resolves the connection (empty = the Settings default, `resolve_model`), refuses more rows than `max_rows` before any call, and runs `_olympia_llm_transform` from `nodes/llm_core.py`. That module is copied verbatim into exports: `_olympia_llm_caller` (a minimal client for both protocols, used by the node too, so the export calls the provider exactly as the node does), `_olympia_llm_fields` (`name: type` with text/number/integer/boolean/`a|b|c`), `_olympia_llm_render` (`{column}`; `{{ }}` literal), `_olympia_llm_parse` (first JSON object in the answer, typed and checked; options match case-insensitively). Rows run in a thread pool; a row whose answer doesn't fit is asked once more, then left empty or fails the run. `timeout_s=3600`. Exports read the key from `Provider.env_key`. Tests: `tests/llm_mock.py` (deterministic answers, ONCE/BROKEN/CAPS cases; JSON-array batches with DIRTY/DUPES).
- **LLM Synthetic Data** (`llm_synthetic`, a source node): `_olympia_llm_synthesize` asks for JSON arrays in batches (`pool.map`, so results are in batch order), checks each row with `_olympia_llm_rows` (the field rules; bad rows dropped, not repaired), de-duplicates on all values, and runs rounds until the row count is reached, at most `max_rounds`, stopping after two rounds that add nothing. The node warns when it got fewer rows than asked and fails only on none.
- **Saved answers** (`llm/cache.py`): the nodes wrap their call function in `cached(call, scope, stats)`; the key hashes the scope (provider, base URL, model, temperature, max tokens), the instructions, the prompt and the seed. SQLite at `<data_dir>/llm_answers.sqlite` (WAL, short-lived connections under a lock, so the API process and workers share it). Retries ask a different prompt, so a bad answer cached once is still followed by its retry. Per node `reuse_answers`; `GET /api/settings/ai` reports `answer_cache`, `DELETE /api/settings/ai/cache` clears it. Exports don't cache.
- **Cost**: connections have optional `input_price` / `output_price` (USD per million tokens); `olympia.llm.prices` returns them, else OpenRouter's published prices (`client.openrouter_prices`), else None, and the nodes then log tokens only (`log_cost`, metric `estimated_cost_usd`). No price is hard-coded.
- **Seeds**: `Provider.supports_seed` (OpenAI, xAI, OpenRouter, Ollama); `_olympia_llm_caller` sends `seed` on the OpenAI-compatible protocol only, and `_olympia_llm_synthesize` gives batch n seed + n.

### Oly, the workflow assistant

- `oly/catalog.py`: `node_catalogue()` (one block per available node from `node_spec`: ports by name and type, `?` = optional, settings with options and defaults) and `connections_summary()` (names and types only). `oly/assistant.py`: the system prompt (rules, catalogue, connections, the current workflow from `describe_workflow`: non-default settings, edges with named ports, compact JSON), `respond()` (history trimmed to 12 turns, alternating and starting with the user; `complete` at temperature 0.2; `extract_json` takes the first object with `reply`/`workflow`), and the repair loop: up to 2 retries with the problems sent back, then a reply that changes nothing.
- `oly/validate.py: check(proposal, current)`: Oly writes ports by **name** (`from`/`from_port`/`to`/`to_port`); the check turns them into indices and refuses unknown or unavailable types, a changed type on an existing id, new subflows, unknown settings, invalid values (the node's own Config), missing or incompatible ports (`core/ports.py`, the frontend's rule), two edges into one input and cycles; unconnected required inputs are warnings. Existing nodes merge the given settings into theirs; new nodes get every default (like a dropped node). Subflows are kept as they are.
- `api/oly.py`: `POST /api/oly/chat {messages, spec, connection?, model?}` → `{reply, workflow | null, warnings, model, connection, input_tokens, output_tokens, attempts}`; `OLY_NOT_READY` when no model is set, `LLM_FAILED` for provider errors. Runs in the API process (a network call, not user code). `olympia.llm.resolve` is the shared connection/model fallback (nodes use it too).
- Tests (`tests/test_oly.py`) play the model with `llm_mock.MockLlm.scripted`.

### Tools in their own environment (Feast, Airbyte)

- Feast and PyAirbyte pin versions Olympia can't share (pandas < 3; Airbyte also older DuckDB and pyarrow), and one uv lock covers every extra, so they are **not extras**: they run in a separate Python environment (decided 2026-11-29).
- `isolated/env.py`: `resolve_python(tool, python, packages, ...)` takes the user's interpreter (a path or a virtualenv folder) or `ensure_env` creates `<data_dir>/envs/<tool>/` (uv when installed, else `venv` + `pip`; `olympia-env.json` records the packages and Python version, and only a change reinstalls). `run_job(python, script, args, inputs, log, cancelled)` writes `job.py`, `args.json` and `in_<name>.parquet` to a temp folder, runs `python -s job.py <dir>` (PYTHONPATH/PYTHONHOME/VIRTUAL_ENV removed), streams stdout (`{"log": ...}` lines unwrapped) to the node's log, kills the process on Stop, turns `error.json` into `JobError`, and reads `out_<name>.parquet` + `result.json`. `job_script(*sources, entry=...)` builds the script from self-contained helper sources plus a main, so the job needs no Olympia install. `EXTRA_PYTHONPATH` is the test seam.
- `nodes/feast.py` (`feast_features`, `reusable=False`, `timeout_s=1800`): checks the repository and features, then runs `_olympia_feast_features` (`nodes/feast_core.py`, also copied into exports) in Feast's environment. Historical: the timestamp column is renamed to `event_timestamp` (UTC) for Feast and back. Online: `entity_rows` from the entity columns, features concatenated onto the input rows.
- **Airbyte** (`connectors/airbyte.py` + `nodes/airbyte.py`, `nodes/airbyte_core.py`): the `airbyte` connection holds the connector name, settings JSON and a credentials JSON secret (`source_config` merges them, credentials win); `run_action(cfg, "read" | "check" | "streams")` runs `_olympia_airbyte_job` in Airbyte's environment. `test` and `list` do real work only when `env_ready(...)` (so a web request never triggers a minutes-long install); otherwise `test` says the environment isn't set up yet and `list` is empty (the node's stream field becomes a text box). The read drops `_airbyte_*` columns. Exports read the credentials from `OLYMPIA_<CONNECTION>_SECRETS`. Tests: `tests/stubs/airbyte`.
- Stop is checked on every output line of a job, not only when it goes quiet: a chatty job must stop as promptly as a quiet one.
- Tests (`tests/test_feast.py`) run real subprocesses with Olympia's Python and a stand-in `feast` package (`tests/stubs/feast`, a point-in-time join); `ensure_env` is tested with its commands recorded, never by downloading.

### Lineage (OpenLineage)

- `olympia/lineage/` (built in; in `plugins.BUILTIN_MODULES` and the `olympia.nodes` entry points): no client library, events are plain JSON. `events.py` (pure): `run_event` (OpenLineage 2-0-2 RunEvent; `parent` run facet for node runs), `job_facets` (jobType DAG/TASK, documentation, sourceCode = the node's exported Python, sql), `table_facets` (schema + outputStatistics rowCount for DataFrames), `external_datasets(node_type, config)` (the real sources and sinks: files by absolute path or URL per OpenLineage naming, SQL as `<connection type>://<name>` + `query/<hash>`, APIs, SaaS, Airbyte, Feast, served models, exports), `node_run_id` (uuid5 of the pipeline run id and the node id).
- `observer.py`: `metadata.lineage {enabled, connection}` (`""` = the local file). START at run start (exported code computed once with `build_sections` for the facets), one COMPLETE per finished node (inputs: upstream `<node>.<port>` datasets in `olympia://<pipeline>` plus external inputs; outputs: its ports with facets plus external outputs), then COMPLETE / FAIL / ABORT. No `abandon`: if delivery fails the observer stops (a `run_info` warning) without telling the server the pipeline failed.
- `connector.py`: the `openlineage` connector (category tracking): target `marquez` (`/api/v1/lineage`), `openmetadata` (`/api/v1/openlineage/lineage`, bearer token), `http` (endpoint configurable) or `file` (JSON Lines, default `<data_dir>/lineage/events.jsonl`); `test` probes `/api/v1/namespaces` (Marquez) or `/api/v1/system/version` (OpenMetadata). Tests: `tests/test_lineage.py` (real engine runs, a mock collector).

### Forecasting and clustering

- Categories `forecast` ("Time Series") and `cluster` ("Clustering") are built in (`core/registry.py`); the frontend has `--cat-forecast` / `--cat-cluster`.
- `nodes/forecast_core.py` holds the forecasting logic as self-contained `_olympia_*` functions (series parsing, season inference, the four methods, metrics, forecast table, backtest, chronological split). `nodes/forecast.py` adds config, logs and plots. Exports call the same functions, copied verbatim; `HELPER_DEPS` pulls in their dependencies transitively.
- One series per table, regular frequency; `_olympia_series` refuses duplicates, missing values and gaps with a fix. Text date columns may arrive as pandas' string dtype, not `object`: check both (`_olympia_date_col`).
- ETS uses statsmodels' `ETSModel` on a `pd.Series` (its intervals break on a bare ndarray in 0.15). `gbm_lags` models first differences recursively with `HistGradientBoostingRegressor(random_state=0)`; it has no intervals. Metrics omit keys that are undefined (MAPE with all-zero actuals, MASE with a flat train) instead of sending NaN.
- `nodes/cluster.py`: K-Means/Hierarchical/DBSCAN add a `cluster` column (noise = -1); silhouette excludes noise and samples 5,000 rows with a fixed seed. Cluster colours follow the cluster id.

### AutoML

`nodes/automl.py` (optional extra `olympia-backend[automl]`, FLAML). The output model is FLAML's `AutoML` object (it keeps FLAML's preprocessing, so downstream nodes call it like any estimator). Task and metric are resolved explicitly before calling FLAML so scores can be reported as scores, not losses. FLAML's own MLflow logging is disabled (`mlflow_logging=False`); Olympia's tracking observer owns the run. FLAML's logger doesn't propagate: attach handlers to `flaml.automl.logger` directly.

---

## 8. Code generation

`core/codegen.py`. Three target formats:

### Python script
Goal: a `.py` file that, when run with the same Python env, produces the same artifacts as Olympia's executor. Structure:

```python
# Generated by Olympia
# Pipeline: <name or "untitled">
# Generated at: <iso ts>

import pandas as pd
import numpy as np
from sklearn... import ...
# ... imports collected from per-node templates ...

# --- Node n1: CSV Loader ---
df_n1 = pd.read_csv("data.csv", sep=",", encoding="utf-8")

# --- Node n2: Missing Value Imputer (mean) ---
from sklearn.impute import SimpleImputer
imputer_n2 = SimpleImputer(strategy="mean")
df_n2 = pd.DataFrame(imputer_n2.fit_transform(df_n1), columns=df_n1.columns)

# --- Node n4: Train/Test Split ---
from sklearn.model_selection import train_test_split
X_n4, y_n4 = df_n3.drop(columns=["target"]), df_n3["target"]
X_train_n4, X_test_n4, y_train_n4, y_test_n4 = train_test_split(
    X_n4, y_n4, test_size=0.2, random_state=42, stratify=y_n4
)
# ...
```

Each node has a `code_template(node, var_in, var_out)` method that returns its lines. The codegen module:
1. Topo-sorts the DAG.
2. Calls each node's template, accumulating imports and body lines.
3. Deduplicates imports.
4. Joins with section headers.

Snapshot-test the output for each starter template (`tests/test_codegen.py`).

### Jupyter notebook
Use `nbformat`. One markdown cell per node (label + description from registry), one code cell per node (the same lines as the script). Keeps the same variable naming convention.

### Pipeline JSON
Pretty-print the `PipelineSpec` with `indent=2, sort_keys=False`.

---

## 9. Persistence

`.olympia` files = the `PipelineSpec` JSON, saved to a path the user provides (no magic location). `POST /api/pipelines/save` validates the path is writable, the parent dir exists, and writes atomically (write to `.tmp`, then `os.replace`).

Autosave: `~/.olympia/autosave/latest.olympia` written every 10s when the in-memory pipeline differs from the last saved version. Keep the previous 5 autosaves rotated (`autosave-1.olympia`, etc.) for recovery.

`~/.olympia/` layout:
```
~/.olympia/
├── cache/<run_id>/        # ephemeral artifact cache, cleared on app shutdown
├── autosave/              # rotated autosaves
├── settings.json          # user prefs (theme override, cache size)
└── recent.json            # last 10 opened pipeline paths
```

---

## 10. Configuration

`config.py` — single Settings class (pydantic-settings). All env vars prefixed `OLYMPIA_`:

| Var | Default | Meaning |
|---|---|---|
| `OLYMPIA_HOST` | `127.0.0.1` | Bind address |
| `OLYMPIA_PORT` | `8000` | |
| `OLYMPIA_DATA_DIR` | `~/.olympia` | Cache, autosave, settings root |
| `OLYMPIA_NODE_TIMEOUT_S` | `300` | Per-node soft timeout |
| `OLYMPIA_CACHE_MAX_GB` | `2` | Cache eviction trigger (LRU, after each run; the current run's entries are kept) |
| `OLYMPIA_KEEP_CACHE` | `false` | Keep cached node results across restarts |
| `OLYMPIA_LOG_LEVEL` | `INFO` | structlog level |
| `OLYMPIA_ALLOW_CUSTOM_CODE` | `true` | Disables `custom_code` if false |
| `OLYMPIA_SCHEDULER` | `true` | Runs schedules while the server runs; false keeps them idle |

**Formerly Athena.** `config.py` copies `ATHENA_*` variables to `OLYMPIA_*` where unset and keeps using `~/.athena` while no `~/.olympia` exists; `connectors/secrets.py` reads the keychain service "athena" as a fallback; the library lists `.athena` files; `plugins.py` also loads the `athena.nodes` / `athena.connectors` entry-point groups; bundles' `needs_athena` is read as `needs_olympia`; and `olympia/_legacy.py` (installed from `olympia/__init__.py`, first on `sys.meta_path`) makes `athena.*` imports the very same `olympia.*` modules so old pickles load. `tests/test_legacy_names.py` covers each.

No environment variable should ever change the **on-the-wire schema**. Configuration affects behavior, not contracts.

---

## 11. Logging & errors

- `structlog` JSON logs to stdout. Each log line includes `run_id` and `node_id` when in scope (use `structlog.contextvars.bind_contextvars`).
- Don't log dataframe contents — log shapes, dtypes, column names at most.
- Don't `except Exception: pass` anywhere. Either re-raise or convert to a typed error.
- HTTP errors return `{ "detail": "...", "code": "STABLE_ERROR_CODE" }`. Frontend matches on `code`, not on message text.

Error codes (initial set):
- `PIPELINE_VALIDATION_FAILED`
- `PIPELINE_HAS_CYCLE`
- `RUN_ALREADY_IN_PROGRESS`
- `RUN_NOT_FOUND`
- `NODE_TYPE_UNKNOWN`
- `CONFIG_INVALID`
- `FILE_NOT_FOUND`
- `FILE_NOT_WRITABLE`

---

## 12. Testing

```
backend/tests/
├── test_dag.py               # topo sort + cycle detection edge cases
├── test_executor.py          # cancellation, error halts, caching, partial run
├── test_codegen.py           # snapshot tests for starter templates
├── test_handlers/
│   ├── test_csv_loader.py
│   ├── test_imputer.py
│   ├── test_rf.py            # one file per non-trivial handler
│   └── ...
├── test_api_pipelines.py     # FastAPI TestClient — happy paths + 4xx cases
├── test_ws.py                # async WS flow with a mocked executor
└── fixtures/
    ├── data/iris.csv
    ├── data/wine.csv
    └── pipelines/             # sample .olympia files for tests
```

Run with `uv run pytest -q`. Coverage target: 80% on `core/`, 60% overall (handlers don't all need exhaustive tests, but the executor and codegen do).

---

## 13. Performance & resource limits

- DataFrame previews: cap at 50 rows × 50 cols. Use `df.head(50).iloc[:, :50]`.
- Plot images: render at 600×400 dpi=80, JPEG isn't allowed (lossy), PNG only. Most plots stay under 50KB.
- Memory: assume single-node datasets fit in RAM. If a `csv_loader` reads >1GB, log a warning and proceed.
- The cache is best-effort. On low disk, evict LRU entries until under `OLYMPIA_CACHE_MAX_GB`.

---

## 14. Security posture

This is a **local** app. We trust the user. But:
- Bind to `127.0.0.1` by default. Document loudly that changing `OLYMPIA_HOST` to `0.0.0.0` exposes the user's filesystem to anyone on the network.
- `csv_loader` and friends accept arbitrary filesystem paths — that's intentional. No path sandboxing.
- `custom_code` runs `exec()` — gated behind `OLYMPIA_ALLOW_CUSTOM_CODE` and shown with a warning in the UI.
- CORS allowlist: `http://localhost:5173`, `http://127.0.0.1:5173`. Nothing else.
- No auth. If a future "share" feature is requested, that's a new product — not a config flag.

---

## 15. What not to do

- Don't introduce a database. Pipelines are files; runs are ephemeral.
- Don't run the executor in a subprocess or container in v1. Threadpool is enough.
- Don't pre-emptively support distributed execution, GPU scheduling, or queueing.
- Don't let `custom_code` import `os.system` without it being obvious — but also don't pretend a sandbox exists when it doesn't. Be honest with the user.
- Don't add cloud SDKs (boto3, gcloud) unless a specific node needs them, in which case make it an extras dep.
- Don't return `Any` from typed functions. If something is genuinely dynamic (artifacts, configs), use a proper union type.
- Don't tightly couple the executor to FastAPI. The executor takes a `broker` interface; tests can swap it for an in-memory list.
