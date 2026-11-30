<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="Olympia" src="docs/assets/logo-light.png" width="420">
  </picture>
</p>

<p align="center">
  <b>Build, run and ship machine-learning pipelines visually, on your own machine.</b><br>
  An open-source alternative to SageMaker Canvas: wire nodes on a canvas, run real pandas, scikit-learn and XGBoost underneath, and export clean Python.
</p>

<p align="center">
  <a href="#setup"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="#setup"><img alt="React 18" src="https://img.shields.io/badge/react-18-61DAFB?logo=react&logoColor=black"></a>
  <a href="https://fastapi.tiangolo.com"><img alt="FastAPI" src="https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white"></a>
  <a href="https://scikit-learn.org"><img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E?logo=scikitlearn&logoColor=white"></a>
  <a href="#security-note"><img alt="Local-first, no telemetry" src="https://img.shields.io/badge/local--first-no%20telemetry-2ea44f"></a>
  <a href="https://github.com/taeefnajib/olympia/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/taeefnajib/olympia?style=flat&logo=github"></a>
</p>

<p align="center">
  <a href="#setup">Quick start</a> ·
  <a href="#features">Features</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a> ·
  <a href="docs/PLUGINS.md">Plugins</a>
</p>

<p align="center">
  <img alt="Loading a template, running it, and inspecting the results in Olympia" src="docs/assets/demo.gif" width="100%">
</p>

---

## Features

- **Visual pipelines that really run.** Drag nodes from a library of 100+ (loaders, cleaning, feature engineering, models, evaluation, explainability, forecasting, clustering), connect typed ports and click **Run**. Every node runs real Python in a worker process, and its status reflects what actually happened.
- **Inspect everything.** Data previews and full profiles of any table, metrics, plots, logs, and the exact Python each node becomes.
- **Export clean code.** A standalone Python script or Jupyter notebook that follows your graph, tested to produce the same results as Olympia. Also exports Airflow DAGs and Dagster jobs.
- **Connect to your data.** Databases (PostgreSQL, MySQL, SQL Server, SQLite, DuckDB), files, cloud storage, SaaS apps and REST APIs, with credentials kept in your OS keychain.
- **AutoML and tuning.** FLAML AutoML search, Optuna tuning, LightGBM / CatBoost / XGBoost, calibration and decision thresholds.
- **Track and register.** Optional MLflow experiment tracking and model registry, local or remote.
- **Serve and monitor.** Package a model and start a local prediction endpoint with Prometheus metrics and request logs; Evidently drift and data-quality reports; quality gates, fairness checks and model cards.
- **Automate.** Cron schedules for saved pipelines, with retraining only when the data drifts.
- **Fast iteration.** A content-addressed cache, "Run from here", subflows you can reuse, version comparison and dataset snapshots.
- **Local-first.** No account, no cloud, no telemetry. Light and dark themes.

## Screenshots

<table>
  <tr>
    <td width="50%"><img alt="A completed classification pipeline" src="docs/assets/canvas.jpg"><br><sub><b>Canvas.</b> A classification pipeline after a run: every node green, results cached for the next run.</sub></td>
    <td width="50%"><img alt="Metrics in the inspector" src="docs/assets/metrics.jpg"><br><sub><b>Metrics.</b> Real scores computed by scikit-learn, no mock numbers.</sub></td>
  </tr>
  <tr>
    <td><img alt="Confusion matrix preview" src="docs/assets/plot.jpg"><br><sub><b>Plots.</b> Confusion matrix, ROC, residuals, SHAP and more, downloadable as PNG.</sub></td>
    <td><img alt="Per-node generated code" src="docs/assets/code.jpg"><br><sub><b>Code.</b> The Python each node becomes in the export.</sub></td>
  </tr>
  <tr>
    <td><img alt="Export dialog" src="docs/assets/export.jpg"><br><sub><b>Export.</b> Script, notebook, pipeline JSON, Airflow DAG or Dagster job.</sub></td>
    <td><img alt="Schedules window" src="docs/assets/schedules.jpg"><br><sub><b>Schedules.</b> Run saved pipelines on cron, with a history of every run.</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img alt="Light theme" src="docs/assets/light.jpg"><br><sub><b>Light theme.</b> Both themes are first-class.</sub></td>
  </tr>
</table>

---

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| **Python** | 3.11 or newer | Backend runtime |
| **uv** | Latest | Python package manager |
| **Node.js** | 18 or newer | Frontend build toolchain |
| **npm** | 9 or newer | Frontend package manager |

### Install `uv` (Python package manager)

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart your terminal after installing so `uv` is on your `PATH`.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/taeefnajib/olympia.git
cd olympia
```

### 2. Install root dev tools

From the project root (installs `concurrently`, which runs both servers together):

```bash
npm install
```

### 3. Install backend dependencies

```bash
cd backend
uv sync
cd ..
```

This creates a `.venv` inside `backend/` and installs all Python dependencies (FastAPI, scikit-learn, pandas, XGBoost, SHAP, matplotlib, etc.).

### 4. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Running the app

### Start both servers at once (recommended)

From the project root:

```bash
npm run dev
```

This launches:
- **Backend** → `http://localhost:8001` (FastAPI + uvicorn, hot-reload on)
- **Frontend** → `http://localhost:5173` (Vite dev server, HMR on)

Open **`http://localhost:5173`** in your browser.

### Start servers individually

**Backend only:**
```bash
cd backend
uv run python -m uvicorn olympia.main:app --reload --port 8001
```

**Frontend only:**
```bash
cd frontend
npm run dev
```

> The frontend proxies `/api` and `/ws` to `localhost:8001` (set `BACKEND_PORT` to use another port), so both must be running for the app to work.

---

## Using the app

1. **Build a pipeline** — drag nodes from the left sidebar onto the canvas, connect output ports to input ports.
2. **Configure nodes** — click any node to open the inspector panel on the right; edit settings in the Settings tab.
3. **Run** — click **Run** (or press `Ctrl/⌘ + Enter`). Nodes light up green as they execute.
4. **Inspect results** — click a completed node and switch to the **Preview**, **Logs**, or **Metrics** tabs. In **Preview**, **Profile** opens a full profile of any table output, and **↓** downloads any output (tables as CSV, models as joblib files).
   The **Code** tab shows the Python that node becomes in the export (with **Full script** for everything); Custom Code and SQL fields are code editors with syntax highlighting. **Tidy layout** (the last button in the canvas controls) arranges the nodes left to right; Ctrl+Z undoes it.
5. **Export code** — click **Export Code** in the top bar to download a standalone Python script, a Jupyter notebook (one cell per node), the pipeline JSON, or an Airflow DAG / Dagster job. The code needs only the libraries it imports, follows your graph exactly, and is tested to produce the same results as running the pipeline in Olympia. Plots are saved as PNG files next to the script.
6. **Save / Load** — click **Save** (or `Ctrl/⌘ + S`) and enter a file path; **Load** opens a saved `.olympia` file or one from your library.

### Oly, the workflow assistant

Click the round **✨** button on the canvas (bottom right) to ask **Oly**. A chat opens above everything, with the app blurred behind it:

- **Build:** "Build a classifier from churn.csv with a train/test split and metrics" puts the nodes on the canvas, connected and configured.
- **Change:** "Add a scaler before the model", "Try LightGBM instead of the random forest", "Use 5-fold cross-validation" edit the workflow you have.
- **Ask:** "What does this workflow do?" answers without changing anything.

Each change is applied as **one undoable step**, listed under Oly's answer (added, removed and changed nodes, with old → new settings), with an **Undo** button while nothing else has changed since; Ctrl+Z works too. Your existing nodes never move; new ones are placed next to their neighbours.

Oly uses the **default model** from Settings → AI models. It sends the model the workflow, the list of available nodes and your saved connections' names, **never your data or credentials**. Every proposal passes the same checks as a hand-built workflow (real node types and settings, compatible ports, no cycles); if the model gets something wrong, Oly asks it to fix it (twice at most), and otherwise changes nothing. It never invents file paths or column names: it tells you which settings to fill in.

### AI models (Settings)

Click the **⚙ Settings** button in the top bar, then **AI models**, to connect the language models Olympia can use: Claude (Anthropic), OpenAI, Gemini, Grok (xAI), OpenRouter, DeepSeek, GLM (Zhipu / Z.ai) and Ollama (models on your own machine; no key, nothing leaves it). Nothing extra to install.

- **＋ Connect** a provider, paste its API key (stored in your OS keychain, or an `env://VAR` reference) and press **Test connection**: it checks the key and lists the models you can use, which then appear in the model field.
- **Default model** is the connection and model Oly, the workflow assistant, will use. LLM nodes can pick another connection.
- **Try it** sends a prompt and shows the answer, the time it took and the tokens used.
- Data goes to a provider only when a node or Oly uses its connection. Change *API base URL* for a proxy, Z.ai outside mainland China, or Ollama on another machine.
- **Prices** (optional, USD per million input / output tokens) turn the token counts the LLM nodes log into cost estimates. Olympia hard-codes no prices, since they change too often; OpenRouter connections use OpenRouter's published prices when you leave them empty.
- **Saved answers**: the LLM nodes keep every answer in a local file, so a row (or batch) they've already answered with the same model and settings costs nothing next time. The section shows how many there are and clears them.

### LLM Transform: a prompt on every row

The **LLM Transform** node (category *AI (LLM)*) sends a prompt for every row of a table to a language model and adds the answers as columns: classify, extract, summarise, translate, clean up. It uses an AI model connection (empty = the default model in Settings).

- Write the prompt with `{column}` placeholders: `Classify the sentiment of this review as positive, negative or neutral: {review}`.
- *Output: text* adds one column with the answer. *Output: fields* asks the model for a JSON object and adds one typed column per field: `sentiment: positive|negative|neutral, score: number, urgent: boolean`. Answers that don't fit (wrong option, not JSON) are asked again once, then left empty or stop the run, as you choose.
- **Max rows** (default 500) refuses to start on a bigger table, so a large dataset can't run up a bill by accident: raise it, or sample first. *Parallel requests* sets how many calls run at once.
- The Logs tab shows progress, the tokens used and, when the connection has prices, the estimated cost (and an estimate before it starts); **Stop** interrupts it.
- **Reuse saved answers** (on by default): rows answered before with the same prompt, model and settings come from the saved answers, so after editing the table only new or changed rows are sent. Turn it off for fresh answers.
- The exported script calls the same provider and model; it reads the key from the provider's usual environment variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `ZHIPUAI_API_KEY`; none for Ollama).

### LLM Synthetic Data

The **LLM Synthetic Data** node generates a table from a description and typed columns, for demos, tests, or data you can't share:

- *Describe the data*: what a row is and what's realistic ("customers of a subscription software company; most on the free plan; bigger firms spend more").
- *Columns* use the same syntax as LLM Transform's fields: `company: text, employees: integer, plan: free|pro|enterprise, monthly_spend: number, churned: boolean`.
- Rows are requested in batches (*Rows per request*, in parallel); every row is checked against the column types, rows that don't fit and duplicates are dropped, and more batches are requested until you have *Rows* rows. If the model stops producing new valid rows, the node says how many it got and how to get more.
- **Seed** (OpenAI, Grok, OpenRouter, Ollama: the providers whose APIs take one) makes the rows repeatable, with a different seed for each batch. Saved answers keep a result stable on every provider: asking for more rows reuses the batches already generated. The exported script generates a new table each time it runs (seeded where the provider allows).

### Connections (databases)

Click **Connections** in the top bar to save a database connection (PostgreSQL, MySQL/MariaDB, SQLite, DuckDB, SQL Server, or any SQLAlchemy URL), then use the **SQL Query** node to pull data from it.

- **Test connection** checks the settings before you save.
- Passwords are stored in your OS keychain (Windows Credential Manager, macOS Keychain, Secret Service), never in `.olympia` files or exported code. You can also enter `env://VAR_NAME` to read a secret from an environment variable.
- Pipelines refer to connections by name, so you can share a pipeline without sharing credentials.
- SQLite works out of the box. Other databases need their driver: `uv pip install -e ".[postgres]"` (or `mysql`, `duckdb`, `mssql`) in `backend/`.

### Data warehouses

Save a warehouse under **Connections → Warehouses**, then query it with the **SQL Query** node like any database:

| Warehouse | Install | You enter |
|---|---|---|
| Snowflake | `uv sync --extra snowflake` | account identifier, user, password, warehouse, database, schema, role |
| BigQuery | `uv sync --extra bigquery` | project, default dataset, a service account key (JSON) or nothing for Application Default Credentials, location |
| Databricks | `uv sync --extra databricks` | a SQL warehouse's server hostname and HTTP path, a personal access token, catalog, schema |
| Amazon Redshift | `uv sync --extra redshift` | cluster or Serverless endpoint, port, database, user, password, SSL mode |

**Test connection** connects and counts the tables in the default schema; the SQL Query node's table picker lists schemas, tables and views. Passwords, tokens and keys go to your OS keychain (or `env://VAR`). In exported code the SQL Query reads the connection's SQLAlchemy URL from an environment variable; the script's comment shows the URL's shape for that warehouse, with your non-secret settings filled in.

### Airbyte sources

Reach any of [Airbyte's sources](https://docs.airbyte.com/integrations/) (hundreds of APIs, SaaS apps and databases) through [PyAirbyte](https://docs.airbyte.com/using-airbyte/pyairbyte/getting-started):

- Under **Connections → APIs & SaaS → Airbyte source**, enter the connector (`source-github`, `source-hubspot`, `source-faker`, ...), its settings as JSON, and its credentials as a separate JSON object. The credentials go to your OS keychain and are merged into the settings only when the source runs.
- The **Airbyte Source** node reads one stream of the connection into a table (*Max records* keeps the first N rows). Airbyte's own bookkeeping columns (`_airbyte_*`) are dropped.
- **Like Feast, PyAirbyte runs in its own Python environment** (it needs older pandas, DuckDB and pyarrow than Olympia's). Olympia creates it on the first run of an Airbyte Source node (this needs the internet once), or you give *Python with PyAirbyte*. PyAirbyte then installs each source connector on its first use. **Test connection** runs the source's real check and lists its streams once that environment exists; before that, it says the environment isn't set up yet.
- The exported script calls PyAirbyte directly (`pip install airbyte`) and reads the credentials JSON from `OLYMPIA_<CONNECTION>_SECRETS`.

### Feast feature store

The **Feast Features** node adds features from a [Feast](https://feast.dev) feature repository to a table of entities:

- *Values: historical* gives each row the feature values **as of its timestamp** (point-in-time correct, from the offline store): training data without leakage. Connect a table with the entity keys and a timestamp column.
- *Values: online* gives the latest values from the online store, keyed by the entity columns: for scoring.
- Name the features (`driver_stats:conv_rate, driver_stats:avg_trips`) or a *Feature service* from the repository.

**Feast runs in its own Python environment**, because it needs pandas < 3 and Olympia uses pandas 3. Give *Python with Feast* (your feature repository's virtualenv, so the Feast version matches your registry), or leave it empty and Olympia creates one on first use in `~/.olympia/envs/feast` (this needs the internet once; set *Feast package* to e.g. `feast==0.40.1` to pin a version). Tables pass between the two as Parquet files. The exported script calls Feast directly, so run it where Feast is installed.

### Files, SQL and cloud storage

- **Parquet Loader** reads a Parquet file or a folder of Parquet files (a partitioned dataset); pick columns to read only what you need.
- **SQL Transform** runs SQL on your data with DuckDB: connected inputs are tables `in1` and `in2`, and you can query files directly (`SELECT * FROM 'data/*.parquet'`). Filter, join, aggregate, window functions.
- **Cloud File Loader** reads CSV, Parquet, JSON Lines or Excel from Amazon S3 (and S3-compatible stores such as MinIO and Cloudflare R2), Google Cloud Storage, Azure Blob / Data Lake, or a local folder. Save the bucket under **Connections → Object Storage** (with **Test connection** and a file browser); paths can be folders or globs like `sales/2026/*.parquet`. Install the driver you need: `uv sync --extra s3` (or `gcs`, `azure`). Exported code reads the same URL with pandas and takes credentials from the environment.

### SaaS apps

Pull data from **GitHub, Stripe, HubSpot, Jira, Zendesk or Shopify** without working out their endpoints and paging (`uv sync --extra api`):

1. **Connections → ＋ GitHub** (or another app): enter just what that app needs (a token; Jira and Zendesk also take your site and email; Shopify your shop name) and **Test connection**. Secrets go to your OS keychain or an `env://VAR` reference.
2. Add a **SaaS Fetch** node, choose the connection, then pick a **Resource** from the list (GitHub issues, Stripe invoices, HubSpot deals, Jira issues…). Some resources take **Parameters**, e.g. `{"owner": "dlt-hub", "repo": "dlt"}` for GitHub issues or `{"jql": "project = ABC"}` for Jira.

Each app's base URL, authentication and pagination are built in. They follow the apps' public API documentation and are tested against local mock servers, not the live services; please report any that don't work with your account. Use **API Fetch** for any other REST API.

### REST APIs

Pull JSON from any REST API with the **API Fetch** node (`uv sync --extra api`, which installs [dlt](https://dlthub.com)).

- Save the API under **Connections → REST API**: base URL, authentication (bearer token, API key in a header or query parameter, or basic auth) and any extra headers. Secrets go to your OS keychain; **Test connection** requests a path you choose.
- In the node, set the endpoint path, query parameters (JSON), and where the records are in the response (e.g. `data.items`, or leave it empty to detect).
- Pagination: *auto* (dlt detects it; check the Logs tab), *page number*, *offset*, *cursor*, *next URL* in the body, or a *Link header*. *Max pages* caps the number of requests (10 by default).
- Nested objects become columns like `address__city`; nested lists are left out and listed in the Logs tab, or keep everything as JSON with *Nested data → json*.
- dlt's anonymous telemetry is switched off, in Olympia and in exported scripts.

### Subflows: reusable groups of nodes

Select a few nodes (Ctrl-click them, or Shift-drag a box around them) and press **Ctrl+G** (or the group button in the canvas controls). They become one **subflow** node; the connections that crossed the selection become its inputs and outputs. It runs, caches and exports exactly like the nodes inside it.

Click a subflow to see the nodes inside with their status and previews, rename it, **Ungroup** it to edit (Ctrl+G again to regroup), or **Save to library**. Saved subflows appear under **My subflows** at the top of the node library; drag one into any pipeline.

### Serving: deploy a model

After a run, select a model node (or Pipeline Wrapper, Calibration, Decision Threshold…), open **Preview** and press **Deploy**. Olympia packages the trained model as a standalone prediction service in `~/.olympia/models/<name>/`:

- `service.py` (FastAPI: `POST /predict`, `GET /schema`, `GET /health`, interactive docs at `/docs`), `model.joblib`, `schema.json` (the features, their kinds and an example request built from medians, never a real row), pinned `requirements.txt`, a `Dockerfile`, a BentoML service with `bentofile.yaml`, and a README. It runs without Olympia.
- **Serving** (top bar) lists your packaged models. **Start endpoint** runs one locally (its own process, reachable only from this machine, stopped when Olympia stops); the test console sends a request and shows the answer. **Download .zip** to run it elsewhere: `python service.py`, `docker build`, or `bentoml serve`.
- **Build** turns a packaged model into a Docker image (`docker build`) or a Bento (`bentoml build`) with your own Docker / BentoML, in the background: the Serving window follows the build log and, when it's done, shows the command to run it (`docker run --rm -p 8000:8000 <name>:latest`). The first build downloads the base image and the pinned packages.
- **Kubernetes (KServe):** to serve the model on a cluster with KServe, give the image a registry name in **Build** (e.g. `ghcr.io/you/churn-model:1`), build it, and **Push image** (after `docker login`). Then pick a **Kubernetes cluster** connection and **Deploy to KServe**.
  - Olympia creates or replaces the InferenceService, follows it until it's Ready and shows its URL; **Delete from KServe** removes it.
  - Replicas can scale to zero when idle.
  - The service answers KServe's V1 protocol (`POST /v1/models/<name>:predict` with `{"instances": [...]}`) as well as `/predict`.
  - **Download manifest** gives the same InferenceService as YAML to `kubectl apply` yourself.

- **Batch predictions:** the **Batch Predict** node scores a whole table with a packaged model (its preprocessing included) and adds `prediction` and `proba_<class>` columns; follow it with CSV Export and schedule the pipeline for recurring scoring. Outside Olympia, the bundle does the same: `python service.py --predict-file new.csv --output predictions.csv` (CSV or Parquet).

**It takes raw rows.** The service replays the pipeline's fitted preprocessing before predicting: Missing Value Imputer, Scaler, One-Hot / Label Encoder, Type Converter, Column Renamer / Selector, Feature Generator, Date Feature Extractor, Text Vectorizer, PCA, String Splitter, Feature Importance Selection and Outlier Detector in clip or flag mode, each with exactly what it learned in training. A **Data Merge** that enriches the data from another table (inner or left join, one row per key on the right) is replayed as a lookup: the service joins each request with that table as it was in training, which is saved in the bundle, so check it's something you're happy to ship. Steps that only shape the training data (removing duplicates or outliers, sampling, SMOTE and other balancing) are skipped. Before packaging, Olympia replays the chain on the training rows and checks that it reproduces the model's training features exactly; if it doesn't, or a step can't be replayed (Custom Code, Data Validator, an outer join…), the Serving window names the steps requests must already reflect.

### ONNX: use a model outside Python

Install the extra once: `cd backend && uv sync --extra onnx` (skl2onnx, onnxmltools and ONNX Runtime). The **ONNX Export** node writes a trained model as an [ONNX](https://onnx.ai) file, which ONNX Runtime runs from C#, Java, JavaScript, C++, mobile apps or Python, without scikit-learn or PyTorch:

- Connect the model and the features it takes (`X_test` from a split works). Every model Olympia trains is supported: scikit-learn models (including Pipeline Wrap, Probability Calibration and Decision Threshold), XGBoost, LightGBM, CatBoost, the statsmodels models, AutoML (its best model), Voting and Stacking ensembles (the members and how they're combined, in one file), the PyTorch neural networks and the fine-tuned text classifier. Features must be numeric: preprocessing nodes before the split aren't part of the file.
- Every file has the same interface: one float input `input` of shape (rows, features) in the training column order, and the outputs `label` and `probabilities` (classifiers; one column per class) or `variable` (regressors). The feature names and classes are stored in the file's metadata.
- **Fine-tuned text classifiers** can't tokenise inside ONNX, so their file takes the tokenizer's output instead (`input_ids`, `attention_mask`, and `token_type_ids` for BERT), and the tokenizer is saved next to it (`model_tokenizer/`, loadable with Hugging Face `AutoTokenizer` or the `tokenizers` library in other languages). The inputs to feed are listed in the file's metadata. Files over 2 GB (very large models) aren't possible in ONNX's single-file format.
- **It checks the file:** ONNX Runtime runs it on up to *Rows to check* rows, and the report gives the largest difference from the model, label agreement and `verified` (1 when within *Tolerance*), so a **Quality Gate** can require it.

### Quality gates, fairness and model cards

- **Quality Gate** checks acceptance rules against the reports connected to it (Metrics, Fairness Check, drift detection…), one per line:

  ```
  f1 >= 0.9
  roc_auc > 0.85
  drifted_columns == 0
  demographic_parity_difference <= 0.1
  ```

  Connect the model through the gate (its *model* input and output) and put Model Saver, Register Model or anything you deploy after it: when a rule fails the run stops at the gate, so a weak model never reaches them. Set *When a rule fails* to *warn* to only log it.
- **Fairness Check** compares a binary classifier across the groups of a column you choose (region, gender, a one-hot column…): each group's selection rate, true-positive rate and accuracy, plus the demographic parity difference, equal opportunity difference and disparate impact ratio (below 0.8 breaks the common four-fifths rule of thumb). Gate on them like any metric.
- **Model cards:** every deployed bundle includes `MODEL_CARD.md` with the model, its data and preprocessing, the metrics and fairness results from the run, the quality gates it passed (or didn't), and sections for you to complete (intended use, limitations). The Serving window shows the same evidence.

### Monitoring: drift, data quality and live traffic

Install the extra once: `uv sync --extra monitoring` (Evidently).

- **Data Drift Report** compares a *current* table with a *reference* one (usually the training data), column by column, with [Evidently](https://www.evidentlyai.com/): K-S or chi-square by default, or the test you choose (Wasserstein, PSI, Jensen-Shannon…) and its threshold. The report says how many columns drifted (`drifted_columns`, `share_drifted`, `dataset_drift`), and the inspector's **Open report** shows Evidently's full interactive report.
- **Prediction Drift** runs the model on both tables and compares its predictions (and, for a binary classifier, its probabilities): `prediction_drift`, `probability_drift`.
- **Data Quality Report** summarises a table (missing values, duplicated rows, constant or empty columns, per-column statistics), side by side with a reference when one is connected.
- **Gate on them** like any metric: `drifted_columns == 0`, `prediction_drift == 0`, `missing_share <= 0.05` in a Quality Gate. With MLflow tracking on, the HTML reports are logged with the run (`olympia/reports/<node>/`).
- **Live traffic:** local endpoints log every predicted row (its raw features, the prediction and a timestamp) to `logs/requests.jsonl` in their bundle and expose **Prometheus metrics** at `/metrics` (requests by status, latency histogram, rows, predictions by class). The **Endpoint Requests** node reads that log as a table: connect it as the *current* input of Data Drift Report or Prediction Drift, with the training data as the reference, to see whether what the model receives still looks like what it learned from. Outside Olympia, `python service.py --log-requests requests.jsonl` does the same.

### Schedules: run pipelines automatically

**Schedules** (top bar) runs a saved pipeline file on a cron schedule: pick the file (or one from your library), a preset or a cron expression (`0 2 * * *` is every day at 02:00; the window shows what it means and the next three times), and save. **Run now** starts it immediately, and each schedule keeps the history of its runs: when, why, how long, and which node failed.

- Schedules run while Olympia is running, in this computer's local time. Times missed while Olympia was closed aren't caught up, and a scheduled run waits if another pipeline is running (it never starts twice). `OLYMPIA_SCHEDULER=false` keeps them without running them.
- The **saved file** runs, not the canvas: save your changes for the next run to pick them up.
- **Retrain only when the data drifts:** Data Drift Report (new data against the training data) → **Quality Gate** with the rule `dataset_drift == 1` and *When a rule fails* set to **skip**, with the new data passing through the gate into training and Model Saver / Register Model. Without drift the gate skips everything after it and the run still completes; with drift the model is retrained on the new data.
- **Airflow and Dagster:** *Export Airflow DAG* / *Export Dagster job* (in Schedules, or Export Code with a cron) give a zip with a DAG or job that runs each node as its own task (so the orchestrator shows every step and can retry one), on the schedule, plus the standalone script, ready to drop into your orchestrator.

### Comparing versions

**Compare** (top bar) shows what changed on the canvas since a saved pipeline: nodes added, removed or changed (each setting's old → new value, including execution settings and changes inside subflows), connection changes and pipeline settings. **Show on canvas** tags the new and changed nodes until you press **Clear**. Nodes are matched by id, so a node whose settings changed shows as changed, not as removed and re-added.

### Re-running fast: the cache and "Run from here"

- **Unchanged nodes aren't recomputed.** When you run again, every node whose settings, upstream nodes and input files are unchanged reuses its earlier result; it shows a **cached** tag and says so in its Logs tab. Change a node and only it and the nodes after it run again; edit the CSV file and everything that depends on it re-runs.
- Nodes that write files, register models, or read from databases, APIs, cloud storage or custom code always run, since the outside world may have changed. If what they return is unchanged, the nodes after them still come from the cache. Turn **Cache** off in a node's execution settings to make it always run.
- **Run from here** (in the inspector) re-runs the selected node and everything after it, taking the nodes before it from the cache. Hover the button to see which nodes will run.
- The cache is capped by `OLYMPIA_CACHE_MAX_GB` and cleared when Olympia stops, unless `OLYMPIA_KEEP_CACHE=true`.

### Dataset snapshots

The **Dataset Snapshot** node saves a Parquet copy of the table it receives, named after a hash of its contents (`training-data-3f9c1a....parquet` in `~/.olympia/snapshots` or a folder you choose), and passes the table on. The same data always gives the same file, written once; any change gives a new one. Read a snapshot back with the **Parquet Loader** to reproduce a run on exactly the same data.

### Data profiling

After a run, click a node, open **Data Preview** and press **Profile** next to a table output. The profile shows:

- an overview (rows, columns by type, missing cells, duplicate rows, memory) and each column's type, missing share, unique values, distribution and summary;
- **findings**: empty or constant columns, heavy missingness, ID-like columns, high-cardinality categories, strong skew, duplicate rows, a missing or imbalanced target, and columns that look like they leak the target;
- the **target**'s distribution and which columns carry information about it (mutual information). The target is a column named `target` unless you pick another.

Tables over 100,000 rows are profiled on a random sample, and the header says so. Download the table as CSV or Parquet from the same window. Outputs are kept until Olympia restarts.

### More models and smarter tuning

- **LightGBM** and **LightGBM Regressor** (included) and **CatBoost** / **CatBoost Regressor** (`uv sync --extra catboost`; handles text columns without one-hot encoding). Connect `X_val`/`y_val` and set *Early stopping rounds* to stop adding trees when validation stops improving.
- **OLS Regression** and **Logistic Regression (statsmodels)** (`uv sync --extra stats`): the classic statistical models with inference. Besides the model, they output a coefficient table (estimate, standard error, t/z statistic, p-value, 95% interval), and the Logs tab shows the full statsmodels summary. Choose *HC3* standard errors when the error variance isn't constant. The models plug into every downstream node (Metrics, Confusion Matrix, Calibration, Decision Threshold, Predict…). Features must be numeric with no missing values.
- **PR-AUC**: the Metrics node now reports average precision next to ROC AUC, and the **Precision-Recall Curve** node plots precision against recall with the no-skill baseline. On imbalanced data it is a more honest score than ROC AUC.
- **Neural Network** and **Neural Network Regressor (PyTorch)** (`uv sync --extra torch`): feed-forward networks with configurable hidden layers, activation, dropout, Adam/AdamW/SGD and weight decay. Features are standardised for you (they must be numeric, with no missing values). Connect `X_val`/`y_val` and set *Early stopping rounds* to stop when the validation loss stops improving and keep the best epoch's weights; the Logs tab shows the loss as it trains, and **Stop** interrupts training. *Device: auto* uses a GPU when PyTorch sees one (only CPU runs are reproducible bit for bit). The exported script contains the same small network class, so it trains identically.
- **HP Tuning Config → Optuna** (`uv sync --extra optuna`): smarter search than grid or random. A value list of more than three numbers (`10-200`) is searched as a range; each trial is cross-validated and shown in the Logs tab.

### Text embeddings (Hugging Face)

Install the extra once: `cd backend && uv sync --extra transformers` (Hugging Face Transformers and PyTorch). Then use the **Text Embeddings** node to turn a text column into numbers any model can learn from:

- Pick the **Text column** and a **Model**: any Hugging Face Hub encoder (the default, `sentence-transformers/all-MiniLM-L6-v2`, is small and good; BGE, E5 and other BERT-style models work too) or a local folder. The first use downloads the model to `~/.cache/huggingface`; after that it works offline. Private or gated models read `HF_TOKEN` from the environment.
- The output replaces the text column with one column per dimension (`emb_0`, `emb_1`, …; 384 for MiniLM), ready for a Train/Test Split and any model, Clustering or PCA. *Keep text column* keeps it alongside.
- *Pooling* `mean` with *Normalize* on is what sentence-transformers models expect; `cls` takes the first token's vector. Pin a **Revision** (a commit hash) so results can't change when the model is updated on the Hub.
- The Logs tab shows progress and **Stop** interrupts it. Large datasets or big models may need a longer node timeout (*Execution settings*) on the first run, while the model downloads.
- The exported script embeds the same way (the helper is included in it). Deployed models don't replay this step yet: a model trained on embeddings expects the `emb_*` columns in requests.

### Fine-tuning text classifiers (Hugging Face)

With the same extra (`uv sync --extra transformers`), the **Fine-tune Text Classifier** node trains a transformer (DistilBERT by default; BERT, RoBERTa, DeBERTa and other Hub models work) to classify a text column:

- Connect `X_train`/`y_train` from a Train/Test Split as for any model, with the text in `X` (pick its **Text column**; other columns are ignored). The output is a regular model: Metrics, Confusion Matrix, Calibration, Decision Threshold, Predict and Model Saver all work with it.
- Connect `X_val`/`y_val` (Train/Val/Test Split) and set *Early stopping rounds* to stop when the validation loss stops improving and keep the best epoch. The Logs tab shows the steps and each epoch's losses and validation accuracy; **Stop** interrupts training.
- It's slow on a CPU: start with a few hundred to a few thousand texts, *Max tokens* 64-128 and 2-3 epochs, or use a GPU (*Device: auto*). The node's default timeout is an hour instead of the usual 5 minutes; raise it under *Execution settings* if you need more.
- **Deploy it** like any model: the service takes raw text in requests (`{"rows": [{"review": "Loved it"}]}`), after replaying any preprocessing before the split. The exported script fine-tunes the same way; call `model.save_pretrained("folder")` on the model to get a Hugging Face folder.

### Lineage (OpenLineage, Marquez, OpenMetadata)

Open **Tracking** in the top bar and tick **Send lineage (OpenLineage)** to report every run of the pipeline as [OpenLineage](https://openlineage.io) events: no extra install.

- **What's sent:** the pipeline run (start, then complete / failed / stopped) and one job per node, with its inputs and outputs: the real sources and sinks (files, SQL connections with the query, cloud storage, APIs, Airbyte streams, Feast, saved models and exports) and the tables passed between nodes, with their schema and row count. Each node's job carries its exported Python, so the code behind every arrow is visible in your catalog.
- **Where:** by default a local file (`~/.olympia/lineage/events.jsonl`). Or save a connection under **Connections → Experiment tracking → OpenLineage**: *marquez* (e.g. `http://localhost:5000`), *openmetadata* (e.g. `http://localhost:8585` with a bot's JWT token; events go to its OpenLineage endpoint), any OpenLineage *http* collector (endpoint configurable), or a *file*. **Test connection** checks the server and the token.
- Lineage problems (server down, token refused) show as a warning on the run and stop the lineage for that run; they never fail it. Nothing is sent unless you turn it on.

### Experiment tracking and model registry (MLflow)

Install the extra once: `cd backend && uv sync --extra mlflow`. Then click **Tracking off** in the top bar to turn tracking on for the pipeline.

- Every run is logged to MLflow: each node's settings, metrics, the trained models, the pipeline file and its exported Python script.
- Runs go to Olympia's built-in local store (`~/.olympia/mlflow`, created on first use in about 20 seconds) or to your own MLflow server: add it under **Connections** as an *MLflow Tracking Server*.
- **Runs** shows the experiment's history. Select two or more runs to compare them side by side: best values in green, settings that differ in amber.
- The **Register Model** node registers a trained model (with an optional alias such as `champion`); **Load Registered Model** brings one back into any pipeline, by alias or version.
- To browse the local store in MLflow's own UI: `uv run mlflow ui --backend-store-uri sqlite:///$HOME/.olympia/mlflow/mlflow.db`.

### Forecasting

The **Time Series** nodes work on one series: a date column and a numeric target at a regular frequency (daily, weekly, monthly, hourly...).

- **Time Series Split** sorts by date and holds out the most recent rows. It never shuffles, so the model never sees the future.
- **Forecaster** fits on the training rows and forecasts the test period, or *Horizon* steps past the end when no test set is connected. Methods:
  - *seasonal_naive*: repeats the last season. The baseline every model should beat.
  - *ets*: exponential smoothing (Holt-Winters), with additive or damped trend and additive or multiplicative seasonality.
  - *arima*: seasonal ARIMA with the orders you set.
  - *gbm_lags*: gradient boosting on lagged changes, forecasting step by step.

  It outputs the forecast table (with a prediction interval, except for *gbm_lags*) and, with a test set, MAE, RMSE, MAPE, sMAPE, MASE (below 1 beats the seasonal-naive baseline) and interval coverage. *ets* and *arima* need `uv sync --extra stats`.
- **Backtest** repeats fit-and-forecast over several cut-off dates (rolling origin) and averages the scores: a more reliable estimate than one test window.

The season length comes from the frequency (7 for daily, 12 for monthly, 52 for weekly, 24 for hourly) unless you set it. Repeated dates, missing values and gaps are reported with what to do; forecast several series by filtering to one first.

### Clustering

- **K-Means** (set *Clusters* to 0 to pick k by silhouette), **Hierarchical Clustering** and **DBSCAN** (finds clusters of any shape and marks outliers as -1) add a `cluster` column to the table. Features are the numeric columns, standardised by default so no column dominates by its units. K-Means also outputs a model that assigns new rows to clusters.
- **Cluster Evaluation** reports silhouette (higher is better), Davies-Bouldin (lower is better) and Calinski-Harabasz scores, draws the clusters on their first two principal components, and outputs a profile: each cluster's size and average feature values.

### Calibration and decision thresholds

For classifiers whose probabilities or cut-off matter (risk scores, fraud, churn):

- **Probability Calibration** makes predicted probabilities match how often the class actually occurs (sigmoid, or isotonic for larger data). Check the result with **Calibration Curve** on the test set: a reliability diagram plus the Brier score and expected calibration error.
- **Decision Threshold** picks the probability cut-off for a binary classifier: best F1 or balanced accuracy, the most recall at a minimum precision (or the reverse), or the lowest cost when a missed positive costs more than a false alarm. Its plot shows precision, recall and F1 at every threshold, and the report compares the chosen threshold with the default 0.5.

Both tune on data the model wasn't fitted on: connect `X_val`/`y_val` from **Train/Val/Test Split**, or leave them empty to use k-fold cross-validation on the training set. Never tune on the test set; evaluate on it afterwards.

### AutoML

Install the extra once: `cd backend && uv sync --extra automl` (FLAML with LightGBM and XGBoost; note that it pins XGBoost below 3.0). Then use the **AutoML Search** node, or load the **AutoML Classification** template.

- It tries several model families (LightGBM, XGBoost, random forest, extra trees, linear models, …) and their hyperparameters within a time budget, and outputs the best model, ready for the Metrics, Confusion Matrix and Register Model nodes.
- Task and metric are inferred unless you set them (ROC AUC for binary classification, log loss for multiclass, R² for regression).
- The preview is a leaderboard: each family's best validation score and how many trials it got. Progress streams to the Logs tab.
- Validation scores come from cross-validation on the training data, so they are usually a little optimistic: judge the model by the Metrics node on the test split.
- In a tracked pipeline the leaderboard and the winning configuration are logged to the run.

### Execution settings

Each node's inspector has an **Execution** section: a timeout, retries with backoff, and whether to reuse cached results. Every pipeline runs in a separate worker process, so a crashing or hung node can't take the app down, and **Stop** always works.

**Runs on** picks where a node runs: the local worker (default) or **Ray**. With Ray, the node runs as a Ray task with the CPUs, memory and GPUs you set reserved for it, and joblib work inside it (forests, grid and random search, cross-validation with `n_jobs`) spreads over the cluster.

- **Ray (local cluster)** starts a Ray cluster on this machine for the run (a few seconds), handy to use a GPU or more cores without changing anything else.
- For a remote cluster, add a **Ray cluster** connection (Connections → ＋ Ray cluster) with its address (`ray://head:10001`), then choose it in **Runs on**. Olympia can send its own code with each task; the cluster needs the ML libraries the node uses (the connection's *Extra pip packages* can install them).
- Install with `uv pip install 'olympia-backend[ray]'`. Results are cached the same way wherever a node ran, logs arrive when a Ray node finishes, and the exported script always runs locally.

**Another machine (a runner):** to run nodes on a GPU box or a server next to the data, install Olympia there and start `olympia-runner`. It listens on 127.0.0.1:8765 and prints a token. Then add an **Olympia runner** connection with its URL and token, and choose it in **Runs on**.

- **Reaching it:** the simplest safe way is an SSH tunnel: `ssh -L 8765:127.0.0.1:8765 you@gpu-box`, then use `http://127.0.0.1:8765` as the URL. To serve it on a network, give it a token you choose (`OLYMPIA_RUNNER_TOKEN`) and TLS (`--ssl-certfile/--ssl-keyfile`). Whoever has the token can run code on that machine.
- **While it runs:** the node's logs stream into the inspector, Stop cancels it on the runner, and `--max-jobs` sets how many nodes it runs at once (the rest wait).
- **File paths** in a node that runs on a runner are that machine's paths (handy for data that lives there). Inputs from earlier nodes are sent along with it.

**Kubernetes:** add a **Kubernetes cluster** connection and choose it in **Runs on** to run a node as a Kubernetes Job. Install the client with `uv pip install 'olympia-backend[k8s]'`.

- **Cluster access** comes from your kubeconfig (a context in it), or the service account when Olympia runs inside the cluster. Nothing secret is stored in the connection.
- **Container image:** Python with the libraries your nodes use, plus `fsspec` and your artifact store's driver (e.g. `s3fs`). Olympia's own code is sent with each Job unless the image already has `olympia-backend`. For example:
  `FROM python:3.11-slim` + `RUN pip install pandas scikit-learn matplotlib pyarrow structlog pydantic pydantic-settings cloudpickle fsspec s3fs` (plus xgboost, lightgbm… if your nodes use them). Matching the library versions you train with locally keeps results identical.
- **Artifact store:** where the node's inputs and outputs are exchanged, e.g. `s3://my-bucket/olympia`. Olympia reaches it with its usual credentials (or a saved storage connection); pods reach it through cluster identity (a service account) or a Secret loaded as environment variables.
- The node's CPU, memory and GPUs become the pod's requests and limits (`nvidia.com/gpu`), and its timeout becomes the Job's deadline, so the pod stops even if Olympia isn't around.
- **Stop** deletes the Job. A wrong image fails the node straight away rather than at the deadline. A pod that crashes is kept for an hour for `kubectl logs`.


### Plugins

Nodes and connectors can come from separately installed Python packages. See [`docs/PLUGINS.md`](docs/PLUGINS.md); `GET /api/plugins` lists what's installed.

### Starter templates

Click **Templates** in the top bar to load a pre-built pipeline. Each template's CSV Loader node points at a small synthetic dataset that ships in `backend/`, so every template runs successfully out of the box with no setup:

| Template | Nodes | Dataset |
|----------|-------|---------|
| Classification Starter | CSV → Imputer → Scaler → Train/Test → Random Forest → Metrics + Confusion Matrix | `backend/data.csv` (300 rows, 4 features + binary `target`) |
| Regression Pipeline | CSV → Imputer → Feature Gen → Train/Test → Linear Regression → Metrics + Residuals | `backend/regression_data.csv` (300 rows, 3 numeric features + continuous `target`) |
| NLP Pipeline | CSV → TF-IDF → Train/Test → Logistic Regression → Metrics + SHAP | `backend/nlp_data.csv` (300 short review-style sentences + binary `target`) |
| AutoML Classification | CSV → Imputer → Train/Test → AutoML Search (30 s) → Metrics + Confusion Matrix | `backend/data.csv` (needs the `automl` extra) |
| Sales Forecasting | CSV → Time Series Split → ETS and a seasonal-naive baseline, plus a 4-fold Backtest | `backend/timeseries_data.csv` (two years of daily `sales`: trend, weekly and yearly seasonality; ETS needs the `stats` extra) |
| Customer Segmentation | CSV → K-Means (k chosen by silhouette) → Cluster Evaluation | `backend/customers_data.csv` (600 customers, 5 numeric features, 4 underlying segments) |

The classification, regression and NLP datasets include a handful of missing values so the Missing Value Imputer node has real work to do, and each is regenerable via the script the datasets were originally produced with (`np.random.default_rng(42)`, so results are reproducible).

---

## Running tests

### Backend

```bash
cd backend
uv run pytest
```

Optional extras (`mlflow`, `automl`, `catboost`, `optuna`, `api`, `stats`, `monitoring`, `torch`, `transformers`, `onnx`) have their own tests, which are skipped when the extra isn't installed: `uv sync --all-extras` runs everything.

```bash
# Verbose output
uv run pytest -v

# A specific file
uv run pytest tests/test_executor.py -v
```

### Frontend

```bash
cd frontend
npm test
```

---

## Project structure

```
olympia/
├── package.json          # root dev scripts (npm run dev, install:all)
│
├── frontend/             # React 18 + TypeScript + Vite
│   └── src/
│       ├── components/   # TopBar, LeftSidebar, GraphCanvas, RightSidebar, modals
│       ├── nodes/        # BaseNode custom React Flow node
│       ├── store/        # Zustand: pipelineStore, executionStore, uiStore
│       ├── hooks/        # useRunPipeline, useAutosave, useTheme, useKeyboardShortcuts
│       ├── lib/          # api client, WebSocket client, DAG utils, validation
│       ├── registry/     # nodeRegistry.ts — single source of truth for node UI metadata
│       └── types/        # TypeScript types mirroring backend Pydantic schemas
│
└── backend/              # FastAPI + Python ML stack
    ├── olympia/
    │   ├── api/          # REST routes: /api/pipelines, /api/runs, /api/nodes
    │   ├── core/         # DAG executor, registry, cache, event broker, codegen
    │   ├── nodes/        # ML node handlers (data, quality, feature, model, eval, deploy…)
    │   ├── schemas/      # Pydantic models for pipeline, events, artifacts
    │   ├── storage/      # .olympia file save/load, autosave rotation
    │   └── utils/        # DataFrame previews, matplotlib → base64, logging
    └── tests/            # pytest suite
```

---

## Configuration

All backend settings are environment variables prefixed `OLYMPIA_`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLYMPIA_HOST` | `127.0.0.1` | Bind address (keep as-is; see security note below) |
| `OLYMPIA_PORT` | `8000` | Backend port |
| `OLYMPIA_DATA_DIR` | `~/.olympia` | Cache, autosave, and settings root |
| `OLYMPIA_NODE_TIMEOUT_S` | `300` | Per-node soft timeout in seconds |
| `OLYMPIA_CACHE_MAX_GB` | `2` | Size limit of the node-result cache; the least recently used results are dropped first |
| `OLYMPIA_KEEP_CACHE` | `false` | Keep cached node results when Olympia restarts (otherwise the cache is cleared on exit) |
| `OLYMPIA_LOG_LEVEL` | `INFO` | structlog level |
| `OLYMPIA_ALLOW_CUSTOM_CODE` | `true` | Set to `false` to disable the Custom Code node |
| `OLYMPIA_SCHEDULER` | `true` | Set to `false` to keep schedules without running them |

Example — raise the node timeout:

```bash
OLYMPIA_NODE_TIMEOUT_S=600 uv run python -m uvicorn olympia.main:app --reload --port 8001
```

---


### Coming from Athena?

Olympia was called Athena. Everything you saved keeps working:

- If `~/.athena` exists and `~/.olympia` doesn't, Olympia keeps using `~/.athena` (rename the folder to `~/.olympia` whenever you like).
- `ATHENA_*` environment variables are still read (`OLYMPIA_*` wins when both are set), and so is `ATHENA_RUNNER_TOKEN`.
- Connection secrets saved in the keychain under "athena" are still found; new ones are stored under "olympia".
- `.athena` pipeline files load and appear in your library; new saves use `.olympia`.
- Models, bundles and plugins made before the rename still load (`athena.*` imports resolve to `olympia.*`).

## Keyboard shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl/⌘ + Enter` | Run pipeline |
| `Ctrl/⌘ + Z` | Undo |
| `Ctrl/⌘ + Shift + Z` | Redo |
| `Ctrl/⌘ + S` | Save pipeline |
| `Delete / Backspace` | Remove selected node or edge |
| `Esc` | Deselect all |

---

## Autosave & recovery

The app autosaves your pipeline to `~/.olympia/autosave/latest.olympia` every 10 seconds when there are unsaved changes. On next launch, if the autosave differs from the default starter pipeline, Olympia automatically restores it and shows a notification.

Up to 5 rotated autosave snapshots are kept (`autosave-1.olympia` … `autosave-5.olympia`).

---

## Data files

Node file paths (e.g. in the **CSV Loader**) are resolved relative to the directory where you started uvicorn. Use absolute paths to be safe:

```
/Users/you/datasets/iris.csv        # macOS / Linux
C:\Users\you\datasets\iris.csv      # Windows
```

---

## Security note

Olympia binds to `127.0.0.1` by default and is intended for **single-user, local use only**. Do not set `OLYMPIA_HOST=0.0.0.0` unless you understand the implications — the backend exposes your local filesystem and can execute arbitrary Python via the Custom Code node.

---

## Troubleshooting

**"Couldn't reach the backend" toast on Run**
- Make sure `uvicorn` is running on port 8001 (or the port in `BACKEND_PORT`).
- Check the terminal for Python import errors on startup.

**Frontend shows a blank page**
- Open browser devtools console for errors.
- Confirm `npm run dev` is running and the Vite server is on port 5173.

**`uv: command not found`**
- Re-open your terminal after installing uv, or run `source ~/.bashrc` / `source ~/.zshrc`.

**`error: uv trampoline failed to canonicalize script path` (Windows)**
- uv's `.exe` launchers (`uvicorn.exe`, `pytest.exe`) can fail on some drives, such as a drive from another Windows install. Run the module instead: `uv run python -m uvicorn ...`, `uv run python -m pytest`. `npm run dev` already does this.

**Port 8001 already in use**
```bash
# macOS / Linux
lsof -i :8001 | grep LISTEN
kill -9 <PID>

# Windows PowerShell
netstat -ano | findstr :8001
Stop-Process -Id <PID> -Force
```

**Python version mismatch**
- Olympia requires Python 3.11+. Check with `python --version` or `python3 --version`.
- `uv` will automatically use the right version if you have it installed; otherwise install Python 3.11 from [python.org](https://www.python.org/downloads/).
