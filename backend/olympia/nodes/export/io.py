"""Export templates for nodes that talk to external systems. Exported code never contains credentials:
it reads them from environment variables (or the provider's standard credential chain)."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines

V = dict[str, Any]


def db_connector(v: V) -> str:
    env = "OLYMPIA_" + "".join(c if c.isalnum() else "_" for c in (v["connection"] or "database")).upper() + "_URL"
    head = f"\n{v['out_dataset']} = {v['out_dataset']}.head({int(v['limit'])})" if v["limit"] else ""
    hint = "the database's SQLAlchemy URL"
    try:
        from olympia.connectors.store import get_connection
        from olympia.connectors.warehouse import WAREHOUSE_TYPES, export_url_hint
        record = get_connection(v["connection"]) if v["connection"] else None
        if record and record["type"] in WAREHOUSE_TYPES:
            hint = export_url_hint(str(record["type"]), record["config"])
    except Exception:  # an unknown or deleted connection: the generic hint
        hint = "the database's SQLAlchemy URL"
    return lines("import os", "import pandas as pd", "from sqlalchemy import create_engine, text",
                 f"# Set {env} to {hint}, for connection {v['connection']!r}.",
                 f"with create_engine(os.environ[{env!r}]).connect() as _conn:",
                 f"    {v['out_dataset']} = pd.read_sql_query(text({v['query']!r}), _conn){head}")


def duckdb_sql(v: V) -> str:
    regs = [f"in1 = {v['in_in1']}" if v["in_in1"] != "None" else "", f"in2 = {v['in_in2']}" if v["in_in2"] != "None" else ""]
    return lines("import duckdb", *regs, f"{v['out_dataset']} = duckdb.sql({v['query']!r}).df()")


def storage_loader(v: V) -> str:
    out = v["out_dataset"]
    try:
        from olympia.connectors.storage import StorageConfig, detect_format, url
        from olympia.connectors.store import get_connection
        cfg = StorageConfig(**get_connection(v["connection"])["config"])
    except Exception:
        return lines("import pandas as pd", f"# Connection {v['connection']!r} isn't saved on this machine: set the file URL here.",
                     f"{out} = pd.read_parquet('s3://bucket/{v['path']}')")
    target = url(cfg, v["path"])
    kind = detect_format(target, v["format"]) or "parquet"
    opts: dict[str, Any] = {}
    if cfg.protocol == "s3" and cfg.endpoint_url:
        opts["client_kwargs"] = {"endpoint_url": cfg.endpoint_url}
    if cfg.protocol == "azure" and cfg.azure_account_name:
        opts["account_name"] = cfg.azure_account_name
    if cfg.anonymous:
        opts["token" if cfg.protocol == "gcs" else "anon"] = "anon" if cfg.protocol == "gcs" else True
    note = {"s3": "# Credentials: the standard AWS chain (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, ~/.aws, or an instance role).",
            "gcs": "# Credentials: GOOGLE_APPLICATION_CREDENTIALS or Application Default Credentials.",
            "azure": "# Credentials: set AZURE_STORAGE_KEY (or use Azure default credentials).", "local": ""}[cfg.protocol]
    reader = {"parquet": "read_parquet", "csv": "read_csv", "tsv": "read_csv", "json": "read_json", "jsonl": "read_json", "excel": "read_excel"}[kind]
    extra = ", sep='\\t'" if kind == "tsv" else ", lines=True" if kind == "jsonl" else ""
    imp = ""
    if cfg.protocol == "azure":
        so, imp = f", storage_options={{**{opts!r}, 'account_key': os.environ.get('AZURE_STORAGE_KEY')}}", "import os"
    else:
        so = f", storage_options={opts!r}" if opts else ""
    head = f".head({int(v['limit'])})" if v["limit"] else ""
    if any(c in str(v["path"]) for c in "*?["):  # a glob: read every matching file and stack them
        open_opts = so.replace(", storage_options=", ", **") if so else ""
        return lines("import fsspec", "import pandas as pd", imp, note,
                     f"_files = fsspec.open_files({target!r}, mode='rb'{open_opts})",
                     f"{out} = pd.concat([pd.{reader}(_f.open(){extra}) for _f in _files], ignore_index=True){head}")
    return lines("import pandas as pd", imp, note, f"{out} = pd.{reader}({target!r}{extra}{so}){head}")


def mlflow_register(v: V) -> str:
    alias = (f"mlflow.MlflowClient().set_registered_model_alias({v['model_name']!r}, {v['alias']!r}, _mv_{v['var']}.version)" if v["alias"] else "")
    return lines("import mlflow",
                 "# Registers into the server in MLFLOW_TRACKING_URI (Olympia's local store is sqlite:///<home>/.olympia/mlflow/mlflow.db).",
                 f"with mlflow.start_run(run_name='register {v['model_name']}'):",
                 f"    _info_{v['var']} = mlflow.sklearn.log_model({v['in_model']}, name='model', serialization_format='cloudpickle')",
                 f"_mv_{v['var']} = mlflow.register_model(_info_{v['var']}.model_uri, {v['model_name']!r})", alias,
                 f"{v['out_report']} = f'Registered {v['model_name']} version {{_mv_{v['var']}.version}}'", f"print({v['out_report']})")


def mlflow_load(v: V) -> str:
    uri = f"models:/{v['model_name']}@{v['alias']}" if str(v["alias"]).strip() else f"models:/{v['model_name']}/{v['version'] or 'latest'}"
    return lines("import mlflow", "# Reads from the server in MLFLOW_TRACKING_URI.", f"{v['out_model']} = mlflow.sklearn.load_model({uri!r})")


EXPORT: dict[str, Template] = {f.__name__: f for f in [db_connector, duckdb_sql, storage_loader, mlflow_register, mlflow_load]}


def api_fetch(v: V) -> str:
    """dlt REST source, as in Olympia. Secrets come from OLYMPIA_<CONNECTION>_TOKEN / _PASSWORD."""
    from pydantic import SecretStr

    from olympia.connectors.http_api import HttpApiConfig, paginator_config, parse_json_object, rest_config
    out, var = v["out_dataset"], v["var"]
    prefix = "OLYMPIA_" + "".join(c if c.isalnum() else "_" for c in (v["connection"] or "api")).upper()
    try:
        from olympia.connectors.store import get_connection
        conn = HttpApiConfig(**get_connection(v["connection"])["config"])
    except Exception:
        return lines("import pandas as pd", f"# Connection {v['connection']!r} isn't saved on this machine: fill in the API details here.",
                     f"{out} = pd.DataFrame()")
    conn = conn.model_copy(update={"token": SecretStr("__ENV_TOKEN__"), "password": SecretStr("__ENV_PASSWORD__")})
    config = rest_config(conn, v["path"], parse_json_object(v["params"], "Query parameters"), v["data_selector"],
                         paginator_config(v["paginator"], v["page_param"], int(v["page_size"]), v["response_path"]))
    source = (repr(config).replace("'__ENV_TOKEN__'", f"os.environ[{prefix + '_TOKEN'!r}]")
              .replace("'__ENV_PASSWORD__'", f"os.environ[{prefix + '_PASSWORD'!r}]"))
    needs = [n for n, used in ((f"{prefix}_TOKEN", "_TOKEN'" in source), (f"{prefix}_PASSWORD", "_PASSWORD'" in source)) if used]
    return lines(
        "import os", "import dlt", "import duckdb", "from dlt.sources.rest_api import rest_api_source",
        f"# Set {' and '.join(needs)} before running (connection {v['connection']!r})." if needs else "",
        f"_src_{var} = rest_api_source({source})",
        f"_src_{var}.max_table_nesting = 0  # keep nested values as JSON" if v["nested"] == "json" else "",
        f"_src_{var}.resources['data'].add_limit({int(v['max_pages'])})" if v["max_pages"] else "",
        f"_pipe_{var} = dlt.pipeline(pipeline_name='olympia_{var}', destination=dlt.destinations.duckdb('olympia_{var}.duckdb'), dataset_name='fetched')",
        f"_pipe_{var}.run(_src_{var})",
        f"with duckdb.connect('olympia_{var}.duckdb', read_only=True) as _con:",
        f"    {out} = _con.execute('SELECT * FROM fetched.data').df().drop(columns=['_dlt_load_id', '_dlt_id'], errors='ignore')",
    )


EXPORT["api_fetch"] = api_fetch


def dataset_snapshot(v: dict) -> str:
    from olympia.nodes.snapshot import default_folder
    folder = str(v["folder"]).strip() or default_folder()
    return lines(f"_path, _hash = _olympia_snapshot({v['in_dataset']}, {folder!r}, {v['name']!r})",
                 "print('Snapshot', _hash, '->', _path)", f"{v['out_dataset']} = {v['in_dataset']}")


EXPORT["dataset_snapshot"] = dataset_snapshot


def saas_fetch(v: dict) -> str:
    """The preset's dlt REST config, as in Olympia. Secrets come from OLYMPIA_<CONNECTION>_<FIELD> variables."""
    import re

    from pydantic import SecretStr

    from olympia.connectors.saas import PAGINATOR_MARKER, rest_source_config
    from olympia.connectors.saas_presets import PRESETS
    out, var = v["out_dataset"], v["var"]
    prefix = "OLYMPIA_" + "".join(c if c.isalnum() else "_" for c in (v["connection"] or "saas")).upper()
    try:
        from olympia.connectors.store import get_connection
        saved = get_connection(v["connection"])
        preset = PRESETS[saved["type"].removeprefix("saas_")]
    except Exception:
        return lines("import pandas as pd", f"# SaaS connection {v['connection']!r} isn't saved on this machine.", f"{out} = pd.DataFrame()")
    from olympia.connectors.saas import config_model
    secret_fields = [c.name for c in preset.credentials if c.secret]
    values = {k: val for k, val in saved["config"].items() if k not in secret_fields}
    values.update({f: SecretStr(f"__ENV_{f.upper()}__") for f in secret_fields})
    config = rest_source_config(preset, config_model(preset)(**values), v["resource"], v["params"], live_paginator=False)
    source = repr(config)
    for f in secret_fields:
        source = source.replace(f"'__ENV_{f.upper()}__'", f"os.environ[{prefix + '_' + f.upper()!r}]")
    source = re.sub(rf"'{PAGINATOR_MARKER}(\{{.*?\}})'", lambda m: f"_OlympiaHasMorePaginator(**{m.group(1)})", source)
    envs = " and ".join(f"{prefix}_{f.upper()}" for f in secret_fields)
    return lines(
        "import os", "import dlt", "import duckdb", "from dlt.sources.rest_api import rest_api_source",
        f"# {preset.label}: set {envs} before running (connection {v['connection']!r}).",
        f"_src_{var} = rest_api_source({source})",
        f"_src_{var}.max_table_nesting = 0  # keep nested values as JSON" if v["nested"] == "json" else "",
        f"_src_{var}.resources['data'].add_limit({int(v['max_pages'])})" if v["max_pages"] else "",
        f"_pipe_{var} = dlt.pipeline(pipeline_name='olympia_{var}', destination=dlt.destinations.duckdb('olympia_{var}.duckdb'), dataset_name='fetched')",
        f"_pipe_{var}.run(_src_{var})",
        f"with duckdb.connect('olympia_{var}.duckdb', read_only=True) as _con:",
        f"    {out} = _con.execute('SELECT * FROM fetched.data').df().drop(columns=['_dlt_load_id', '_dlt_id'], errors='ignore')",
    )


EXPORT["saas_fetch"] = saas_fetch
