"""Cloud data warehouses through SQLAlchemy: Snowflake, BigQuery, Databricks SQL and Redshift.

Each connector asks only for what its warehouse needs and builds a SQLAlchemy engine; testing, listing and reading
are the SQL connector's (``sql_test`` / ``sql_list`` / ``sql_read``), so the SQL Query node reads from any of them.
Drivers are optional extras (``olympia-backend[snowflake]`` ...); Redshift speaks the PostgreSQL protocol and uses
psycopg. Secrets (passwords, tokens, the BigQuery key) live in the OS keychain like every connection's.
"""
from __future__ import annotations

import importlib.util
import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, SecretStr

from olympia.connectors.sql import _clean_error, sql_list, sql_read, sql_test
from olympia.sdk.connector import ConnectorBase, Resource, TestResult, connector
from olympia.sdk.node import ui

if TYPE_CHECKING:
    import pandas as pd

WAREHOUSE_TYPES = ("snowflake", "bigquery", "databricks", "redshift")
SQL_TYPES = ",".join(("sql", *WAREHOUSE_TYPES))
"""Connector types the SQL Query node accepts."""
SECRET_HELP = "Stored in your OS keychain. Or enter env://VAR to read an environment variable."


def _require(module: str, extra: str, label: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(f"The {label} driver isn't installed. Run: pip install 'olympia-backend[{extra}]' "
                           f"(in backend/: uv sync --extra {extra})")


class Warehouse(ConnectorBase):
    """test / list / read for a connector that can build a SQLAlchemy engine."""

    label = ""

    def engine(self, cfg: Any) -> Any:
        raise NotImplementedError

    def schema(self, cfg: Any) -> str | None:
        return str(getattr(cfg, "schema_", "") or "") or None

    def test(self, cfg: Any) -> TestResult:
        try:
            engine = self.engine(cfg)
        except Exception as exc:  # noqa: BLE001  (missing settings, driver or credentials: Test connection says which)
            return TestResult(False, _clean_error(exc))
        return sql_test(engine, self.schema(cfg), self.label)

    def list(self, cfg: Any, path: str | None = None) -> list[Resource]:
        return sql_list(self.engine(cfg), path, self.schema(cfg))

    def read(self, cfg: Any, query: str, limit: int | None = None) -> pd.DataFrame:
        return sql_read(self.engine(cfg), query, limit)


# ---- Snowflake ---------------------------------------------------------------------------------------

class SnowflakeConfig(BaseModel):
    account: str = ""
    user: str = ""
    password: SecretStr = SecretStr("")
    warehouse: str = ""
    database: str = ""
    schema_: str = ""
    role: str = ""


def snowflake_url(cfg: SnowflakeConfig) -> str:
    _require("snowflake.sqlalchemy", "snowflake", "Snowflake")
    if not cfg.account.strip() or not cfg.user.strip():
        raise ValueError("Enter the Snowflake account identifier and user")
    from snowflake.sqlalchemy import URL  # type: ignore[attr-defined]  # the public helper, re-exported without __all__
    parts = {"account": cfg.account.strip(), "user": cfg.user.strip(), "password": cfg.password.get_secret_value(),
             "database": cfg.database.strip(), "schema": cfg.schema_.strip(), "warehouse": cfg.warehouse.strip(), "role": cfg.role.strip()}
    return str(URL(**{k: v for k, v in parts.items() if v}))


@connector(
    "snowflake", label="Snowflake", category="warehouse",
    description="A Snowflake account: query tables and views with the SQL Query node.",
    library="snowflake-sqlalchemy", license="Apache-2.0 (snowflake-sqlalchemy, snowflake-connector-python)",
    fields={
        "account": ui("Account identifier", help="orgname-accountname, or the account locator with its region (xy12345.eu-west-1)"),
        "user": ui("User"),
        "password": ui("Password", help=SECRET_HELP),
        "warehouse": ui("Warehouse", help="The virtual warehouse that runs the queries"),
        "database": ui("Database"),
        "schema_": ui("Schema"),
        "role": ui("Role", help="Empty = the user's default role"),
    },
    extras={"Snowflake": "pip install 'olympia-backend[snowflake]'"},
)
class SnowflakeConnector(Warehouse):
    Config = SnowflakeConfig
    label = "Snowflake"

    def engine(self, cfg: SnowflakeConfig) -> Any:
        from sqlalchemy import create_engine
        return create_engine(snowflake_url(cfg), pool_pre_ping=True, connect_args={"login_timeout": 30})  # default: 120 s


# ---- BigQuery ----------------------------------------------------------------------------------------

class BigQueryConfig(BaseModel):
    project: str = ""
    dataset: str = ""
    credentials: SecretStr = SecretStr("")
    location: str = ""


def bigquery_engine(cfg: BigQueryConfig) -> Any:
    _require("sqlalchemy_bigquery", "bigquery", "BigQuery")
    if not cfg.project.strip():
        raise ValueError("Enter the Google Cloud project id")
    from sqlalchemy import create_engine
    kwargs: dict[str, Any] = {}
    key = cfg.credentials.get_secret_value().strip()
    if key:
        try:
            kwargs["credentials_info"] = json.loads(key)
        except ValueError as exc:
            raise ValueError("The service account key must be the JSON file's contents") from exc
    if cfg.location.strip():
        kwargs["location"] = cfg.location.strip()
    url = f"bigquery://{cfg.project.strip()}" + (f"/{cfg.dataset.strip()}" if cfg.dataset.strip() else "")
    try:
        return create_engine(url, **kwargs)
    except Exception as exc:
        if type(exc).__name__ == "DefaultCredentialsError":
            raise ValueError("No Google credentials: paste a service account key, or run `gcloud auth application-default "
                             "login` on this machine") from exc
        raise


@connector(
    "bigquery", label="BigQuery", category="warehouse",
    description="A Google BigQuery project: query tables and views with the SQL Query node.",
    library="sqlalchemy-bigquery", license="MIT (sqlalchemy-bigquery); Apache-2.0 (google-cloud-bigquery)",
    fields={
        "project": ui("Project id"),
        "dataset": ui("Default dataset", help="Tables without a dataset in the query are looked up here"),
        "credentials": ui("Service account key (JSON)", help="The key file's contents. Empty = Application Default Credentials "
                                                              "(gcloud auth application-default login). " + SECRET_HELP),
        "location": ui("Location", help="e.g. EU or us-central1. Empty = BigQuery's default"),
    },
    extras={"BigQuery": "pip install 'olympia-backend[bigquery]'"},
)
class BigQueryConnector(Warehouse):
    Config = BigQueryConfig
    label = "BigQuery"

    def engine(self, cfg: BigQueryConfig) -> Any:
        return bigquery_engine(cfg)

    def schema(self, cfg: BigQueryConfig) -> str | None:
        return cfg.dataset.strip() or None


# ---- Databricks --------------------------------------------------------------------------------------

class DatabricksConfig(BaseModel):
    host: str = ""
    http_path: str = ""
    token: SecretStr = SecretStr("")
    catalog: str = ""
    schema_: str = ""


def databricks_url(cfg: DatabricksConfig) -> Any:
    _require("databricks.sqlalchemy", "databricks", "Databricks")
    host = cfg.host.strip().removeprefix("https://").rstrip("/")
    if not host or not cfg.http_path.strip():
        raise ValueError("Enter the server hostname and the HTTP path of a SQL warehouse (its Connection details tab)")
    if not cfg.token.get_secret_value():
        raise ValueError("Enter a personal access token")
    from sqlalchemy.engine import URL
    query = {"http_path": cfg.http_path.strip(), "catalog": cfg.catalog.strip(), "schema": cfg.schema_.strip()}
    return URL.create("databricks", username="token", password=cfg.token.get_secret_value(), host=host,
                      query={k: v for k, v in query.items() if v})


@connector(
    "databricks", label="Databricks", category="warehouse",
    description="A Databricks SQL warehouse: query Unity Catalog tables with the SQL Query node.",
    library="databricks-sqlalchemy", license="Apache-2.0 (databricks-sqlalchemy, databricks-sql-connector)",
    fields={
        "host": ui("Server hostname", help="e.g. dbc-a1b2c3d4-e5f6.cloud.databricks.com"),
        "http_path": ui("HTTP path", help="e.g. /sql/1.0/warehouses/abcdef1234567890"),
        "token": ui("Access token", help="A personal access token. " + SECRET_HELP),
        "catalog": ui("Catalog"),
        "schema_": ui("Schema"),
    },
    extras={"Databricks": "pip install 'olympia-backend[databricks]'"},
)
class DatabricksConnector(Warehouse):
    Config = DatabricksConfig
    label = "Databricks"

    def engine(self, cfg: DatabricksConfig) -> Any:
        from sqlalchemy import create_engine
        return create_engine(databricks_url(cfg))


# ---- Redshift ----------------------------------------------------------------------------------------

class RedshiftConfig(BaseModel):
    host: str = ""
    port: int = 5439
    database: str = "dev"
    username: str = ""
    password: SecretStr = SecretStr("")
    schema_: str = "public"
    sslmode: Literal["require", "verify-full", "prefer", "disable"] = "require"


def redshift_url(cfg: RedshiftConfig) -> Any:
    _require("psycopg", "redshift", "Redshift (PostgreSQL)")
    if not cfg.host.strip() or not cfg.username.strip():
        raise ValueError("Enter the cluster or workgroup endpoint and the user")
    from sqlalchemy.engine import URL
    return URL.create("postgresql+psycopg", username=cfg.username.strip(), password=cfg.password.get_secret_value() or None,
                      host=cfg.host.strip().split(":")[0], port=cfg.port, database=cfg.database.strip() or None,
                      query={"sslmode": cfg.sslmode, "connect_timeout": "15"})  # a wrong endpoint fails in seconds, not minutes


@connector(
    "redshift", label="Amazon Redshift", category="warehouse",
    description="An Amazon Redshift cluster or Serverless workgroup: query tables with the SQL Query node.",
    library="psycopg", license="LGPL-3.0 (psycopg)",
    fields={
        "host": ui("Endpoint", help="e.g. my-cluster.abc123.eu-west-1.redshift.amazonaws.com (without :5439/dev)"),
        "port": ui("Port"),
        "database": ui("Database"),
        "username": ui("User"),
        "password": ui("Password", help=SECRET_HELP),
        "schema_": ui("Schema"),
        "sslmode": ui("SSL", help="Redshift requires encrypted connections by default"),
    },
    extras={"Redshift": "pip install 'olympia-backend[redshift]'"},
)
class RedshiftConnector(Warehouse):
    Config = RedshiftConfig
    label = "Redshift"

    def engine(self, cfg: RedshiftConfig) -> Any:
        from sqlalchemy import create_engine
        return create_engine(redshift_url(cfg), pool_pre_ping=True)


def export_url_hint(conn_type: str, config: dict[str, Any]) -> str:
    """For exported scripts: the SQLAlchemy URL shape of a connection, with its non-secret settings filled in."""
    c = {k: str(v or "") for k, v in config.items()}
    if conn_type == "snowflake":
        q = "&".join(f"{k}={c[k]}" for k in ("warehouse", "role") if c.get(k))
        return (f"snowflake://{c.get('user') or 'USER'}:PASSWORD@{c.get('account') or 'ACCOUNT'}/{c.get('database') or 'DATABASE'}"
                + (f"/{c['schema_']}" if c.get("schema_") else "") + (f"?{q}" if q else "") + "  (pip install snowflake-sqlalchemy)")
    if conn_type == "bigquery":
        return (f"bigquery://{c.get('project') or 'PROJECT'}" + (f"/{c['dataset']}" if c.get("dataset") else "")
                + "?credentials_path=/path/to/key.json  (or omit it for Application Default Credentials; pip install sqlalchemy-bigquery)")
    if conn_type == "databricks":
        q = "&".join(f"{k}={c[f]}" for k, f in (("http_path", "http_path"), ("catalog", "catalog"), ("schema", "schema_")) if c.get(f))
        return f"databricks://token:TOKEN@{c.get('host') or 'HOST'}?{q}  (pip install databricks-sqlalchemy)"
    if conn_type == "redshift":
        return (f"postgresql+psycopg://{c.get('username') or 'USER'}:PASSWORD@{c.get('host') or 'HOST'}:{c.get('port') or 5439}/"
                f"{c.get('database') or 'dev'}?sslmode={c.get('sslmode') or 'require'}  (pip install 'psycopg[binary]')")
    return "the database's SQLAlchemy URL"
