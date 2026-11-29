"""SQL databases through SQLAlchemy: PostgreSQL, MySQL/MariaDB, SQLite, DuckDB, SQL Server, or any SQLAlchemy URL."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, SecretStr

from olympia.sdk.connector import ConnectorBase, Resource, TestResult, connector
from olympia.sdk.node import ui

if TYPE_CHECKING:
    import pandas as pd

# dialect -> (SQLAlchemy driver name, import name of the DB driver, pip extra)
DRIVERS: dict[str, tuple[str, str | None, str | None]] = {
    "postgresql": ("postgresql+psycopg", "psycopg", "postgres"),
    "mysql": ("mysql+pymysql", "pymysql", "mysql"),
    "sqlite": ("sqlite", None, None),
    "duckdb": ("duckdb", "duckdb_engine", "duckdb"),
    "mssql": ("mssql+pyodbc", "pyodbc", "mssql"),
}
DEFAULT_PORTS = {"postgresql": 5432, "mysql": 3306, "mssql": 1433}


class SqlConfig(BaseModel):
    dialect: Literal["postgresql", "mysql", "sqlite", "duckdb", "mssql", "url"] = "postgresql"
    host: str = "localhost"
    port: int = 5432
    database: str = ""
    username: str = ""
    password: SecretStr = SecretStr("")
    url: str = ""
    """Full SQLAlchemy URL for dialect="url" (without the password; that goes in Password)."""
    schema_: str = ""


def engine_url(cfg: SqlConfig) -> Any:
    from sqlalchemy.engine import URL, make_url

    if cfg.dialect == "url":
        if not cfg.url:
            raise ValueError("Enter a SQLAlchemy URL, e.g. postgresql+psycopg://user@host/db")
        url = make_url(cfg.url)
        pw = cfg.password.get_secret_value()
        return url.set(password=pw) if pw else url
    driver, module, extra = DRIVERS[cfg.dialect]
    if module is not None:
        import importlib.util
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f"The {cfg.dialect} driver isn't installed. Run: pip install 'olympia-backend[{extra}]'")
    if cfg.dialect in ("sqlite", "duckdb"):
        if not cfg.database:
            raise ValueError("Enter the database file path (or :memory:)")
        return URL.create(driver, database=cfg.database)
    return URL.create(driver, username=cfg.username or None, password=cfg.password.get_secret_value() or None,
                      host=cfg.host or None, port=cfg.port or None, database=cfg.database or None)


def make_engine(cfg: SqlConfig) -> Any:
    from sqlalchemy import create_engine
    return create_engine(engine_url(cfg), pool_pre_ping=True)


@connector(
    "sql", label="SQL Database", category="database",
    description="PostgreSQL, MySQL/MariaDB, SQLite, DuckDB, SQL Server, or any SQLAlchemy URL.",
    library="SQLAlchemy", license="MIT (SQLAlchemy; drivers have their own licenses)",
    fields={
        "dialect": ui("Database"),
        "host": ui("Host"),
        "port": ui("Port"),
        "database": ui("Database name or file", help="For SQLite and DuckDB: the file path, or :memory:"),
        "username": ui("Username"),
        "password": ui("Password", help="Stored in your OS keychain. Or enter env://VAR to read an environment variable."),
        "url": ui("SQLAlchemy URL", help="Only for Database = url. Leave the password out of the URL."),
        "schema_": ui("Default schema"),
    },
    extras={
        "PostgreSQL": "pip install 'olympia-backend[postgres]'",
        "MySQL / MariaDB": "pip install 'olympia-backend[mysql]'",
        "DuckDB": "pip install 'olympia-backend[duckdb]'",
        "SQL Server": "pip install 'olympia-backend[mssql]'",
    },
)
class SqlConnector(ConnectorBase):
    Config = SqlConfig

    def test(self, cfg: SqlConfig) -> TestResult:
        try:
            engine = make_engine(cfg)
        except Exception as exc:  # noqa: BLE001  (drivers raise many types; Test connection reports any of them)
            return TestResult(False, _clean_error(exc))
        return sql_test(engine, cfg.schema_ or None)

    def list(self, cfg: SqlConfig, path: str | None = None) -> list[Resource]:
        return sql_list(make_engine(cfg), path, cfg.schema_ or None, flat=cfg.dialect in ("sqlite", "duckdb"))

    def read(self, cfg: SqlConfig, query: str, limit: int | None = None) -> pd.DataFrame:
        return sql_read(make_engine(cfg), query, limit)


# ---- shared by every SQLAlchemy-backed connector (databases and warehouses) ---------------------------

def sql_test(engine: Any, schema: str | None, label: str = "") -> TestResult:
    """Connect, run SELECT 1, count the tables in the default schema."""
    from sqlalchemy import inspect, text
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            version = engine.dialect.server_version_info
            tables = len(inspect(conn).get_table_names(schema=schema))
    except Exception as exc:  # noqa: BLE001  (drivers raise many types; Test connection reports any of them)
        return TestResult(False, _clean_error(exc))
    ver = ".".join(map(str, version)) if version else ""
    name = label or f"{engine.dialect.name} {ver}".strip()
    return TestResult(True, f"Connected to {name} · {tables} tables" + (f" in {schema}" if schema else ""),
                      {"dialect": engine.dialect.name, "tables": tables})


def sql_list(engine: Any, path: str | None, schema: str | None, flat: bool = False) -> list[Resource]:
    """Schemas (when none is chosen), else the tables and views of ``path`` or the default schema."""
    from sqlalchemy import inspect
    with engine.connect() as conn:
        insp = inspect(conn)
        if path is None and not flat and not schema:
            return [Resource(s, s, "schema", True) for s in insp.get_schema_names()]
        target = path or schema or None
        prefix = f"{target}." if target else ""
        tables = [Resource(f"{prefix}{t}", t, "table") for t in insp.get_table_names(schema=target)]
        views = [Resource(f"{prefix}{v}", v, "view") for v in insp.get_view_names(schema=target)]
        return tables + views


def sql_read(engine: Any, query: str, limit: int | None = None) -> pd.DataFrame:
    import pandas as pd
    from sqlalchemy import text
    with engine.connect() as conn:
        if limit:
            chunks = pd.read_sql_query(text(query), conn, chunksize=limit)
            return next(iter(chunks), pd.DataFrame())
        return pd.read_sql_query(text(query), conn)


def _clean_error(exc: Exception) -> str:
    msg = str(getattr(exc, "orig", None) or exc).strip().splitlines()[0]
    return f"{type(exc).__name__}: {msg}"[:400]
