"""Warehouse connections (Snowflake, BigQuery, Databricks, Redshift): real SQLAlchemy engines from each connector's
settings (no network), clean errors, the shared list/read path through the SQL Query node (an SQLite engine stands
in for the warehouse), and the export hint. No real warehouse is contacted."""
import json
from pathlib import Path

import pandas as pd
import pytest
import structlog
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from olympia.connectors import secrets
from olympia.connectors.warehouse import (
    BigQueryConfig,
    DatabricksConfig,
    DatabricksConnector,
    RedshiftConfig,
    SnowflakeConfig,
    SnowflakeConnector,
    bigquery_engine,
    databricks_url,
    export_url_hint,
    redshift_url,
    snowflake_url,
)
from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.main import app
from olympia.schemas.pipeline import PipelineSpec

client = TestClient(app)


@pytest.fixture(autouse=True)
def memory_secrets():
    old = secrets.get_store()
    secrets.set_store(secrets.MemoryStore())
    yield
    secrets.set_store(old)


def test_snowflake_url_escapes_the_password_and_carries_warehouse_and_role():
    pytest.importorskip("snowflake.sqlalchemy")
    url = snowflake_url(SnowflakeConfig(account="xy12345.eu-west-1", user="ana", password="p@ss/w", warehouse="WH",
                                        database="SALES", schema_="PUBLIC", role="ANALYST"))
    assert url.startswith("snowflake://ana:p%40ss%2Fw@xy12345.eu-west-1/SALES/PUBLIC?")
    assert "warehouse=WH" in url and "role=ANALYST" in url
    assert SnowflakeConnector().engine(SnowflakeConfig(account="a", user="u")).dialect.name == "snowflake"
    with pytest.raises(ValueError, match="account identifier and user"):
        snowflake_url(SnowflakeConfig(account="a"))


def test_databricks_and_redshift_urls():
    pytest.importorskip("databricks.sqlalchemy")
    url = databricks_url(DatabricksConfig(host="https://dbc-1.cloud.databricks.com/", http_path="/sql/1.0/warehouses/abc",
                                          token="dapi123", catalog="main", schema_="sales"))
    assert url.render_as_string(hide_password=True) == \
        "databricks://token:***@dbc-1.cloud.databricks.com?catalog=main&http_path=%2Fsql%2F1.0%2Fwarehouses%2Fabc&schema=sales"
    assert DatabricksConnector().engine(DatabricksConfig(host="h", http_path="/p", token="t")).dialect.name == "databricks"
    with pytest.raises(ValueError, match="personal access token"):
        databricks_url(DatabricksConfig(host="h", http_path="/p"))
    url = redshift_url(RedshiftConfig(host="c.abc.eu-west-1.redshift.amazonaws.com:5439", username="ana", password="pw"))
    assert url.render_as_string(hide_password=True) == \
        "postgresql+psycopg://ana:***@c.abc.eu-west-1.redshift.amazonaws.com:5439/dev?connect_timeout=15&sslmode=require"


def _service_account_key() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    return json.dumps({"type": "service_account", "project_id": "my-project", "private_key_id": "k1", "private_key": pem,
                       "client_email": "olympia@my-project.iam.gserviceaccount.com", "client_id": "1",
                       "token_uri": "https://oauth2.googleapis.com/token"})


def test_bigquery_engine_from_a_key_or_a_clear_error(monkeypatch):
    pytest.importorskip("sqlalchemy_bigquery")
    engine = bigquery_engine(BigQueryConfig(project="my-project", dataset="sales", credentials=_service_account_key(), location="EU"))
    assert engine.dialect.name == "bigquery" and engine.url.render_as_string() == "bigquery://my-project/sales"
    with pytest.raises(ValueError, match="JSON file's contents"):
        bigquery_engine(BigQueryConfig(project="p", credentials="not json"))
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    def no_adc(*args, **kwargs):
        raise DefaultCredentialsError("none")
    monkeypatch.setattr(google.auth, "default", no_adc)
    with pytest.raises(ValueError, match="gcloud auth application-default login"):
        bigquery_engine(BigQueryConfig(project="p"))


def test_missing_driver_and_unreachable_warehouse_are_explained(monkeypatch):
    res = client.post("/api/connections/test", json={"type": "redshift", "config": {"host": "warehouse.invalid", "username": "u", "sslmode": "disable"}}).json()
    assert not res["ok"] and "OperationalError" in res["message"]
    import olympia.connectors.warehouse as wh
    monkeypatch.setattr(wh.importlib.util, "find_spec", lambda name: None)
    res = client.post("/api/connections/test", json={"type": "snowflake", "config": {"account": "a", "user": "u"}}).json()
    assert not res["ok"] and "olympia-backend[snowflake]" in res["message"]


@pytest.fixture
def warehouse_db(tmp_path: Path, monkeypatch):
    """A Snowflake connection whose engine is an SQLite file with a table and a view."""
    db = tmp_path / "wh.sqlite"
    engine = create_engine(f"sqlite:///{db}")
    pd.DataFrame({"region": ["EU", "US", "EU"], "revenue": [10.0, 20.0, 5.0]}).to_sql("orders", engine, index=False)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE VIEW eu_orders AS SELECT * FROM orders WHERE region = 'EU'")
    monkeypatch.setattr(SnowflakeConnector, "engine", lambda self, cfg: engine)
    client.put("/api/connections", json={"name": "snow", "type": "snowflake", "config": {
        "account": "xy12345", "user": "ana", "password": "secret-pw", "warehouse": "WH", "database": "SALES", "schema_": ""}}).raise_for_status()
    return engine


def test_test_list_and_the_sql_query_node_read_through_a_warehouse(warehouse_db):
    from olympia.nodes.data import DbConnectorHandler
    res = client.post("/api/connections/test", json={"type": "snowflake", "name": "snow", "config": {"account": "xy12345", "user": "ana"}}).json()
    assert res["ok"] and res["message"].startswith("Connected to Snowflake · 1 tables")
    names = [r["name"] for r in client.get("/api/connections/snow/resources", params={"path": "main"}).json()["resources"]]
    assert names == ["orders", "eu_orders"]
    ctx = ExecutionContext(node_id="q", node_type="db_connector", config={"connection": "snow", "query": "SELECT region, SUM(revenue) AS revenue FROM orders GROUP BY region ORDER BY region"},
                           inputs=[], run_id="r", cache_dir=Path("."), logger=structlog.get_logger())
    out = DbConnectorHandler()(ctx).outputs[0]
    assert out.to_dict("list") == {"region": ["EU", "US"], "revenue": [15.0, 20.0]}


def test_the_sql_query_node_offers_warehouse_connections_and_exports_a_url_hint(warehouse_db):
    spec = client.get("/api/nodes").json()["nodes"]
    query = next(n for n in spec if n["type"] == "db_connector")
    assert next(f for f in query["config"] if f["id"] == "connection")["connector"] == "sql,snowflake,bigquery,databricks,redshift"
    pipeline = PipelineSpec.model_validate({"nodes": [{"id": "q", "type": "db_connector", "position": {"x": 0, "y": 0},
                                                       "config": {"connection": "snow", "query": "SELECT 1"}}], "edges": []})
    code = pipeline_to_python(pipeline)
    assert "# Set OLYMPIA_SNOW_URL to snowflake://ana:PASSWORD@xy12345/SALES?warehouse=WH" in code
    assert "secret-pw" not in code
    assert export_url_hint("bigquery", {"project": "p", "dataset": "d"}).startswith("bigquery://p/d?credentials_path=")
