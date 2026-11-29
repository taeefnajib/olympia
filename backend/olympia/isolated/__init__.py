"""Tools that run in their own Python environment (Feast, Airbyte), so their dependencies (pandas < 3, older DuckDB
and pyarrow, ...) never change Olympia's. See ``env.py``."""
