"""A stand-in for the parts of PyAirbyte that Olympia uses, for tests (the real one pins pandas < 3).

"source-stub" has the streams users and orders; `count` in its config sets how many users it returns, and the token
"bad" fails the check. Results carry Airbyte's _airbyte_* bookkeeping columns, as PyAirbyte's do.
"""
import pandas as pd

__version__ = "0.0-stub"


class _Dataset:
    def __init__(self, df):
        self._df = df

    def to_pandas(self):
        return self._df


class _Source:
    def __init__(self, name, config):
        if name != "source-stub":
            raise ValueError(f"Connector {name} isn't in the registry")
        self.config, self.selected = config, []

    def check(self):
        if self.config.get("token") == "bad":
            raise ValueError("Check failed: 401 Unauthorized (bad credentials)")

    def get_available_streams(self):
        return ["users", "orders"]

    def select_streams(self, streams):
        self.selected = streams

    def read(self):
        n = int(self.config.get("count", 3))
        frames = {"users": pd.DataFrame({"id": range(n), "name": [f"user{i}" for i in range(n)]}),
                  "orders": pd.DataFrame({"id": [1, 2], "total": [9.5, 20.0]})}
        return {s: _Dataset(frames[s].assign(_airbyte_raw_id="x", _airbyte_extracted_at="2026-01-01")) for s in self.selected}


def get_source(name, config=None, install_if_missing=True, version=None):
    return _Source(name, config or {})
