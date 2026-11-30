"""A stand-in for the parts of Feast that Olympia uses, for tests (the real Feast needs pandas < 3).

A repository is a folder with feature_store.yaml and features.parquet (columns: the entity key, event_timestamp, then
one column per feature of the view named in the yaml's `view:` line). Historical retrieval is a point-in-time join;
online retrieval returns each key's latest values. The feature service "all" means every feature.
"""
import os

import pandas as pd

__version__ = "0.0-stub"


class _Result:
    def __init__(self, df):
        self._df = df

    def to_df(self):
        return self._df


class FeatureStore:
    def __init__(self, repo_path):
        yaml = open(os.path.join(repo_path, "feature_store.yaml"), encoding="utf-8").read()
        self.view = next(line.split(":", 1)[1].strip() for line in yaml.splitlines() if line.startswith("view:"))
        self.key = next(line.split(":", 1)[1].strip() for line in yaml.splitlines() if line.startswith("entity:"))
        self.data = pd.read_parquet(os.path.join(repo_path, "features.parquet"))
        self.data["event_timestamp"] = pd.to_datetime(self.data["event_timestamp"], utc=True)

    def get_feature_service(self, name):
        if name != "all":
            raise ValueError(f"Feature service {name} does not exist")
        return [f"{self.view}:{c}" for c in self.data.columns if c not in (self.key, "event_timestamp")]

    def _columns(self, features):
        cols = []
        for f in features:
            view, _, col = f.partition(":")
            if view != self.view or col not in self.data.columns:
                raise ValueError(f"Feature {f} does not exist")
            cols.append(col)
        return cols

    def get_historical_features(self, entity_df, features):
        cols = self._columns(features)
        left = entity_df.sort_values("event_timestamp").reset_index(drop=True)
        right = self.data[[self.key, "event_timestamp", *cols]].sort_values("event_timestamp")
        return _Result(pd.merge_asof(left, right, on="event_timestamp", by=self.key, direction="backward"))

    def get_online_features(self, features, entity_rows):
        cols = self._columns(features)
        latest = self.data.sort_values("event_timestamp").groupby(self.key).tail(1).set_index(self.key)
        rows = [{self.key: r[self.key], **{c: latest[c].get(r[self.key]) for c in cols}} for r in entity_rows]
        return _Result(pd.DataFrame(rows))
