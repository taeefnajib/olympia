"""Feast feature retrieval, run in Feast's own environment (``olympia.isolated``).

``_olympia_feast_features`` is self-contained: Olympia builds the job script from its source, and codegen copies it
verbatim into exported scripts, so both retrieve features the same way. ``_olympia_feast_job`` is the job's entry.
"""
from __future__ import annotations


def _olympia_feast_features(entities, repo_path, features="", feature_service="", mode="historical",
                            timestamp_col="event_timestamp", entity_columns="", log=print):
    """Features from a Feast repository for the rows of ``entities`` (a DataFrame of entity keys).

    ``mode="historical"``: point-in-time correct values as of each row's ``timestamp_col`` (for training; reads the
    offline store). ``mode="online"``: the latest values from the online store (for scoring), keyed by
    ``entity_columns`` (empty = every column but the timestamp). Features are ``view:feature`` names, comma-separated,
    or a ``feature_service``. Returns (the table with the features added, info).
    """
    import os

    import feast
    import pandas as pd
    if not os.path.isfile(os.path.join(repo_path, "feature_store.yaml")):
        raise ValueError(f"{repo_path!r} isn't a Feast repository (no feature_store.yaml in it)")
    store = feast.FeatureStore(repo_path=repo_path)
    if feature_service.strip():
        wanted = store.get_feature_service(feature_service.strip())
        log(f"Feature service {feature_service.strip()!r}")
    else:
        wanted = [f.strip() for f in features.split(",") if f.strip()]
        if not wanted:
            raise ValueError("Name the features (view:feature, comma-separated) or a feature service")
        log(f"{len(wanted)} feature(s): {', '.join(wanted[:8])}{' ...' if len(wanted) > 8 else ''}")
    rows = entities.copy()
    if mode == "online":
        keys = [c.strip() for c in entity_columns.split(",") if c.strip()] or [c for c in rows.columns if c != timestamp_col]
        missing = [k for k in keys if k not in rows.columns]
        if missing:
            raise ValueError(f"Entity columns not in the data: {missing}")
        found = store.get_online_features(features=wanted, entity_rows=rows[keys].to_dict("records")).to_df()
        extra = [c for c in found.columns if c not in keys]
        out = pd.concat([rows.reset_index(drop=True), found[extra].reset_index(drop=True)], axis=1)
    else:
        if timestamp_col not in rows.columns:
            raise ValueError(f"Historical features need each row's time: no column {timestamp_col!r} "
                             f"(columns: {list(rows.columns)[:20]})")
        rows = rows.rename(columns={timestamp_col: "event_timestamp"}) if timestamp_col != "event_timestamp" else rows
        rows["event_timestamp"] = pd.to_datetime(rows["event_timestamp"], utc=True)
        out = store.get_historical_features(entity_df=rows, features=wanted).to_df()
        if timestamp_col != "event_timestamp":
            out = out.rename(columns={"event_timestamp": timestamp_col})
    return out, {"rows": len(out), "feast_version": getattr(feast, "__version__", "")}


def _olympia_feast_job(inputs, args, log):
    """The job's entry (``olympia.isolated.env.job_script``)."""
    out, info = _olympia_feast_features(inputs["entities"], args["repo_path"], args.get("features", ""),
                                        args.get("feature_service", ""), args.get("mode", "historical"),
                                        args.get("timestamp_col", "event_timestamp"), args.get("entity_columns", ""), log)
    return {"dataset": out}, info
