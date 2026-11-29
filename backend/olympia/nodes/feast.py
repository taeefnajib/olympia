"""Feast Features: add features from a Feast feature repository to a table of entities.

Feast pins pandas < 3, so it never runs in Olympia's environment: the work happens in Feast's own (the user's
repository virtualenv, or one Olympia creates; see ``olympia.isolated``). The helper in ``nodes/feast_core.py`` is
the job and the export.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from olympia.core.handler import ExecutionContext, HandlerResult
from olympia.nodes.export import EXPORT
from olympia.nodes.feast_core import _olympia_feast_features, _olympia_feast_job
from olympia.sdk import Port, node, ui
from olympia.utils.dataframes import preview_dataframe

PYTHON_HELP = ("The Python of an environment with Feast installed, or its folder (e.g. your feature repository's .venv), "
               "so the Feast version matches your registry. Empty = an environment Olympia creates on first use "
               "(needs the internet once; Feast's own versions never touch Olympia's)")


@node(
    "feast_features", reusable=False, label="Feast Features", category="feature",
    description="Add features from a Feast feature store to a table of entities: point-in-time values for training, or the latest for scoring",
    inputs=[Port("entities", "dataset")], outputs=[Port("dataset", "dataset")],
    fields={
        "repo_path": ui("Feature repository", help="The folder with feature_store.yaml"),
        "mode": ui("Values", help="historical: as of each row's timestamp, from the offline store (training data without "
                                  "leakage). online: the latest values from the online store (scoring)"),
        "features": ui("Features", help="view:feature names, comma-separated, e.g. driver_stats:conv_rate, driver_stats:avg_trips"),
        "feature_service": ui("Feature service", help="Instead of listing features: a feature service defined in the repository"),
        "timestamp_col": ui("Timestamp column", help="Historical: each row's point in time"),
        "entity_columns": ui("Entity columns", help="Online: the entity key columns, comma-separated. Empty = every column but the timestamp"),
        "feast_version": ui("Feast package", help="What Olympia's own environment installs, e.g. feast==0.40.1 to match your registry"),
        "python": ui("Python with Feast", help=PYTHON_HELP),
    },
    code=EXPORT["feast_features"],
    timeout_s=1800,
)
class FeastFeaturesHandler:
    class Config(BaseModel):
        repo_path: str = "feature_repo"
        mode: Literal["historical", "online"] = "historical"
        features: str = ""
        feature_service: str = ""
        timestamp_col: str = "event_timestamp"
        entity_columns: str = ""
        feast_version: str = "feast"
        python: str = ""

    def __call__(self, ctx: ExecutionContext) -> HandlerResult:
        from olympia.isolated.env import job_script, resolve_python, run_job
        cfg = self.Config(**ctx.config)
        entities = ctx.inputs[0] if ctx.inputs else None
        if entities is None:
            raise ValueError("Connect a table of entities (the keys Feast's feature views use, plus a timestamp for historical values)")
        repo = Path(cfg.repo_path).expanduser().resolve()
        if not (repo / "feature_store.yaml").is_file():
            raise ValueError(f"{repo} isn't a Feast repository (no feature_store.yaml in it)")
        if not cfg.features.strip() and not cfg.feature_service.strip():
            raise ValueError("Name the features (view:feature, comma-separated) or a feature service")
        log = ctx.logger.info
        python = resolve_python("feast", cfg.python, [cfg.feast_version.strip() or "feast"], log, ctx.cancelled)
        script = job_script(inspect.getsource(_olympia_feast_features), inspect.getsource(_olympia_feast_job), entry="_olympia_feast_job")
        args = {"repo_path": str(repo), "features": cfg.features, "feature_service": cfg.feature_service, "mode": cfg.mode,
                "timestamp_col": cfg.timestamp_col, "entity_columns": cfg.entity_columns}
        log(f"Retrieving {cfg.mode} features for {len(entities):,} rows with {python}")
        outputs, result = run_job(python, script, args, {"entities": entities}, log, ctx.cancelled)
        out = outputs["dataset"]
        added = [c for c in out.columns if c not in entities.columns and c != "event_timestamp"]
        log(f"Feast {result.get('feast_version', '')} added {len(added)} column(s) in {result.get('seconds', 0)} s")
        return HandlerResult(outputs=[out], preview=preview_dataframe(out), metrics={"rows": float(len(out)), "features": float(len(added))})
