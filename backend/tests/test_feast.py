"""Feast Features and the separate-environment runner (olympia.isolated). Jobs run as real subprocesses with
Olympia's own Python and a stand-in `feast` package (tests/stubs/feast) on their path: the plumbing (Parquet in and
out, live logs, errors, Stop, environment resolution) is real; only Feast is stood in. Nothing is downloaded."""
import sys
from pathlib import Path

import pandas as pd
import pytest
import structlog

from olympia.core.codegen import pipeline_to_python
from olympia.core.handler import ExecutionContext
from olympia.isolated import env as isolated
from olympia.nodes.feast import FeastFeaturesHandler
from olympia.schemas.pipeline import PipelineSpec

STUBS = str(Path(__file__).parent / "stubs")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "driver_repo"
    root.mkdir()
    (root / "feature_store.yaml").write_text("project: drivers\nview: driver_stats\nentity: driver_id\n", encoding="utf-8")
    pd.DataFrame({
        "driver_id": [1, 1, 2, 2],
        "event_timestamp": pd.to_datetime(["2026-01-01", "2026-01-10", "2026-01-01", "2026-01-10"], utc=True),
        "conv_rate": [0.1, 0.5, 0.2, 0.7], "avg_trips": [10, 50, 20, 70],
    }).to_parquet(root / "features.parquet")
    return root


@pytest.fixture(autouse=True)
def stub_feast(monkeypatch):
    monkeypatch.setattr(isolated, "EXTRA_PYTHONPATH", [STUBS])


def _run(config: dict, entities: pd.DataFrame, cancelled: bool = False):
    ctx = ExecutionContext(node_id="f", node_type="feast_features", config={"python": sys.executable, **config}, inputs=[entities],
                           run_id="r", cache_dir=Path("."), logger=structlog.get_logger(), _cancelled=lambda: cancelled)
    return FeastFeaturesHandler()(ctx)


ENTITIES = pd.DataFrame({"driver_id": [1, 2, 1], "when": pd.to_datetime(["2026-01-05", "2026-01-12", "2026-01-20"]), "label": [0, 1, 1]})


def test_historical_features_are_point_in_time(repo):
    res = _run({"repo_path": str(repo), "features": "driver_stats:conv_rate, driver_stats:avg_trips", "timestamp_col": "when"}, ENTITIES)
    out = res.outputs[0].sort_values(["driver_id", "when"]).reset_index(drop=True)
    assert list(out.columns) == ["driver_id", "when", "label", "conv_rate", "avg_trips"]
    assert out["conv_rate"].tolist() == [0.1, 0.5, 0.7]  # driver 1 on the 5th sees the 1st's value, not the 10th's
    assert res.metrics == {"rows": 3.0, "features": 2.0}


def test_online_features_and_feature_services(repo):
    out = _run({"repo_path": str(repo), "mode": "online", "feature_service": "all", "entity_columns": "driver_id"}, ENTITIES).outputs[0]
    assert out["conv_rate"].tolist() == [0.5, 0.7, 0.5] and out["label"].tolist() == [0, 1, 1]  # the latest values, rows kept


def test_errors_come_back_clean(repo, tmp_path):
    with pytest.raises(ValueError, match="isn't a Feast repository"):
        _run({"repo_path": str(tmp_path), "features": "x:y"}, ENTITIES)
    with pytest.raises(ValueError, match="Name the features"):
        _run({"repo_path": str(repo)}, ENTITIES)
    with pytest.raises(isolated.JobError, match="Feature driver_stats:speed does not exist"):
        _run({"repo_path": str(repo), "features": "driver_stats:speed", "timestamp_col": "when"}, ENTITIES)
    with pytest.raises(isolated.JobError, match="no column 'event_timestamp'"):
        _run({"repo_path": str(repo), "features": "driver_stats:conv_rate"}, ENTITIES)
    with pytest.raises(isolated.JobError, match="No Python interpreter"):
        _run({"repo_path": str(repo), "features": "driver_stats:conv_rate", "python": str(tmp_path / "nope" / "python")}, ENTITIES)


def test_stop_kills_the_job(repo):
    with pytest.raises(RuntimeError, match="cancelled"):
        _run({"repo_path": str(repo), "features": "driver_stats:conv_rate", "timestamp_col": "when"}, ENTITIES, cancelled=True)


def test_olympias_environment_is_created_once_and_reused(tmp_path, monkeypatch):
    """ensure_env runs the setup commands only when the environment or its packages change."""
    from olympia.config import settings
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    commands: list[list[str]] = []

    def fake_stream(cmd, log, cancelled, env=None, cwd=None):
        commands.append(cmd)
        if "venv" in cmd:
            python = isolated._python_in(Path(cmd[cmd.index("venv") + 1]))
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("")
        return 0, []
    monkeypatch.setattr(isolated, "_stream", fake_stream)
    logs: list[str] = []
    first = isolated.ensure_env("feast", ["feast"], logs.append, lambda: False)
    assert first == isolated._python_in(tmp_path / "envs" / "feast") and len(commands) == 2
    assert "first use: this downloads feast" in logs[0]
    isolated.ensure_env("feast", ["feast"], logs.append, lambda: False)
    assert len(commands) == 2  # reused
    isolated.ensure_env("feast", ["feast==0.40.1"], logs.append, lambda: False)
    assert len(commands) == 3 and commands[-1][-1] == "feast==0.40.1"  # only the packages are reinstalled


def test_export_runs_the_same_helper(repo, tmp_path, monkeypatch):
    entities = tmp_path / "entities.csv"
    ENTITIES.to_csv(entities, index=False)
    spec = PipelineSpec.model_validate({"nodes": [
        {"id": "c", "type": "csv_loader", "position": {"x": 0, "y": 0}, "config": {"path": str(entities)}},
        {"id": "f", "type": "feast_features", "position": {"x": 0, "y": 0},
         "config": {"repo_path": str(repo), "features": "driver_stats:conv_rate", "timestamp_col": "when"}},
    ], "edges": [{"id": "e", "source": "c", "target": "f"}]})
    code = pipeline_to_python(spec)
    assert "def _olympia_feast_features(" in code and "from olympia" not in code
    monkeypatch.syspath_prepend(STUBS)  # the script runs where Feast is installed: here, the stand-in
    ns: dict = {"__name__": "__main__"}
    exec(compile(code, "pipeline.py", "exec"), ns)  # noqa: S102 - the export under test
    exported = ns["df_f"].sort_values(["driver_id", "when"]).reset_index(drop=True)
    from_node = _run({"repo_path": str(repo), "features": "driver_stats:conv_rate", "timestamp_col": "when"},
                     pd.read_csv(entities)).outputs[0].sort_values(["driver_id", "when"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(exported, from_node, check_dtype=False)
