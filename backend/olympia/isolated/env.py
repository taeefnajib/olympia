"""Run a job in a separate Python environment and get tables back.

Some integrations pin versions Olympia can't share (Feast and PyAirbyte need pandas < 3; Airbyte also older DuckDB
and pyarrow). Adding them as extras would change every install's versions, because one lock file covers all extras.
Instead they run in their own environment:

- one the user points to (``python``: e.g. their Feast repository's virtualenv), or
- one Olympia creates on first use under ``<data_dir>/envs/<tool>/`` with uv when it's installed, else venv + pip,
  and reinstalls only when the requested packages change. Creating it needs the internet once.

A job is a self-contained script (no Olympia import) run as a subprocess: tables go in and come out as Parquet,
``args.json`` holds its settings, log lines are streamed live (``{"log": "..."}`` on stdout), Stop kills it, and an
``error.json`` becomes a clean error.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from olympia.config import settings

if TYPE_CHECKING:
    import pandas as pd

EXTRA_PYTHONPATH: list[str] = []
"""Test seam: folders put on the job's PYTHONPATH (e.g. a stand-in package). Empty in normal use."""

Log = Callable[[str], None]
WINDOWS_ROOT_LIMIT = 100
"""Above this many characters, an environment folder risks Windows' 260-character path limit (Airbyte's CDK nests
files ~110 characters deep below site-packages)."""


class JobError(RuntimeError):
    """A job failed; the message is the tool's own explanation."""


def _python_in(root: Path) -> Path:
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _stream(cmd: list[str], log: Log, cancelled: Callable[[], bool], env: dict[str, str] | None = None,
            cwd: str | None = None) -> tuple[int, list[str]]:
    """Run ``cmd``, passing each output line to ``log`` (JSON ``{"log": ...}`` lines unwrapped); kill it on Stop.
    Returns (exit code, the last 40 lines)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=env, cwd=cwd)
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    tail: list[str] = []
    while True:
        if cancelled():  # checked on every line too: a chatty job must stop as promptly as a quiet one
            proc.kill()
            proc.wait()
            raise RuntimeError("Stopped: the run was cancelled")
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            continue
        if line is None:
            break
        text = line
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                text = str(parsed["log"]) if isinstance(parsed, dict) and "log" in parsed else line
            except ValueError:
                text = line
        if text.strip():
            log(text)
            tail = [*tail[-39:], text]
    return proc.wait(), tail


def ensure_env(tool: str, packages: list[str], log: Log, cancelled: Callable[[], bool]) -> Path:
    """The Python of Olympia's environment for ``tool`` with ``packages``, created or updated when needed."""
    root = Path(settings.data_dir) / "envs" / tool
    marker = root / "olympia-env.json"
    python = _python_in(root)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    wanted: dict[str, object] = {"packages": sorted(packages), "python": version}
    if python.exists() and marker.exists():
        try:
            if json.loads(marker.read_text(encoding="utf-8")) == wanted:
                return python
        except ValueError:
            pass  # a damaged marker: reinstall below
    log(f"Setting up a separate environment for {tool} in {root} (first use: this downloads {', '.join(packages)})")
    if os.name == "nt" and len(str(root)) > WINDOWS_ROOT_LIMIT:
        log(f"Warning: {root} is a long path. Some packages (e.g. Airbyte's) have files nested deep enough to pass Windows' "
            "260-character limit there and fail to import. Enable long paths in Windows, or use a shorter OLYMPIA_DATA_DIR")
    root.parent.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    steps: list[list[str]] = (
        [[uv, "venv", str(root), "--python", version], [uv, "pip", "install", "--python", str(python), *packages]] if uv
        else [[sys.executable, "-m", "venv", str(root)], [str(python), "-m", "pip", "install", "--disable-pip-version-check", *packages]])
    if python.exists():
        steps = steps[1:]  # the environment exists; only the packages changed
    for cmd in steps:
        code, tail = _stream(cmd, log, cancelled)
        if code != 0:
            raise JobError(f"Couldn't set up the {tool} environment ({' '.join(cmd[:3])} ... failed): " + " | ".join(tail[-3:]))
    marker.write_text(json.dumps(wanted), encoding="utf-8")
    log(f"The {tool} environment is ready")
    return python


def env_ready(tool: str, python: str, packages: list[str]) -> bool:
    """Whether a job could start now without setting anything up (the user's interpreter exists, or Olympia's
    environment for the tool is installed with these packages)."""
    if python.strip():
        path = Path(python.strip()).expanduser()
        return (_python_in(path) if path.is_dir() else path).exists()
    root = Path(settings.data_dir) / "envs" / tool
    marker = root / "olympia-env.json"
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
    except ValueError:
        return False
    if not isinstance(recorded, dict):
        return False
    return _python_in(root).exists() and recorded.get("packages") == sorted(packages)         and recorded.get("python") == f"{sys.version_info.major}.{sys.version_info.minor}"


def resolve_python(tool: str, python: str, packages: list[str], log: Log, cancelled: Callable[[], bool]) -> Path:
    """The user's interpreter when given (a path, or a virtualenv folder), else Olympia's environment for the tool."""
    given = python.strip()
    if not given:
        return ensure_env(tool, packages, log, cancelled)
    path = Path(given).expanduser()
    if path.is_dir():
        path = _python_in(path)
    if not path.exists():
        raise JobError(f"No Python interpreter at {path}: give the python executable (or the virtualenv folder) that has {tool} "
                       "installed, or leave it empty for Olympia's own environment")
    return path


def run_job(python: Path, script: str, args: dict[str, Any], inputs: dict[str, pd.DataFrame], log: Log,
            cancelled: Callable[[], bool]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run ``script`` (source code) with ``python``; returns (output tables by name, the job's result.json)."""
    import pandas as pd
    job = Path(tempfile.mkdtemp(prefix="olympia-job-"))
    try:
        (job / "job.py").write_text(script, encoding="utf-8")
        (job / "args.json").write_text(json.dumps(args, default=str), encoding="utf-8")
        for name, df in inputs.items():
            df.to_parquet(job / f"in_{name}.parquet", index=False)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env["PYTHONIOENCODING"] = "utf-8"
        if EXTRA_PYTHONPATH:
            env["PYTHONPATH"] = os.pathsep.join(EXTRA_PYTHONPATH)
        start = time.monotonic()
        code, tail = _stream([str(python), "-s", str(job / "job.py"), str(job)], log, cancelled, env=env, cwd=str(job))
        error = job / "error.json"
        if error.exists():
            raise JobError(json.loads(error.read_text(encoding="utf-8")).get("message", "The job failed"))
        if code != 0:
            raise JobError(f"The job exited with code {code}: " + " | ".join(tail[-5:]))
        outputs = {p.stem.removeprefix("out_"): pd.read_parquet(p) for p in job.glob("out_*.parquet")}
        result_file = job / "result.json"
        result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
        result["seconds"] = round(time.monotonic() - start, 2)
        return outputs, result
    finally:
        shutil.rmtree(job, ignore_errors=True)


JOB_MAIN = '''

def _olympia_job_main():
    """Run by Olympia in the tool's own environment: read the inputs, call the helper, write the outputs."""
    import json
    import sys
    import traceback
    from pathlib import Path

    import pandas as pd
    job = Path(sys.argv[1])
    try:
        args = json.loads((job / "args.json").read_text(encoding="utf-8"))
        inputs = {{p.stem[3:]: pd.read_parquet(p) for p in job.glob("in_*.parquet")}}
        outputs, result = {entry}(inputs, args, lambda msg: print(json.dumps({{"log": str(msg)}}), flush=True))
        for name, df in outputs.items():
            df.to_parquet(job / f"out_{{name}}.parquet", index=False)
        (job / "result.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    except Exception as exc:  # reported to Olympia as the node's error
        (job / "error.json").write_text(json.dumps({{"message": str(exc) or type(exc).__name__,
                                                     "traceback": traceback.format_exc()}}), encoding="utf-8")
        sys.exit(1)


if __name__ == "__main__":
    _olympia_job_main()
'''


def job_script(*sources: str, entry: str) -> str:
    """A runnable job from self-contained helper sources and the name of ``entry(inputs, args, log) -> (outputs, result)``."""
    return "\n\n".join(sources) + JOB_MAIN.format(entry=entry)
