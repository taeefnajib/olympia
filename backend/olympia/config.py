import os
from pathlib import Path

from pydantic_settings import BaseSettings

# Olympia was called Athena. Old ATHENA_* variables keep working (OLYMPIA_* wins when both are set), and an
# existing ~/.athena folder keeps being used until a ~/.olympia one exists, so nothing saved is left behind.
LEGACY_ENV_PREFIX = "ATHENA_"
LEGACY_DATA_DIR = Path.home() / ".athena"


def adopt_legacy_env() -> None:
    """Copy ATHENA_* environment variables to OLYMPIA_* where the new name isn't set."""
    for key, value in list(os.environ.items()):
        if key.startswith(LEGACY_ENV_PREFIX):
            os.environ.setdefault("OLYMPIA_" + key.removeprefix(LEGACY_ENV_PREFIX), value)


def default_data_dir() -> Path:
    new = Path.home() / ".olympia"
    return LEGACY_DATA_DIR if not new.exists() and LEGACY_DATA_DIR.exists() else new


adopt_legacy_env()


class Settings(BaseSettings):
    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = default_data_dir()
    node_timeout_s: int = 300
    cache_max_gb: float = 2.0
    keep_cache: bool = False
    """Keep cached node results across restarts (OLYMPIA_KEEP_CACHE). Off: the cache is cleared when Olympia stops."""
    log_level: str = "INFO"
    allow_custom_code: bool = True
    scheduler: bool = True
    """Run schedules while Olympia is running (OLYMPIA_SCHEDULER). Off: schedules are kept but never fire."""

    model_config = {"env_prefix": "OLYMPIA_"}

    @property
    def pipelines_dir(self) -> Path:
        return self.data_dir / "pipelines"


settings = Settings()
