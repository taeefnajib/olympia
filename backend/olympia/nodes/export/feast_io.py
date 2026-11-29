"""Export template: Feast Features. ``_olympia_feast_features`` is copied verbatim into the script; run the script in
an environment with Feast installed (Feast needs pandas < 3)."""
from __future__ import annotations

from typing import Any

from olympia.nodes.export.common import Template, lines

V = dict[str, Any]


def feast_features(v: V) -> str:
    return lines(
        f"# Feast: run this script where Feast is installed ({v['feast_version'] or 'feast'}), e.g. your feature repository's environment",
        f"{v['out_dataset']}, _feast_info = _olympia_feast_features({v['in_entities']}, {v['repo_path']!r}, features={v['features']!r}, "
        f"feature_service={v['feature_service']!r}, mode={v['mode']!r}, timestamp_col={v['timestamp_col']!r}, "
        f"entity_columns={v['entity_columns']!r})")


EXPORT: dict[str, Template] = {"feast_features": feast_features}
