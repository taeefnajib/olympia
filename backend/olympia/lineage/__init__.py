"""Lineage: OpenLineage events for every run of a pipeline with lineage on (``metadata.lineage``).

Importing this package registers the ``openlineage`` connector and the run observer. No client library: events are
plain JSON sent with httpx (or appended to a local file).
"""
from olympia.lineage import connector, observer  # noqa: F401
