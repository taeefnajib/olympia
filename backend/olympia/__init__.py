"""Olympia: a local, visual ML engineering platform (formerly called Athena)."""
from olympia import _legacy

_legacy.install()  # pickles made before the rename (athena.*) still load
