"""Port type compatibility, the same rule as the frontend's ``lib/validation.ts: portsCompatible``.

A connection is valid when the types are equal, or between the generic ``dataset`` and a split's typed tables
(X_train, y_test, ...), in either direction. Keep the two in step.
"""
from __future__ import annotations

DATASET_COMPATIBLE = frozenset({"dataset", "X_train", "y_train", "X_test", "y_test", "X_val", "y_val"})


def ports_compatible(source: str, target: str) -> bool:
    if source == target:
        return True
    return (target == "dataset" and source in DATASET_COMPATIBLE) or (source == "dataset" and target in DATASET_COMPATIBLE)
