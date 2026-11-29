"""Olympia was called Athena: let ``athena.*`` imports resolve to ``olympia.*``.

Models, bundles and cached results pickled before the rename refer to classes by their old module path
(``athena.nodes.stats._StatsOLS``, ``athena.core.handler.HandlerResult``…). This import hook makes those load.
It only answers for ``athena`` when no real ``athena`` package is installed, so it never shadows another project.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import Any

OLD, NEW = "athena", "olympia"


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        return importlib.import_module(self.target)  # the real module, registered under the old name too

    def exec_module(self, module: ModuleType) -> None:
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != OLD and not fullname.startswith(OLD + "."):
            return None
        new = NEW + fullname[len(OLD):]
        if importlib.util.find_spec(new) is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(new), is_package=True)


def install() -> None:
    if any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        return
    # a genuinely installed package named "athena" (someone else's) wins: only alias when there is none
    for finder in sys.meta_path:
        try:
            if finder.find_spec(OLD, None) is not None:  # type: ignore[attr-defined]
                return
        except (AttributeError, ImportError, ValueError):
            continue
    sys.meta_path.insert(0, _AliasFinder())  # first, so athena.x.y is the very same module as olympia.x.y, never a copy
