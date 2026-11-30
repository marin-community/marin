# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Importing every Taskforge module needs only the distributions marin-taskforge declares."""

import subprocess
import sys

_PROBE = """
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata as metadata
import pkgutil
import sys
import sysconfig
from importlib.machinery import ModuleSpec
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = "marin-taskforge"
UNPLACED = (None, "built-in", "frozen")

seen: set[tuple[str, frozenset[str]]] = set()
stack = [(ROOT, frozenset[str]())]
files: set[Path] = set()
roots: set[Path] = set()
while stack:
    name, extras = stack.pop()
    key = (canonicalize_name(name), extras)
    if key in seen:
        continue
    seen.add(key)
    dist = metadata.distribution(name)
    for file in dist.files or ():
        path = Path(str(dist.locate_file(file))).resolve()
        files.add(path)
        if path.suffix == ".pth" and path.exists():
            roots.update(Path(line).resolve() for line in path.read_text().splitlines() if line.startswith("/"))
    for line in dist.requires or ():
        req = Requirement(line)
        if req.marker is None or any(req.marker.evaluate({"extra": e}) for e in extras or {""}):
            stack.append((req.name, frozenset(req.extras)))

homes = (*roots, *(Path(sysconfig.get_paths()[k]).resolve() for k in ("stdlib", "platstdlib")))


def _declared(spec: ModuleSpec) -> bool:
    places = ([] if spec.origin in UNPLACED else [spec.origin]) + list(spec.submodule_search_locations or ())
    if not places:
        return True
    for place in (Path(str(p)).resolve() for p in places):
        if place in files or any(place.is_relative_to(home) for home in homes):
            return True
        if any(f.is_relative_to(place) for f in files):
            return True
    return False


class _Boundary(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if "." in fullname or fullname in sys.builtin_module_names:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname)
        if spec is not None and not _declared(spec):
            raise ModuleNotFoundError(f"{fullname} ({spec.origin}) is from no distribution {ROOT} declares")
        return None


sys.meta_path.insert(0, _Boundary())
try:
    importlib.import_module("zephyr")
except ModuleNotFoundError:
    pass
else:
    raise SystemExit("the boundary let zephyr through")
taskforge = importlib.import_module("taskforge")
for mod in pkgutil.walk_packages(taskforge.__path__, "taskforge."):
    importlib.import_module(mod.name)
"""


def test_every_taskforge_module_imports_with_only_its_declared_dependencies() -> None:
    done = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
