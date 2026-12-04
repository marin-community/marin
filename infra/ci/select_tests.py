# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Select which tests to run based on changed files.

Builds a module-level import graph over the workspace, walks it backwards from the
changed modules, and emits the test files that transitively import them.

Two rules shape the graph:

- Only imports at module scope propagate. The codebase forbids lazy imports, so an
  import inside a function body is assumed not to affect what a test exercises.
- ``import a.b`` depends on ``a`` as well as ``a.b``, because Python executes
  ``a/__init__.py`` on the way in. A package whose ``__init__`` re-exports its
  submodules therefore ties every importer to all of them.

Test helper modules under a test tree participate in the graph too, so a test that
reaches source code only through a shared helper is still selected.

Usage:
    python infra/ci/select_tests.py --base-ref <SHA>  # pull request or push
    python infra/ci/select_tests.py --run-all-tests   # scheduled or manual run
"""

import argparse
import ast
import json
import re
import subprocess
import tomllib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

# Ordered list of workspace member short names.
SCOPES: tuple[str, ...] = (
    "rigging",
    "taskforge",
    "haliax",
    "iris",
    "fray",
    "levanter",
    "zephyr",
    "marin",
    "dupekit",
    "finelog",
    "finestore",
    "ducky",
    "skyrlrecipe",
    "evalrecords",
    "verifyit",
    "deploy",
    "iac",
)


@dataclass(frozen=True)
class SourceRoot:
    """A top-level package and the directory that must be importable for it to resolve."""

    package_dir: str
    """Repo-relative directory holding the package, e.g. ``lib/levanter/src/levanter``."""
    import_root: str
    """Repo-relative directory on ``sys.path``, e.g. ``lib/levanter/src``."""


EXPERIMENTS_DIR = "experiments"
EXPERIMENT_README = "README.md"

SOURCE_ROOTS: tuple[SourceRoot, ...] = (
    *(SourceRoot(f"lib/{scope}/src/{scope}", f"lib/{scope}/src") for scope in SCOPES if scope not in {"deploy", "iac"}),
    SourceRoot("lib/rolloutengine/src/rolloutengine", "lib/rolloutengine/src"),
    SourceRoot("lib/shellbox/src/shellbox", "lib/shellbox/src"),
    SourceRoot("lib/taskcompendium/src/taskcompendium", "lib/taskcompendium/src"),
    SourceRoot("infra/deploy/src/marin_deploy", "infra/deploy/src"),
    SourceRoot("infra/pulumi/src/iac", "infra/pulumi/src"),
    SourceRoot("infra/loom", "."),
    SourceRoot("infra/shellsim", "."),
    SourceRoot(EXPERIMENTS_DIR, "."),
    SourceRoot("infra/ci", "."),
    SourceRoot("infra/marina/src/marina", "infra/marina/src"),
    SourceRoot("infra/marina/apps", "infra/marina/apps"),
)

# Dependency and native-build changes can affect every local test environment.
LOCAL_BROAD_TRIGGERS: frozenset[str] = frozenset({"uv.lock", "pyproject.toml", "scripts/rust_mode.py"})

# Selector and workflow changes run the complete CI matrix to validate the
# orchestration itself. Locally, their import-dependent tests are sufficient;
# the exhaustive matrix still runs after the branch is pushed.
CI_BROAD_TRIGGERS: frozenset[str] = frozenset({"infra/ci/select_tests.py", ".github/workflows/unified-unit.yaml"})

BROAD_TRIGGERS = LOCAL_BROAD_TRIGGERS | CI_BROAD_TRIGGERS

_NATIVE_CONFIG = ("vendor/skyrl/cloud/iris/", "vendor/skyrl/skyrl-train/skyrl_train/config/")
_SKYRL_SOURCES = ("vendor/skyrl/", "lib/skyrlrecipe/")
# Tests that the import graph misses, by scope: a change under one of a test's prefixes selects it.
# Marin's launch tests read SkyRL's native configuration files, and the grader-interpreter sweep
# imports every verifyit module at run time rather than through static imports.
DIRECT_TEST_TRIGGERS: dict[str, dict[str, tuple[str, ...]]] = {
    "marin": {
        "tests/rl/test_skyrl.py": (
            *_NATIVE_CONFIG,
            "vendor/skyrl/marinskyrl/checkpoint_paths.py",
            "vendor/skyrl/skyrl-train/skyrl_train/utils/tracking.py",
        ),
        "experiments/post_training/rl_tests/test_rl.py": _SKYRL_SOURCES,
        "experiments/post_training/rl_tests/test_rl_submission.py": _SKYRL_SOURCES,
        "experiments/post_training/rl_tests/test_rl_train_long.py": _SKYRL_SOURCES,
        "experiments/post_training/rl_tests/test_rl_gate.py": _NATIVE_CONFIG,
        "experiments/post_training/rl_tests/test_rl_gate_configuration.py": _NATIVE_CONFIG,
        "experiments/post_training/rl_tests/test_rl_gate_report.py": _NATIVE_CONFIG,
        "experiments/post_training/rl_tests/test_rl_publication.py": _NATIVE_CONFIG,
    },
    "verifyit": {"lib/verifyit/tests/test_grader_interpreters.py": ("lib/verifyit/src/verifyit/",)},
}

# uv package names and pytest paths for each workspace scope.
UV_PACKAGE: dict[str, str] = {
    "rigging": "marin-rigging",
    "taskforge": "marin-taskforge",
    "haliax": "marin-haliax",
    "iris": "marin-iris",
    "fray": "marin-fray",
    "levanter": "marin-levanter",
    "zephyr": "marin-zephyr",
    "marin": "marin-core",
    "dupekit": "marin-dupekit",
    "finelog": "marin-finelog",
    "finestore": "marin-finestore",
    "ducky": "marin-ducky",
    "skyrlrecipe": "marin-skyrlrecipe",
    "evalrecords": "marin-evalrecords",
    "verifyit": "marin-verifyit",
    "deploy": "marin-deploy",
    "iac": "marin-iac",
}

UV_EXTRAS: dict[str, list[str]] = {
    # Daytona: the evaluation tests that run episodes on Daytona machines need its SDK.
    "marin": ["cpu", "dedup", "daytona"],
    "iac": ["deploy"],
    "verifyit": ["all"],
}

PYTHON_VERSION = "3.12"
# `-n auto` counts physical cores, so it starts 2 workers on a 4-vCPU hosted runner.
# `logical` starts one per vCPU.
PYTEST_ARGS: tuple[str, ...] = (
    "--durations=5",
    "-n",
    "logical",
    "--dist=worksteal",
    "--tb=short",
)

RUN_ALL_REASON = "run-all-tests"
BROAD_TRIGGER_REASON = "broad-trigger"
DIFF_DRIVEN_REASON = "diff-driven"

TEST_DIRS: dict[str, tuple[str, ...]] = {
    **{scope: (f"lib/{scope}/tests",) for scope in UV_PACKAGE if scope not in {"deploy", "iac", "marin"}},
    "deploy": ("infra/deploy/tests",),
    # The Loom Pulumi program imports iac and runs in its environment. It mixes source
    # and tests, so its non-Python inputs force the scope.
    "iac": ("infra/pulumi/tests", "infra/loom"),
    "marin": ("tests", EXPERIMENTS_DIR),
}

# Files outside a scope's test directories that its tests read. The import graph cannot
# see these reads, so a change to one runs the whole scope.
EXTERNAL_TEST_INPUTS: dict[str, frozenset[str]] = {
    "iac": frozenset(
        {
            ".github/actions/launch-loom-run/action.yaml",
            ".github/workflows/ops-codehealth-refinement.yaml",
            ".github/workflows/ops-fork-ferry.yaml",
        }
    ),
}

# The Levanter and Marin suites run long enough to be worth spreading over extra runners;
# every other scope finishes in a few minutes on one. A sharded scope splits its selected
# files across this many parallel matrix legs.
SHARD_COUNT: dict[str, int] = {"levanter": 5, "marin": 6}

# A shard carries fixed environment-setup overhead, so stop adding runners once each would
# hold fewer than this many files: a small selection runs faster in one leg than spread thin.
MIN_FILES_PER_SHARD = 15

# Native (maturin) packages, keyed by their owning scope. A change under a crate's
# rust/ tree is invisible to the Python import graph, so classify force-selects the
# owning scope and builds it from source. Its own tests cover the extension;
# downstream consumers are selected only by their Python-level changes and run
# against the prebuilt wheel.
NATIVE_CRATE_DIR: dict[str, str] = {
    "dupekit": "lib/dupekit/rust",
    "finelog": "lib/finelog/rust",
    "iris": "lib/iris/rust",
}

# The matrix `setup` tag that unified-unit.yaml maps to the Rust source-build
# steps (toolchain + cargo cache + scripts/rust_mode.py dev).
RUST_SETUP_TAG = "rust"
# A native source build (finelog links the datafusion/arrow tree) exceeds the
# default per-leg budget; source-build legs carry this timeout instead.
SOURCE_BUILD_TIMEOUT = 30
DEFAULT_LEG_TIMEOUT = 15

# Suites outside the import-selected Python matrix.
# TaskCompendium, Shellbox, RolloutEngine and Taskforge use the root lock. Iris
# smoke drives a browser. Harbor uses its own lock and local Marin sources.
# Levanter's accelerator lanes use its selected files below.
DEPENDENCY_MANIFESTS: tuple[str, ...] = ("uv.lock", "pyproject.toml")
EXTRA_SUITE_TRIGGERS: dict[str, tuple[str, ...]] = {
    "rl-progress": (
        "infra/marina/",
        "lib/finestore/src/finestore/rl/",
        "lib/marin/src/marin/rl/",
        "lib/marin/src/marin/execution/",
        "experiments/post_training/rl",
        "experiments/post_training/snowball_rl.py",
        "experiments/post_training/skyrl_test_support.py",
        "infra/ci/",
        ".github/workflows/unified-unit.yaml",
        *DEPENDENCY_MANIFESTS,
    ),
    "skyrl-wheel": (
        "lib/skyrlrecipe/",
        "vendor/skyrl/",
        "lib/finelog/",
        "lib/finestore/",
        "lib/iris/",
        "lib/rigging/",
        "lib/rolloutengine/",
        "lib/shellbox/",
        "lib/taskcompendium/",
        "lib/verifyit/",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
    ),
    "harbor-unit": (
        "vendor/harbor/",
        "lib/shellbox/",
        "lib/finestore/",
        "lib/rigging/",
        "lib/taskcompendium/",
        "lib/verifyit/",
        "lib/marin/src/marin/evaluation/harbor/",
        "experiments/post_training/task_curation/calibforge_rebuild.py",
        "experiments/post_training/task_curation/calibforge_fixtures.py",
        "experiments/post_training/task_curation/daytona_identity.py",
        "experiments/post_training/task_curation/task_tars.py",
        "experiments/post_training/task_curation/tests/test_calibforge_rebuild.py",
        "experiments/post_training/task_curation/tests/test_daytona_identity.py",
        "experiments/post_training/task_curation/tests/task_tar_fixtures.py",
        "infra/ci/select_tests.py",
        "infra/ci/run_harbor_tests.py",
        "infra/ci/run_tests.py",
        ".github/workflows/unified-unit.yaml",
    ),
    "iris-e2e-smoke": ("lib/iris/", ".github/workflows/unified-unit.yaml", *DEPENDENCY_MANIFESTS),
    "shellbox-unit": (
        "lib/shellbox/",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
        *DEPENDENCY_MANIFESTS,
    ),
    "taskcompendium-unit": (
        "lib/taskcompendium/",
        "lib/shellbox/",
        "lib/rigging/",
        "lib/verifyit/",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
        *DEPENDENCY_MANIFESTS,
    ),
    "rolloutengine-unit": (
        "lib/rolloutengine/",
        "lib/finelog/",
        "lib/taskcompendium/",
        "lib/verifyit/",
        "lib/rigging/",
        "lib/shellbox/",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
        *DEPENDENCY_MANIFESTS,
    ),
    "taskforge-unit": (
        "lib/taskforge/",
        "experiments/taskforge/",
        "lib/rolloutengine/",
        "lib/zephyr/",
        "lib/fray/",
        "lib/taskcompendium/",
        "lib/iris/",
        "lib/shellbox/",
        "lib/verifyit/",
        "lib/rigging/",
        "lib/finelog/",
        "lib/finestore/",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
        *DEPENDENCY_MANIFESTS,
    ),
}

LEVANTER_ACCELERATOR_TRIGGERS: tuple[str, ...] = (
    "lib/levanter/",
    "lib/haliax/",
    "infra/ci/select_tests.py",
    ".github/workflows/unified-unit.yaml",
)
LEVANTER_TORCH_TRIGGERS = (*LEVANTER_ACCELERATOR_TRIGGERS, *DEPENDENCY_MANIFESTS)

TPU_MARKER_ENVIRONMENT = {
    "python_version": "3.12",
    "python_full_version": "3.12.0",
    "sys_platform": "linux",
    "platform_machine": "x86_64",
    "platform_system": "Linux",
    "os_name": "posix",
    "implementation_name": "cpython",
    "implementation_version": "3.12.0",
    "platform_python_implementation": "CPython",
}
TPU_CONFLICT_EXTRA = "extra-14-marin-levanter-tpu"
# The TPU job's `uv run --package marin-levanter --frozen --group test --extra tpu` installs the
# requested `test` group plus uv's implicit default `dev` group; neither the root nor Levanter
# sets `default-groups`.
LEVANTER_TPU_GROUPS = ("test", "dev")
UV_LOCK_VERSION = 1
# uv writes lockfile revision 3 (0.8.4 to 0.12.21) or 5 (0.12.22 and later). Revision 5 adds
# only dependency-group metadata, which the TPU graph does not read.
UV_LOCK_REVISIONS = frozenset({3, 5})
PACKAGE_IDENTITY_FIELDS = ("name", "version", "source")
LEVANTER_TORCH_SUITE = "levanter-torch"
LEVANTER_TPU_SUITE = "levanter-tpu"


# ---------------------------------------------------------------------------
# Import parsing
# ---------------------------------------------------------------------------


def path_to_module(path: Path, import_root: Path) -> str | None:
    """Dotted module name for a .py file, or None if it is outside ``import_root``.

    lib/levanter/src/levanter/store/cache.py -> levanter.store.cache
    """
    try:
        rel = path.relative_to(import_root)
    except ValueError:
        return None
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def ancestors(dotted: str) -> list[str]:
    """Every dotted prefix of a module name, shortest first: a.b.c -> [a, a.b, a.b.c]."""
    parts = dotted.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def _absolute_base(node: ast.ImportFrom, module_name: str, is_package: bool) -> str:
    """Absolute dotted prefix named by a ``from ... import`` statement."""
    if node.level == 0:
        return node.module or ""
    package = module_name if is_package else module_name.rsplit(".", 1)[0] if "." in module_name else ""
    parts = package.split(".") if package else []
    up = node.level - 1
    if up > len(parts):
        return ""
    base_parts = parts[: len(parts) - up]
    return ".".join(base_parts + (node.module.split(".") if node.module else []))


def imported_names(path: Path, module_name: str) -> set[str]:
    """Absolute dotted names referenced by top-level import statements.

    ``from a.b import c`` yields both ``a.b`` and the candidate ``a.b.c``: the caller
    decides which of those is a real module. A file that will not parse would silently
    drop its edges from the graph, under-selecting tests, so the SyntaxError propagates.
    """
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))

    names: set[str] = set()
    is_package = path.name == "__init__.py"
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _absolute_base(node, module_name, is_package)
            if not base:
                continue
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def resolve(names: set[str], known: set[str]) -> set[str]:
    """Known modules whose execution the given import names trigger, ancestors included."""
    return {ancestor for name in names for ancestor in ancestors(name) if ancestor in known}


# ---------------------------------------------------------------------------
# Workspace graph
# ---------------------------------------------------------------------------


def workspace_modules(repo_root: Path) -> dict[str, Path]:
    """Every importable workspace source module, dotted name -> file."""
    modules: dict[str, Path] = {}
    for source_root in SOURCE_ROOTS:
        package = repo_root / source_root.package_dir
        if not package.exists():
            continue
        import_root = repo_root / source_root.import_root
        for py in package.rglob("*.py"):
            module = path_to_module(py, import_root)
            if module:
                modules[module] = py
    return modules


def build_importers(modules: dict[str, Path], emptied: frozenset[str] = frozenset()) -> dict[str, set[str]]:
    """importers[M] = modules whose top-level imports execute M.

    ``emptied`` names modules whose own imports are ignored, as if their body were
    reduced to a docstring. The import-graph analyzer uses it to simulate deleting a
    re-export hub; production selection passes the default empty set.
    """
    known = set(modules)
    importers: dict[str, set[str]] = defaultdict(set)
    for module, py in modules.items():
        if module in emptied:
            continue
        for dependency in resolve(imported_names(py, module), known):
            if dependency != module:
                importers[dependency].add(module)
    return dict(importers)


def affected_modules(seeds: set[str], importers: dict[str, set[str]]) -> set[str]:
    """BFS: the seeds plus every module that transitively imports one."""
    visited = set(seeds)
    queue = list(seeds)
    while queue:
        module = queue.pop()
        for importer in importers.get(module, ()):
            if importer not in visited:
                visited.add(importer)
                queue.append(importer)
    return visited


# ---------------------------------------------------------------------------
# Test trees
# ---------------------------------------------------------------------------


def is_test_module(filename: str) -> bool:
    """Whether pytest would collect this file by name (default ``python_files`` convention).

    Only such files may be passed to pytest explicitly: an explicit path is imported even
    when it does not match the collection convention, so handing pytest a helper module
    (workload script, stub, generator) crashes the run if the helper's imports are not
    installed in the lane's environment.
    """
    return (filename.startswith("test_") or filename.endswith("_test.py")) and filename.endswith(".py")


def has_static_test_items(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            if any(
                isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name.startswith("test_")
                for method in node.body
            ):
                return True
    return False


def _test_tree(scope: str, repo_root: Path) -> dict[str, Path]:
    """Python files in a scope's test directories, keyed by repository-root module name.

    Package test trees need distinct internal names so dependency analysis does
    not conflate same-named helpers in different packages. Relative imports
    resolve against the same canonical name.
    """
    tree: dict[str, Path] = {}
    for directory in TEST_DIRS[scope]:
        for py in (repo_root / directory).rglob("*.py"):
            module = path_to_module(py, repo_root)
            if module:
                tree[module] = py
    return tree


def _tree_dependencies(
    module: str,
    tree: dict[str, Path],
    known: set[str],
    cache: dict[str, set[str]],
    visiting: set[str],
) -> set[str]:
    """Workspace modules a test-tree module depends on, following intra-tree helpers."""
    if module in cache:
        return cache[module]
    if module in visiting:
        return set()  # import cycle between helpers
    visiting.add(module)

    names = imported_names(tree[module], module)
    dependencies = resolve(names, known)
    for name in names:
        for ancestor in ancestors(name):
            if ancestor in tree and ancestor != module:
                dependencies |= _tree_dependencies(ancestor, tree, known, cache, visiting)

    visiting.discard(module)
    cache[module] = dependencies
    return dependencies


def dependencies_by_test_file(scope: str, repo_root: Path, known: set[str]) -> dict[str, set[str]]:
    """Collectable test file (repo-relative) -> workspace modules it transitively imports."""
    tree = _test_tree(scope, repo_root)
    cache: dict[str, set[str]] = {}
    return {
        str(py.relative_to(repo_root)): _tree_dependencies(module, tree, known, cache, set())
        for module, py in tree.items()
        if is_test_module(py.name)
    }


# ---------------------------------------------------------------------------
# Diff analysis
# ---------------------------------------------------------------------------


def git_changed_files(base_ref: str, repo_root: Path) -> list[str]:
    """Files changed between base_ref and HEAD (repo-root-relative POSIX paths)."""
    # --no-renames: a file moved out of a native crate's rust/ tree must surface as a
    # delete of its old path, or its scope would miss the source-build trigger; with
    # rename detection git reports only the destination.
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        cwd=repo_root,
        check=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def _marker_value(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in TPU_MARKER_ENVIRONMENT:
        return TPU_MARKER_ENVIRONMENT[node.id]
    if isinstance(node, ast.Name) and node.id == "extra":
        raise ValueError("extra markers need a comparison")
    raise ValueError("unsupported lockfile marker value")


def _marker_matches(expression: str, active_extras: set[str]) -> bool:
    """Evaluate uv lock markers for the Python 3.12 Linux TPU image."""

    def evaluate(node: ast.expr) -> bool:
        if isinstance(node, ast.BoolOp):
            values = [evaluate(value) for value in node.values]
            if isinstance(node.op, ast.And):
                return all(values)
            if isinstance(node.op, ast.Or):
                return any(values)
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
            left, right = node.left, node.comparators[0]
            operation = node.ops[0]
            if (
                isinstance(left, ast.Name)
                and left.id == "extra"
                and isinstance(right, ast.Constant)
                and isinstance(right.value, str)
            ):
                if not right.value.startswith(("extra-", "group-")):
                    raise ValueError("unsupported package extra marker")
                if isinstance(operation, ast.Eq):
                    return right.value in active_extras
                if isinstance(operation, ast.NotEq):
                    return right.value not in active_extras
            left_value = _marker_value(left)
            right_value = _marker_value(right)
            if isinstance(left, ast.Name) and left.id in {
                "python_version",
                "python_full_version",
                "implementation_version",
            }:
                left_release = tuple(int(part) for part in left_value.split("."))
                right_release = tuple(int(part) for part in right_value.split("."))
                if left.id != "python_version" and right_release[:2] == (3, 12) and len(right_release) > 2:
                    raise ValueError("TPU image Python patch version is not pinned")
                length = max(len(left_release), len(right_release))
                left_value = left_release + (0,) * (length - len(left_release))
                right_value = right_release + (0,) * (length - len(right_release))
            if isinstance(operation, ast.Eq):
                return left_value == right_value
            if isinstance(operation, ast.NotEq):
                return left_value != right_value
            if isinstance(operation, ast.Lt):
                return left_value < right_value
            if isinstance(operation, ast.LtE):
                return left_value <= right_value
            if isinstance(operation, ast.Gt):
                return left_value > right_value
            if isinstance(operation, ast.GtE):
                return left_value >= right_value
            if isinstance(operation, ast.In):
                return left_value in right_value
            if isinstance(operation, ast.NotIn):
                return left_value not in right_value
        raise ValueError("unsupported lockfile marker expression")

    return evaluate(ast.parse(expression, mode="eval").body)


def _matching_resolution_markers(package: dict, active_extras: set[str]) -> tuple[str, ...] | None:
    markers = package.get("resolution-markers", [])
    if not isinstance(markers, list):
        raise ValueError("invalid package resolution markers")
    if not markers:
        return ()
    matching = tuple(marker for marker in markers if _marker_matches(marker, active_extras))
    return matching or None


def _package_identity(package: dict) -> str:
    return json.dumps({key: package.get(key) for key in PACKAGE_IDENTITY_FIELDS}, sort_keys=True)


def _lock_graph(lock: dict) -> tuple[set[str], set[str]]:
    """Resolved package records and dependency edges installed by the TPU command."""
    if (
        lock.get("version") != UV_LOCK_VERSION
        or lock.get("revision") not in UV_LOCK_REVISIONS
        or not isinstance(lock.get("package"), list)
    ):
        raise ValueError("unsupported uv lockfile")
    packages = lock["package"]
    by_name: dict[str, list[dict]] = defaultdict(list)
    for package in packages:
        by_name[package["name"]].append(package)
    if len(by_name["marin-levanter"]) != 1:
        raise ValueError("ambiguous Levanter package")

    active_extras = {TPU_CONFLICT_EXTRA}
    nodes: set[str] = set()
    edges: set[str] = set()
    visited: set[tuple[str, tuple[str, ...]]] = set()
    pending = [(by_name["marin-levanter"][0], ("tpu",), True)]
    while pending:
        package, requested_extras, is_root = pending.pop()
        identity = _package_identity(package)
        visit_key = identity, requested_extras
        if visit_key in visited:
            continue
        visited.add(visit_key)

        matching_markers = _matching_resolution_markers(package, active_extras)
        if matching_markers is None:
            raise ValueError("reachable package excludes the TPU environment")
        nodes.add(
            json.dumps(
                {key: package.get(key) for key in ("name", "version", "source", "sdist", "wheels")}
                | {"markers": matching_markers},
                sort_keys=True,
            )
        )

        dependency_lists = [package.get("dependencies", [])]
        optional = package.get("optional-dependencies", {})
        for extra in requested_extras:
            if extra not in optional:
                raise ValueError("requested extra absent from lockfile")
            dependency_lists.append(optional[extra])
        if is_root:
            groups = package.get("dev-dependencies", {})
            for group in LEVANTER_TPU_GROUPS:
                if group not in groups:
                    raise ValueError("Levanter dependency group absent from lockfile")
                dependency_lists.append(groups[group])

        for dependencies in dependency_lists:
            if not isinstance(dependencies, list):
                raise ValueError("invalid lockfile dependencies")
            for dependency in dependencies:
                marker = dependency.get("marker")
                if marker is not None and not _marker_matches(marker, active_extras):
                    continue
                candidates = [
                    candidate
                    for candidate in by_name[dependency["name"]]
                    if all(candidate.get(key) == dependency[key] for key in ("version", "source") if key in dependency)
                    and _matching_resolution_markers(candidate, active_extras) is not None
                ]
                if len(candidates) != 1:
                    raise ValueError("ambiguous or missing dependency variant")
                target = candidates[0]
                target_extras = (
                    tuple(sorted(dependency.get("extra", [])))
                    if isinstance(dependency.get("extra"), list)
                    else ((dependency["extra"],) if "extra" in dependency else ())
                )
                target_identity = _package_identity(target)
                edges.add(json.dumps((identity, dependency, target_identity), sort_keys=True))
                pending.append((target, target_extras, False))
    return nodes, edges


def _root_install_settings(manifest: dict, reachable_names: set[str], editable_paths: set[str]) -> dict:
    """Root settings that can affect a frozen Levanter package install."""
    uv = manifest.get("tool", {}).get("uv", {}).copy()
    sources = uv.pop("sources", {})
    workspace = uv.pop("workspace", {})
    members = workspace.get("members", [])
    return {
        "requires-python": manifest.get("project", {}).get("requires-python"),
        "build-system": manifest.get("build-system"),
        "uv": uv,
        "reachable-members": sorted(editable_paths & set(members)),
        "sources": {name: source for name, source in sources.items() if name in reachable_names},
    }


def levanter_tpu_dependencies_changed(base_ref: str | None, repo_root: Path) -> bool:
    """Conservatively detect whether a manifest diff changes the TPU install."""
    if base_ref is None:
        return True
    try:
        merge_base = subprocess.run(
            ["git", "merge-base", base_ref, "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout.strip()

        def base_file(path: str) -> bytes:
            return subprocess.run(
                ["git", "show", f"{merge_base}:{path}"], cwd=repo_root, capture_output=True, check=True
            ).stdout

        base_lock = tomllib.loads(base_file("uv.lock").decode())
        head_lock = tomllib.loads((repo_root / "uv.lock").read_text())
        base_manifest = tomllib.loads(base_file("pyproject.toml").decode())
        head_manifest = tomllib.loads((repo_root / "pyproject.toml").read_text())
        if any(
            base_lock.get(key) != head_lock.get(key)
            for key in base_lock.keys() | head_lock.keys()
            if key not in {"package", "manifest"}
        ):
            return True
        if {key: value for key, value in base_lock.get("manifest", {}).items() if key != "members"} != {
            key: value for key, value in head_lock.get("manifest", {}).items() if key != "members"
        }:
            return True
        base_graph = _lock_graph(base_lock)
        head_graph = _lock_graph(head_lock)
        if base_graph != head_graph:
            return True
        records = [json.loads(node) for node in base_graph[0]]
        names = {record["name"] for record in records}
        editable_paths = {record["source"]["editable"] for record in records if "editable" in record["source"]}
        if (editable_paths & set(base_lock["manifest"]["members"])) != (
            editable_paths & set(head_lock["manifest"]["members"])
        ):
            return True
        return _root_install_settings(base_manifest, names, editable_paths) != _root_install_settings(
            head_manifest, names, editable_paths
        )
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, subprocess.CalledProcessError):
        return True


@dataclass(frozen=True)
class ClassifyResult:
    """Classification of repo-root-relative changed file paths."""

    broad: bool
    """True if any broad trigger was found (run everything)."""
    src_modules: set[str]
    """Dotted module names of changed source files."""
    direct_tests: dict[str, list[str]]
    """{scope: [repo-root-relative test file paths]}."""
    forced: set[str]
    """Scopes that must run their full test suite."""
    native_changed: set[str]
    """Scopes whose native crate (lib/<scope>/rust) changed — need a source build."""


def classify(
    changed_files: list[str],
    repo_root: Path,
    broad_triggers: frozenset[str] = BROAD_TRIGGERS,
) -> ClassifyResult:
    """Classify repo-root-relative changed file paths."""
    broad = False
    src_modules: set[str] = set()
    direct_tests: dict[str, list[str]] = defaultdict(list)
    forced: set[str] = set()
    native_changed: set[str] = set()
    experiment_asset_areas: set[str] = set()

    for filepath in changed_files:
        if filepath in broad_triggers:
            broad = True
            continue

        forced.update(scope for scope, inputs in EXTERNAL_TEST_INPUTS.items() if filepath in inputs)

        for scope, owners in DIRECT_TEST_TRIGGERS.items():
            for owner, prefixes in owners.items():
                if filepath.startswith(prefixes) and (repo_root / owner).exists():
                    direct_tests[scope].append(owner)

        # A native crate's rust/ tree is not on any import root, so this branch
        # runs before source-root handling. The change is invisible to the Python
        # import graph, so force-select the owning scope and mark it for a source
        # build; its own tests exercise the extension.
        native_scope = next(
            (scope for scope, crate_dir in NATIVE_CRATE_DIR.items() if filepath.startswith(f"{crate_dir}/")),
            None,
        )
        if native_scope is not None:
            forced.add(native_scope)
            native_changed.add(native_scope)
            continue

        source_root = next(
            (root for root in SOURCE_ROOTS if filepath.startswith(f"{root.package_dir}/")),
            None,
        )
        if source_root is not None:
            if filepath.endswith(".py"):
                module = path_to_module(repo_root / filepath, repo_root / source_root.import_root)
                if module:
                    src_modules.add(module)

        for scope in SCOPES:
            if any(filepath.startswith(f"{directory}/") for directory in TEST_DIRS[scope]):
                # Experiments contain source and tests. Ordinary source changes select
                # dependent tests through the import graph.
                filename = PurePosixPath(filepath).name
                if (
                    source_root is not None
                    and filepath.endswith(".py")
                    and filename != "conftest.py"
                    and not is_test_module(filename)
                ):
                    # Deleted modules have no edges in the current import graph.
                    if not (repo_root / filepath).exists():
                        forced.add(scope)
                    break
                # No test reads a checked-in experiment README.
                if filepath.startswith(f"{EXPERIMENTS_DIR}/") and filename == EXPERIMENT_README:
                    break
                area = experiment_asset_area(filepath)
                if area is not None:
                    experiment_asset_areas.add(area)
                    break
                # conftest.py, helper modules (stubs, workload scripts, generators), and
                # non-Python assets (snapshots, fixtures, data files) can all change test
                # behavior without being directly collectable: run the full scope so the
                # tests that own this file are not missed.
                if not is_test_module(filename):
                    forced.add(scope)
                elif (repo_root / filepath).exists() and has_static_test_items(repo_root / filepath):
                    direct_tests[scope].append(filepath)
                elif (repo_root / filepath).exists():
                    # Helpers named test_*.py satisfy pytest's file convention but do not
                    # own test items. Their importers are not recoverable from a direct
                    # file selection, so run the scope that consumes the helper.
                    forced.add(scope)
                break

            package_root = {"deploy": "infra/deploy", "iac": "infra/pulumi"}.get(scope, f"lib/{scope}")
            if filepath in (f"{package_root}/conftest.py", f"{package_root}/pyproject.toml"):
                forced.add(scope)
                break

    if experiment_asset_areas:
        asset_tests = experiment_asset_tests(experiment_asset_areas, repo_root)
        direct_tests["marin"] = sorted(set(direct_tests["marin"]) | set(asset_tests))
        src_modules.update(experiment_area_modules(experiment_asset_areas, repo_root))

    return ClassifyResult(
        broad=broad,
        src_modules=src_modules,
        direct_tests=dict(direct_tests),
        forced=forced,
        native_changed=native_changed,
    )


def extra_suites(changed_files: list[str]) -> list[str]:
    """Out-of-band suites to run for this diff."""
    return sorted(
        suite
        for suite, prefixes in EXTRA_SUITE_TRIGGERS.items()
        if any(filepath.startswith(prefix) for prefix in prefixes for filepath in changed_files)
    )


def _node_markers(node: ast.AST) -> set[str]:
    markers: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id == "skip_if_no_torch":
            markers.add("torch")
        if (
            isinstance(child, ast.Attribute)
            and isinstance(child.value, ast.Attribute)
            and child.value.attr == "mark"
            and isinstance(child.value.value, ast.Name)
            and child.value.value.id == "pytest"
        ):
            markers.add(child.attr)
    return markers


def markers_for_test_file(path: Path) -> frozenset[str]:
    """Return markers used to select a test file's accelerator lanes.

    Inspect module-level pytestmark, test/class decorators, and parameter marks
    without importing tests. The skip_if_no_torch helper also supplies torch.
    Unknown/generated test shapes conservatively include the Torch lane.
    """
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    markers: set[str] = set()
    found_test = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        ):
            markers.update(_node_markers(node.value))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found_test = True
            for decorator in node.decorator_list:
                markers.update(_node_markers(decorator))
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for decorator in node.decorator_list:
                markers.update(_node_markers(decorator))
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name.startswith("test_"):
                    found_test = True
                    for decorator in method.decorator_list:
                        markers.update(_node_markers(decorator))
    if not found_test:
        markers.add("torch")
    return frozenset(markers)


# ---------------------------------------------------------------------------
# Test selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixLeg:
    """Configuration for one unified-unit pytest job."""

    label: str
    package: str
    python: str
    extras: str
    pytest_args: str
    test_paths: str
    setup: str
    timeout: int


def matrix_leg(
    scope: str,
    tests: list[str],
    shard: tuple[int, int] | None = None,
    *,
    source_build: bool = False,
) -> MatrixLeg:
    """Build one unified-unit matrix leg with uv/pytest arguments.

    ``shard`` is a ``(index, total)`` pair when the scope's suite is split across several
    runners; it rides in the label so each shard surfaces as its own workflow job.
    ``source_build`` flags a leg whose native extension must be built from source (the
    workflow reads the ``setup`` tag).
    """
    label = scope if shard is None else f"{scope} {shard[0]}/{shard[1]}"
    return MatrixLeg(
        label=label,
        package=UV_PACKAGE[scope],
        python=PYTHON_VERSION,
        extras=" ".join(f"--extra {extra}" for extra in UV_EXTRAS.get(scope, [])),
        pytest_args=" ".join(PYTEST_ARGS),
        test_paths=" ".join(tests or TEST_DIRS[scope]),
        setup=RUST_SETUP_TAG if source_build else "",
        timeout=SOURCE_BUILD_TIMEOUT if source_build else DEFAULT_LEG_TIMEOUT,
    )


def all_test_files(scope: str, repo_root: Path) -> list[str]:
    """Every collectable test file in a scope's suite, repo-relative and sorted."""
    return sorted(
        str(py.relative_to(repo_root)) for py in _test_tree(scope, repo_root).values() if is_test_module(py.name)
    )


def experiment_asset_area(filepath: str) -> str | None:
    """The ``experiments/<area>`` name owning a non-Python file, or None.

    Python files, and files directly in ``experiments/``, have no area: they keep the
    import-graph or full-scope handling.
    """
    parts = PurePosixPath(filepath).parts
    if len(parts) < 3 or parts[0] != EXPERIMENTS_DIR or filepath.endswith(".py"):
        return None
    return parts[1]


def experiment_area_modules(areas: set[str], repo_root: Path) -> set[str]:
    """Non-test modules under ``experiments/<area>/``, as changed sources for the import graph.

    An area module can load one of the area's files for tests elsewhere that import it,
    e.g. ``experiments.datakit.hero_data`` reads ``hero_data_paths.json`` for
    ``tests/datakit/test_hero_data.py``.
    """
    return {
        module
        for area in areas
        for py in (repo_root / EXPERIMENTS_DIR / area).rglob("*.py")
        if not is_test_module(py.name) and (module := path_to_module(py, repo_root))
    }


def experiment_asset_tests(areas: set[str], repo_root: Path) -> list[str]:
    """Marin test files that may read a non-Python file under ``experiments/<area>/``.

    Tests read configs and fixtures through paths the import graph cannot see, from
    anywhere in their area (a sibling ``fixtures/`` directory, ``../datasets``, a
    campaign config several levels down). Select every test in the area, plus tests
    elsewhere whose source names the area as ``experiments/<area>`` or
    ``"experiments" / "<area>"``. Tests that reach the file through an area module are
    selected by the import graph (see ``experiment_area_modules``).
    """
    names = "|".join(re.escape(area) for area in sorted(areas))
    mention = re.compile(rf"""{EXPERIMENTS_DIR}/(?:{names})\b|["']{EXPERIMENTS_DIR}["']\s*/\s*["'](?:{names})["']""")
    prefixes = tuple(f"{EXPERIMENTS_DIR}/{area}/" for area in areas)
    return [
        path
        for path in all_test_files("marin", repo_root)
        if path.startswith(prefixes) or mention.search((repo_root / path).read_text(encoding="utf-8", errors="replace"))
    ]


def shard_files(tests: list[str], count: int) -> list[list[str]]:
    """Deal ``tests`` round-robin into ``count`` chunks.

    Expensive tests cluster by directory (``experiments/grug/``, ``tests/grug/``), so
    contiguous slices of the sorted list put a whole cluster on one runner. Interleaving
    spreads each directory across every chunk.
    """
    return [tests[index::count] for index in range(count)]


def scope_legs(
    scope: str,
    tests: list[str] | None,
    repo_root: Path,
    *,
    source_build: bool = False,
) -> list[MatrixLeg]:
    """Matrix legs for one scope: one leg, or several when the scope is sharded.

    ``tests is None`` runs the full suite. A sharded scope expands that to its file list so
    full and diff-driven runs spread across the same runners; below MIN_FILES_PER_SHARD it
    stays a single leg. ``source_build`` flags the legs whose native extension must be built
    from source.
    """
    cap = SHARD_COUNT.get(scope, 1)
    files = tests if tests is not None else (all_test_files(scope, repo_root) if cap > 1 else None)
    if cap <= 1 or files is None or len(files) <= MIN_FILES_PER_SHARD:
        return [matrix_leg(scope, files or [], source_build=source_build)]

    # Floor, not ceil: pick the largest shard count that still leaves every shard at least
    # MIN_FILES_PER_SHARD files, so a medium selection is not split into runners so small that
    # setup overhead dominates (16 files stays one leg, not two 8-file legs).
    count = min(cap, len(files) // MIN_FILES_PER_SHARD)
    if count <= 1:
        return [matrix_leg(scope, sorted(files), source_build=source_build)]
    chunks = shard_files(sorted(files), count)
    return [
        matrix_leg(scope, chunk, shard=(index + 1, count), source_build=source_build)
        for index, chunk in enumerate(chunks)
    ]


def compute_matrix(
    src_modules: set[str],
    direct_tests: dict[str, list[str]],
    forced_scopes: set[str],
    source_build_scopes: set[str],
    repo_root: Path,
) -> list[MatrixLeg]:
    """Compute the test matrix.

    Returns a list of matrix legs. Each leg has a label, package (uv name), Python
    version, uv extras, pytest arguments, test paths, and a source-build
    ``setup``/``timeout``. An empty tests list means run the full suite directory;
    a scope may fan out into several sharded legs.
    ``source_build_scopes`` are the scopes whose legs must build the native extension from
    source.
    """
    if not (src_modules or direct_tests or forced_scopes):
        return []

    modules = workspace_modules(repo_root)
    known = set(modules)
    affected = affected_modules(src_modules, build_importers(modules)) if src_modules else set()

    matrix: list[MatrixLeg] = []
    for scope in SCOPES:
        source_build = scope in source_build_scopes
        if scope in forced_scopes:
            matrix.extend(scope_legs(scope, None, repo_root, source_build=source_build))
            continue

        selected = set(direct_tests.get(scope, []))
        if affected:
            for test_file, dependencies in dependencies_by_test_file(scope, repo_root, known).items():
                if dependencies & affected:
                    selected.add(test_file)

        if selected:
            matrix.extend(scope_legs(scope, sorted(selected), repo_root, source_build=source_build))

    return matrix


def full_matrix(repo_root: Path, source_build_scopes: set[str]) -> list[MatrixLeg]:
    """Every scope, each running its full suite (sharded where configured)."""
    legs: list[MatrixLeg] = []
    for scope in SCOPES:
        legs.extend(scope_legs(scope, None, repo_root, source_build=scope in source_build_scopes))
    return legs


def selected_scope_test_paths(matrix: list[MatrixLeg], scope: str) -> list[str]:
    """Return the unique pytest paths selected for one scope across all matrix shards."""
    package = UV_PACKAGE[scope]
    return sorted({path for leg in matrix if leg.package == package for path in leg.test_paths.split()})


def accelerator_suite_test_paths(
    matrix: list[MatrixLeg],
    repo_root: Path,
    selected_lanes: set[str],
) -> dict[str, list[str]]:
    """Return affected Levanter tests split by accelerator lane."""
    if not selected_lanes:
        return {}

    selected = selected_scope_test_paths(matrix, "levanter")
    if not selected:
        return {}

    torch_paths: list[str] = []
    tpu_paths: list[str] = []
    if any(test_path in TEST_DIRS["levanter"] for test_path in selected):
        selected = all_test_files("levanter", repo_root)
    for test_path in selected:
        markers = markers_for_test_file(repo_root / test_path)
        # Accelerator and multi-device coverage is opt-in, including for full-suite and scheduled runs.
        if "torch" in markers:
            torch_paths.append(test_path)
        if {"tpu", "multidevice"} & markers:
            tpu_paths.append(test_path)

    suites: dict[str, list[str]] = {}
    if LEVANTER_TORCH_SUITE in selected_lanes and torch_paths:
        suites[LEVANTER_TORCH_SUITE] = torch_paths
    if LEVANTER_TPU_SUITE in selected_lanes and tpu_paths:
        suites[LEVANTER_TPU_SUITE] = tpu_paths
    return suites


@dataclass(frozen=True)
class SelectionResult:
    """Selected CI matrix legs and out-of-band suites for a set of changed files."""

    reason: str
    matrix: list[MatrixLeg]
    suites: list[str]
    suite_test_paths: dict[str, list[str]]


def _select_changed_tests(
    changed_files: list[str],
    repo_root: Path,
    broad_triggers: frozenset[str],
    *,
    run_all_tests: bool = False,
    base_ref: str | None = None,
) -> SelectionResult:
    classification = classify(changed_files, repo_root, broad_triggers)
    source_build_scopes = set(classification.native_changed)

    if run_all_tests:
        reason, matrix = RUN_ALL_REASON, full_matrix(repo_root, source_build_scopes)
    elif classification.broad:
        reason, matrix = BROAD_TRIGGER_REASON, full_matrix(repo_root, source_build_scopes)
    else:
        reason = DIFF_DRIVEN_REASON
        matrix = compute_matrix(
            classification.src_modules,
            classification.direct_tests,
            classification.forced,
            source_build_scopes,
            repo_root,
        )

    selected_lanes: set[str] = set()
    if any(path.startswith(prefix) for prefix in LEVANTER_TORCH_TRIGGERS for path in changed_files):
        selected_lanes.add(LEVANTER_TORCH_SUITE)
    source_or_ci_changed = any(
        path.startswith(prefix) for prefix in LEVANTER_ACCELERATOR_TRIGGERS for path in changed_files
    )
    manifest_changed = any(path in DEPENDENCY_MANIFESTS for path in changed_files)
    if source_or_ci_changed or (manifest_changed and levanter_tpu_dependencies_changed(base_ref, repo_root)):
        selected_lanes.add(LEVANTER_TPU_SUITE)
    suite_test_paths = accelerator_suite_test_paths(matrix, repo_root, selected_lanes)
    selected_extra_suites = EXTRA_SUITE_TRIGGERS if run_all_tests else extra_suites(changed_files)
    suites = sorted((*selected_extra_suites, *suite_test_paths))
    return SelectionResult(
        reason=reason,
        matrix=matrix,
        suites=suites,
        suite_test_paths=suite_test_paths,
    )


def select_changed_tests(
    changed_files: list[str],
    repo_root: Path,
    *,
    run_all_tests: bool = False,
    base_ref: str | None = None,
) -> SelectionResult:
    """Return the CI test plan for repo-relative changed paths."""
    return _select_changed_tests(
        changed_files,
        repo_root,
        BROAD_TRIGGERS,
        run_all_tests=run_all_tests,
        base_ref=base_ref,
    )


def select_local_tests(
    changed_files: list[str],
    repo_root: Path,
    *,
    run_all_tests: bool = False,
    base_ref: str | None = None,
) -> SelectionResult:
    """Return affected local tests without expanding CI-only orchestration changes."""
    return _select_changed_tests(
        changed_files,
        repo_root,
        LOCAL_BROAD_TRIGGERS,
        run_all_tests=run_all_tests,
        base_ref=base_ref,
    )


def select_all_tests(repo_root: Path) -> SelectionResult:
    """Return the scheduled/manual plan when no diff base is available."""
    matrix = full_matrix(repo_root, set(NATIVE_CRATE_DIR))
    suite_test_paths = accelerator_suite_test_paths(matrix, repo_root, {LEVANTER_TORCH_SUITE, LEVANTER_TPU_SUITE})
    return SelectionResult(
        reason=RUN_ALL_REASON,
        matrix=matrix,
        suites=sorted((*EXTRA_SUITE_TRIGGERS, *suite_test_paths)),
        suite_test_paths=suite_test_paths,
    )


def selection_payload(selection: SelectionResult) -> dict[str, object]:
    """Return a JSON-serializable GitHub Actions matrix payload."""
    return {
        "reason": selection.reason,
        "matrix": [asdict(leg) for leg in selection.matrix],
        "suites": selection.suites,
        "suite_test_paths": selection.suite_test_paths,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Select tests to run from a diff against a base ref.")
    parser.add_argument("--base-ref", metavar="SHA", help="Git SHA or ref to diff HEAD against")
    parser.add_argument(
        "--run-all-tests",
        action="store_true",
        help="Run every package's full suite regardless of the diff",
    )
    args = parser.parse_args()
    if not (args.base_ref or args.run_all_tests):
        parser.error("pass --base-ref, --run-all-tests, or both")

    repo_root = Path(__file__).parent.parent.parent

    # Without a base ref there is no diff to inspect, so conservatively build every native
    # extension from source and run the out-of-band suites too.
    if args.base_ref is None:
        print(json.dumps(selection_payload(select_all_tests(repo_root)), indent=2))
        return

    changed = git_changed_files(args.base_ref, repo_root)
    selection = select_changed_tests(changed, repo_root, run_all_tests=args.run_all_tests, base_ref=args.base_ref)
    print(json.dumps(selection_payload(selection), indent=2))


if __name__ == "__main__":
    main()
