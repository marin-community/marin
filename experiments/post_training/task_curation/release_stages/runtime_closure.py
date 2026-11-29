# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve the distributions reachable from a frozen qualification worker."""

import ast
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import tomllib
from functools import cache
from pathlib import Path
from typing import Literal

from packaging.markers import Marker
from pydantic import BaseModel, ConfigDict

from experiments.post_training.task_curation.release_stages.recipe_identity import (
    git_module,
    module_imports,
    module_symbols,
    referenced_globals,
    revision_paths,
)


class RuntimePackage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    version: str | None
    source: str
    artifact_hashes: tuple[str, ...]


class RuntimeClosure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-executed-runtime-closure-v1"] = "atlas-executed-runtime-closure-v1"
    revision: str
    entry_revision: str
    lock_path: str
    lock_sha256: str
    project: str
    python_version: Literal["3.12"] = "3.12"
    platform: Literal["linux-x86_64"] = "linux-x86_64"
    extras: tuple[str, ...] = ()
    module_seeds: tuple[tuple[str, str], ...] = ()
    imported_distributions: tuple[str, ...]
    packages: tuple[RuntimePackage, ...]
    unresolved_imports: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        document = {
            "lock_path": self.lock_path,
            "project": self.project,
            "extras": self.extras,
            "python_version": self.python_version,
            "platform": self.platform,
            "packages": [package.model_dump(mode="json") for package in self.packages],
            "unresolved_imports": self.unresolved_imports,
        }
        return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


class RuntimeClosureDelta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    qualified: tuple[RuntimeClosure, ...]
    current: tuple[RuntimeClosure, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def unchanged(self) -> bool:
        return not (self.added or self.removed or self.changed) and not any(
            closure.unresolved_imports for closure in (*self.qualified, *self.current)
        )

    def digest(self, *, current: bool) -> str:
        closures = self.current if current else self.qualified
        return hashlib.sha256(json.dumps([closure.digest for closure in closures]).encode()).hexdigest()


def normalized_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


@cache
def git_toml(repo: Path, revision: str, path: str) -> tuple[dict, str]:
    content = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=repo)
    return tomllib.loads(content.decode()), hashlib.sha256(content).hexdigest()


def applies(marker: str | None, extras: set[str]) -> bool:
    if marker is None:
        return True
    # The receipts pin the Python minor, not its patch or the host kernel.
    if (
        any(name in marker for name in ("python_full_version", "implementation_version"))
        and re.search(r"[\"']3\.12\.\d", marker)
    ) or any(name in marker for name in ("platform_release", "platform_version")):
        raise ValueError(f"Runtime marker needs an unrecorded interpreter/host identity: {marker}")
    environment = {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
        "python_version": "3.12",
        "python_full_version": "3.12.0",
        "implementation_version": "3.12.0",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }
    return any(Marker(marker).evaluate({**environment, "extra": extra}, context="lock_file") for extra in extras or {""})


@cache
def installed_packages(
    repo: Path, revision: str, lock_path: str, project: str, extras: tuple[str, ...]
) -> dict[str, dict]:
    lock, _ = git_toml(repo, revision, lock_path)
    if lock.get("version") != 1 or lock.get("revision") != 5:
        raise ValueError(f"Unsupported runtime lock format: {lock_path}")
    records = {}
    for record in lock["package"]:
        records.setdefault(normalized_name(record["name"]), []).append(record)
    selected, visited, edges = {}, set(), {}
    pending = [(normalized_name(project), frozenset(extras), None, None)]
    while pending:
        name, active_extras, version, source = pending.pop()
        token = (name, active_extras, version, json.dumps(source, sort_keys=True))
        if token in visited:
            continue
        visited.add(token)
        candidates = [
            record
            for record in records.get(name, [])
            if (version is None or record.get("version") == version)
            and (source is None or record["source"] == source)
            and (
                not record.get("resolution-markers")
                or any(applies(m, set(active_extras)) for m in record["resolution-markers"])
            )
        ]
        if len(candidates) != 1:
            raise ValueError(f"Runtime lock cannot resolve {name} at {revision}: {len(candidates)} candidates")
        record = candidates[0]
        if name in selected and selected[name] != record:
            raise ValueError(f"Conflicting runtime package variants: {name}")
        selected[name] = record
        dependencies = list(record.get("dependencies", []))
        for extra in active_extras:
            dependencies.extend(record.get("optional-dependencies", {}).get(extra, []))
        for edge in dependencies:
            if applies(edge.get("marker"), set(active_extras)):
                dependency = normalized_name(edge["name"])
                edges.setdefault(name, set()).add(dependency)
                pending.append((dependency, frozenset(edge.get("extra", [])), edge.get("version"), edge.get("source")))
    return {
        name: {**record, "runtime_dependencies": tuple(sorted(edges.get(name, ())))} for name, record in selected.items()
    }


@cache
def module_distributions() -> dict[str, tuple[str, ...]]:
    return {
        module: tuple(sorted(normalized_name(name) for name in names))
        for module, names in importlib.metadata.packages_distributions().items()
    }


@cache
def distribution_names(module: str) -> tuple[tuple[str, ...], bool]:
    """Return owning distributions and whether the name is a known module or namespace.

    A namespace can be known without having an owning distribution of its own.
    """
    candidates = module_distributions().get(module.split(".")[0], ())
    if len(candidates) <= 1:
        return candidates, bool(candidates)
    prefix = module.replace(".", "/")
    exact, namespace = [], False
    for name in candidates:
        paths = {str(path) for path in importlib.metadata.distribution(name).files or ()}
        if prefix + ".py" in paths or prefix + "/__init__.py" in paths:
            exact.append(name)
        namespace |= any(path.startswith(prefix + "/") for path in paths)
    return tuple(sorted(exact)), bool(exact) or namespace


def initialization_imports(tree: ast.Module) -> ast.Module:
    """Collect imports executed by module and class initialization, including guarded imports."""
    pending, imports = list(tree.body), []
    while pending:
        node = pending.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
        ):
            pending.extend(node.orelse)
            continue
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return ast.Module(body=imports, type_ignores=[])


@cache
def imports_for_worker(
    repo: Path, revision: str, seeds: tuple[tuple[str, str], ...], entry_revision: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return imported distribution names and imports without a resolvable owner."""
    lock, _ = git_toml(repo, revision, "uv.lock")
    workspace = [
        (record["source"]["editable"], normalized_name(record["name"]))
        for record in lock["package"]
        if "editable" in record["source"] and record["source"]["editable"] != "."
    ]
    names = {normalized_name(record["name"]) for record in lock["package"]}
    distributions, unresolved, visited = set(), set(), set()
    worker_modules = {
        "experiments.post_training.task_curation.release_stages.definition_process",
        "experiments.post_training.task_curation.release_stages.reverification_packet",
    }
    pending = [
        (module, symbol.split(".")[0], entry_revision if module in worker_modules else revision)
        for module, symbol in seeds
    ]
    paths = revision_paths(repo, revision)
    while pending:
        module, symbol, module_revision = pending.pop()
        if (module, symbol, module_revision) in visited or module.split(".")[0] in sys.stdlib_module_names:
            continue
        visited.add((module, symbol, module_revision))
        try:
            path, tree = git_module(repo, module_revision, module)
        except ValueError:
            child = f"{module}.{symbol}" if symbol else module
            prefix = child.replace(".", "/")
            if symbol and any(p == prefix + ".py" or p.startswith(prefix + "/") for p in paths):
                pending.append((child, "", revision))
                continue
            if any(p.startswith(module.replace(".", "/") + "/") for p in paths):
                continue
            root = module.split(".")[0]
            matches, namespace = distribution_names(child)
            if not matches:
                matches, parent_namespace = distribution_names(module)
                namespace |= parent_namespace
            if not matches and normalized_name(root) in names:
                matches = (normalized_name(root),)
            if matches:
                distributions.update(matches)
            elif not namespace:
                unresolved.add(root)
            continue
        distributions.update(name for directory, name in workspace if path.startswith(directory.rstrip("/") + "/"))
        symbols, bindings = module_symbols(tree), module_imports(module, path, tree)
        # These imports execute when the selected worker first loads the module.
        if (module, "@imports", module_revision) not in visited:
            visited.add((module, "@imports", module_revision))
            initializers = module_imports(module, path, initialization_imports(tree))
            pending.extend((target, "", revision) for target, _ in initializers.values())
        if not symbol:
            continue
        if symbol not in symbols:
            if symbol in bindings:
                pending.append((*bindings[symbol], revision))
            else:
                child = f"{module}.{symbol}"
                try:
                    git_module(repo, revision, child)
                except ValueError:
                    pass
                else:
                    pending.append((child, "", revision))
            continue
        node = symbols[symbol]
        for name in referenced_globals(node):
            if name in symbols:
                pending.append((module, name, module_revision))
            elif name in bindings:
                pending.append((*bindings[name], revision))
        for nested in ast.walk(node):
            if isinstance(nested, ast.Attribute):
                chain, root_node = [], nested
                while isinstance(root_node, ast.Attribute):
                    chain.append(root_node.attr)
                    root_node = root_node.value
                if isinstance(root_node, ast.Name) and root_node.id in bindings:
                    target_module, target_symbol = bindings[root_node.id]
                    if not target_symbol:
                        pending.append((".".join((target_module, *reversed(chain[1:]))), chain[0], revision))
            if isinstance(nested, ast.Import):
                pending.extend((alias.name, "", revision) for alias in nested.names)
            elif isinstance(nested, ast.ImportFrom) and nested.module and not nested.level:
                pending.extend((nested.module, alias.name, revision) for alias in nested.names)
    return tuple(sorted(distributions)), tuple(sorted(unresolved))


def package_identity(record: dict) -> RuntimePackage:
    hashes = [artifact["hash"] for artifact in record.get("wheels", []) if "hash" in artifact]
    if "hash" in record.get("sdist", {}):
        hashes.append(record["sdist"]["hash"])
    if "registry" in record["source"] and not hashes:
        raise ValueError(f"Registry runtime package has no hashed artifacts: {record['name']}")
    return RuntimePackage(
        name=normalized_name(record["name"]),
        version=record.get("version"),
        source=json.dumps(record["source"], sort_keys=True),
        artifact_hashes=tuple(sorted(hashes)),
    )


@cache
def runtime_closure(
    repo: Path, revision: str, mode: str, recipe_json: str, entry_revision: str | None = None
) -> tuple[RuntimeClosure, ...]:
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Runtime closure requires an immutable Git revision")
    python = subprocess.check_output(["git", "show", f"{revision}:.python-version"], cwd=repo, text=True).strip()
    if python != "3.12":
        raise ValueError(f"Runtime closure cannot reuse an unqualified Python profile: {python}")
    recipe = json.loads(recipe_json)
    seeds = [("experiments.post_training.task_curation.release_stages.definition_process", "run_probe")]
    if recipe.get("adapter") != "task-spec-import" or mode == "controls":
        pending = [recipe]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if value.get("kind") in {"function", "model", "dataclass", "enum"}:
                    seeds.append((value["module"], value["name"]))
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
    if mode == "controls":
        seeds.append(("experiments.post_training.task_curation.release_stages.reverification_packet", "prepare_packet"))
    imported, unresolved = imports_for_worker(repo, revision, tuple(sorted(set(seeds))), entry_revision or revision)
    installed = installed_packages(repo, revision, "uv.lock", "marin-root", ())
    _, digest = git_toml(repo, revision, "uv.lock")
    # Include each imported distribution's declared runtime dependencies and selected extras.
    selected, pending = {}, [name for name in imported if name in installed]
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        selected[name] = installed[name]
        if not ({"editable", "directory", "virtual"} & installed[name]["source"].keys()):
            pending.extend(installed[name]["runtime_dependencies"])
    missing = tuple(sorted(set(unresolved) | {name for name in imported if name not in installed}))
    result = [
        RuntimeClosure(
            revision=revision,
            entry_revision=entry_revision or revision,
            lock_path="uv.lock",
            lock_sha256=digest,
            project="marin-root",
            module_seeds=tuple(sorted(set(seeds))),
            imported_distributions=imported,
            packages=tuple(package_identity(selected[name]) for name in sorted(selected)),
            unresolved_imports=missing,
        )
    ]
    if mode == "controls":
        path = "vendor/harbor/uv.lock"
        packages = installed_packages(repo, revision, path, "harbor", ("runtime",))
        _, digest = git_toml(repo, revision, path)
        result.append(
            RuntimeClosure(
                revision=revision,
                entry_revision=entry_revision or revision,
                lock_path=path,
                lock_sha256=digest,
                project="harbor",
                extras=("runtime",),
                imported_distributions=("harbor",),
                packages=tuple(package_identity(packages[name]) for name in sorted(packages)),
            )
        )
    return tuple(result)


def closure_delta(qualified: tuple[RuntimeClosure, ...], current: tuple[RuntimeClosure, ...]) -> RuntimeClosureDelta:
    def identities(closures):
        return {f"{closure.lock_path}:{package.name}": package for closure in closures for package in closure.packages}

    before, after = identities(qualified), identities(current)
    return RuntimeClosureDelta(
        qualified=qualified,
        current=current,
        added=tuple(sorted(after.keys() - before.keys())),
        removed=tuple(sorted(before.keys() - after.keys())),
        changed=tuple(sorted(name for name in before.keys() & after.keys() if before[name] != after[name])),
    )
