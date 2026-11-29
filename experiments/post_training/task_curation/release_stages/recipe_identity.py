# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare recipe definitions and grader dependencies without catalog metadata noise."""

import ast
import hashlib
import json
import subprocess
import symtable
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict

GRADER_MODULES = (
    "experiments.post_training.task_curation.datasets.",
    "taskcompendium.convert.",
    "taskcompendium.runtime.",
    "taskcompendium.pipeline.controls",
    "taskcompendium.pipeline.verification",
    "experiments.post_training.task_curation.acceptance_controls",
    "experiments.post_training.task_curation.ingest_stages.backend",
    "experiments.post_training.task_curation.pipeline",
    "experiments.post_training.task_curation.difficulty_config",
    "experiments.post_training.task_curation.environment",
    "experiments.post_training.task_curation.prebuilt",
    "experiments.post_training.task_curation.retained_release",
    "taskcompendium.harbor.",
    "taskcompendium.models",
    "verifyit",
)


class RecipeDifference(BaseModel):
    sealed: str | None
    base: str | None
    main: str | None


class RecipeIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    module: str
    symbol: str
    sealed_revision: str
    main_revision: str
    sealed_sha256: str
    main_sha256: str
    sealed_definitions: dict[str, str]
    main_definitions: dict[str, str]
    unmerged_definitions: dict[str, str]
    common_base: str
    drift_definitions: dict[str, RecipeDifference]


def referenced_globals(definition: ast.AST) -> set[str]:
    """Resolve names by Python scope so local variables cannot bind unrelated globals."""
    pending = [symtable.symtable(ast.unparse(definition), "<recipe>", "exec")]
    result = set()
    while pending:
        scope = pending.pop()
        result.update(
            symbol.get_name() for symbol in scope.get_symbols() if symbol.is_global() and symbol.is_referenced()
        )
        pending.extend(scope.get_children())
    return result


@cache
def revision_paths(repo_root: Path, revision: str) -> frozenset[str]:
    result = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", revision], cwd=repo_root, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(f"Recipe revision {revision} is unavailable")
    return frozenset(result.stdout.splitlines())


@cache
def git_module(repo_root: Path, revision: str, module: str) -> tuple[str, ast.Module]:
    relative = Path(*module.split("."))
    paths = revision_paths(repo_root, revision)
    roots = {Path()}
    for path in paths:
        parts = Path(path).parts
        if len(parts) > 3 and parts[0] == "lib" and parts[2] == "src":
            roots.add(Path(*parts[:3]))
    for root in sorted(roots):
        for candidate in (root / relative.with_suffix(".py"), root / relative / "__init__.py"):
            path = candidate.as_posix()
            if path not in paths:
                continue
            result = subprocess.run(["git", "show", f"{revision}:{path}"], cwd=repo_root, capture_output=True, text=True)
            if result.returncode == 0:
                return path, ast.parse(result.stdout)
    raise ValueError(f"Recipe module {module} is unavailable at {revision}")


def module_symbols(tree: ast.Module) -> dict[str, ast.AST]:
    result = {}
    for node in tree.body:
        if isinstance(node, ast.If | ast.Try):
            # Runtime-version compatibility definitions belong to the entire
            # conditional, including both supported interpreter branches.
            for nested in ast.walk(node):
                if isinstance(nested, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    result[nested.name] = node
                elif isinstance(nested, ast.ImportFrom):
                    for alias in nested.names:
                        result[alias.asname or alias.name] = node
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            result[node.name] = node
        elif isinstance(node, ast.TypeAlias):
            result[node.name.id] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    result[target.id] = node
    return result


def module_imports(module: str, path: str, tree: ast.Module) -> dict[str, tuple[str, str]]:
    imports = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0],
                    "",
                )
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            package = module.split(".") if path.endswith("/__init__.py") else module.split(".")[:-1]
            base = package[: len(package) - node.level + 1]
            imported = ".".join((*base, *((node.module or "").split(".") if node.module else ())))
        else:
            imported = node.module or ""
        for alias in node.names:
            imports[alias.asname or alias.name] = (imported, alias.name)
    return imports


@cache
def definition_fingerprints(
    repo_root: Path, revision: str, module: str, symbol: str, sealed_revision: str = ""
) -> tuple[dict[str, str], dict[str, str]]:
    """Hash reachable recipe code, ignoring unrelated source registrations and comments."""
    fingerprints = {}
    unmerged = {}
    ancestry = subprocess.run(
        ["git", "merge-base", revision, sealed_revision or revision], cwd=repo_root, capture_output=True, text=True
    )
    if ancestry.returncode:
        raise ValueError(f"Recipe ancestry is unavailable: {revision}/{sealed_revision or revision}")
    base = ancestry.stdout.strip()
    pending = [(module, symbol.split(".")[0])]
    while pending:
        current, name = pending.pop()
        key = f"{current}:{name}"
        if key in fingerprints:
            continue
        if name != "*":
            try:
                git_module(repo_root, revision, current)
            except ValueError:
                try:
                    git_module(repo_root, revision, f"{current}.{name}")
                except ValueError:
                    pass
                else:
                    fingerprints[key] = hashlib.sha256(f"module:{current}.{name}".encode()).hexdigest()
                    pending.append((f"{current}.{name}", "*"))
                    continue
        actual_revision = revision
        try:
            path, tree = git_module(repo_root, revision, current)
            symbols = module_symbols(tree)
            imports = module_imports(current, path, tree)
        except ValueError:
            path, tree, symbols, imports = "", None, {}, {}
        if name != "*" and name not in symbols and name not in imports and sealed_revision:
            try:
                _, base_tree = git_module(repo_root, base, current)
                existed = name in module_symbols(base_tree) or name in module_imports(current, path, base_tree)
            except ValueError:
                existed = False
            if existed:
                fingerprints[key] = hashlib.sha256(b"definition-removed-from-main").hexdigest()
                continue
            # Main never carried this definition: it was introduced on the
            # sealed integration branch. Shared dependencies still compare to
            # main; record the exact origin instead of calling absence drift.
            path, tree = git_module(repo_root, sealed_revision, current)
            symbols = module_symbols(tree)
            imports = module_imports(current, path, tree)
            actual_revision = sealed_revision
            unmerged[key] = sealed_revision
        if name != "*" and name not in symbols:
            if name in imports:
                target_module, target_name = imports[name]
                pending.append((target_module, target_name))
                fingerprints[key] = hashlib.sha256(f"{target_module}:{target_name}".encode()).hexdigest()
                continue
            raise ValueError(f"Recipe definition {key} is unavailable at {revision}")
        if tree is None:
            raise ValueError(f"Recipe definition {key} is unavailable at {revision}")
        definition = tree if name == "*" else symbols[name]
        fingerprints[key] = hashlib.sha256(ast.dump(definition, include_attributes=False).encode()).hexdigest()
        used = referenced_globals(definition)
        for dependency in sorted(used):
            if dependency in symbols:
                pending.append((current, dependency))
            elif dependency in imports:
                target_module, target_name = imports[dependency]
                if target_module == module or target_module.startswith(GRADER_MODULES):
                    if target_name:
                        pending.append((target_module, target_name))
                    else:
                        attributes = set()
                        for node in ast.walk(definition):
                            if not isinstance(node, ast.Attribute):
                                continue
                            parts = []
                            root = node
                            while isinstance(root, ast.Attribute):
                                parts.append(root.attr)
                                root = root.value
                            if isinstance(root, ast.Name) and root.id == dependency:
                                attributes.add(tuple(reversed(parts)))
                        if not attributes:
                            raise ValueError(f"Unresolved module dependency {dependency} in {key} at {revision}")
                        for parts in attributes:
                            if parts[0] == "__file__":
                                # Runtime packaging copies these actual package bytes.
                                # __file__ is Python module metadata, not a missing
                                # source definition; bind the complete copied subtree.
                                package_path, _ = git_module(repo_root, revision, target_module)
                                copied = str(Path(package_path).parent)
                                inventory = subprocess.run(
                                    ["git", "ls-tree", "-r", revision, "--", copied],
                                    cwd=repo_root,
                                    capture_output=True,
                                    check=True,
                                ).stdout
                                fingerprints[f"package:{target_module}"] = hashlib.sha256(inventory).hexdigest()
                                continue
                            # A qualified module import may traverse packages before
                            # reaching its first definition.
                            target = target_module
                            for part in parts:
                                _, dependency_tree = git_module(repo_root, revision, target)
                                if part in module_symbols(dependency_tree):
                                    pending.append((target, part))
                                    break
                                target = f"{target}.{part}"
                            else:
                                raise ValueError(
                                    f"Unresolved qualified dependency {dependency}.{'.'.join(parts)} in {key}"
                                )
        for node in ast.walk(definition):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if len(node.value) > 240 or "\n" in node.value or "\0" in node.value or "://" in node.value:
                continue
            relative = Path(node.value)
            if relative.is_absolute() or relative.suffix not in {".py", ".sh", ".js", ".json"}:
                continue
            resource = str(Path(path).parent / relative)
            stored = subprocess.run(["git", "show", f"{actual_revision}:{resource}"], cwd=repo_root, capture_output=True)
            if stored.returncode == 0:
                fingerprints[f"resource:{resource}"] = hashlib.sha256(stored.stdout).hexdigest()
    return fingerprints, unmerged


def recipe_identity(
    repo_root: Path, module: str, symbol: str, sealed_revision: str, main_revision: str
) -> RecipeIdentity:
    sealed, _ = definition_fingerprints(repo_root, sealed_revision, module, symbol)
    main, unmerged = definition_fingerprints(repo_root, main_revision, module, symbol, sealed_revision)
    ancestry = subprocess.run(
        ["git", "merge-base", sealed_revision, main_revision], cwd=repo_root, capture_output=True, text=True
    )
    if ancestry.returncode:
        raise ValueError(f"Recipe ancestry is unavailable: {sealed_revision}/{main_revision}")
    common_base = ancestry.stdout.strip()
    base, _ = definition_fingerprints(repo_root, common_base, module, symbol, sealed_revision)
    drift = {
        key: RecipeDifference(sealed=sealed.get(key), base=base.get(key), main=main.get(key))
        for key in set(base) | set(main)
        if main.get(key) != base.get(key) and main.get(key) != sealed.get(key)
    }
    return RecipeIdentity(
        module=module,
        symbol=symbol,
        sealed_revision=sealed_revision,
        main_revision=main_revision,
        sealed_sha256=hashlib.sha256(json.dumps(sealed, sort_keys=True).encode()).hexdigest(),
        main_sha256=hashlib.sha256(json.dumps(main, sort_keys=True).encode()).hexdigest(),
        sealed_definitions=sealed,
        main_definitions=main,
        unmerged_definitions=unmerged,
        common_base=common_base,
        drift_definitions=drift,
    )
