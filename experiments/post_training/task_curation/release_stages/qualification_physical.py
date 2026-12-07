# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind physical proofs to the driver archive that actually executed each task."""

import ast
import hashlib
import symtable
from collections.abc import Callable
from copy import deepcopy
from functools import cache
from pathlib import Path
from types import CodeType

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_types import (
    ExecutedPhysicalProof,
    PhysicalEmitScope,
)
from experiments.post_training.task_curation.release_stages.recipe_identity import git_module
from experiments.post_training.task_curation.release_stages.reverification import DefinitionProbe, TaskProbe
from experiments.post_training.task_curation.release_stages.reverification_index import checked_comparison
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    SourceReverification,
    code_archive,
    git_value,
)

PHYSICAL_SCRIPTS = (
    "experiments.post_training.task_curation.release_stages.definition_process",
    "experiments.post_training.task_curation.release_stages.reverification_packet",
    "experiments.post_training.task_curation.release_stages.reverification_physical",
)


@cache
def physical_scripts_digest(repo: Path, revision: str) -> str:
    """Hash the three actual worker scripts separately from their frozen runtime."""
    digest = hashlib.sha256()
    for module in PHYSICAL_SCRIPTS:
        _, tree = git_module(repo, revision, module)
        digest.update(module.encode())
        digest.update(ast.dump(tree, include_attributes=False).encode())
    return digest.hexdigest()


@cache
def emit_scripts_digest(repo: Path, revision: str) -> str | None:
    """Retain every script AST except run_probe's unreachable suffix in emit-task mode."""
    digest = hashlib.sha256()
    predicate = ast.dump(ast.parse('request["mode"] == "emit-task"', mode="eval").body)
    for module in PHYSICAL_SCRIPTS:
        _, original = git_module(repo, revision, module)
        tree = deepcopy(original)
        if module == PHYSICAL_SCRIPTS[0]:
            functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_probe"]
            if len(functions) != 1:
                return None
            function = functions[0]
            branches = [
                index
                for index, node in enumerate(function.body)
                if isinstance(node, ast.If) and ast.dump(node.test) == predicate
            ]
            if len(branches) != 1:
                return None
            index = branches[0]
            branch = function.body[index]
            if not isinstance(branch, ast.If) or branch.orelse or not isinstance(branch.body[-1], ast.Return):
                return None
            complete = deepcopy(function)
            function.body = function.body[: index + 1]
            digest.update(emission_compilation_digest(complete, function).encode())
        digest.update(module.encode())
        digest.update(ast.dump(tree, include_attributes=False).encode())
    return digest.hexdigest()


def emission_compilation_digest(complete: ast.FunctionDef, emitted: ast.FunctionDef) -> str:
    """Bind compiler flags and prefix name resolution affected by the entire function."""
    compiled = compile(ast.Module(body=[complete], type_ignores=[]), "<physical-worker>", "exec", dont_inherit=True)
    code = next(value for value in compiled.co_consts if isinstance(value, CodeType) and value.co_name == complete.name)
    digest = hashlib.sha256(str(code.co_flags).encode())
    full = symtable.symtable(ast.unparse(complete), "<physical-worker>", "exec").get_children()[0]
    prefix = symtable.symtable(ast.unparse(emitted), "<physical-worker>", "exec").get_children()[0]
    pending = [(full, prefix)]
    while pending:
        whole, selected = pending.pop()
        if (whole.get_name(), whole.get_type()) != (selected.get_name(), selected.get_type()):
            raise ValueError("The emitted worker's lexical scopes do not match the complete function")
        digest.update(f"{selected.get_name()}:{selected.get_type()}".encode())
        for symbol in sorted(selected.get_symbols(), key=lambda value: value.get_name()):
            actual = whole.lookup(symbol.get_name())
            digest.update(actual.get_name().encode())
            digest.update(
                bytes(
                    (
                        actual.is_local(),
                        actual.is_global(),
                        actual.is_free(),
                        actual.is_nonlocal(),
                        actual.is_parameter(),
                    )
                )
            )
        children = selected.get_children()
        if len(whole.get_children()) < len(children):
            raise ValueError("The emitted worker lost a lexical scope")
        pending.extend(zip(whole.get_children()[: len(children)], children, strict=True))
    return digest.hexdigest()


def observed_physical_pair(task: TaskProbe) -> bool:
    """Static samples lack the physical collector's compiled task and oracle/noop artifacts."""
    observations = task.observations
    return (
        isinstance(task.outcome, dict)
        and set(task.outcome) == {"oracle", "noop"}
        and isinstance(observations, dict)
        and isinstance(observations.get("compiled_task_sha256"), str)
        and len(observations["compiled_task_sha256"]) == 64
        and isinstance(observations.get("oracle"), dict)
        and bool(observations["oracle"].get("result_sha256"))
        and isinstance(observations.get("negative_control"), dict)
        and bool(observations["negative_control"].get("trial"))
    )


@cache
def verify_driver_archive(repo: Path, revision: str, tree_sha: str, archive_uri: str, archive_sha256: str) -> None:
    archive = ArtifactRef(uri=archive_uri, sha256=archive_sha256)
    if git_value(repo, "rev-parse", f"{revision}^{{tree}}") != tree_sha:
        raise ValueError("Physical driver tree differs from its recorded revision")
    expected = code_archive(repo, revision, archive.uri.rsplit("/code/", 1)[0], write=False)
    if expected != archive:
        raise ValueError("Physical driver archive differs from its committed execution tree")


def physical_proofs(
    repo: Path,
    source: SourceReverification,
    comparison: ArtifactRef,
    current_revision: str,
    *,
    reader: Callable[[ArtifactRef], dict] = read_ref,
) -> tuple[ExecutedPhysicalProof, ...]:
    """Follow retry lineage to the original driver for every conclusive current task."""
    checked_comparison(source, comparison, reader)
    current_digest = physical_scripts_digest(repo, current_revision)

    def collect(reference: ArtifactRef) -> tuple[ExecutedPhysicalProof, ...]:
        document = reader(reference)
        probe_ref = ArtifactRef.model_validate(document["current"])
        probe = DefinitionProbe.model_validate(reader(probe_ref))
        if probe.source_id != source.source_id or probe.execution != "executed":
            raise ValueError("Physical proof must name the source and an executed probe")
        actual = {task.task_id for task in probe.tasks}
        reused = document.get("reused_current")
        inherited = []
        reused_ids = set()
        if reused is not None:
            prior = reader(ArtifactRef.model_validate(reused["controls"]))
            rows = [row for row in prior["results"] if row["source_id"] == source.source_id]
            if len(rows) != 1:
                raise ValueError("Physical retry requires one exact predecessor comparison")
            reused_ids = set(reused["task_ids"])
            for binding in collect(ArtifactRef.model_validate(rows[0]["comparison"])):
                retained = tuple(task for task in binding.task_ids if task in reused_ids)
                if retained:
                    inherited.append(binding.model_copy(update={"task_ids": retained}))
        fresh = tuple(sorted(actual - reused_ids))
        if fresh:
            driver = document["driver"]
            physical_ids = {task.task_id for task in probe.tasks if observed_physical_pair(task)}
            old_scope = emit_scripts_digest(repo, driver["revision"])
            current_scope = emit_scripts_digest(repo, current_revision)
            binding = ExecutedPhysicalProof(
                source_id=source.source_id,
                comparison=reference,
                probe=probe_ref,
                revision=driver["revision"],
                tree_sha=driver["tree_sha"],
                code=ArtifactRef.model_validate(driver["code"]),
                execution_job=driver["execution_job"],
                task_ids=fresh,
                scripts_sha256=physical_scripts_digest(repo, driver["revision"]),
                current_scripts_sha256=current_digest,
            )
            verify_driver_archive(repo, binding.revision, binding.tree_sha, binding.code.uri, binding.code.sha256)
            for physical in (True, False):
                identifiers = tuple(task for task in fresh if (task in physical_ids) == physical)
                if not identifiers:
                    continue
                scope = (
                    PhysicalEmitScope(qualified_sha256=old_scope, current_sha256=current_scope)
                    if physical and old_scope is not None and current_scope is not None
                    else None
                )
                inherited.append(binding.model_copy(update={"task_ids": identifiers, "emit_scope": scope}))
        covered = [task for binding in inherited for task in binding.task_ids]
        if len(set(covered)) != len(covered) or set(covered) != actual:
            raise ValueError("Physical driver provenance does not cover the exact current panel")
        return tuple(inherited)

    return collect(comparison)
