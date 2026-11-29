# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind physical proofs to the driver archive that actually executed each task."""

import ast
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_types import ExecutedPhysicalProof
from experiments.post_training.task_curation.release_stages.recipe_identity import git_module
from experiments.post_training.task_curation.release_stages.reverification import DefinitionProbe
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
            inherited.append(binding)
        covered = [task for binding in inherited for task in binding.task_ids]
        if len(set(covered)) != len(covered) or set(covered) != actual:
            raise ValueError("Physical driver provenance does not cover the exact current panel")
        return tuple(inherited)

    return collect(comparison)
