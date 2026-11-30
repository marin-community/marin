# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep qualification landing and retry state outside the attested source checkout."""

import json
import subprocess
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY
from experiments.post_training.task_curation.ingest_stages.eligibility import require_starting_state
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.host_inputs import catalog_snapshot
from experiments.post_training.task_curation.ingest_stages.landing import (
    commit_qualification,
    prepare_landing_environment,
)
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def already_landed(execution: IngestExecution, report: ArtifactRef, checkout: Path) -> str | None:
    """Recover an interrupted remote push by comparing the complete qualification."""
    subprocess.run(["git", "fetch", "origin", "atlas-env-audit"], cwd=checkout, check=True)
    source_root = Path(__file__).resolve().parents[4]
    path = REGISTRATION_DIRECTORY.relative_to(source_root) / f"{canonical_sha256(execution.policy.source_id)}.json"
    found = subprocess.check_output(["git", "ls-tree", "origin/atlas-env-audit", "--", str(path)], cwd=checkout)
    if not found:
        return None
    pointer = subprocess.check_output(["git", "show", f"origin/atlas-env-audit:{path.as_posix()}"], cwd=checkout)
    remote = read_registry_document(RegistryReference.model_validate_json(pointer))
    expected = read_ref(ArtifactRef.model_validate(read_ref(report)["outputs"]["admission"]))
    if remote != {execution.policy.source_id: expected}:
        raise ValueError("A different qualification is already registered for this source")
    return subprocess.check_output(["git", "rev-parse", "origin/atlas-env-audit"], cwd=checkout, text=True).strip()


def land_qualification(execution: IngestExecution, report: ArtifactRef, checkout: Path, landing_log: Path) -> str:
    """Land from an isolated worktree; same-execution retries recover a completed push."""
    path = StoragePath(execution.artifact_root) / "landing.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["report"] != report.model_dump(mode="json"):
            raise ValueError("Saved landing belongs to another completed worker report")
        return saved["revision"]
    revision = already_landed(execution, report, checkout)
    if revision is None:
        target = checkout.parent / f"atlas-ingest-landing-{execution.policy.digest()[:16]}"
        branch = f"benfeuer/atlas-ingest-landing-{execution.policy.digest()[:16]}"
        exists = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", branch], cwd=checkout, check=False
        ).returncode
        if target.exists() or exists == 0:
            raise ValueError(
                f"An interrupted landing needs inspection: worktree {target}, branch {branch}; "
                "preserve its changes before retry"
            )
        # The landing stages on the CURRENT tip's code: the staged content is the
        # sealed receipts' data, so landed workflow improvements (claim
        # retirement, family supersession, gate fixes) apply to older sealed
        # executions. Both identities seal into the landing receipt below.
        # The landing re-runs the eligibility gate against the LIVE rebased tip's
        # declarations before any commit or push: a status flipped by another workflow
        # between entry and landing refuses here (the intended exit — this execution's
        # own Pending→Available transition — happens after this gate, so it passes).
        state = catalog_snapshot(checkout)
        require_starting_state(execution.policy, state["starting"])
        landing_code_revision = _git(checkout, "rev-parse", "HEAD")
        subprocess.run(
            ["git", "worktree", "add", "-b", branch, str(target), landing_code_revision], cwd=checkout, check=True
        )
        try:
            prepare_landing_environment(target)
            revision = commit_qualification(execution, report, target, landing_log)
        except BaseException:
            # A failed or raced attempt is deterministic from the sealed report — the next
            # retry rebuilds it — so a discarded attempt must not leave the worktree and
            # branch behind tripping the manual-inspection guard (ruling 2026-11-29). A
            # hard-killed driver still leaves them for inspection by design.
            subprocess.run(["git", "worktree", "remove", "--force", str(target)], cwd=checkout, check=False)
            subprocess.run(["git", "branch", "-D", branch], cwd=checkout, check=False)
            raise
        subprocess.run(["git", "worktree", "remove", str(target)], cwd=checkout, check=True)
    seal_manifest(
        {
            "revision": revision,
            "report": report.model_dump(mode="json") if report is not None else None,
            "sealed_execution_revision": execution.source_revision,
            "landing_code_revision": landing_code_revision,
        },
        str(path),
    )
    return revision
