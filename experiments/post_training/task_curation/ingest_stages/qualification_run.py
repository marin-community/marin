# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep qualification landing and retry state outside the attested source checkout."""

import json
import os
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
    LandingHeld,
    commit_qualification,
    prepare_landing_environment,
)
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

LANDING_HOLD_RELPATH = "landing-held-frozen.json"


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def _hold_state_path(execution: IngestExecution) -> StoragePath:
    return StoragePath(execution.artifact_root) / LANDING_HOLD_RELPATH


def record_landing_hold(execution: IngestExecution, checkout: Path, reason: str) -> None:
    """Record the typed HOLD after the frozen push refused and keep the sealed commit.

    The push refused before its lock (exit 75): the landing worktree keeps its
    complete, committed landing selection for inspection and a later resume, and
    this receipt documents that state for the resume's inspection guard (the
    identity-following landing was held this way during the 2026-11-30 release
    freeze). A repeat hold overwrites the receipt: the latest held commit is
    the resume's truth, and earlier held attempts were discarded on resume.
    """

    subject = _git(checkout, "rev-parse", "HEAD")
    branch = _git(checkout, "rev-parse", "--abbrev-ref", "HEAD")
    document = {
        "kind": "landing-held-frozen",
        "reason": reason,
        "source_id": execution.policy.source_id,
        "landing_branch": branch,
        "landing_commit": subject,
    }
    _hold_state_path(execution).write_bytes(
        (json.dumps(document, indent=2, sort_keys=True) + "\n").encode(), auto_mkdir=True
    )


def read_landing_hold(execution: IngestExecution) -> dict | None:
    """The recorded freeze HOLD state, or ``None`` when no hold was recorded."""
    path = _hold_state_path(execution)
    if not path.exists():
        return None
    return json.loads(path.read_bytes())


def _discard_held_landing(execution: IngestExecution, checkout: Path, target: Path, branch: str, held: dict) -> None:
    """Discard a freeze-held landing attempt after verifying it matches its receipt.

    The hold receipt names the held commit and branch; the resume only
    discards what the receipt recorded (a mismatch is a manual-inspection
    error, never a blind discard), then clears the receipt so a subsequent
    hold re-records cleanly.
    """
    if held.get("landing_branch") != branch:
        raise ValueError(
            f"A held landing needs inspection: receipt names branch {held.get('landing_branch')}, "
            f"this execution's branch is {branch}"
        )
    if target.exists():
        if (
            subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", held["landing_commit"]],
                cwd=checkout,
                check=False,
                capture_output=True,
            ).returncode
            != 0
        ):
            raise ValueError(f"A held landing needs inspection: held commit {held['landing_commit']} is gone")
        subprocess.run(["git", "worktree", "remove", "--force", str(target)], cwd=checkout, check=False)
    if subprocess.run(["git", "rev-parse", "--verify", "--quiet", branch], cwd=checkout, check=False).returncode == 0:
        subprocess.run(["git", "branch", "-D", branch], cwd=checkout, check=False)
    _hold_state_path(execution).rm()


def _remote_registration(execution: IngestExecution, checkout: Path) -> tuple[RegistryReference, dict] | None:
    """The source's registration pointer and document on the remote target, or ``None``."""
    subprocess.run(["git", "fetch", "origin", "atlas-env-audit"], cwd=checkout, check=True)
    source_root = Path(__file__).resolve().parents[4]
    path = REGISTRATION_DIRECTORY.relative_to(source_root) / f"{canonical_sha256(execution.policy.source_id)}.json"
    found = subprocess.check_output(["git", "ls-tree", "origin/atlas-env-audit", "--", str(path)], cwd=checkout)
    if not found:
        return None
    pointer = subprocess.check_output(["git", "show", f"origin/atlas-env-audit:{path.as_posix()}"], cwd=checkout)
    reference = RegistryReference.model_validate_json(pointer)
    return reference, read_registry_document(reference)


def already_landed(execution: IngestExecution, report: ArtifactRef, checkout: Path) -> str | None:
    """Recover an interrupted remote push by comparing the complete qualification.

    A differing admission for the same source is a supersession, not a conflict:
    a re-qualification of an admitted-then-re-excluded source replaces the
    pointer (``registered_sources`` applies repair admissions over the previous
    registration). The replacement still runs every landing gate — the live
    eligibility check refuses a source another workflow already re-admitted,
    and the declaration audit owns the lineage relation against the current
    declaration. A pointer keyed by another source still refuses.
    """
    remote = _remote_registration(execution, checkout)
    if remote is None:
        return None
    _, remote_document = remote
    expected = read_ref(ArtifactRef.model_validate(read_ref(report)["outputs"]["admission"]))
    if remote_document == {execution.policy.source_id: expected}:
        return subprocess.check_output(["git", "rev-parse", "origin/atlas-env-audit"], cwd=checkout, text=True).strip()
    if execution.policy.source_id not in remote_document:
        raise ValueError("A different qualification is already registered for this source")
    return None


def replaced_registration(execution: IngestExecution, report: ArtifactRef, checkout: Path) -> RegistryReference | None:
    """The old registration pointer this landing replaces, for the receipt's typing.

    Ruling 2026-12-01: a sanctioned re-qualification seals the pointer it
    replaced beside both code identities. ``None`` when nothing is registered
    or the registration already equals this admission (the crash-recovery
    branch — nothing is replaced). A pointer keyed by another source refuses
    exactly like the landing gate.
    """
    remote = _remote_registration(execution, checkout)
    if remote is None:
        return None
    pointer, remote_document = remote
    expected = read_ref(ArtifactRef.model_validate(read_ref(report)["outputs"]["admission"]))
    if remote_document == {execution.policy.source_id: expected}:
        return None
    if execution.policy.source_id not in remote_document:
        raise ValueError("A different qualification is already registered for this source")
    return pointer


def land_qualification(execution: IngestExecution, report: ArtifactRef, checkout: Path, landing_log: Path) -> str:
    """Land from an isolated worktree; same-execution retries recover a completed push."""
    path = StoragePath(execution.artifact_root) / "landing.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["report"] != report.model_dump(mode="json"):
            raise ValueError("Saved landing belongs to another completed worker report")
        return saved["revision"]
    revision = already_landed(execution, report, checkout)
    target = checkout.parent / f"atlas-ingest-landing-{execution.policy.digest()[:16]}"
    branch_prefix = os.environ.get("ATLAS_INGEST_LANDING_BRANCH_PREFIX", "benfeuer")
    branch = f"{branch_prefix}/atlas-ingest-landing-{execution.policy.digest()[:16]}"
    held = read_landing_hold(execution)
    if held is not None and revision is not None:
        # The main push landed but the freeze held the corrective claim-retirement
        # re-derivation: its commit is deterministic from the landed tree, and the
        # held worktree keeps it. Fail closed for inspection — after the freeze
        # lifts, re-derive the retirement against the landed tree (the receipt
        # records the held branch and commit) rather than sealing over it.
        raise ValueError(
            "A held corrective landing needs inspection: the qualification landed but "
            "a freeze-held corrective commit remains; re-derive the retirement after "
            "the freeze lifts"
        )
    if held is not None:
        # A freeze-held attempt: the sentinel refused the push before its lock,
        # nothing landed, and the worktree keeps the sealed commit. The attempt
        # is deterministic from the sealed report, so the resume discards it
        # (after verifying it matches the hold receipt) and rebuilds against the
        # CURRENT tip — re-pushing a held commit built on a pre-freeze base
        # could bypass the landing-time gates that landed while the freeze was
        # in force.
        _discard_held_landing(execution, checkout, target, branch, held)
    if revision is None:
        exists = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", branch], cwd=checkout, check=False
        ).returncode
        if target.exists() or exists == 0:
            raise ValueError(
                f"An interrupted landing needs inspection: worktree {target}, branch {branch}; "
                "preserve its changes before retry"
            )
        # The replacement typing resolves inside the staging branch: a landing
        # that recovers from the remote registration replaces nothing, and a
        # refused landing never re-reads the remote (ruling 2026-12-01).
        replaced = replaced_registration(execution, report, checkout)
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
        except LandingHeld as hold:
            # The freeze refused the push before its lock: nothing landed. Keep
            # the sealed landing commit and its worktree for the resume (the
            # hold receipt records them) and surface the typed hold to the
            # driver, which exits cleanly — a later run discards the attempt
            # and rebuilds it against the current tip.
            record_landing_hold(execution, target, hold.reason)
            raise
        except BaseException:
            # A failed or raced attempt is deterministic from the sealed report — the next
            # retry rebuilds it — so a discarded attempt must not leave the worktree and
            # branch behind tripping the manual-inspection guard (ruling 2026-11-29). A
            # hard-killed driver still leaves them for inspection by design.
            subprocess.run(["git", "worktree", "remove", "--force", str(target)], cwd=checkout, check=False)
            subprocess.run(["git", "branch", "-D", branch], cwd=checkout, check=False)
            raise
        subprocess.run(["git", "worktree", "remove", str(target)], cwd=checkout, check=True)
    else:
        # The crash-recovery branch resolved the landing from the remote registration:
        # seal against the CURRENT tip's code identity, the way the staging path does.
        landing_code_revision = _git(checkout, "rev-parse", "HEAD")
        replaced = None
    seal_manifest(
        {
            "revision": revision,
            "report": report.model_dump(mode="json") if report is not None else None,
            "sealed_execution_revision": execution.source_revision,
            "landing_code_revision": landing_code_revision,
            "replaced_registration": None if replaced is None else replaced.model_dump(mode="json"),
        },
        str(path),
    )
    return revision
