# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recheck a continuation's immutable data cut separately from its metadata producer."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.atlas_drift import (
    CheckState,
    DriftCheck,
    DriftEvidence,
    DriftReport,
    measure_drift,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref


class BuildExecutionScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    plan_uri: str
    data_revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class FrozenGateScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    execution: BuildExecutionScope
    plan: ArtifactRef
    data_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    declarations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def scoped_report(plan: dict, declared: dict, evidence: DriftEvidence) -> DriftReport:
    """Keep every admission check and append the separately verified data decision."""
    report = measure_drift(declared, evidence)
    if plan.get("policy_recut") is not None:
        from experiments.post_training.task_curation.release_stages.policy_recut import (  # noqa: PLC0415
            require_frozen_catalog,
            verified,
        )

        result = verified(ArtifactRef.model_validate(plan["policy_recut"]))
        require_frozen_catalog(result.cut, declared)
        decision = result.cut.decision
        check = DriftCheck(
            source_id=decision.source_id,
            check="duplicate-identity",
            state=CheckState.DRIFT,
            reason=decision.claim.reason,
            evidence=decision.claim.evidence,
        )
        report = report.model_copy(update={"checks": (*report.checks, check)})
        if result.cut.continuation is not None:
            from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415 — avoids pipeline module cycles
                verified as verified_continuation,
            )

            manifest = verified_continuation(result.cut.continuation).manifest
            report = report.model_copy(
                update={"pending": {**report.pending, **{row.id: row.pending_claims for row in manifest.pending}}}
            )
    return report.model_copy(update={"current_evidence": evidence.model_dump(mode="json")})


def validate_scope(document: dict, scope: BuildExecutionScope, producer: str) -> DriftReport:
    bound = FrozenGateScope.model_validate(document["frozen_scope"])
    plan = read_ref(bound.plan)
    evidence = DriftEvidence.model_validate(document["drift"]["current_evidence"])
    declared = document["frozen_declarations"]
    if (
        bound.execution != scope
        or bound.plan.uri != scope.plan_uri
        or plan["source_revision"] != scope.data_revision
        or plan["release_id"] != document["release_id"]
        or bound.producer_revision != producer
        or evidence.current_revision != scope.data_revision
        or evidence.current_tree_sha != bound.data_tree_sha
        or canonical_sha256(declared) != bound.declarations_sha256
    ):
        raise ValueError("Continuation admission proof differs from its frozen data cut or metadata producer")
    # Post-cut declarations never enter this check. Each frozen declaration is
    # checked against its own exact population, recipe and qualification facts.
    return scoped_report(plan, declared, evidence)


def measure_frozen(scope: BuildExecutionScope, release_id: str, evidence: ArtifactRef | None, repo_root: Path) -> dict:
    raw = Path(scope.plan_uri).read_bytes() if "://" not in scope.plan_uri else StoragePath(scope.plan_uri).read_bytes()
    plan_ref = ArtifactRef(uri=scope.plan_uri, sha256=hashlib.sha256(raw).hexdigest())
    plan = read_ref(plan_ref)
    if (plan["source_revision"], plan["release_id"]) != (scope.data_revision, release_id):
        raise ValueError("Continuation scope does not bind this release plan")
    producer = guard.repo_head(repo_root)
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{scope.data_revision}^{{tree}}"], cwd=repo_root, text=True
    ).strip()
    worker = Path(__file__).with_name("frozen_build_worker.py")
    # A real detached checkout preserves callable/module identity as well as
    # declarations. -S prevents editable .pth files selecting the producer tree.
    with tempfile.TemporaryDirectory(prefix="atlas-frozen-gate-", dir=repo_root.parent) as temporary:
        root = Path(temporary) / "checkout"
        subprocess.run(
            ["git", "worktree", "add", "--quiet", "--detach", str(root), scope.data_revision], cwd=repo_root, check=True
        )
        try:
            output = Path(temporary) / "assessment.json"
            environment = os.environ.copy()
            environment.pop(guard.ATTESTED_REVISION_ENV, None)
            environment["PYTHONPATH"] = os.pathsep.join(
                map(
                    str,
                    [
                        root,
                        *sorted((root / "lib").glob("*/src")),
                        *sorted((root / "infra").glob("*/src")),
                        *[Path(path) for path in sys.path if path.endswith("site-packages")],
                    ],
                )
            )
            bootstrap = (
                "import pathlib,runpy,sys;"
                "from experiments.post_training.task_curation import release_stages;"
                "release_stages.__path__=[str(pathlib.Path(sys.argv[1]).resolve().parent)];"
                "sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"
            )
            command = [
                sys.executable,
                "-S",
                "-c",
                bootstrap,
                str(worker),
                "--root",
                str(root),
                "--revision",
                scope.data_revision,
                "--release",
                release_id,
                "--output",
                str(output),
            ]
            if evidence:
                command.extend(["--evidence", evidence.model_dump_json()])
            subprocess.run(command, cwd=root, env=environment, check=True)
            document = json.loads(output.read_text())
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(root)], cwd=repo_root, check=True)
    document["frozen_scope"] = FrozenGateScope(
        execution=scope,
        plan=plan_ref,
        data_tree_sha=tree,
        producer_revision=producer,
        declarations_sha256=canonical_sha256(document["frozen_declarations"]),
    ).model_dump(mode="json")
    if plan.get("policy_recut") is not None:
        evidence_document = document["drift"]["current_evidence"]
        report = scoped_report(plan, document["frozen_declarations"], DriftEvidence.model_validate(evidence_document))
        document["drift"] = report.model_dump(mode="json")
        document["blocked"] = report.blocked
    validate_scope(document, scope, producer)
    return document
