# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A coordinator landing freeze holds the push typed and resumably.

The freeze sentinel (``~/.local/share/atlas-push/FREEZE``) refuses a push before
its lock with exit 75; the landing step treats that as a HOLD, not a failure:
the sealed landing commit is kept in its worktree, the hold is recorded for the
resume, and the driver exits cleanly. A later run discards the deterministic
held attempt and rebuilds it against the current tip (ruling 2026-11-30).
"""

import json
import subprocess
from pathlib import Path

import pytest

import experiments.post_training.task_curation.ingest_stages.landing as landing
from experiments.post_training.task_curation.atlas_db_store import SourceRegistryRow, configured_atlas_store
from experiments.post_training.task_curation.ingest_stages import qualification_run
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

CONFIG = Path(__file__).with_name("..").resolve() / "ingest_stages/configs/tasktrove-math-stack-qa-repair.json"
REPORT = "memory://completed-worker-report"


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


@pytest.fixture()
def checkout(tmp_path: Path) -> Path:
    """A local repository whose origin carries an atlas-env-audit branch."""
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    (repo / "seed.txt").write_text("seed\n")
    stub = repo / "infra" / "pre-commit.py"
    stub.parent.mkdir(parents=True)
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", str(origin))
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "origin", "main:atlas-env-audit")
    config = IngestConfig.model_validate_json(CONFIG.read_text())
    with configured_atlas_store() as store:
        store.upsert_source(
            SourceRegistryRow.from_declaration(
                {
                    "id": config.source_id,
                    "dataset_id": config.upstream.repository,
                    "dataset_revision": config.upstream.revision,
                    "status": "Excluded",
                    "exclusion_claims": [
                        {
                            "reason": "grader-defect",
                            "evidence": {
                                "kind": "missing-artifact",
                                "message": "Pinned grader needs repair.",
                                "expected": "grader-defect-remeasurement-receipt",
                            },
                        }
                    ],
                }
            )
        )
    return repo


def execution(checkout: Path, tmp_path: Path) -> IngestExecution:
    return IngestExecution(
        policy=IngestConfig.model_validate(json.loads(CONFIG.read_text())),
        source_revision=git(checkout, "rev-parse", "HEAD"),
        artifact_version="test",
        artifact_root=str(tmp_path / "artifacts"),
        worker_argv=("uv", "run", "--no-sync", "python", "-m", "worker"),
        initial_artifacts={},
    )


def frozen_push(calls: dict) -> "subprocess.run":
    """atlas-push refuses with the coordinator's freeze (exit 75) on every call."""
    real_run = subprocess.run

    def fake(command, **kwargs):
        if command and Path(str(command[0])).name == "atlas-push":
            calls["pushes"] += 1
            return subprocess.CompletedProcess(
                command,
                landing.PUSH_FREEZE_EXIT,
                stdout="",
                stderr=(
                    "HELD: the landing freeze sentinel exists\n"
                    "reason: Coordinator freeze test: release cut in flight\n"
                    "retry after the coordinator removes the sentinel\n"
                ),
            )
        return real_run(command, **kwargs)

    return fake


def test_a_frozen_push_holds_the_landing_typed_and_keeps_the_commit(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """Exit 75 is a HOLD, not a failure: ``commit_qualification`` raises the typed
    ``LandingHeld`` after exactly one push attempt (a freeze never retries), the
    landing commit stays in the worktree, and the reason is the sentinel's line."""
    work = tmp_path / "held-worktree"
    git(checkout, "worktree", "add", str(work), "-b", "held-landing")
    calls = {"pushes": 0}
    monkeypatch.setattr(landing.subprocess, "run", frozen_push(calls))

    def staging(execution, report, checkout, *, expected=None, overrides=None):
        proposal = checkout / "proposal.json"
        proposal.write_text("{}\n")
        registry = checkout / "registry.json"
        registry.write_text("{}\n")
        return proposal, registry, [proposal, registry]

    monkeypatch.setattr(landing, "stage_qualification", staging)
    execution_record = execution(checkout, tmp_path)

    with pytest.raises(landing.LandingHeld, match="release cut in flight"):
        landing.commit_qualification(
            execution_record,
            ArtifactRef(uri=REPORT, sha256="0" * 64),
            work,
            tmp_path / "landings.jsonl",
        )
    assert calls["pushes"] == 1, "a freeze hold must not retry the push"


def test_land_qualification_records_the_hold_and_keeps_the_worktree(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """The freeze hold keeps the landing worktree and branch for the resume (the
    interrupted-landing guard tripped on them otherwise) and records the typed
    hold receipt under the execution's artifact root."""
    execution_record = execution(checkout, tmp_path)
    report_ref = ArtifactRef(uri=REPORT, sha256="0" * 64)

    def held_attempt(execution, report, target, landing_log):
        (target / "pointer.json").write_text("{}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        raise landing.LandingHeld("release cut in flight")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", held_attempt)

    with pytest.raises(landing.LandingHeld, match="release cut in flight"):
        qualification_run.land_qualification(execution_record, report_ref, checkout, tmp_path / "landings.jsonl")

    # The worktree and branch SURVIVE the hold for the resume's inspection.
    target = checkout.parent / f"atlas-ingest-landing-{execution_record.policy.digest()[:16]}"
    branch = f"benfeuer/atlas-ingest-landing-{execution_record.policy.digest()[:16]}"
    assert target.exists(), "the held attempt's worktree must survive the hold"
    assert subprocess.run(["git", "rev-parse", "--verify", branch], cwd=checkout, check=False).returncode == 0

    hold = qualification_run.read_landing_hold(execution_record)
    assert hold is not None and hold["kind"] == "landing-held-frozen"
    assert hold["reason"] == "release cut in flight"
    assert hold["landing_branch"] == branch
    assert hold["landing_commit"] == git(target, "rev-parse", "HEAD")
    # Nothing sealed: the landing receipt is absent.
    assert not (tmp_path / "artifacts" / "landing.json").exists()


def test_a_held_landing_resumes_by_rebuilding_at_the_current_tip(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """After the freeze lifts, the resume discards the held attempt (verifying it
    matches the hold receipt), rebuilds against the current tip, lands, and clears
    the hold receipt."""
    execution_record = execution(checkout, tmp_path)
    report_ref = ArtifactRef(uri=REPORT, sha256="0" * 64)
    attempts = []

    def attempt(execution, report, target, landing_log):
        attempts.append(target)
        (target / "pointer.json").write_text(f"attempt {len(attempts)}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        if len(attempts) == 1:
            raise landing.LandingHeld("release cut in flight")
        return git(target, "rev-parse", "HEAD")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", attempt)

    with pytest.raises(landing.LandingHeld):
        qualification_run.land_qualification(execution_record, report_ref, checkout, tmp_path / "landings.jsonl")

    revision = qualification_run.land_qualification(execution_record, report_ref, checkout, tmp_path / "landings.jsonl")

    assert revision
    assert len(attempts) == 2
    assert not attempts[0].exists(), "the held worktree is discarded by the resume"
    assert qualification_run.read_landing_hold(execution_record) is None, "the hold receipt clears on resume"
    sealed = json.loads((tmp_path / "artifacts" / "landing.json").read_text())
    assert sealed["revision"] == revision


def test_a_held_receipt_naming_a_different_branch_needs_inspection(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """The resume only discards what the hold receipt names: a receipt naming
    another branch is a manual-inspection error, never a blind discard."""
    execution_record = execution(checkout, tmp_path)

    # Record a hold naming a mismatched branch (simulating a stale receipt from
    # another execution's attempt).
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts" / "landing-held-frozen.json").write_text(
        json.dumps(
            {
                "kind": "landing-held-frozen",
                "reason": "release cut in flight",
                "source_id": execution_record.policy.source_id,
                "landing_branch": "benfeuer/atlas-ingest-landing-deadbeefdeadbeef",
                "landing_commit": "f" * 40,
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="needs inspection"):
        qualification_run.land_qualification(execution_record, None, checkout, tmp_path / "landings.jsonl")
