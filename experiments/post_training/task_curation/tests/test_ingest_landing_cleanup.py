# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A raced or failed qualification landing cleans up its own worktree and branch."""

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


def report() -> dict:
    """The minimal completed-worker report reference the landing seals against."""
    return {"uri": REPORT, "sha256": "0" * 64}


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


@pytest.fixture()
def checkout(tmp_path: Path) -> Path:
    """A local repository whose origin carries an atlas-env-audit branch."""
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    (repo / "seed.txt").write_text("seed\n")
    git(repo, "add", "seed.txt")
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


def test_a_raced_landing_cleans_its_own_worktree_and_branch(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """A tip advance mid-landing exhausts the race loop; the discarded attempt must not
    leave the worktree and branch behind tripping the manual-inspection guard on the
    next attempt (the multiturnchat landing raced the tip three times on 2026-11-29).
    """

    def raced_attempt(execution, report, target, landing_log):
        # Stage a pointer commit the way the real stager does, then lose the race: the
        # tip advanced mid-landing and the bounded loop discards the attempt.
        (target / "pointer.json").write_text("{}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        raise RuntimeError("LandingRaceExceeded: the registry pointers kept moving")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", raced_attempt)
    landing = tmp_path / "landing"

    with pytest.raises(RuntimeError, match="LandingRaceExceeded"):
        qualification_run.land_qualification(
            execution(checkout, tmp_path),
            None,  # already_landed returns before reading the report on a fresh source
            checkout,
            landing,
        )

    assert not landing.exists()
    branch = "benfeuer/atlas-ingest-landing-" + execution(checkout, tmp_path).policy.digest()[:16]
    assert subprocess.run(["git", "rev-parse", "--verify", branch], cwd=checkout, check=False).returncode != 0


def test_the_guard_no_longer_trips_after_a_raced_attempt(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """After the cleanup, a retry (the next driver's land_qualification call) reaches the
    worktree creation instead of the manual-inspection guard."""
    attempts = []
    report_ref = ArtifactRef(uri=REPORT, sha256="0" * 64)

    def staged_attempt(execution, report, target, landing_log):
        attempts.append(target)
        (target / "pointer.json").write_text("{}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        if len(attempts) == 1:
            # The first driver loses the race and exits; the pointer commit it staged is
            # discarded with its worktree by the cleanup.
            raise RuntimeError("LandingRaceExceeded: the registry pointers kept moving")
        return git(target, "rev-parse", "HEAD")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", staged_attempt)
    landing = tmp_path / "landing"

    with pytest.raises(RuntimeError, match="LandingRaceExceeded"):
        qualification_run.land_qualification(execution(checkout, tmp_path), report_ref, checkout, landing)

    revision = qualification_run.land_qualification(execution(checkout, tmp_path), report_ref, checkout, landing)

    assert revision
    assert len(attempts) == 2
    assert not attempts[0].exists()
    # The successful attempt's worktree is removed by the flow itself.
    assert not attempts[1].exists()


def test_the_landing_worktree_uses_tip_code_and_seals_both_identities(
    checkout: Path, tmp_path: Path, monkeypatch
) -> None:
    """The landing stages on the CURRENT tip's code while the staged content
    stays the sealed receipts' data: the worktree branch carries files that
    exist only at the checkout's tip (not at the execution's sealed
    revision), and the landing receipt records both identities —
    sealed_execution_revision (the code that produced the receipts) and
    landing_code_revision (the tip). The content source is pinned to the
    sealed report: the stager reads the caller's report reference, so the
    staged admission digest cannot drift from the sealed receipts."""
    report_ref = ArtifactRef(uri=REPORT, sha256="0" * 64)
    execution_record = execution(checkout, tmp_path)
    # Diverge the two identities: the checkout advances past the sealed revision.
    (checkout / "tip-only-file.txt").write_text("tip code\n")
    git(checkout, "add", "tip-only-file.txt")
    git(checkout, "commit", "-m", "tip-only workflow improvement")
    landing_code = git(checkout, "rev-parse", "HEAD")
    assert landing_code != execution_record.source_revision

    seen_worktrees = []
    report_refs = []

    def staged_attempt(execution, report, target, landing_log):
        seen_worktrees.append(target)
        report_refs.append(report)
        # The worktree's code is the tip's: the tip-only file is present.
        assert (target / "tip-only-file.txt").read_text() == "tip code\n"
        (target / "pointer.json").write_text("{}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        return git(target, "rev-parse", "HEAD")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", staged_attempt)
    landing_log = tmp_path / "landing-log.jsonl"

    revision = qualification_run.land_qualification(execution_record, report_ref, checkout, landing_log)

    assert revision
    assert len(seen_worktrees) == 1
    assert report_refs[0] == report_ref  # the content source is the sealed report itself
    saved = json.loads((tmp_path / "artifacts" / "landing.json").read_text())
    assert saved["revision"] == revision
    assert saved["sealed_execution_revision"] == execution_record.source_revision
    assert saved["landing_code_revision"] == landing_code


def test_a_landing_rebase_that_drops_the_retirement_is_re_derived(checkout: Path, tmp_path: Path, monkeypatch) -> None:
    """Other lanes move the claims document concurrently; the landing's internal
    rebase can drop the staged retirement or restore the row (the websearch
    landing lost its retirement this way). The landing re-derives the
    retirement against the LANDED tree: the checkout's document loses the
    admitted source's row and the corrective commit lands through atlas-push."""
    execution_record = execution(checkout, tmp_path)
    source_id = execution_record.policy.source_id
    claims_path = checkout / "experiments/post_training/task_curation/datasets/exclusion_claims.json"
    claims_path.parent.mkdir(parents=True, exist_ok=True)
    claim_row = {
        "reason": "no-supported-backend",
        "evidence": {"kind": "note", "message": "ruled", "uri": None, "sha256": None},
    }
    claims_path.write_text(json.dumps({"version": 1, "claims": {source_id: [claim_row]}}))
    git(checkout, "add", "experiments/post_training/task_curation/datasets/exclusion_claims.json")
    git(checkout, "commit", "-m", "claims state")

    # The LANDED tree: a concurrent lane restored the row after the staged
    # retirement — its revision carries the source's claim again.
    landed_tree = tmp_path / "landed"
    landed_tree.mkdir()
    git(landed_tree, "init", "-b", "main")
    (landed_tree / "claims.json").write_text(claims_path.read_text())
    (landed_tree / "claims.json").write_text(json.dumps({"version": 1, "claims": {source_id: [claim_row]}}))
    git(landed_tree, "add", "claims.json")
    git(landed_tree, "commit", "-m", "the concurrent lane restores the row")
    landed_revision = git(landed_tree, "rev-parse", "HEAD")

    # The checkout's document: the staged retirement applied (the row is gone).
    checkout_claims = json.loads(claims_path.read_text())
    del checkout_claims["claims"][source_id]
    claims_path.write_text(json.dumps(checkout_claims, indent=2))

    pushes = []
    real_run = landing.subprocess.run

    def dispatch_run(command, **kwargs):
        if any("atlas-push" in str(part) for part in command):
            pushes.append(command)
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        return real_run(command, **kwargs)

    monkeypatch.setattr(landing.subprocess, "run", dispatch_run)

    # The git show reads the LANDED tree's document via a subprocess with cwd=checkout:
    # the landed tree is a separate repo, so the helper's check_output must resolve it —
    # the production helper runs against the landing checkout's own repo; this test
    # writes the landed document into the checkout as the landed tree's content.
    checkout_claims["claims"][source_id] = [claim_row]
    claims_path.write_text(json.dumps(checkout_claims, indent=2))
    git(checkout, "add", "experiments/post_training/task_curation/datasets/exclusion_claims.json")
    git(checkout, "commit", "-m", "the landed tree carries the restored row")
    landed_revision = git(checkout, "rev-parse", "HEAD")

    landing.rederive_claim_retirement(execution_record, landed_revision, checkout)

    document = json.loads(claims_path.read_text())
    assert source_id not in document["claims"], "the retirement must be re-derived after the rebase"
    assert len(pushes) == 1, "the corrective re-derivation landing ran through atlas-push"


def test_a_discarded_staging_attempt_leaves_no_untracked_registration(
    checkout: Path, tmp_path: Path, monkeypatch
) -> None:
    """A staging race discards the attempt by resetting the landing worktree, but the
    discarded staging wrote UNTRACKED artifacts (the registration document above all):
    ``git reset --hard`` keeps them, and the resurvey's catalog snapshot then projects
    the QUALIFIED declaration through ``all_sources``, failing its own staleness gate
    (``fingerprint task input is stale`` — the calendar-v3 landing died this way).
    The discard must clean the worktree's untracked files."""
    worktree = tmp_path / "landing-worktree"
    git(checkout, "worktree", "add", str(worktree), "-b", "landing-branch")
    # The staging attempt writes the registration the way stage_qualification does:
    # an untracked file inside the registration directory.
    registration = worktree / "experiments/post_training/task_curation/datasets/ingest_admissions/deadbeef.json"
    registration.parent.mkdir(parents=True)
    registration.write_text("{}\n")

    landing._discard_landing_commit(worktree, execution(checkout, tmp_path))

    assert not registration.exists(), "the discarded attempt's registration must not survive the reset"
