# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing race resurveys at the refreshed head from the sealed fingerprint, fail-closed."""

import itertools
import json
import subprocess
from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages import landing
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.registry_update import pointers_at_revision
from experiments.post_training.task_curation.ingest_stages.resurvey import ResurveyRequest
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.manifest import read_ref as read_sealed

FROZEN_REVISION = "a" * 40
REFRESHED_REVISION = "d" * 40
SURVEY_URI = "s3://fixture/survey.json"


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def pointer_document(revision: str) -> dict:
    return {
        "repo": "open-athena/fixture-registry",
        "revision": revision,
        "path": "registry-objects/fixture.json",
        "sha256": "e" * 64,
    }


@pytest.fixture(autouse=True)
def no_environment_build(monkeypatch):
    """The resurvey bundle's environment build is real subprocess work.

    ``prepare_landing_environment`` runs a real ``uv sync`` inside the bundled
    worktree (``777d83b161``): the fixture repositories below carry only the
    registry pointer files, so a real sync has no project to resolve. The build
    is covered by ``test_ingest_landing_env.py``; these tests patch it out and
    keep asserting the bundle itself (the detached, seal-time worktree).
    """

    def build(target: Path) -> None:
        target.joinpath(".venv").mkdir(exist_ok=True)

    monkeypatch.setattr(landing, "prepare_landing_environment", build)


@pytest.fixture
def landing_state(tmp_path):
    """The landing worktree at the frozen base and origin moved to the refreshed tip."""
    policy = IngestConfig(
        source_id="TaskTrove:fixture-landing-v1",
        upstream={"repository": "open-athena/fixture-landing-v1", "revision": "b" * 40, "path": "tasks.parquet"},
        intended_use=["train"],
        converter_module="experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair",
        cluster="cw-us-east-02a",
        mode=IngestMode.REPAIR,
    )
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    checkout = tmp_path / "landing"

    def commit(revision: str, message: str) -> str:
        args = ["git", "-C", str(checkout)]
        for name in ("source_fingerprint_index.json", "source_population_locators.json"):
            path = checkout / "experiments/post_training/task_curation" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(pointer_document(revision), indent=2) + "\n")
        # The landing's post-push retirement re-derivation reads the landed tree's
        # claims document (the websearch landing's corrective commit): the fixture
        # repository must carry one or every successful landing fails its git show.
        claims = checkout / "experiments/post_training/task_curation/datasets/exclusion_claims.json"
        claims.parent.mkdir(parents=True, exist_ok=True)
        if not claims.exists():
            claims.write_text(json.dumps({"claims": {}}, indent=2) + "\n")
        subprocess.run([*args, "add", "-A"], check=True)
        subprocess.run([*args, "commit", "-qm", message], check=True)
        return git(checkout, "rev-parse", "HEAD")

    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "user.email", "fixture@example.test"], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "user.name", "fixture"], check=True)
    base = commit(FROZEN_REVISION, "frozen base")
    stub = checkout / "infra/pre-commit.py"
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    subprocess.run(["git", "-C", str(checkout), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(checkout), "commit", "-q", "--amend", "-m", "frozen base"], check=True)
    base = git(checkout, "rev-parse", "HEAD")
    execution = IngestExecution(
        policy=policy,
        source_revision=base,
        artifact_version="2026.11.28",
        artifact_root=str(tmp_path / "root"),
        worker_argv=("python", "-m", "worker"),
        initial_artifacts={},
    )
    subprocess.run(["git", "-C", str(checkout), "remote", "add", "origin", str(origin)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "push", "-q", str(origin), f"{base}:refs/heads/atlas-env-audit"], check=True
    )
    # The competing qualification commits the refreshed pointers, lands on origin,
    # and the worktree stands back at the frozen base: the race the landing hits.
    tip = commit(REFRESHED_REVISION, "competing qualification")
    subprocess.run(
        ["git", "-C", str(checkout), "push", "-q", "--force", str(origin), f"{tip}:refs/heads/atlas-env-audit"],
        check=True,
    )
    subprocess.run(["git", "-C", str(checkout), "reset", "-q", "--hard", base], check=True)
    subprocess.run(["git", "-C", str(checkout), "fetch", "origin", "atlas-env-audit"], check=True)
    return execution, checkout


@pytest.fixture
def outputs(tmp_path):
    """The sealed complete-report outputs the landing reads."""
    declaration = seal_manifest(
        {
            "id": "TaskTrove:fixture-landing-v1",
            "dataset_id": "open-athena/fixture-landing-v1",
            "dataset_revision": "b" * 40,
            "pipeline": None,
        },
        str(tmp_path / "declaration.json"),
    )
    fingerprint_reference = seal_manifest(
        {"uri": SURVEY_URI, "sha256": "1" * 64, "input_sha256": "2" * 64},
        str(tmp_path / "fingerprint-reference.json"),
    )
    locators = seal_manifest({"files": {}, "prepared": {}}, str(tmp_path / "locators.json"))
    return {
        "declaration": declaration,
        "fingerprint-reference": fingerprint_reference,
        "locators": locators,
    }


@pytest.fixture
def report(tmp_path, outputs) -> ArtifactRef:
    document = {"outputs": {name: ref.model_dump(mode="json") for name, ref in outputs.items()}}
    return ArtifactRef.model_validate(seal_manifest(document, str(tmp_path / "report.json")))


def passing_resurvey(tmp_path, execution, outputs, captured: dict):
    """The fake regional resurvey: binds the refreshed pointers to the sealed fingerprint."""
    attempts = itertools.count(1)

    def run(execution, request_path: Path, checkout: Path, report: ArtifactRef) -> None:
        request = ResurveyRequest.model_validate_json(request_path.read_bytes())
        captured["request"] = request
        captured["request_path"] = request_path
        assert request.pointers == pointers_at_revision(checkout, "origin/atlas-env-audit")
        assert request.pointers.fingerprints.revision == REFRESHED_REVISION
        assert request.fingerprint_reference == outputs["fingerprint-reference"]
        assert request.output_root
        attempt = next(attempts)
        survey = seal_manifest({"sealed": True, "attempt": attempt}, request.output_root + f"/survey-{attempt}.json")
        locators = seal_manifest({"files": {}, "prepared": {}}, request.output_root + f"/locators-{attempt}.json")
        document = {"outputs": {"survey": survey.model_dump(mode="json"), "locators": locators.model_dump(mode="json")}}
        report_path = Path(report.uri)
        assert report_path.parent.as_posix() == Path(request.output_root).as_posix()
        seal_manifest(document, str(report_path))

    return run


def atlas_push_race(racing: int, calls: dict):
    """atlas-push aborts with the rebase conflict for the first ``racing`` calls."""

    real_run = subprocess.run

    def fake(command, **kwargs):
        if command and Path(str(command[0])).name == "atlas-push":
            calls["pushes"] += 1
            racing_now = calls["pushes"] <= racing
            code = landing.REBASE_CONFLICT_EXIT if racing_now else 0
            stdout = "ABORTED: rebase onto origin/atlas-env-audit conflicts\n" if racing_now else ""
            return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")
        return real_run(command, **kwargs)

    return fake


def committing_stage(tmp_path, captured: list):
    """A stage_qualification fake that records the expected pointers and overrides."""

    def fake(execution, report, checkout, *, expected=None, overrides=None):
        captured.append({"expected": expected, "overrides": overrides})
        proposal = checkout / f"proposal-{len(captured)}.json"
        proposal.write_text("{}\n")
        registry_proposal = checkout / f"registry-{len(captured)}.json"
        registry_proposal.write_text("{}\n")
        return proposal, registry_proposal, [proposal, registry_proposal]

    return fake


def test_race_resurveys_at_the_refreshed_head_and_lands(tmp_path, landing_state, outputs, report, monkeypatch):
    execution, checkout = landing_state
    calls = {"pushes": 0}
    captured_stage: list = []
    captured_resurvey: dict = {}
    monkeypatch.setattr(landing, "catalog_snapshot", lambda checkout: {"catalog": {}})
    monkeypatch.setattr(landing, "stage_qualification", committing_stage(tmp_path, captured_stage))
    monkeypatch.setattr(landing, "run_resurvey", passing_resurvey(tmp_path, execution, outputs, captured_resurvey))
    monkeypatch.setattr(landing.subprocess, "run", atlas_push_race(1, calls))

    revision = landing.commit_qualification(execution, report, checkout, tmp_path / "landings.jsonl")
    assert calls["pushes"] == 2
    assert revision == git(checkout, "rev-parse", "HEAD")
    refreshed = pointers_at_revision(checkout, "origin/atlas-env-audit")
    assert captured_stage[0]["expected"] is None
    assert captured_stage[1]["expected"] == refreshed
    overrides = captured_stage[1]["overrides"]
    rebuilt = read_sealed(overrides["fingerprint-reference"])
    assert rebuilt["uri"].endswith("survey-1.json")
    assert rebuilt["sha256"] == file_sha256(StoragePath(rebuilt["uri"]))
    assert overrides["locators"].uri.endswith("locators-1.json")
    assert captured_resurvey["request"].fingerprint_reference == outputs["fingerprint-reference"]
    # The discarded first commit is gone; the worktree stands on the refreshed tip
    # with the rebuilt qualification commit above it.
    subjects = git(checkout, "log", "--format=%s", "-2").splitlines()
    assert subjects == ["Register a measured Atlas source qualification", "competing qualification"]


def test_race_with_a_new_unacknowledged_overlap_refuses_the_landing(
    tmp_path, landing_state, outputs, report, monkeypatch
):
    execution, checkout = landing_state
    calls = {"pushes": 0}

    def refusing_resurvey(execution, request_path: Path, checkout: Path, report: ArtifactRef) -> None:
        raise ValueError("resolve or acknowledge measured source-overlap flags before admission")

    monkeypatch.setattr(landing, "catalog_snapshot", lambda checkout: {"catalog": {}})
    monkeypatch.setattr(landing, "run_resurvey", refusing_resurvey)
    monkeypatch.setattr(landing, "stage_qualification", committing_stage(tmp_path, []))
    monkeypatch.setattr(landing.subprocess, "run", atlas_push_race(99, calls))
    with pytest.raises(ValueError, match="resolve or acknowledge"):
        landing.commit_qualification(execution, report, checkout, tmp_path / "landings.jsonl")
    # Fail closed: one push attempt, no retry past the fresh overlap refusal.
    assert calls["pushes"] == 1


def test_a_head_that_keeps_moving_fails_typed(tmp_path, landing_state, outputs, report, monkeypatch):
    execution, checkout = landing_state
    calls = {"pushes": 0}
    captured: dict = {}
    monkeypatch.setattr(landing, "catalog_snapshot", lambda checkout: {"catalog": {}})
    monkeypatch.setattr(landing, "run_resurvey", passing_resurvey(tmp_path, execution, outputs, captured))
    monkeypatch.setattr(landing, "stage_qualification", committing_stage(tmp_path, []))
    monkeypatch.setattr(landing.subprocess, "run", atlas_push_race(landing.RACE_ATTEMPTS + 1, calls))
    with pytest.raises(landing.LandingRaceExceeded, match="moved through"):
        landing.commit_qualification(execution, report, checkout, tmp_path / "landings.jsonl")


def test_a_license_index_race_inside_the_gates_resurveys(tmp_path, landing_state, outputs, report, monkeypatch):
    """The proposal's expected-files check fails inside the --test command (exit 5)."""
    execution, checkout = landing_state
    calls = {"pushes": 0}
    captured_stage: list = []
    captured_resurvey: dict = {}
    real_run = subprocess.run

    def fake(command, **kwargs):
        if command and Path(str(command[0])).name == "atlas-push":
            calls["pushes"] += 1
            if calls["pushes"] == 1:
                return subprocess.CompletedProcess(
                    command,
                    5,
                    stdout="ABORTED: tests failed on the landing head\n",
                    stderr=("ValueError: Atlas qualification pointers moved; " "rebase and rebuild this proposal\n"),
                )
            return subprocess.CompletedProcess(command, 0)
        return real_run(command, **kwargs)

    monkeypatch.setattr(landing, "stage_qualification", committing_stage(tmp_path, captured_stage))
    monkeypatch.setattr(landing, "run_resurvey", passing_resurvey(tmp_path, execution, outputs, captured_resurvey))
    monkeypatch.setattr(landing.subprocess, "run", fake)

    landing.commit_qualification(execution, report, checkout, tmp_path / "landings.jsonl")
    assert calls["pushes"] == 2
    # The rebuild recomputes expected_files at the fresh head: the second stage call
    # carries the resurveyed overrides and the refreshed pointers.
    rebuilt = read_sealed(captured_stage[1]["overrides"]["fingerprint-reference"])
    assert rebuilt["uri"].endswith("survey-1.json")
    assert captured_stage[1]["expected"] == pointers_at_revision(checkout, "origin/atlas-env-audit")


def test_the_resurvey_bundles_the_tree_that_sealed_its_request(tmp_path, landing_state, outputs, report, monkeypatch):
    """The bundle pins the seal-time head; a moving worktree cannot desync the schema."""
    execution, checkout = landing_state
    captured_stage: list = []
    captured_resurvey: dict = {}
    worktree_adds: list = []
    heads: list = []
    real_run = subprocess.run

    def spy(command, **kwargs):
        if command[:3] == ["git", "worktree", "add"]:
            worktree_adds.append(command)
            heads.append(git(checkout, "rev-parse", "HEAD"))
        return real_run(command, **kwargs)

    monkeypatch.setattr(landing, "stage_qualification", committing_stage(tmp_path, captured_stage))
    monkeypatch.setattr(landing, "run_resurvey", passing_resurvey(tmp_path, execution, outputs, captured_resurvey))
    calls = {"pushes": 0}
    real_run = subprocess.run

    def fake_push(command, **kwargs):
        if command and Path(str(command[0])).name == "atlas-push":
            calls["pushes"] += 1
            if calls["pushes"] == 1:
                return subprocess.CompletedProcess(
                    command,
                    landing.REBASE_CONFLICT_EXIT,
                    stdout="ABORTED: rebase onto origin/atlas-env-audit conflicts\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(command, 0)
        return spy(command, **kwargs)

    monkeypatch.setattr(landing.subprocess, "run", fake_push)

    landing.commit_qualification(execution, report, checkout, tmp_path / "landings.jsonl")
    assert worktree_adds, "the resurvey must bundle a pinned detached worktree"
    command = worktree_adds[0]
    # The bundle pins the worktree's head AT SEAL TIME (after the race rebase), not
    # the pre-race base and not whatever the worktree becomes later.
    assert command[-1] == heads[0]
    bundle = Path(command[-2])
    assert bundle != checkout
    # The request ran against the pinned bundle, and its request file lived there.
    assert Path(captured_resurvey["request_path"]).parent == bundle
