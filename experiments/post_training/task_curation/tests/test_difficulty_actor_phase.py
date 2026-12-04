# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Actor-phase failure typing and the attempt batch's registry credential."""

import base64
import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")

from finestore.rl.difficulty import Solver
from harbor.host_capabilities import HostCapabilities

from experiments.post_training.task_curation import difficulty_trials
from experiments.post_training.task_curation.difficulty import run_action
from experiments.post_training.task_curation.difficulty.importer import receipt_row
from experiments.post_training.task_curation.difficulty.planner import AttemptBatch, SourceAttempts
from experiments.post_training.task_curation.difficulty.run_action import REGISTRY_AUTH_SECRET, attempt_command
from experiments.post_training.task_curation.difficulty.state import GapReason, Outcome
from experiments.post_training.task_curation.difficulty_preparation import grader_tier_backend
from experiments.post_training.task_curation.difficulty_prepared import (
    GRADER_PRIVILEGE_DROP_UID,
    PreparedTask,
    grader_requires_multi_uid,
)
from experiments.post_training.task_curation.difficulty_trials import (
    DEFECTIVE_ACTOR_IMAGES,
    actor_phase_gap_reason,
    missing_machine_image_artifact_uri,
    pinned_registry_reference,
    run_task,
)
from experiments.post_training.task_curation.tests.test_difficulty_runtime_protocols import candidate

FULL_INDEX_PIN = (
    "ghcr.io/marin-community/rl-data-openresearcher@sha256:"
    "ff448d3a683247068454eaa67ee7e25e75b5357ee74e80696b5df18d15e016fa"
)


def prepared_task(pin: str, tmp_path) -> PreparedTask:
    directory = tmp_path / "task"
    directory.mkdir()
    (directory / "task-spec.json").write_text(json.dumps({"environment_requirements": {"docker_image": pin}}))
    return PreparedTask(
        task_id="openresearcher-task",
        runtime_sha256="a" * 64,
        path=str(directory),
        workload="task_spec",
        backend="local",
        reason=None,
        judge_model=None,
    )


def trial_result(*, exception: bool, env_finished: bool, verifier_started: bool):
    return SimpleNamespace(
        exception_info=SimpleNamespace(exception_type="RuntimeError") if exception else None,
        verifier=SimpleNamespace(started_at="2026-11-22T00:00:00+00:00") if verifier_started else None,
        environment_setup=SimpleNamespace(
            started_at="2026-11-22T00:00:00+00:00",
            finished_at="2026-11-22T00:01:00+00:00" if env_finished else None,
        ),
    )


def test_broken_actor_pin_stays_the_source_image_defect(tmp_path):
    task = prepared_task(next(iter(DEFECTIVE_ACTOR_IMAGES)), tmp_path)
    result = trial_result(exception=True, env_finished=False, verifier_started=False)
    reason = actor_phase_gap_reason(task, result)
    assert reason is not None and reason.startswith("environment_artifact_missing:")


def test_unfinished_environment_start_types_the_image_ref(tmp_path):
    task = prepared_task(FULL_INDEX_PIN, tmp_path)
    result = trial_result(exception=True, env_finished=False, verifier_started=False)
    assert actor_phase_gap_reason(task, result) == f"environment_start_failure:{FULL_INDEX_PIN}"


def test_started_environment_never_types_a_start_failure(tmp_path):
    task = prepared_task(FULL_INDEX_PIN, tmp_path)
    crashed_after_start = trial_result(exception=True, env_finished=True, verifier_started=False)
    assert actor_phase_gap_reason(task, crashed_after_start) is None
    graded = trial_result(exception=True, env_finished=True, verifier_started=True)
    assert actor_phase_gap_reason(task, graded) is None
    clean = trial_result(exception=False, env_finished=True, verifier_started=False)
    assert actor_phase_gap_reason(task, clean) is None


def test_start_failure_receipt_types_the_image_reference(tmp_path):
    """A failed-pull attempt receipt lands as the typed start failure, never coverage."""
    receipt = tmp_path / "attempt.json"
    receipt.write_text(
        json.dumps(
            {
                "task_id": "openresearcher-task",
                "status": "infrastructure",
                "reward": None,
                "reason": f"environment_start_failure:{FULL_INDEX_PIN}",
            }
        )
        + "\n"
    )
    sample = {
        "source_id": "OpenResearcher:OpenResearcher-Dataset",
        "release": {"repo": "open-athena/openresearcher", "revision": "8d5a48bf4994f861c903cc90f34e1530c25ea052"},
        "converter_version": "2026.11.13.1",
        "converter_revision": "847c3c52650c45bc2cb8dacde9e4a4150c8ecd9a",
        "task_specs_sha256": "d" * 64,
        "tasks": [{"task_id": "openresearcher-task", "task_sha256": "b" * 64}],
    }
    row = receipt_row(
        {"uri": str(receipt), "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()},
        sample,
        Solver.HOSTED,
        "run",
        "2026-11-22T00:00:00+00:00",
    )
    assert row.outcome == Outcome.UNSCORED
    assert row.reason == GapReason.ENVIRONMENT_START_FAILURE
    assert row.artifact_uri == FULL_INDEX_PIN


def test_attempt_batch_carries_its_registry_credential():
    source = SourceAttempts(
        "OpenResearcher:OpenResearcher-Dataset",
        "population",
        (("openresearcher-task", "b" * 64, 1),),
        "s3://queue/sources.json",
        "c" * 64,
        (),
    )
    action = AttemptBatch(Solver.HOSTED, (source,), 1)
    with_auth = attempt_command(action, "manifest.json", "ledger", "output", "/tmp/local", registry_auth=True)
    assert with_auth[-2:] == ["--registry-auth-secret", REGISTRY_AUTH_SECRET]
    without_auth = attempt_command(action, "manifest.json", "ledger", "output", "/tmp/local", registry_auth=False)
    assert "--registry-auth-secret" not in without_auth


@pytest.mark.parametrize("regional", [False, True])
def test_native_action_entrypoint_bounds_only_regional_host_concurrency(monkeypatch, tmp_path, regional):
    """A TPU host cap changes scheduling, preserving the frozen runtime command."""
    source = SourceAttempts("source", "population", (("task", "b" * 64, 1),), "queue", "c" * 64, ())
    action = AttemptBatch(Solver.SMALL, (source,), 1)
    ledger = str(tmp_path / "ledger")
    manifest, serving_pool = "manifest.json", "regional-pool"
    monkeypatch.setattr(
        "sys.argv", ["run_action", "--manifest", manifest, "--ledger", ledger, "--serving-pool", serving_pool]
    )
    monkeypatch.setattr(run_action, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(run_action, "load_action", lambda _: action)
    monkeypatch.setattr(run_action, "campaign_record", lambda _: {"campaign_id": "frozen"} if regional else None)
    monkeypatch.setattr(run_action, "marin_prefix", lambda: str(tmp_path))
    monkeypatch.setattr(run_action, "get_secret", lambda _: "fixture")
    calls = []
    monkeypatch.setattr(run_action, "subprocess", SimpleNamespace(run=lambda command, **kwargs: calls.append(command)))
    run_action.main()
    assert len(calls) == 1
    actual = calls[0]
    assert actual[actual.index("--workers") + 1] == ("4" if regional else "16")
    baseline = attempt_command(
        action,
        manifest,
        ledger,
        actual[actual.index("--output-root") + 1],
        actual[actual.index("--local-root") + 1],
        registry_auth=True,
        serving_pool=serving_pool,
    )
    actual = list(actual)
    actual[actual.index("--workers") + 1] = baseline[baseline.index("--workers") + 1]
    assert actual == baseline


def test_registry_reference_pins_its_digest(monkeypatch):
    pinned_registry_reference.cache_clear()
    pinned = "ghcr.io/marin-community/rollout-images:task-curation-env-0427f1c8ec6612e4@sha256:" + "e" * 64
    assert pinned_registry_reference(pinned) == pinned

    calls = []

    def fake_run(command, check, capture_output, text, timeout):
        calls.append(command)
        return SimpleNamespace(stdout="sha256:" + "e" * 64 + "\n", returncode=0, stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    reference = "ghcr.io/marin-community/rollout-images:task-curation-env-0427f1c8ec6612e4"
    resolved = pinned_registry_reference(reference, authfile="/run/auth.json")
    assert resolved == reference + "@sha256:" + "e" * 64
    assert calls[0][0:2] == ["skopeo", "inspect"]
    assert calls[0][calls[0].index("--authfile") + 1] == "/run/auth.json"
    assert calls[0][-1] == f"docker://{reference}"
    # One registry lookup per (reference, authfile) pair.
    pinned_registry_reference(reference, authfile="/run/auth.json")
    assert len(calls) == 1


def test_registry_reference_reports_the_skopeo_failure(monkeypatch):
    pinned_registry_reference.cache_clear()

    def fake_run(command, check, capture_output, text, timeout):
        return SimpleNamespace(stdout="", returncode=1, stderr='time="..." level=fatal msg="boom"')

    monkeypatch.setattr("subprocess.run", fake_run)
    reference = "ghcr.io/marin-community/rollout-images:task-curation-env-0427f1c8ec6612e4"
    try:
        pinned_registry_reference(reference, authfile="/run/auth.json")
        raise AssertionError("expected the digest lookup to raise")
    except ValueError as error:
        assert "rc=1" in str(error) and "boom" in str(error)


def test_registry_lookup_recovers_from_transient_failure_and_caches_only_success(monkeypatch):
    pinned_registry_reference.cache_clear()
    responses = iter(
        [
            SimpleNamespace(
                stdout="", returncode=1, stderr="received unexpected HTTP status: 500 Internal Server Error"
            ),
            SimpleNamespace(stdout="sha256:" + "a" * 64, returncode=0, stderr=""),
        ]
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr("time.sleep", lambda _: None)
    reference = "ghcr.io/marin-community/rollout-images:transient-test"
    expected = reference + "@sha256:" + "a" * 64
    assert pinned_registry_reference(reference) == expected
    # A cached success must not invoke the exhausted registry fixture again.
    assert pinned_registry_reference(reference) == expected


@pytest.mark.parametrize("failure", ["http_500", "timeout"])
def test_registry_lookup_exhausts_transient_failures_without_caching_them(monkeypatch, failure):
    pinned_registry_reference.cache_clear()
    requests = []
    delays = []

    def run(command, **kwargs):
        requests.append(kwargs["timeout"])
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(
            stdout="", returncode=1, stderr="received unexpected HTTP status: 500 Internal Server Error"
        )

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("time.sleep", delays.append)
    reference = "ghcr.io/marin-community/rollout-images:unavailable-test"
    with pytest.raises(ValueError, match="Registry digest lookup"):
        pinned_registry_reference(reference)
    assert requests == [30, 30, 30]
    assert delays == [1, 2]
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="sha256:" + "b" * 64, returncode=0, stderr="")
    )
    assert pinned_registry_reference(reference) == reference + "@sha256:" + "b" * 64


@pytest.mark.parametrize("status", [401, 403, 404])
def test_registry_lookup_does_not_retry_permanent_errors(monkeypatch, status):
    pinned_registry_reference.cache_clear()
    responses = iter([SimpleNamespace(stdout="", returncode=1, stderr=f"received unexpected HTTP status: {status}")])
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr("time.sleep", lambda _: pytest.fail("Permanent registry errors must not retry"))
    with pytest.raises(ValueError, match=f"HTTP status: {status}"):
        pinned_registry_reference("ghcr.io/marin-community/rollout-images:permanent-test")


def test_registry_lookup_rejects_malformed_success_without_retry(monkeypatch):
    pinned_registry_reference.cache_clear()
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="sha256:not-a-digest", returncode=0, stderr="")
    )
    monkeypatch.setattr("time.sleep", lambda _: pytest.fail("Malformed successful output must fail closed"))
    with pytest.raises(ValueError, match="sha256:not-a-digest"):
        pinned_registry_reference("ghcr.io/marin-community/rollout-images:malformed-test")


def _spec_with_verifier_resources(*contents: str) -> dict:
    return {
        "resources": {
            "verifier": [
                {
                    "path": f"file-{index}.py",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(content.encode()).decode(),
                    },
                }
                for index, content in enumerate(contents)
            ]
        }
    }


def test_grader_requires_multi_uid_detects_the_privilege_drop():
    dropping = _spec_with_verifier_resources(
        "import json\n", f"sandbox = LocalLeanSandbox({GRADER_PRIVILEGE_DROP_UID})\n"
    )
    assert grader_requires_multi_uid(dropping) is True
    plain = _spec_with_verifier_resources("import json\nrun_tests()\n")
    assert grader_requires_multi_uid(plain) is False
    assert grader_requires_multi_uid({"resources": {}}) is False


def test_grader_tier_backend_routes_every_grader_to_daytona():
    """The 2026-12-04 ruling: every difficulty grader machine runs on Daytona.

    The source-level backend verdict never selects the grading tier, and the
    multi-uid signal is only diagnostic (Daytona's full uid map serves every
    grader, privilege-dropping or not).
    """
    assert grader_tier_backend("local", native=False, requires_multi_uid=True) == "daytona"
    assert grader_tier_backend("local", native=False, requires_multi_uid=False) == "daytona"
    assert grader_tier_backend("daytona", native=False, requires_multi_uid=True) == "daytona"
    assert grader_tier_backend("local", native=True, requires_multi_uid=True) == "daytona"


def test_missing_machine_image_hold_types_the_artifact_gap(monkeypatch, tmp_path):
    """A manifest-unknown grader machine tag holds the task, never crash-loops the batch."""
    tag = "ghcr.io/marin-community/rollout-images:task-curation-env-4cdb3e1082f1d475"
    directory = tmp_path / "task"
    directory.mkdir()
    (directory / "task-spec.json").write_text(
        json.dumps({"grader": {"environment": {"packages_lock": "memory://declared/requirements.lock"}}})
    )
    task = PreparedTask(
        task_id="lean-task",
        runtime_sha256="a" * 64,
        path=str(directory),
        workload="task_spec",
        backend="local",
        reason=None,
        judge_model=None,
    )
    config = candidate().model_copy(update={"environment_options": {}})

    monkeypatch.setattr(difficulty_trials, "task_spec_grader_machine_image", lambda prepared: tag)
    monkeypatch.setattr(difficulty_trials, "declared_grader_machine_image", lambda lock_url: tag)
    pinned_registry_reference.cache_clear()

    def fake_run(command, check, capture_output, text, timeout):
        return SimpleNamespace(
            stdout="",
            returncode=1,
            stderr='time="..." level=fatal msg="reading manifest: manifest unknown"',
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    outcome = run_task(
        task,
        config,
        "http://model.invalid/v1",
        tmp_path / "local",
        str(tmp_path / "run/trials"),
        None,
        0,
        host_capabilities=HostCapabilities(),
    )
    (attempt,) = outcome.attempts
    assert attempt.status == "pending"
    assert attempt.reward is None
    uri = "s3://marin-us-east-02a/marin/images/env-4cdb3e1082f1d475/2026.10.08/requirements.lock"
    assert attempt.reason == f"environment_artifact_missing:{uri}"
    assert outcome.pending_reason == attempt.reason
    evidence = tmp_path / "run/trials" / hashlib.sha256(b"lean-task").hexdigest() / "00" / "construction-error.json"
    written = json.loads(evidence.read_text())
    assert written["reason"] == attempt.reason
    assert written["exception_type"] == "ValueError"


def test_missing_machine_image_maps_to_regional_artifact_uri():
    """A manifest-unknown failure for a composed task-curation environment tag maps to the
    environment's regional requirements.lock artifact, which the planner holds and rebuilds."""
    tag = "ghcr.io/marin-community/rollout-images:task-curation-env-4cdb3e1082f1d475"
    error = (
        "ValueError: Registry digest lookup failed for "
        "ghcr.io/marin-community/rollout-images:task-curation-env-4cdb3e1082f1d475 (rc=2): "
        'level=fatal msg="Error parsing image name "docker://ghcr.io/marin-community/rollout-images:'
        'task-curation-env-4cdb3e1082f1d475": reading manifest: manifest unknown"'
    )
    uri = missing_machine_image_artifact_uri(tag, error)
    assert uri == ("s3://marin-us-east-02a/marin/images/env-4cdb3e1082f1d475/2026.10.08/requirements.lock")
    assert missing_machine_image_artifact_uri(tag, error) == uri


def test_missing_machine_image_ignores_other_failures():
    """Transport errors and other images must stay loud, not become artifact gaps."""
    tag = "ghcr.io/marin-community/rollout-images:task-curation-env-4cdb3e1082f1d475"
    assert missing_machine_image_artifact_uri(tag, "Connection reset by peer") is None
    assert missing_machine_image_artifact_uri("ghcr.io/marin-community/other:latest", "manifest unknown") is None
