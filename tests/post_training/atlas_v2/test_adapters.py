# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 production adapters (origin/main RLSource, S3, LLM judges, Daytona, Marina)."""

import json
from pathlib import Path
from uuid import uuid4

import pytest

from experiments.post_training.atlas_v2.adapters.daytona_env import (
    ConcurrentRuntimeControlExecutor,
    DaytonaBuildOutcome,
    DaytonaEnvBuilder,
    GradeExecutionResult,
)
from experiments.post_training.atlas_v2.adapters.llm_judges import (
    QcPanelJudge,
    RuntimeFailureTriageJudge,
)
from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HttpApiProber,
    SubprocessMarinaDeployer,
)
from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    GraderType,
    IntegrityError,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.stages.build_env import (
    UniqueEnvSpec,
    static_check_dockerfile,
)
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    run_runtime_check,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from tests.post_training.atlas_v2.support import make_source


class _FakeCompletionClient:
    def __init__(self, response: str | Exception) -> None:
        self._response = response

    def complete(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class _FakeDaytonaBackend:
    def __init__(self, outcome: DaytonaBuildOutcome) -> None:
        self._outcome = outcome

    def build_and_start(
        self,
        *,
        env_digest: str,
        dockerfile: str,
        declared_startup_timeout: float,
        push_ghcr: bool,
    ) -> DaytonaBuildOutcome:
        return self._outcome


class _FakeGraderBackend:
    def __init__(self, rewards_by_submission: dict[str, GradeExecutionResult]) -> None:
        self._rewards = rewards_by_submission

    def grade(self, *, task: TaskSpec, submission: str, backend: str) -> GradeExecutionResult:
        return self._rewards[submission]


def test_real_origin_main_source_conversion_and_spec_sync_idempotency(
    atlas_db: LocalAtlasDb,
) -> None:
    raw_sources = skyrl_math.sources()
    assert len(raw_sources) > 0
    sha = "a" * 40
    specs = [convert_rl_data_source(s, spec_commit_sha=sha) for s in raw_sources[:5]]

    # Digests must be deterministic across repeated conversions.
    specs_again = [convert_rl_data_source(s, spec_commit_sha=sha) for s in raw_sources[:5]]
    assert [s.component_digests() for s in specs] == [s.component_digests() for s in specs_again]

    # Seed registry rows with their current digests and verify spec_sync is a zero-revocation no-op.
    for spec in specs:
        with atlas_db.transaction() as tx:
            tx.upsert_registry_status(
                source_id=spec.source_id,
                status=SourceStatus.PENDING,
                upstream=spec.upstream,
                digests=spec.component_digests(),
                spec_commit_sha=sha,
                on_main=True,
            )

    assert run_spec_sync(atlas_db, specs, git_commit_sha=sha, on_main=True) == []
    assert run_spec_sync(atlas_db, specs, git_commit_sha=sha, on_main=True) == []


def test_s3_object_store_immutability_and_verified_roundtrip(tmp_path: Path) -> None:
    store = S3ObjectStore(configure_coreweave=False)
    json_uri = f"file://{tmp_path}/manifest.json"
    uri, digest = store.write_json_immutable(json_uri, {"files": 2, "ok": True})
    assert store.exists_with_sha256(uri, digest)
    assert store.read_json_verified(uri, digest) == {"files": 2, "ok": True}

    # Identical content is idempotent; conflicting content raises IntegrityError.
    assert store.write_json_immutable(json_uri, {"files": 2, "ok": True}) == (uri, digest)
    with pytest.raises(IntegrityError):
        store.write_json_immutable(json_uri, {"files": 99, "ok": False})

    pq_uri = f"file://{tmp_path}/tasks.parquet"
    pq_out, pq_sha = store.write_parquet_immutable(pq_uri, [{"task_id": "t1", "prompt": "2+2"}])
    assert store.read_parquet_verified(pq_out, pq_sha) == [{"task_id": "t1", "prompt": "2+2"}]


@pytest.mark.parametrize(
    ("dockerfile", "expect_ok"),
    [
        ("FROM python:3.12-slim\nRUN echo ok", True),
        ("FROM python@sha256:" + "a" * 64 + "\nRUN echo ok", True),
        ("FROM scratch\nCOPY bin /bin", True),
        ("FROM python:latest\nRUN echo bad", False),
        ("FROM ubuntu\nRUN echo unpinned", False),
        ("FROM python:3.12-slim\nRUN --privileged echo nope", False),
        ("# only comments\n", False),
    ],
)
def test_static_dockerfile_linter_edge_cases(dockerfile: str, expect_ok: bool) -> None:
    env = UniqueEnvSpec(env_digest="d" * 64, dockerfile=dockerfile, declared_startup_timeout=30.0)
    err = static_check_dockerfile(env)
    assert (err is None) is expect_ok


def test_daytona_env_builder_and_concurrent_runtime_executor() -> None:
    builder = DaytonaEnvBuilder(
        _FakeDaytonaBackend(DaytonaBuildOutcome(ok=True, build_seconds=14.5, startup_seconds=4.2))
    )
    env = UniqueEnvSpec(env_digest="e" * 64, dockerfile="FROM python:3.12-slim", declared_startup_timeout=30.0)
    res = builder.build_and_time(env, push_ghcr=False)
    assert res.status == "ready"
    assert res.build_seconds == 14.5
    assert res.startup_seconds == 4.2

    tasks = [
        TaskSpec(task_id="t1", prompt="2+2?", grader_type=GraderType.RULE_BASED, reference_solution="4"),
        TaskSpec(task_id="t2", prompt="3+3?", grader_type=GraderType.RULE_BASED, reference_solution="6"),
    ]
    executor = ConcurrentRuntimeControlExecutor(
        _FakeGraderBackend(
            {
                "": GradeExecutionResult(reward=0.0, exit_code=0),
                "4": GradeExecutionResult(reward=1.0, exit_code=0),
                "6": GradeExecutionResult(reward=0.0, exit_code=0, stderr="wrong answer"),
            }
        )
    )
    ctrl = executor.run_controls(
        tasks=tasks,
        env_output={},
        backend="local",
        run_noop=True,
        run_oracle=True,
        max_concurrency=16,
    )
    assert ctrl.controls_tested == 2
    assert ctrl.noop_false_positives == 0
    assert ctrl.oracle_tested == 2
    assert ctrl.oracle_pass_rate == 0.5
    assert len(ctrl.failures) == 1
    assert ctrl.failures[0].task_id == "t2"
    assert ctrl.failures[0].control_kind == "oracle"


@pytest.mark.parametrize(
    "bad_response",
    [
        "not valid json at all",
        json.dumps({"unexpected_key": []}),
        RuntimeError("LLM API 503 overloaded"),
    ],
)
def test_runtime_triage_judge_fails_safe_to_infra_and_holds_pending(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    bad_response: str | Exception,
) -> None:
    judge = RuntimeFailureTriageJudge(_FakeCompletionClient(bad_response), model_pin="triage-test-v1")
    failure = ControlFailure(task_id="t1", control_kind="noop", reward=1.0, exit_code=0, stderr="unexpected")

    summary = judge.judge(failures=[failure], backend="local")
    assert summary.source_causal_task_ids == set()
    assert len(summary.infra_action_items) == 1

    # Wire into Stage 6: malformed judge output must hold Pending + record action item (never Exclude).
    tasks_uri, tasks_sha = object_store.write_parquet_immutable(
        "s3://bucket/tasks.parquet",
        [TaskSpec(task_id="t1", prompt="p1", grader_type=GraderType.RULE_BASED).to_row()],
    )
    source = make_source(source_id="demo/triage-failsafe", repo="demo/triage-failsafe")
    with atlas_db.transaction() as tx:
        tx.upsert_registry_status(source_id=source.source_id, status=SourceStatus.PENDING)
        tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.DEDUP,
            stage_commit_sha="1" * 40,
            input_pin={},
            output_ref={
                "disposition": "pass",
                "tasks_uri": tasks_uri,
                "tasks_sha256": tasks_sha,
                "has_oracle": False,
                "assigned_backend": "local",
            },
        )
        tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.BUILD_ENV,
            stage_commit_sha="1" * 40,
            input_pin={},
            output_ref={"disposition": "pass", "dropped_task_ids": []},
        )

    executor = ConcurrentRuntimeControlExecutor(_FakeGraderBackend({"": GradeExecutionResult(reward=1.0, exit_code=0)}))
    run_id = uuid4()
    outcome = run_runtime_check(
        db=atlas_db,
        store=object_store,
        runner=executor,
        triage_judge=judge,
        source=source,
        run_id=run_id,
        iris_job_id=None,
        stage_commit_sha="1" * 40,
    )
    assert not isinstance(outcome, type(None))
    row = atlas_db.get_registry_row(source.source_id)
    assert row is not None and row.status == SourceStatus.PENDING
    assert atlas_db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK) is None
    assert len(atlas_db.list_ingest_action_items(run_id)) == 1


def test_qc_panel_judge_parses_fenced_json_and_filters_unknown_ids() -> None:
    fenced = (
        "```json\n"
        + json.dumps(
            {
                "verdict": "Some issues",
                "defective_task_ids": ["t1", "nonexistent_id"],
                "defect_counts": {"ambiguous": 1},
            }
        )
        + "\n```"
    )
    judge = QcPanelJudge(_FakeCompletionClient(fenced), model_id="qc-test-v1")
    tasks = [
        TaskSpec(task_id="t1", prompt="ambiguous?", grader_type=GraderType.RULE_BASED),
        TaskSpec(task_id="t2", prompt="clear?", grader_type=GraderType.RULE_BASED),
    ]
    judgment = judge.review_panel(tasks)
    assert judgment.verdict == "Some issues"
    assert judgment.defective_task_ids == ["t1"]
    assert judgment.defect_counts == {"ambiguous": 1}


def test_dist_measurement_asset_validator_blocks_html_401_and_missing_keys(tmp_path: Path) -> None:
    meas = tmp_path / "measurements"
    meas.mkdir()
    (meas / "summary.json").write_text(json.dumps({"version": 1, "sources": []}), encoding="utf-8")

    validator = DistMeasurementAssetValidator(tmp_path, required_keys_by_file={"summary.json": ("version", "sources")})
    assert validator.validate("app123").ok is True

    # Simulate an accidental 401 HTML page written as a JSON asset.
    (meas / "corrupt.json").write_text("<!DOCTYPE html><html><body>401 Unauthorized</body></html>", encoding="utf-8")
    report = validator.validate("app123")
    assert report.ok is False
    assert any("corrupt.json" in e and "HTML" in e for e in report.errors)

    (meas / "corrupt.json").unlink()
    (meas / "summary.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    missing_key_report = validator.validate("app123")
    assert missing_key_report.ok is False
    assert any("sources" in e for e in missing_key_report.errors)


def test_http_api_prober_and_subprocess_marina_deployer(tmp_path: Path) -> None:
    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            return 200, json.dumps({"sources": [{"id": "s1"}, {"id": "s2"}]}).encode("utf-8")
        return 200, b"{}"

    prober = HttpApiProber(http_get=_fake_get)
    report = prober.probe(base_url="http://127.0.0.1:8080", live_counts={"available_sources": 2})
    assert report.ok is True
    assert report.available_sources == 2

    commands: list[list[str]] = []

    def _fake_cmd(argv: object) -> tuple[int, str, str]:
        cmd = list(argv)  # type: ignore[arg-type]
        commands.append(cmd)
        return 0, "Released rl_data_catalog as v50\n", ""

    deployer = SubprocessMarinaDeployer(app_dir=tmp_path, run_cmd=_fake_cmd)
    rev = deployer.release_app(app="rl_data_catalog", app_sha="abcdef123456")
    assert rev == "v50"
    deployer.rollback_app(app="rl_data_catalog", revision="v49")
    assert commands[1][-2:] == ["rl_data_catalog", "v49"]
