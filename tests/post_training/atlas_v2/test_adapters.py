# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 production adapters (origin/main RLSource, S3, LLM judges, Daytona, Marina)."""

import base64
import io
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from finestore.rl.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT
from finestore.rl.licenses import (
    LICENSE_REGISTRY_ISSUE,
    LICENSE_RESOLVER_VERSION,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseReceipt,
)
from finestore.rl.licenses import LicenseEvidence as PinnedLicenseEvidence
from taskcompendium.convert.answers import answer_task
from taskcompendium.models import Source
from taskcompendium.pipeline.assessment_specs import ATLAS_QC_JUDGE, AssessmentJudgeSpec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.task_key import TaskKey, parse_task_key
from verifyit.spec import EmptyOutputPolicy, ExactSpec

from experiments.post_training.atlas_v2.adapters.daytona_env import (
    ConcurrentRuntimeControlExecutor,
    DaytonaBuildOutcome,
    DaytonaEnvBuilder,
    DaytonaSdkBuildBackend,
    GradeExecutionResult,
)
from experiments.post_training.atlas_v2.adapters.hf_archive import HuggingFaceUpstreamFetcher
from experiments.post_training.atlas_v2.adapters.llm_judges import (
    OpenAICompatibleLlmClient,
    QcPanelJudge,
    RuntimeFailureTriageJudge,
    qc_task_evidence,
)
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    MainTaskGraderBackend,
    TaskCompendiumControlExecutor,
)
from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.adapters.source_specs import (
    DeclarationLicenseFetcher,
    convert_rl_data_source,
    declaration_license_ids,
    license_ids_from_tags,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    ControlMode,
    GraderType,
    IntegrityError,
    RunVerb,
    SourceInfraBlock,
    SourceStatus,
    StageName,
    TaskSpec,
    TriageClassification,
    UpstreamHost,
    UpstreamPin,
    sha256_bytes,
)
from experiments.post_training.atlas_v2.projection import project_api_sources
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.build_env import (
    UniqueEnvSpec,
    static_check_dockerfile,
)
from experiments.post_training.atlas_v2.stages.license_check import (
    LicenseDisposition,
    LicenseEvidence,
    evaluate_license_policy,
    run_license_check,
)
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    run_runtime_check,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from experiments.post_training.task_curation.sources import all_sources
from tests.post_training.atlas_v2.support import make_per_source_deps, make_source, write_jsonl_fixture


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
        dockerfile: str,
        declared_startup_timeout: float,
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

    assert run_spec_sync(atlas_db, specs, git_commit_sha=sha, on_main=True) == []
    rows = atlas_db.list_registry_rows()
    assert {row.source_id for row in rows} == {spec.source_id for spec in specs}
    assert all(row.status == SourceStatus.PENDING for row in rows)
    assert atlas_db.get_registry_digests([spec.source_id for spec in specs]) == {
        spec.source_id: spec.component_digests() for spec in specs
    }
    assert run_spec_sync(atlas_db, specs, git_commit_sha=sha, on_main=True) == []


def test_s3_object_store_immutability_and_verified_roundtrip(tmp_path: Path) -> None:
    store = S3ObjectStore()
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

    raw_path = tmp_path / "source.jsonl"
    raw_uri = raw_path.as_uri()
    raw = b'{"task_id":"source"}\n'
    raw_sha = sha256_bytes(raw)
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        store.write_stream_immutable(raw_uri, io.BytesIO(raw), expected_sha256="f" * 64, expected_bytes=len(raw))
    assert not raw_path.exists()
    assert not list(tmp_path.glob("*.staging"))
    assert store.write_stream_immutable(raw_uri, io.BytesIO(raw), expected_sha256=raw_sha, expected_bytes=len(raw)) == (
        raw_sha,
        len(raw),
    )
    with pytest.raises(IntegrityError, match="Immutable object conflict"):
        store.write_stream_immutable(raw_uri, io.BytesIO(b"other"), expected_sha256=None, expected_bytes=None)
    assert store.read_bytes_verified(raw_uri, raw_sha) == raw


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
    res = builder.build_and_time(env)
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
        control_mode=ControlMode.NOOP_AND_ORACLE,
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
        storage_root=".",
        db=atlas_db,
        store=object_store,
        runner=executor,
        triage_judge=judge,
        source=source,
        run_id=run_id,
        iris_job_id=None,
        stage_commit_sha="1" * 40,
    )
    assert isinstance(outcome, SourceInfraBlock)
    row = atlas_db.get_registry_row(source.source_id)
    assert row is not None and row.status == SourceStatus.PENDING
    assert atlas_db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK) is None
    assert len(atlas_db.list_ingest_action_items(run_id)) == 1


def _assess_task_response(
    *,
    task_id: str,
    verdict: str,
    explanation: str = "Checked evidence.",
    evidence_ids: list[str] | str | None = None,
) -> dict[str, Any]:
    args = {
        "task_id": task_id,
        "verdict": verdict,
        "explanation": explanation,
        "evidence_ids": evidence_ids or ["task"],
    }
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call_{task_id}",
                            "type": "function",
                            "function": {
                                "name": "assess_task",
                                "arguments": json.dumps(args),
                            },
                        }
                    ],
                },
            }
        ]
    }


class _PerTaskChatTransport:
    def __init__(self, responses_by_task: dict[str, dict[str, Any]]) -> None:
        self._responses = responses_by_task
        self.seen_bodies: list[Mapping[str, Any]] = []

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self.seen_bodies.append(body)
        user_payload = json.loads(body["messages"][1]["content"])
        return self._responses[str(user_payload["task_id"])]


def test_qc_panel_judge_delegates_to_taskcompendium_assessment_review() -> None:
    # 1 issue out of 4 reviewed tasks => 10 * 1 > 4 and 2 * 1 < 4 => SOME_ISSUES via SourceQualityResult.
    transport = _PerTaskChatTransport(
        {
            "t1": _assess_task_response(
                task_id="t1", verdict="some_issues", explanation="ambiguous wording", evidence_ids="task"
            ),
            "t2": _assess_task_response(task_id="t2", verdict="good"),
            "t3": _assess_task_response(task_id="t3", verdict="good"),
            "t4": _assess_task_response(task_id="t4", verdict="good"),
        }
    )
    judge = QcPanelJudge(transport, judge=ATLAS_QC_JUDGE, max_concurrent=2)
    tasks = [
        TaskSpec(
            task_id=f"t{i}",
            prompt=f"Task {i}?",
            grader_type=GraderType.RULE_BASED,
            metadata={"source_id": "AI-MO:numina_math"},
        )
        for i in range(1, 5)
    ]
    judgment = judge.review_panel(tasks)
    assert judgment.verdict == "SOME_ISSUES"
    assert judgment.defective_task_ids == ["t1"]
    assert judgment.defect_counts == {"some_issues": 1}
    issue = next(row for row in judgment.rows if row["task_id"] == "t1")
    assert issue["evidence_ids"] == ["task"]
    assert issue["coercions"] == ["evidence_ids"]
    assert len(transport.seen_bodies) == 4
    assert transport.seen_bodies[0]["tool_choice"] == {"type": "function", "function": {"name": "assess_task"}}


def test_qc_receipt_uses_conclusive_review_rate(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    source = make_source(source_id="demo/qc", repo="demo/qc")
    fixture = write_jsonl_fixture(
        tmp_path / "fixture", [{"task_id": f"t{i}", "prompt": f"Compute square number {i}"} for i in range(1, 5)]
    )
    judge = QcPanelJudge(
        _PerTaskChatTransport(
            {
                "t1": _assess_task_response(task_id="t1", verdict="bad"),
                "t2": _assess_task_response(task_id="t2", verdict="good"),
                "t3": _assess_task_response(task_id="t3", verdict="unknown"),
                "t4": {"choices": []},
            }
        ),
        judge=ATLAS_QC_JUDGE,
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/qc": fixture},
        licenses_by_repo={"demo/qc": ("MIT",)},
        qc_judge=judge,
    )
    outcomes = run_batch_pipeline(
        db=atlas_db, deps=deps, specs=[source], stage_commit_sha="1" * 40, main_commit_sha="1" * 40
    ).outcomes

    receipt = outcomes[0].receipts[StageName.QC_REVIEW].output_ref
    assert receipt["qc_result"] == "BAD"
    assert receipt["issue_rate"] == 0.5
    assert receipt["reviewed"] == 2
    assert receipt["unavailable_count"] == receipt["uncertain_count"] == 1
    panel = object_store.read_parquet_verified(receipt["panel_uri"], expected_sha256=receipt["panel_sha256"])
    assert {parse_task_key(row["task_key"]) for row in panel} == {
        TaskKey(source.source_id, f"t{i}") for i in range(1, 5)
    }


def test_dist_measurement_asset_validator_blocks_html_401_and_missing_keys(tmp_path: Path) -> None:
    meas = tmp_path / "measurements"
    meas.mkdir()
    (meas / "summary.json").write_text(json.dumps({"version": 1, "sources": []}), encoding="utf-8")

    validator = DistMeasurementAssetValidator(tmp_path, required_keys_by_file={"summary.json": ("version", "sources")})
    assert validator.validate().ok is True

    # Simulate an accidental 401 HTML page written as a JSON asset.
    (meas / "corrupt.json").write_text("<!DOCTYPE html><html><body>401 Unauthorized</body></html>", encoding="utf-8")
    report = validator.validate()
    assert report.ok is False
    assert any("corrupt.json" in e and "HTML" in e for e in report.errors)

    (meas / "corrupt.json").unlink()
    (meas / "summary.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    missing_key_report = validator.validate()
    assert missing_key_report.ok is False
    assert any("sources" in e for e in missing_key_report.errors)


def test_http_api_prober_validates_routes_and_counts() -> None:
    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            return 200, json.dumps({"sources": [{"id": "s1"}, {"id": "s2"}]}).encode("utf-8")
        return 200, b"{}"

    prober = HttpApiProber(http_get=_fake_get)
    report = prober.probe(base_url="http://127.0.0.1:8080", live_counts={"available_sources": 2})
    assert report.ok is True
    assert report.available_sources == 2


@dataclass(frozen=True)
class _FakeSibling:
    rfilename: str
    size: int | None = None
    lfs: dict[str, str] | None = None


@dataclass(frozen=True)
class _FakeDatasetInfo:
    sha: str
    siblings: list[_FakeSibling]


class _FakeHfApi:
    def __init__(self, info: _FakeDatasetInfo) -> None:
        self._info = info

    def dataset_info(
        self, repo_id: str, *, revision: str | None = None, files_metadata: bool = True
    ) -> _FakeDatasetInfo:
        return self._info


def test_hf_upstream_fetcher_resolves_sha_filters_subpath_and_bounds_files() -> None:
    sha = "a" * 40
    payloads = {
        "data/part-000.parquet": b"parquet-0",
        "data/part-001.parquet": b"parquet-1",
    }
    info = _FakeDatasetInfo(
        sha=sha,
        siblings=[
            _FakeSibling(rfilename=".gitattributes", size=10),
            _FakeSibling(rfilename="README.md", size=20),
            _FakeSibling(
                rfilename="data/part-000.parquet",
                size=len(payloads["data/part-000.parquet"]),
                lfs={"sha256": sha256_bytes(payloads["data/part-000.parquet"])},
            ),
            _FakeSibling(
                rfilename="data/part-001.parquet",
                size=len(payloads["data/part-001.parquet"]),
            ),
        ],
    )
    fetcher = HuggingFaceUpstreamFetcher(
        api=_FakeHfApi(info),
        file_opener=lambda repo, filename, rev: io.BytesIO(payloads[filename]),
        max_files=2,
        allowed_extensions=(".parquet",),
    )
    pin = UpstreamPin(host=UpstreamHost.HF, repo="org/ds", revision="main", subpath="data")
    resolved_sha, files = fetcher.resolve_and_list(pin)
    assert resolved_sha == sha
    assert [file.relpath for file in files] == ["part-000.parquet", "part-001.parquet"]
    assert files[0].expected_sha256 == sha256_bytes(b"parquet-0")
    with files[0].open() as reader:
        assert reader.read() == payloads["data/part-000.parquet"]

    bounded_fetcher = HuggingFaceUpstreamFetcher(api=_FakeHfApi(info), max_files=1)
    with pytest.raises(IntegrityError, match="exceeds the 1 file limit"):
        bounded_fetcher.resolve_and_list(pin)

    bad_fetcher = HuggingFaceUpstreamFetcher(api=_FakeHfApi(_FakeDatasetInfo(sha="not-a-sha", siblings=[])))
    with pytest.raises(IntegrityError):
        bad_fetcher.resolve_and_list(pin)


def test_main_converter_and_verifyit_grader_roundtrip(
    tmp_path: Path, atlas_db: LocalAtlasDb, object_store: LocalObjectStore
) -> None:
    numina_source = next(s for s in skyrl_math.sources() if s.info.id == "AI-MO:numina_math")
    rows = [
        {
            "problem": "What is 6 * 7?",
            "answer": "42",
            "solution": r"\boxed{42}",
            "problem_type": "Algebra",
            "question_type": "math-word-problem",
            "source": "amc",
        },
        {
            "problem": "Prove that sqrt(2) is irrational.",
            "answer": "proof",
            "solution": "Assume rational...",
            "problem_type": "Number Theory",
            "question_type": "proof",
            "source": "olympiads",
        },
    ]
    sha = "a" * 40
    source_id = numina_source.info.id
    source = convert_rl_data_source(numina_source, spec_commit_sha=sha)
    fixture = tmp_path / "numina"
    LocalObjectStore(fixture).write_parquet_immutable("rows.parquet", rows)
    deps = replace(
        make_per_source_deps(
            store=object_store,
            fixtures_by_repo={source.upstream.repo: fixture},
            licenses_by_repo={source.upstream.repo: ("Apache-2.0",)},
        ),
        row_converter=MainRecipeRowConverter({source_id: numina_source}),
    )
    batch = run_batch_pipeline(
        db=atlas_db, deps=deps, specs=[source], stage_commit_sha=sha, main_commit_sha=sha, stop_after=StageName.CONVERT
    )
    receipt = batch.outcomes[0].receipts[StageName.CONVERT].output_ref
    assert receipt["raw_rows"] == 2
    assert receipt["converted_rows"] == receipt["rejected_rows"] == 1
    assert receipt["rejection_reasons"] == {"missing_final_answer": 1}
    rows = object_store.read_parquet_verified(receipt["converted_uri"], expected_sha256=receipt["converted_sha256"])
    (row,) = rows
    assert json.loads(row["task_json"])["id"] == row["task_id"]
    assert TASKCOMPENDIUM_SPEC_KEY not in json.loads(row["grader_config_json"])
    tasks = [TaskSpec.from_row(row)]
    assert tasks[0].reference_solution is not None

    executor = ConcurrentRuntimeControlExecutor(MainTaskGraderBackend())
    ctrl = executor.run_controls(
        tasks=tasks,
        env_output={},
        backend="local",
        control_mode=ControlMode.NOOP_AND_ORACLE,
        max_concurrency=2,
    )
    assert ctrl.controls_tested == 1
    assert ctrl.noop_false_positives == 0
    assert ctrl.oracle_tested == 1
    assert ctrl.oracle_pass_rate == 1.0
    assert ctrl.failures == []

    # Verify TaskCompendiumControlExecutor delegates directly to taskcompendium.pipeline.controls.run_controls.
    tc_executor = TaskCompendiumControlExecutor(
        controls_by_source=(
            {numina_source.info.id: numina_source.config.controls} if numina_source.config.controls is not None else None
        ),
    )
    tc_ctrl = tc_executor.run_controls(
        tasks=tasks,
        env_output={},
        backend="local",
        control_mode=ControlMode.NOOP_AND_ORACLE,
        max_concurrency=2,
    )
    assert tc_ctrl.controls_tested == 1
    assert tc_ctrl.noop_false_positives == 0
    assert tc_ctrl.oracle_tested == 1
    assert tc_ctrl.oracle_pass_rate == 1.0
    assert tc_ctrl.failures == []


@pytest.mark.parametrize("control_mode", [ControlMode.NOOP_ONLY, ControlMode.NOOP_AND_ORACLE])
def test_runtime_controls_detect_empty_reply_reward_even_with_oracle(control_mode: ControlMode) -> None:
    prompt = "What is six times seven?"
    raw = RawRow("t1", Source(dataset="fixture", revision="r1", row="0", importer_revision="v1"), {})
    task = answer_task(raw, prompt=prompt, spec=ExactSpec(("",), empty_output=EmptyOutputPolicy.GRADE))
    projected = TaskSpec(
        task_id=task.id,
        prompt=prompt,
        grader_type=GraderType.RULE_BASED,
        reference_solution="",
        grader_config={TASKCOMPENDIUM_SPEC_KEY: task.model_dump(mode="json")},
    )

    result = TaskCompendiumControlExecutor().run_controls(
        tasks=[projected], env_output={}, backend="local", control_mode=control_mode, max_concurrency=1
    )

    assert result.controls_tested == 1
    assert result.noop_false_positives == 1
    assert result.oracle_tested == int(control_mode == ControlMode.NOOP_AND_ORACLE)
    (failure,) = result.failures
    assert failure.task_id == task.id
    assert failure.control_kind == "noop"


class _FakeDaytonaClient:
    def __init__(self, *, fail_create: bool = False) -> None:
        self.created: list[str] = []
        self.deleted: list[str] = []
        self._fail_create = fail_create

    async def create(self, params: Any, *, timeout: float) -> str:
        if self._fail_create:
            raise RuntimeError("daytona sandbox launch failed")
        snap = str(params.snapshot)
        self.created.append(snap)
        return f"sbx-{snap}"

    async def delete(self, sandbox: Any) -> None:
        self.deleted.append(str(sandbox))


def test_daytona_sdk_build_backend_times_build_startup_and_cleans_up_sandbox() -> None:
    ticks = iter([100.0, 112.5, 112.5, 115.5])
    fake_client = _FakeDaytonaClient()

    @asynccontextmanager
    async def _factory() -> AsyncIterator[_FakeDaytonaClient]:
        yield fake_client

    async def _fake_ensurer(client: Any, source: Any) -> str:
        assert source.dockerfile.is_file()
        return "shellbox-test-snap"

    backend = DaytonaSdkBuildBackend(
        client_factory=_factory,
        snapshot_ensurer=_fake_ensurer,
        params_factory=lambda snap: type("_P", (), {"snapshot": snap})(),
        clock=lambda: next(ticks),
    )
    outcome = backend.build_and_start(
        dockerfile="FROM python:3.12-slim\nRUN echo ok\n",
        declared_startup_timeout=60.0,
    )
    assert outcome.ok is True
    assert outcome.build_seconds == 12.5
    assert outcome.startup_seconds == 3.0
    assert outcome.snapshot_name == "shellbox-test-snap"
    assert fake_client.created == ["shellbox-test-snap"]
    assert fake_client.deleted == ["sbx-shellbox-test-snap"]

    failing_client = _FakeDaytonaClient(fail_create=True)

    @asynccontextmanager
    async def _failing_factory() -> AsyncIterator[_FakeDaytonaClient]:
        yield failing_client

    failing_backend = DaytonaSdkBuildBackend(
        client_factory=_failing_factory,
        snapshot_ensurer=_fake_ensurer,
        params_factory=lambda snap: type("_P", (), {"snapshot": snap})(),
        clock=lambda: 10.0,
    )
    with pytest.raises(RuntimeError, match="launch failed"):
        failing_backend.build_and_start(
            dockerfile="FROM python:3.12-slim\n",
            declared_startup_timeout=60.0,
        )


class _FakeChatTransport:
    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self._response = response
        self.seen_bodies: list[Mapping[str, Any]] = []

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self.seen_bodies.append(body)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_openai_compatible_llm_client_with_triage_failsafe_and_qc_panel() -> None:
    ok_transport = _FakeChatTransport(_assess_task_response(task_id="t1", verdict="good"))
    qc_judge = QcPanelJudge(ok_transport, judge=ATLAS_QC_JUDGE, max_concurrent=1)
    judgment = qc_judge.review_panel([TaskSpec(task_id="t1", prompt="2+2?", grader_type=GraderType.RULE_BASED)])
    assert judgment.verdict == "GOOD"
    assert ok_transport.seen_bodies[0]["model"] == ATLAS_QC_JUDGE.spec.model
    assert ok_transport.seen_bodies[0]["messages"][0]["content"] == ATLAS_QC_JUDGE.spec.system_prompt

    err_client = OpenAICompatibleLlmClient(
        base_url="https://ortet.example/v1",
        api_key="test-key",
        timeout=30.0,
        transport=_FakeChatTransport(ConnectionError("Chat request returned HTTP 500")),
    )
    triage = RuntimeFailureTriageJudge(err_client, model_pin="gpt-5-mini")
    summary = triage.judge(
        failures=[ControlFailure(task_id="t1", control_kind="infra", reward=None, exit_code=1, stderr="500")],
        backend="daytona",
    )
    assert len(summary.decisions) == 1
    assert summary.decisions[0].classification == TriageClassification.INFRA_OR_NON_SOURCE


class _ScriptedChatTransport:
    """Chat transport that answers each request from a per-task script, then from a default."""

    def __init__(self, script: dict[str, list[dict[str, Any]]], default: dict[str, Any]) -> None:
        self._script = {task_id: list(responses) for task_id, responses in script.items()}
        self._default = default
        self.seen_bodies: list[Mapping[str, Any]] = []

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        self.seen_bodies.append(body)
        content = body["messages"][1]["content"]
        text = content if isinstance(content, str) else content[-1]["text"]
        task_id = str(json.loads(text)["task_id"])
        queued = self._script.get(task_id)
        return queued.pop(0) if queued else self._default


def _converted_task_row(
    task_id: str,
    *,
    prompt: str = "Do the thing",
    verifier_source: str = "print('ok')",
    image_base64: str | None = None,
) -> dict[str, Any]:
    """A retained Atlas row whose grader config carries a converted TaskCompendium TaskSpec."""
    resources: dict[str, list[dict[str, Any]]] = {
        "verifier": [
            {
                "path": "tests/verifier.py",
                "source": {"content_base64": base64.b64encode(verifier_source.encode("utf-8")).decode("ascii")},
            }
        ]
    }
    if image_base64 is not None:
        resources["worker"] = [{"path": "reference_drawing.png", "source": {"content_base64": image_base64}}]
    spec = {
        "id": task_id,
        "context": {"events": [{"type": "message", "role": "user", "content": prompt}]},
        "environment_requirements": {},
        "answer_type": "text",
        "answer_format": {"kind": "plain_text"},
        "grader": {"kind": "none", "reason": "declared source contract"},
        "source": {"dataset": "demo", "revision": "abc", "row": "0", "importer_revision": "1"},
        "resources": resources,
    }
    return {
        "task_id": task_id,
        "prompt": prompt,
        "grader_type": GraderType.RULE_BASED.value,
        "grader_config_json": json.dumps({"recipe_name": "demo", TASKCOMPENDIUM_SPEC_KEY: spec}),
    }


def _request_evidence(body: Mapping[str, Any]) -> dict[str, Any]:
    content = body["messages"][1]["content"]
    text = content if isinstance(content, str) else content[-1]["text"]
    return json.loads(text)


def test_qc_panel_judge_sends_the_converted_task_and_its_verifier_evidence() -> None:
    transport = _ScriptedChatTransport({}, _assess_task_response(task_id="t1", verdict="good", evidence_ids="task"))
    judge = QcPanelJudge(transport, judge=ATLAS_QC_JUDGE, max_concurrent=1)
    task = TaskSpec.from_row(
        _converted_task_row("t1", verifier_source="assert answer == '42'\n", prompt="Compute the answer")
    )

    judge.review_panel([task])

    request = _request_evidence(transport.seen_bodies[0])
    assert sorted(request["evidence"]) == ["grader", "submission", "task"]
    assert request["evidence"]["task"]["resources"][0]["path"] == "tests/verifier.py"
    assert "assert answer == '42'" in request["evidence"]["task"]["resources"][0]["text"]
    assert request["evidence"]["submission"]["answer_type"] == "text"
    assert set(request["allowed_evidence_ids"]) == {"curation", "grader", "submission", "task"}


def test_qc_panel_judge_keeps_the_end_of_a_long_prompt() -> None:
    operation = "Operation: find the parents of node abc123"
    prompt = f"{'edge-u v\n' * 20_000}{operation}"
    transport = _ScriptedChatTransport({}, _assess_task_response(task_id="t1", verdict="good"))
    judge = QcPanelJudge(transport, judge=ATLAS_QC_JUDGE, max_concurrent=1)

    judge.review_panel([TaskSpec(task_id="t1", prompt=prompt, grader_type=GraderType.UNIT_TEST)])

    request = _request_evidence(transport.seen_bodies[0])
    sent = request["evidence"]["task"]["prompt"]
    assert len(prompt) > 128_000
    assert operation in (sent if isinstance(sent, str) else sent["suffix"])


def test_qc_task_evidence_names_the_missing_converted_spec_and_keeps_retained_evidence() -> None:
    evidence, omissions = qc_task_evidence(
        TaskSpec(
            task_id="t1",
            prompt="Read data.csv in the workspace and report the total",
            grader_type=GraderType.UNIT_TEST,
            grader_config={"kind": "script", "answer_path": "/app/answer.txt"},
            reference_solution="total = 42",
        )
    )

    assert evidence["task"]["prompt"].startswith("Read data.csv")
    assert evidence["grader"]["kind"] == "script"
    assert evidence["reference"]["reference_solution"] == "total = 42"
    assert any(omission.startswith("task:") for omission in omissions)
    assert any(omission.startswith("submission:") for omission in omissions)


def test_qc_panel_judge_retries_a_truncated_response_before_reporting_it_unavailable() -> None:
    transport = _ScriptedChatTransport(
        {"t1": [{"choices": []}]},
        _assess_task_response(task_id="t1", verdict="some_issues", explanation="truncated prompt"),
    )
    judge = QcPanelJudge(transport, judge=ATLAS_QC_JUDGE, max_concurrent=1)

    judgment = judge.review_panel([TaskSpec(task_id="t1", prompt="2+2?", grader_type=GraderType.RULE_BASED)])

    assert judgment.unavailable_count == 0
    assert judgment.defective_task_ids == ["t1"]
    assert len(transport.seen_bodies) == 2
    assert transport.seen_bodies[1]["max_tokens"] > transport.seen_bodies[0]["max_tokens"]


def test_qc_panel_judge_attaches_image_parts_only_for_a_vision_reviewer() -> None:
    task = TaskSpec.from_row(_converted_task_row("t1", image_base64=base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()))
    vision_judge = AssessmentJudgeSpec(
        name="demo-vision", revision="demo", spec=ATLAS_QC_JUDGE.spec, accepts_images=True
    )
    transport = _ScriptedChatTransport({}, _assess_task_response(task_id="t1", verdict="good"))
    QcPanelJudge(transport, judge=vision_judge, max_concurrent=1).review_panel([task])
    vision_content = transport.seen_bodies[0]["messages"][1]["content"]
    assert vision_content[0]["type"] == "image_url"
    assert vision_content[0]["image_url"]["url"].startswith("data:image/png;base64,")

    text_transport = _ScriptedChatTransport({}, _assess_task_response(task_id="t1", verdict="good"))
    QcPanelJudge(text_transport, judge=ATLAS_QC_JUDGE, max_concurrent=1).review_panel([task])
    assert isinstance(text_transport.seen_bodies[0]["messages"][1]["content"], str)


def test_projection_api_sources_matches_rl_data_catalog_frontend_contract(atlas_db: LocalAtlasDb) -> None:
    sha = "c" * 40
    src = make_source(source_id="org/frontend-contract", spec_commit_sha=sha)
    with atlas_db.transaction() as tx:
        tx.upsert_registry_status(
            source_id=src.source_id,
            status=SourceStatus.AVAILABLE,
            upstream=src.upstream,
            digests=src.component_digests(),
            spec_commit_sha=sha,
            on_main=True,
        )
        tx.insert_stage_receipt(
            source_id=src.source_id,
            stage=StageName.DEDUP,
            stage_commit_sha=sha,
            input_pin={},
            output_ref={
                "disposition": "pass",
                "grader_type": "rule_based",
                "shared_vs_separate_grader": "shared",
            },
        )
        tx.insert_stage_receipt(
            source_id=src.source_id,
            stage=StageName.QC_REVIEW,
            stage_commit_sha=sha,
            input_pin={},
            output_ref={
                "disposition": "pass",
                "qc_tier": "SAMPLE",
                "verdict": "Good",
                "qc_result": "GOOD",
                "issue_rate": 0.0,
                "reviewed": 1,
                "issue_count": 0,
                "findings": [],
                "judge_spec": ATLAS_QC_JUDGE.spec_id,
                "panel_uri": "s3://bucket/qc/frontend-contract/sample/panel.parquet",
                "panel_sha256": "a" * 64,
            },
        )
    snap = run_snapshot_db(
        db=atlas_db,
        specs=[src],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    load_id = str(snap.output_ref["load_id"])
    payload = project_api_sources(atlas_db, load_id)
    assert payload["load_id"] == load_id
    assert payload["snapshot_id"] == load_id
    assert payload["created_at"] is not None
    assert payload["synced_at"] == payload["created_at"]
    assert payload["daytona_snapshot_limit"] == DAYTONA_SAFE_SNAPSHOT_LIMIT
    assert payload["count"] == 1
    assert payload["sources"][0]["id"] == "org/frontend-contract"
    assert payload["sources"][0]["result"] == "GOOD"
    assert payload["sources"][0]["issue_rate"] == 0.0
    assert payload["sources"][0]["assessment"]["status"] == "complete"


def test_license_markers_require_review_even_beside_a_permissive_license() -> None:
    licenses = license_ids_from_tags(["license:check-subset", "license:apache-2.0"])
    verdict = evaluate_license_policy(LicenseEvidence(licenses, "https://example.invalid/license"))
    assert verdict.disposition == LicenseDisposition.UNRESOLVED


def test_internal_mirror_without_license_evidence_requires_review() -> None:
    licenses = declaration_license_ids(all_sources()["Marin:thoughtcrime"])
    verdict = evaluate_license_policy(LicenseEvidence(licenses, "https://example.invalid/license"))
    assert verdict.disposition == LicenseDisposition.UNRESOLVED


@pytest.mark.parametrize(("restriction", "rule_id"), [("terms", "F1"), ("scoped_ban", "F3")])
def test_pinned_restrictions_override_permissive_spdx_in_production(
    atlas_db: LocalAtlasDb, restriction: str, rule_id: str
) -> None:
    raw = all_sources()["AI-MO:numina_math"]
    commit = "a" * 40
    initial = convert_rl_data_source(raw, spec_commit_sha=commit)
    pinned_identity = {
        "source_id": initial.source_id,
        "dataset_id": initial.upstream.repo,
        "revision": initial.upstream.revision,
    }
    decision_url = "https://example.invalid/scoped-ban"
    decisions = []
    if restriction == "scoped_ban":
        decisions.append(
            LicenseDecision(
                **pinned_identity,
                kind=LicenseDecisionKind.BAN,
                approved=False,
                who="coordinator",
                when="2026-12-15T00:00:00+00:00",
                scope=[initial.intended_use],
                rationale="Scoped training ban at this pin.",
                evidence_urls=[decision_url],
                issue_url=LICENSE_REGISTRY_ISSUE,
            )
        )
    pinned = LicenseReceipt(
        **pinned_identity,
        resolved_at="2026-12-15T00:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            PinnedLicenseEvidence(
                url="https://example.invalid/pinned-license",
                kind="license",
                sha256="a" * 64,
                license_ids=["apache-2.0"],
                quoted_lines=["Use is restricted to research."],
                restrictive_terms=restriction == "terms",
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
        decisions=decisions,
    )
    declared = replace(raw, info=replace(raw.info, license_receipt=pinned))
    spec = convert_rl_data_source(declared, spec_commit_sha=commit)
    assert initial.component_digests().upstream_digest != spec.component_digests().upstream_digest

    receipt = run_license_check(
        db=atlas_db,
        fetcher=DeclarationLicenseFetcher({spec.source_id: declared}),
        source=spec,
        verb=RunVerb.INGEST,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=commit,
    )
    assert receipt.output_ref["disposition"] == LicenseDisposition.BAN
    assert receipt.output_ref["rule_id"] == rule_id
    assert receipt.output_ref["evidence_uri"] == (decision_url if decisions else pinned.evidence[0].url)
