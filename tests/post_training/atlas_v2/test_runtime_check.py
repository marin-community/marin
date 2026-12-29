# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Stage 4 census, snapshot freezing, projection mapping, and /api/sources UI gates."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ScriptGrader,
    Source,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.assessment_specs import ATLAS_QC_JUDGE
from taskcompendium.pipeline.qc_record import IncompleteQcRecord

from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HeadlessPlaywrightSmokeRunner,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    CompatProbeFailedError,
    GraderType,
    PrerequisiteMissingError,
    SourceStatus,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.projection import project_api_sources
from experiments.post_training.atlas_v2.release.compat_probe import run_compat_probe
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.dedup import (
    compute_grading_environment_evidence,
    dedup_fingerprint_and_tag,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeEphemeralServerFactory,
    FakePlaywrightRunner,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)


def test_dedup_computes_real_grading_environment_census_and_mixed_grader() -> None:
    tasks = [
        TaskSpec(task_id="t1", prompt="Solve 2 + 2", grader_type=GraderType.RULE_BASED),
        TaskSpec(
            task_id="t2",
            prompt="Pass pytest in container",
            grader_type=GraderType.UNIT_TEST,
            dockerfile="FROM python:3.12-slim\nRUN echo ok",
            has_golden_control=True,
        ),
    ]
    dedup_out = dedup_fingerprint_and_tag(tasks)
    assert dedup_out.metadata.grader_type == "mixed"
    assert dedup_out.metadata.shared_vs_separate_grader == "separate"
    assert dedup_out.metadata.has_oracle

    evidence = compute_grading_environment_evidence(dedup_out.unique_tasks, evidence_url="s3://bucket/tasks.parquet")
    assert evidence.assessed_tasks == 2
    assert evidence.required_counts == {"docker_image": 1, "in_process": 1}
    assert evidence.declared_counts == {"unavailable": 2}
    assert evidence.status_counts == {"unavailable": 2}

    empty_evidence = compute_grading_environment_evidence([], evidence_url="s3://bucket/empty.parquet")
    assert empty_evidence.assessed_tasks == 0
    assert empty_evidence.required_counts == {}
    assert empty_evidence.status_counts == {}


def test_grading_census_distinguishes_workspace_mismatch_and_missing_lock(tmp_path: Path) -> None:
    missing_lock = str(tmp_path / "missing.uv.lock")
    environments = {
        "workspace": EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="example.invalid/grader@sha256:" + "a" * 64,
        ),
        "locked": EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            packages_lock=missing_lock,
        ),
    }
    tasks = []
    for name, environment in environments.items():
        native = TaskCompendiumSpec(
            id=name,
            source=Source(dataset="fixture", revision="r1", row=name, importer_revision="v1"),
            context=ConversationInput(events=(TextMessage(role="user", content="Produce the result."),)),
            environment_requirements=EnvironmentRequirements(),
            answer_type=AnswerType.WORKSPACE_STATE if name == "workspace" else AnswerType.TEXT,
            answer_format=PlainText(),
            grader=ScriptGrader(argv=("true",), placement=GraderMachine(environment=environment), answer_path=None),
        )
        tasks.append(
            TaskSpec(
                task_id=name,
                prompt="Produce the result.",
                grader_type=GraderType.UNIT_TEST,
                grader_config={TASKCOMPENDIUM_SPEC_KEY: native.model_dump(mode="json")},
            )
        )
    evidence = compute_grading_environment_evidence(tasks, evidence_url="file:///fixture/tasks.parquet")
    assert evidence.required_counts == {"shared": 1, "separate": 1}
    assert evidence.declared_counts == {"separate": 2}
    assert evidence.status_counts == {"mismatch": 1, "unavailable": 1}
    assert evidence.missing_artifact_counts == {missing_lock: 1}


def test_snapshot_freezes_grader_mapping_and_fails_closed_when_missing(
    atlas_db: LocalAtlasDb,
) -> None:
    sha = "a" * 40
    src_rule = make_source(source_id="org/rule-src", spec_commit_sha=sha)
    src_mixed = make_source(source_id="org/mixed-src", spec_commit_sha=sha)
    census = compute_grading_environment_evidence(
        [TaskSpec(task_id="t1", prompt="p1", grader_type=GraderType.RULE_BASED)],
        evidence_url="s3://bucket/rule/tasks.parquet",
    ).model_dump(mode="json")

    with atlas_db.transaction() as tx:
        for src, grader, shared, env in (
            (src_rule, "rule_based", "shared", census),
            (src_mixed, "mixed", "separate", None),
        ):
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
                    "grader_type": grader,
                    "shared_vs_separate_grader": shared,
                    "grading_environment": env,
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
                    "panel_uri": f"s3://bucket/qc/{src.source_id}/sample.parquet",
                    "panel_sha256": "b" * 64,
                },
            )

    snap = run_snapshot_db(
        db=atlas_db,
        specs=[src_rule, src_mixed],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    load_id = str(snap.output_ref["load_id"])

    # Revoking the live dedup receipt must NOT change the already-frozen projection.
    with atlas_db.transaction() as tx:
        tx.revoke_stages(
            source_id=src_rule.source_id,
            stages=[StageName.DEDUP],
            revoked_by_stage="test",
            revoked_reason="verify snapshot immutability",
        )

    projected = {row["id"]: row for row in project_api_sources(atlas_db, load_id)["sources"]}
    assert projected["org/rule-src"]["grader_type"] == "script"
    assert projected["org/rule-src"]["grading_environment"]["required_counts"] == {"in_process": 1}
    assert projected["org/mixed-src"]["grader_type"] == "mixed"
    assert "grading_environment" not in projected["org/mixed-src"]

    # An Available source without a valid dedup grader_type/shared_vs_separate_grader must fail snapshot_db closed.
    bad_db = LocalAtlasDb(":memory:")
    src_missing = make_source(source_id="org/missing-dedup", spec_commit_sha=sha)
    with bad_db.transaction() as tx:
        tx.upsert_registry_status(
            source_id=src_missing.source_id,
            status=SourceStatus.AVAILABLE,
            upstream=src_missing.upstream,
            digests=src_missing.component_digests(),
            spec_commit_sha=sha,
            on_main=True,
        )
    with pytest.raises(PrerequisiteMissingError, match="org/missing-dedup"):
        run_snapshot_db(
            db=bad_db,
            specs=[src_missing],
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha,
            main_commit_sha=sha,
        )

    # An Available source with dedup but missing Stage 7 qc_review must also fail snapshot_db closed.
    bad_qc_db = LocalAtlasDb(":memory:")
    src_missing_qc = make_source(source_id="org/missing-qc", spec_commit_sha=sha)
    with bad_qc_db.transaction() as tx:
        tx.upsert_registry_status(
            source_id=src_missing_qc.source_id,
            status=SourceStatus.AVAILABLE,
            upstream=src_missing_qc.upstream,
            digests=src_missing_qc.component_digests(),
            spec_commit_sha=sha,
            on_main=True,
        )
        tx.insert_stage_receipt(
            source_id=src_missing_qc.source_id,
            stage=StageName.DEDUP,
            stage_commit_sha=sha,
            input_pin={},
            output_ref={
                "disposition": "pass",
                "grader_type": "rule_based",
                "shared_vs_separate_grader": "shared",
            },
        )
    with pytest.raises(PrerequisiteMissingError, match="org/missing-qc"):
        run_snapshot_db(
            db=bad_qc_db,
            specs=[src_missing_qc],
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha,
            main_commit_sha=sha,
        )


def test_snapshot_refuses_a_counts_only_qc_record(atlas_db: LocalAtlasDb) -> None:
    """A frozen QC record must carry its per-task findings, not just the summary counts."""
    sha = "d" * 40
    src = make_source(source_id="org/counts-only-qc", spec_commit_sha=sha)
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
                "qc_result": "SOME_ISSUES",
                "issue_rate": 0.24,
                "reviewed": 100,
                "issue_count": 24,
                "findings": [],
                "judge_spec": ATLAS_QC_JUDGE.spec_id,
                "panel_uri": "s3://bucket/qc/counts-only/sample.parquet",
                "panel_sha256": "b" * 64,
            },
        )
    with pytest.raises(IncompleteQcRecord, match="org/counts-only-qc"):
        run_snapshot_db(
            db=atlas_db,
            specs=[src],
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha,
            main_commit_sha=sha,
        )


@pytest.mark.parametrize(
    ("bad_row_patch", "expected_error_fragment"),
    [
        ({"grader_type": ""}, "grader_type"),
        ({"grader_type": None}, "grader_type"),
        ({"grader_type": "Pending"}, "grader_type"),
        ({"task_count": None}, "task_count"),
        ({"filtration": {"population_count": 10, "admitted_count": None, "excluded_count": 0}}, "filtration"),
        ({"grading_environment": None}, "NOT MEASURED"),
        ({"grading_environment": {"required_counts": {}, "status_counts": {"assessed": 1}}}, "NOT MEASURED"),
        ({"result": None}, "Not assessed"),
        ({"assessment": {"status": "pending"}}, "incomplete assessment"),
    ],
)
def test_compat_probe_blocks_blank_grader_filtration_or_nan_task_count(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    bad_row_patch: dict[str, object],
    expected_error_fragment: str,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "fx_bad_chip",
        [{"task_id": "t1", "prompt": "Compute 3 + 3.", "answer": "6", "reference_solution": "6"}],
    )
    source = make_source(source_id="org/chip-gate", repo="org/chip-gate")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={source.upstream.repo: fixture_dir},
        licenses_by_repo={source.upstream.repo: ("MIT",)},
    )
    sha = "1" * 40
    run_batch_pipeline(db=atlas_db, deps=deps, specs=[source], stage_commit_sha=sha, main_commit_sha=sha)
    snap = run_snapshot_db(
        db=atlas_db,
        specs=[source],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    load_id = str(snap.output_ref["load_id"])

    base_row: dict[str, object] = {
        "id": source.source_id,
        "status": "Available",
        "grader_type": "script",
        "task_count": 1,
        "grading_environment": {
            "assessed_tasks": 1,
            "required_counts": {"in_process": 1},
            "declared_counts": {"in_process": 1},
            "status_counts": {"assessed": 1},
            "reason_counts": {},
            "evidence_url": "s3://bucket/tasks.parquet",
        },
        "filtration": {"population_count": 1, "admitted_count": 1, "excluded_count": 0},
        "result": "GOOD",
        "issue_rate": 0.0,
        "assessment": {"status": "complete"},
    }
    base_row.update(bad_row_patch)

    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            return 200, json.dumps({"sources": [base_row]}).encode("utf-8")
        if url.endswith("/api/source-statuses"):
            return 200, json.dumps({"sources": [{"source_id": source.source_id, "status": "Available"}]}).encode("utf-8")
        return 200, b"{}"

    with pytest.raises(CompatProbeFailedError, match=expected_error_fragment):
        run_compat_probe(
            storage_root=".",
            db=atlas_db,
            store=object_store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=FakeEphemeralServerFactory(),
            api_prober=HttpApiProber(http_get=_fake_get),
            playwright=FakePlaywrightRunner(),
            load_id=load_id,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha,
        )


def test_playwright_smoke_fails_on_pending_grader_or_not_measured_grading_chips() -> None:
    pytest.importorskip("playwright.sync_api")
    html_body = (
        "<!DOCTYPE html><html><body>"
        "<div id='metric-sources'>1</div>"
        "<div id='metric-examples'>10</div>"
        "<div id='metric-quality'>—</div>"
        "<div id='origin-tabs'>All (1)</div>"
        "<div id='visible-count'>1</div>"
        "<table><tbody id='rows'>"
        "<tr><td>src/a</td><td class='grader-cell'>Pending</td><td class='grading-chips'>NOT MEASURED</td></tr>"
        "</tbody></table>"
        "</body></html>"
    ).encode()

    class _BadChipsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_body)))
            self.end_headers()
            self.wfile.write(html_body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BadChipsHandler)
    host, port = httpd.server_address[:2]
    host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        report = HeadlessPlaywrightSmokeRunner().run_smoke(
            base_url=f"http://{host_str}:{port}",
            routes=["/"],
        )
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)

    assert report.ok is False
    assert any(".grader-cell" in b and "Pending" in b for b in report.error_banners)
    assert any(".grading-chips" in b and "NOT MEASURED" in b for b in report.error_banners)
