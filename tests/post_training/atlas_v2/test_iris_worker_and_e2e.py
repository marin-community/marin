# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Multi-source E2E tests for Iris worker entrypoint, real origin/main converter+grader, and release pipeline."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from experiments.post_training.atlas_v2.adapters.daytona_env import ConcurrentRuntimeControlExecutor
from experiments.post_training.atlas_v2.adapters.main_converter import (
    MainRecipeRowConverter,
    MainTaskGraderBackend,
)
from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.source_specs import (
    convert_rl_data_source,
    declaration_license_ids,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.iris_worker import main as iris_worker_cli
from experiments.post_training.atlas_v2.iris_worker import run_iris_ingest_worker
from experiments.post_training.atlas_v2.models import (
    ControlMode,
    EnvSpec,
    PromotionBlockedError,
    SourceStatus,
    StageName,
    TaskSpec,
    TriageClassification,
)
from experiments.post_training.atlas_v2.runner import (
    PerSourceDeps,
    ReleaseDeps,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher
from experiments.post_training.atlas_v2.stages.commit_db import git_is_ancestor
from experiments.post_training.atlas_v2.stages.decontaminate import LocalSmokeDecontaminator
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    ControlRunResult,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from tests.post_training.atlas_v2.support import (
    FakeEnvBuilder,
    FakePlaywrightRunner,
    FakeQcJudge,
    FakeTriageJudge,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)


class _HybridRuntimeRunner:
    """Runs real verifyit MainTaskGraderBackend for recipe tasks and a toggleable infra failure for container tasks."""

    def __init__(self, *, fail_container_infra: bool) -> None:
        self._real = ConcurrentRuntimeControlExecutor(MainTaskGraderBackend())
        self.fail_container_infra = fail_container_infra

    def run_controls(
        self,
        *,
        tasks: list[TaskSpec],
        env_output: dict[str, Any],
        backend: str,
        control_mode: ControlMode,
        max_concurrency: int,
    ) -> ControlRunResult:
        if any("taskcompendium_spec" in t.grader_config for t in tasks):
            return self._real.run_controls(
                tasks=tasks,
                env_output=env_output,
                backend=backend,
                control_mode=control_mode,
                max_concurrency=max_concurrency,
            )
        if self.fail_container_infra:
            return ControlRunResult(
                controls_tested=len(tasks),
                noop_false_positives=0,
                oracle_tested=len(tasks),
                oracle_pass_rate=0.0,
                failures=[
                    ControlFailure(
                        task_id=tasks[0].task_id,
                        control_kind="infra",
                        reward=None,
                        exit_code=137,
                        stderr="daytona sandbox quota exceeded",
                    )
                ],
            )
        return ControlRunResult(
            controls_tested=len(tasks),
            noop_false_positives=0,
            oracle_tested=len(tasks),
            oracle_pass_rate=1.0,
        )


def test_iris_worker_multi_source_e2e_resume_and_release_pipeline(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    tmp_path: Path,
) -> None:
    sha = "a" * 40
    skyrl_sources = {s.info.id: s for s in skyrl_math.sources()}
    numina_raw = skyrl_sources["AI-MO:numina_math"]
    banned_raw = next(s for sid, s in sorted(skyrl_sources.items()) if sid != "AI-MO:numina_math")

    numina_spec = convert_rl_data_source(numina_raw, spec_commit_sha=sha)
    banned_spec = convert_rl_data_source(banned_raw, spec_commit_sha=sha)
    container_spec = make_source(
        source_id="org/container-infra-resume",
        repo="org/container-infra-resume",
        spec_commit_sha=sha,
        env_spec=EnvSpec(
            name="container-env",
            version="v1",
            dockerfile="FROM python:3.12-slim\nRUN echo ready",
            declared_startup_timeout=60.0,
        ),
    )

    numina_fixture = tmp_path / "numina_fixture"
    numina_fixture.mkdir()
    LocalObjectStore(numina_fixture).write_parquet_immutable(
        "tasks.parquet",
        [
            {
                "problem": "What is 6 * 7?",
                "answer": "42",
                "solution": r"\boxed{42}",
                "problem_type": "Algebra",
                "question_type": "math-word-problem",
                "source": "amc",
            }
        ],
    )
    container_fixture = tmp_path / "container_fixture"
    write_jsonl_fixture(
        container_fixture,
        [
            {
                "task_id": "c1",
                "prompt": "Run unit test in container",
                "reference_solution": "ok",
                "dockerfile": "FROM python:3.12-slim\nRUN echo ready",
                "declared_startup_timeout": 60.0,
            }
        ],
    )

    runtime_runner = _HybridRuntimeRunner(fail_container_infra=True)
    deps = PerSourceDeps(
        storage_root=".",
        store=object_store,
        license_fetcher=StaticLicenseFetcher(
            {
                numina_spec.upstream.repo: declaration_license_ids(numina_raw),
                banned_spec.upstream.repo: ("CC-BY-NC-4.0",),
                container_spec.upstream.repo: ("MIT",),
            }
        ),
        upstream_fetcher=LocalDirectoryUpstreamFetcher(
            {
                numina_spec.upstream.repo: numina_fixture,
                container_spec.upstream.repo: container_fixture,
            }
        ),
        env_builder=FakeEnvBuilder(),
        runtime_runner=runtime_runner,
        triage_judge=FakeTriageJudge(
            default_classification=TriageClassification.INFRA_OR_NON_SOURCE,
            signature="daytona-quota",
        ),
        qc_judge=FakeQcJudge(),
        decontaminator=LocalSmokeDecontaminator(),
        git_ancestor_fn=lambda a, b: True,
        row_converter=MainRecipeRowConverter({numina_spec.source_id: numina_raw}),
    )

    specs = [numina_spec, banned_spec, container_spec]
    report_uri = "s3://marin-us-east-02a/marin/rl-data/atlas/reports/worker-run-1.json"
    report_1, _ = run_iris_ingest_worker(
        db=atlas_db,
        deps=deps,
        specs=specs,
        stage_commit_sha=sha,
        main_commit_sha=sha,
        iris_job_id="iris-job-test-001",
        report_uri=report_uri,
    )

    assert report_1.iris_job_id == "iris-job-test-001"
    assert report_1.source_statuses[numina_spec.source_id] == SourceStatus.AVAILABLE.value
    assert report_1.source_statuses[banned_spec.source_id] == SourceStatus.EXCLUDED.value
    assert report_1.source_statuses[container_spec.source_id] == SourceStatus.PENDING.value
    assert list(atlas_db.get_valid_receipts(banned_spec.source_id).keys()) == [StageName.LICENSE_CHECK]
    assert len(report_1.action_list) == 1
    assert report_1.action_list[0].signature == "daytona-quota"
    assert report_1.report_uri == report_uri
    assert report_1.report_sha256 is not None
    stored_report = object_store.read_json_verified(report_uri, report_1.report_sha256)
    assert stored_report["iris_job_id"] == "iris-job-test-001"

    # Fix the transient infra failure and re-run: container source resumes directly at Stage 6.
    runtime_runner.fail_container_infra = False
    report_2, _ = run_iris_ingest_worker(
        db=atlas_db,
        deps=deps,
        specs=specs,
        stage_commit_sha=sha,
        main_commit_sha=sha,
        iris_job_id="iris-job-test-002",
    )

    assert report_2.executed_stages[numina_spec.source_id] == []
    assert report_2.executed_stages[banned_spec.source_id] == []
    assert report_2.executed_stages[container_spec.source_id] == [
        StageName.RUNTIME_CHECK.value,
        StageName.QC_REVIEW.value,
        StageName.DECONTAMINATE.value,
        StageName.COMMIT_DB.value,
    ]
    assert report_2.source_statuses[container_spec.source_id] == SourceStatus.AVAILABLE.value
    assert report_2.action_list == []

    # Release pipeline over the resulting multi-status catalog (2 Available, 1 Excluded).
    rel = run_release_pipeline(
        db=atlas_db,
        deps=ReleaseDeps(
            storage_root=".",
            store=object_store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=LocalAtlasServerFactory(atlas_db),
            api_prober=HttpApiProber(),
            playwright=FakePlaywrightRunner(),
        ),
        specs=specs,
        main_commit_sha=sha,
        stage_commit_sha=sha,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None and current.load_id == rel.load_id
    assert rel.snapshot_receipt.output_ref["available_sources"] == 2
    assert rel.snapshot_receipt.output_ref["excluded_sources"] == 1


def test_iris_worker_cli_dry_run_captures_env_job_id(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "numina_cli_fixture"
    fixture_dir.mkdir()
    LocalObjectStore(fixture_dir).write_parquet_immutable(
        "tasks.parquet",
        [
            {
                "problem": "What is 10 + 15?",
                "answer": "25",
                "solution": r"\boxed{25}",
                "problem_type": "Algebra",
                "question_type": "math-word-problem",
                "source": "amc",
            }
        ],
    )
    store_root = tmp_path / "store"
    report_uri = "reports/cli-worker-report.json"

    runner = CliRunner()
    res = runner.invoke(
        iris_worker_cli,
        [
            "--source",
            "AI-MO:numina_math",
            "--storage-root",
            str(store_root),
            "--fixture-dir",
            str(fixture_dir),
            "--report-uri",
            report_uri,
            "--dry-run",
        ],
        env={"IRIS_JOB_ID": "iris-env-42"},
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["iris_job_id"] == "iris-env-42"
    assert payload["source_statuses"] == {"AI-MO:numina_math": "Available"}
    assert len(payload["executed_stages"]["AI-MO:numina_math"]) == 9
    assert payload["report_uri"] == report_uri
    assert payload["report_sha256"] is not None
    stored = LocalObjectStore(store_root).read_json_verified(report_uri, payload["report_sha256"])
    assert stored["iris_job_id"] == "iris-env-42"


def _init_git_repo_with_branch(repo_dir: Path) -> tuple[str, str]:
    """Create a real git repo with origin/main and a worker branch commit ahead of it."""
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo_dir, check=True)
    commit = [
        "git",
        "-c",
        "user.name=Atlas Test",
        "-c",
        "user.email=atlas-test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
    ]
    subprocess.run([*commit, "--allow-empty", "-m", "main"], cwd=repo_dir, check=True)
    main_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", main_sha], cwd=repo_dir, check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "benfeuer/worker-branch"], cwd=repo_dir, check=True)
    subprocess.run([*commit, "--allow-empty", "-m", "worker branch commit"], cwd=repo_dir, check=True)
    branch_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    return main_sha, branch_sha


def test_production_worker_rejects_spec_commit_not_on_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_sha, branch_sha = _init_git_repo_with_branch(tmp_path)
    monkeypatch.chdir(tmp_path)

    db_path = tmp_path / "atlas.db"
    result = CliRunner().invoke(
        iris_worker_cli,
        [
            "--source",
            "AI-MO:numina_math",
            "--dsn",
            str(db_path),
            "--storage-root",
            str(tmp_path / "store"),
            "--decon-keys-path",
            str(tmp_path / "keys"),
            "--spec-commit-sha",
            branch_sha,
        ],
    )

    assert result.exit_code == 2
    assert branch_sha[:10] in result.output and main_sha[:10] in result.output
    assert not db_path.exists()


def test_branch_worker_commits_when_spec_commit_is_on_main_and_records_worker_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_sha, branch_sha = _init_git_repo_with_branch(tmp_path)
    monkeypatch.chdir(tmp_path)

    fixture_dir = tmp_path / "fixtures"
    write_jsonl_fixture(fixture_dir, [{"id": "t1", "prompt": "1+1?", "answer": "2"}])
    db = LocalAtlasDb(str(tmp_path / "atlas.db"))
    store = LocalObjectStore(tmp_path / "store")
    spec = make_source(source_id="demo/on-main", repo="demo/on-main", spec_commit_sha=main_sha)
    deps = replace(
        make_per_source_deps(
            store=store,
            fixtures_by_repo={"demo/on-main": fixture_dir},
            licenses_by_repo={"demo/on-main": ("MIT",)},
        ),
        git_ancestor_fn=git_is_ancestor,
    )

    report, _ = run_iris_ingest_worker(
        db=db,
        deps=deps,
        specs=[spec],
        stage_commit_sha=branch_sha,
        spec_commit_sha=main_sha,
        worker_branch="benfeuer/worker-branch",
        main_commit_sha=main_sha,
    )

    assert report.source_statuses == {"demo/on-main": "Available"}
    assert report.stage_commit_sha == branch_sha
    assert report.spec_commit_sha == main_sha
    assert report.worker_branch == "benfeuer/worker-branch"
    receipts = db.get_valid_receipts("demo/on-main")
    assert len(receipts) == 9
    for receipt in receipts.values():
        assert receipt.stage_commit_sha == branch_sha
        assert receipt.output_ref["worker_commit_sha"] == branch_sha
        assert receipt.output_ref["worker_branch"] == "benfeuer/worker-branch"


def test_commit_db_refuses_spec_commit_not_on_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_sha, branch_sha = _init_git_repo_with_branch(tmp_path)
    monkeypatch.chdir(tmp_path)

    fixture_dir = tmp_path / "fixtures"
    write_jsonl_fixture(fixture_dir, [{"id": "t1", "prompt": "1+1?", "answer": "2"}])
    db = LocalAtlasDb(str(tmp_path / "atlas.db"))
    store = LocalObjectStore(tmp_path / "store")
    spec = make_source(source_id="demo/off-main", repo="demo/off-main", spec_commit_sha=branch_sha)
    deps = replace(
        make_per_source_deps(
            store=store,
            fixtures_by_repo={"demo/off-main": fixture_dir},
            licenses_by_repo={"demo/off-main": ("MIT",)},
        ),
        git_ancestor_fn=git_is_ancestor,
    )

    with pytest.raises(PromotionBlockedError, match="not an ancestor of origin/main"):
        run_iris_ingest_worker(
            db=db,
            deps=deps,
            specs=[spec],
            stage_commit_sha=branch_sha,
            spec_commit_sha=branch_sha,
            worker_branch="benfeuer/worker-branch",
            main_commit_sha=main_sha,
        )

    row = db.get_registry_row("demo/off-main")
    assert row is not None and row.status != SourceStatus.AVAILABLE
