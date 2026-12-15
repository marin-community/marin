# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for real localhost HTTP compat_probe, origin/main E2E, and snapshot immutability."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner

from experiments.post_training.atlas_v2.adapters.marina_release import (
    DistMeasurementAssetValidator,
    HeadlessPlaywrightSmokeRunner,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.clean_room import (
    LiveSourceSnapshot,
    recreate_catalog_clean_room,
)
from experiments.post_training.atlas_v2.cli import cli
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    CompatProbeFailedError,
    InfraActionItem,
    PostFlipSmokeFailedError,
    ReleaseStageName,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.projection import (
    project_api_assessment,
    project_api_sources,
    project_api_status,
)
from experiments.post_training.atlas_v2.release.compat_probe import run_compat_probe
from experiments.post_training.atlas_v2.release.flip_live import run_flip_live
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import (
    ReleaseDeps,
    run_batch_pipeline,
    run_release_pipeline,
)
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from tests.post_training.atlas_v2.support import (
    FakeEphemeralServerFactory,
    FakePlaywrightRunner,
    make_per_source_deps,
    write_jsonl_fixture,
)


def test_snapshot_rekeys_when_only_open_actions_change(atlas_db: LocalAtlasDb) -> None:
    source_id = "src/pending"
    with atlas_db.transaction() as tx:
        tx.upsert_registry_status(source_id=source_id, status=SourceStatus.PENDING)
    sha = "a" * 40
    old = run_snapshot_db(
        db=atlas_db, specs=[], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )
    with atlas_db.transaction() as tx:
        tx.record_ingest_action_items(
            run_id=uuid4(),
            source_id=source_id,
            stage=StageName.RUNTIME_CHECK,
            items=[InfraActionItem("worker-capacity", "Workers unavailable", 3)],
            evidence_uri="file:///runtime-report.json",
            evidence_sha256="b" * 64,
        )

    updated = run_snapshot_db(
        db=atlas_db, specs=[], run_id=uuid4(), iris_job_id=None, stage_commit_sha=sha, main_commit_sha=sha
    )

    assert old.load_id != updated.load_id
    assert project_api_status(atlas_db, old.load_id)["open_action_list"] == []
    (action,) = project_api_status(atlas_db, updated.load_id)["open_action_list"]
    assert action["signature"] == "worker-capacity"
    assert action["affected_sources"] == [source_id]
    assert action["total_affected_tasks"] == 3


def test_real_localhost_http_release_pipeline_and_snapshot_immutability(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    census = {
        "assessed_tasks": 250,
        "required_counts": {"in_process": 250},
        "declared_counts": {"in_process": 250},
        "status_counts": {"assessed": 250},
        "reason_counts": {},
        "evidence_url": "s3://marin-us-east-02a/marin/rl-data/atlas/deduped/src-avail-1/tasks.parquet",
    }
    snapshots = [
        LiveSourceSnapshot(
            source_id="src/avail-1",
            status=SourceStatus.AVAILABLE,
            task_count=250,
            grading_environment=census,
        ),
        LiveSourceSnapshot(
            source_id="src/avail-2",
            status=SourceStatus.AVAILABLE,
            task_count=150,
            grading_environment={
                "assessed_tasks": 150,
                "required_counts": {"in_process": 150},
                "declared_counts": {"in_process": 150},
                "status_counts": {"assessed": 150},
                "reason_counts": {},
                "evidence_url": "s3://marin-us-east-02a/marin/rl-data/atlas/deduped/src-avail-2/tasks.parquet",
            },
        ),
        LiveSourceSnapshot(source_id="src/excl-1", status=SourceStatus.EXCLUDED, primary_exclusion_reason="license-ban"),
        LiveSourceSnapshot(source_id="src/pend-1", status=SourceStatus.PENDING, stage_label="Intake queued"),
        LiveSourceSnapshot(
            source_id="src/depr-1",
            status=SourceStatus.DEPRECATED,
            replacement_source_id="src/avail-1",
            task_count=100,
        ),
    ]
    recreate_catalog_clean_room(db=atlas_db, snapshots=snapshots)

    dist_dir = Path("infra/marina/apps/rl_data_catalog/dist")
    release_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
    )

    rel_1 = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[],
        main_commit_sha="1" * 40,
        stage_commit_sha="1" * 40,
    )
    current = atlas_db.get_atlas_current()
    assert current is not None and current.load_id == rel_1.load_id

    # Mutating the registry AFTER snapshot must NOT alter projections of rel_1.load_id!
    with atlas_db.transaction() as tx:
        tx.set_source_status("src/excl-1", SourceStatus.EXCLUDED, exclusion_reason="grader-broken")
    projected_status = project_api_status(atlas_db, rel_1.load_id)
    assert projected_status["excluded_by_reason"] == {"license-ban": 1}
    projected_sources = {s["id"]: s for s in project_api_sources(atlas_db, rel_1.load_id)["sources"]}
    assert projected_sources["src/excl-1"]["exclusion_reason"] == "license-ban"

    # A subsequent release failing post-flip Playwright smoke rolls back cleanly to rel_1.load_id.
    bad_live_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(dist_dir),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(fail_on_prefix="https://atlas.oa.dev"),
    )
    with pytest.raises(PostFlipSmokeFailedError):
        run_release_pipeline(
            db=atlas_db,
            deps=bad_live_deps,
            specs=[],
            main_commit_sha="2" * 40,
            stage_commit_sha="2" * 40,
        )

    rolled = atlas_db.get_atlas_current()
    assert rolled is not None and rolled.load_id == rel_1.load_id


def test_real_origin_main_source_end_to_end_through_real_http_compat_probe(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    real_raw = skyrl_math.sources()[0]
    sha = "a" * 40
    spec = convert_rl_data_source(real_raw, spec_commit_sha=sha)

    fixture_dir = tmp_path / "real_fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    if spec.converter.source_format.value == "parquet":
        store_tmp = LocalObjectStore(fixture_dir)
        store_tmp.write_parquet_immutable(
            "tasks.parquet",
            [{"task_id": "t1", "prompt": "Solve 6 * 7", "answer": "42", "reference_solution": "42"}],
        )
    else:
        write_jsonl_fixture(
            fixture_dir,
            [{"task_id": "t1", "prompt": "Solve 6 * 7", "answer": "42", "reference_solution": "42"}],
        )

    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={spec.upstream.repo: fixture_dir},
        licenses_by_repo={spec.upstream.repo: ("Apache-2.0",)},
    )
    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[spec],
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE

    release_deps = ReleaseDeps(
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
    )
    rel = run_release_pipeline(
        db=atlas_db,
        deps=release_deps,
        specs=[spec],
        main_commit_sha=sha,
        stage_commit_sha=sha,
    )
    assert atlas_db.get_atlas_current() is not None
    assert rel.snapshot_receipt.output_ref["available_sources"] == 1


def test_cli_run_source_end_to_end() -> None:
    runner = CliRunner()
    res = runner.invoke(cli, ["run-source", "--source", "AI-MO:numina_math", "--no-playwright"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["source_id"] == "AI-MO:numina_math"
    assert payload["final_status"] == "Available"
    assert len(payload["executed_stages"]) == 9
    assert payload["compat_probe_routes"] == ["/", "/status.html", "/difficulty.html", "/curriculum.html"]


def _make_missing_source_http_get(
    *,
    sources_ids: list[str],
    status_available_ids: list[str],
    filtration_by_id: dict[str, dict[str, int | None] | None] | None = None,
):
    default_filtration = {"population_count": 100, "admitted_count": 100, "excluded_count": 0}

    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            rows = []
            for sid in sources_ids:
                row: dict[str, object] = {
                    "id": sid,
                    "status": "Available",
                    "grader_type": "script",
                    "task_count": 100,
                    "grading_environment": {
                        "shared_vs_separate_grader": "shared",
                        "required_counts": {"shared": 100},
                        "status_counts": {"Available": 100},
                    },
                }
                if filtration_by_id is not None and sid in filtration_by_id:
                    if filtration_by_id[sid] is not None:
                        row["filtration"] = filtration_by_id[sid]
                else:
                    row["filtration"] = default_filtration
                rows.append(row)
            return 200, json.dumps({"sources": rows}).encode("utf-8")
        if url.endswith("/api/source-statuses"):
            return (
                200,
                json.dumps(
                    {"sources": [{"source_id": sid, "status": "Available"} for sid in status_available_ids]}
                ).encode("utf-8"),
            )
        return 200, b"{}"

    return _fake_get


def test_compat_probe_blocks_release_when_available_source_missing_from_api_sources(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    snapshots = [
        LiveSourceSnapshot(source_id="src/avail-1", status=SourceStatus.AVAILABLE, task_count=100),
        LiveSourceSnapshot(source_id="src/newly-promoted", status=SourceStatus.AVAILABLE, task_count=50),
    ]
    recreation = recreate_catalog_clean_room(db=atlas_db, snapshots=snapshots)
    load_id = recreation.load_id

    buggy_prober = HttpApiProber(
        http_get=_make_missing_source_http_get(
            sources_ids=["src/avail-1"],
            status_available_ids=["src/avail-1", "src/newly-promoted"],
        )
    )
    with pytest.raises(CompatProbeFailedError, match="src/newly-promoted"):
        run_compat_probe(
            db=atlas_db,
            store=object_store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=FakeEphemeralServerFactory(),
            api_prober=buggy_prober,
            playwright=FakePlaywrightRunner(),
            load_id=load_id,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha="a" * 40,
        )
    assert atlas_db.get_valid_release_receipt(load_id=load_id, stage=ReleaseStageName.COMPAT_PROBE) is None


@pytest.mark.parametrize("smoke_raises", [False, True])
def test_flip_live_rolls_back_when_post_flip_checks_fail(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    smoke_raises: bool,
) -> None:
    sha_v1 = "1" * 40
    sha_v2 = "2" * 40
    census_v1 = {
        "assessed_tasks": 100,
        "required_counts": {"in_process": 100},
        "declared_counts": {"in_process": 100},
        "status_counts": {"assessed": 100},
        "reason_counts": {},
        "evidence_url": "s3://marin-us-east-02a/marin/rl-data/atlas/deduped/src-avail-1/tasks.parquet",
    }
    census_v2 = {
        "assessed_tasks": 50,
        "required_counts": {"in_process": 50},
        "declared_counts": {"in_process": 50},
        "status_counts": {"assessed": 50},
        "reason_counts": {},
        "evidence_url": "s3://marin-us-east-02a/marin/rl-data/atlas/deduped/src-newly-promoted/tasks.parquet",
    }

    # Release v1 with 1 Available source cleanly.
    v1 = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[
            LiveSourceSnapshot(
                source_id="src/avail-1",
                status=SourceStatus.AVAILABLE,
                task_count=100,
                grading_environment=census_v1,
            )
        ],
        stage_commit_sha=sha_v1,
    )
    run_compat_probe(
        db=atlas_db,
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
        load_id=v1.load_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha_v1,
    )
    run_flip_live(
        db=atlas_db,
        playwright=FakePlaywrightRunner(),
        load_id=v1.load_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha_v1,
    )
    cur = atlas_db.get_atlas_current()
    assert cur is not None and cur.load_id == v1.load_id

    # Stage v2 adding a newly promoted Available source; compat_probe passes on staged server.
    v2 = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[
            LiveSourceSnapshot(
                source_id="src/newly-promoted",
                status=SourceStatus.AVAILABLE,
                task_count=50,
                grading_environment=census_v2,
            ),
        ],
        stage_commit_sha=sha_v2,
    )
    run_compat_probe(
        db=atlas_db,
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
        server_factory=LocalAtlasServerFactory(atlas_db),
        api_prober=HttpApiProber(),
        playwright=FakePlaywrightRunner(),
        load_id=v2.load_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha_v2,
    )

    # Post-flip live API omits src/newly-promoted from /api/sources -> must roll back to v1!
    buggy_live_prober = HttpApiProber(
        http_get=_make_missing_source_http_get(
            sources_ids=["src/avail-1"],
            status_available_ids=["src/avail-1", "src/newly-promoted"],
        )
    )
    playwright = FakePlaywrightRunner()
    if smoke_raises:

        def fail_to_start(**kwargs: object) -> None:
            raise RuntimeError("browser failed to start")

        monkeypatch.setattr(playwright, "run_smoke", fail_to_start)
        expected = pytest.raises(RuntimeError, match="browser failed to start")
    else:
        expected = pytest.raises(PostFlipSmokeFailedError, match="src/newly-promoted")
    with expected:
        run_flip_live(
            db=atlas_db,
            playwright=playwright,
            api_prober=None if smoke_raises else buggy_live_prober,
            load_id=v2.load_id,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=sha_v2,
            live_base_url="http://127.0.0.1:9999",
        )

    rolled_back = atlas_db.get_atlas_current()
    assert rolled_back is not None and rolled_back.load_id == v1.load_id
    assert atlas_db.get_valid_release_receipt(load_id=v2.load_id, stage=ReleaseStageName.FLIP_LIVE) is None


def test_compat_probe_blocks_when_available_source_has_null_filtration_fields(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    recreation = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[LiveSourceSnapshot(source_id="src/avail-null-filt", status=SourceStatus.AVAILABLE, task_count=10)],
    )
    buggy_prober = HttpApiProber(
        http_get=_make_missing_source_http_get(
            sources_ids=["src/avail-null-filt"],
            status_available_ids=["src/avail-null-filt"],
            filtration_by_id={
                "src/avail-null-filt": {
                    "population_count": None,
                    "admitted_count": 10,
                    "excluded_count": None,
                }
            },
        )
    )
    with pytest.raises(CompatProbeFailedError, match="filtration"):
        run_compat_probe(
            db=atlas_db,
            store=object_store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=FakeEphemeralServerFactory(),
            api_prober=buggy_prober,
            playwright=FakePlaywrightRunner(),
            load_id=recreation.load_id,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha="b" * 40,
        )


def test_playwright_smoke_fails_on_nan_or_undefined_main_view_metrics() -> None:
    pytest.importorskip("playwright.sync_api")
    html_body = (
        b"<!DOCTYPE html><html><body>"
        b"<div id='metric-sources'>42</div>"
        b"<div id='metric-examples'>NaN</div>"
        b"<div id='metric-quality'>100%</div>"
        b"<div id='origin-tabs'>All (42)</div>"
        b"<div id='visible-count'>undefined</div>"
        b"<table><tbody><tr><td>src/a</td></tr></tbody></table>"
        b"</body></html>"
    )

    class _BadMetricsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_body)))
            self.end_headers()
            self.wfile.write(html_body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BadMetricsHandler)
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
    assert any("#metric-examples" in b and "NaN" in b for b in report.error_banners)
    assert any("#visible-count" in b and "undefined" in b for b in report.error_banners)


def test_projection_never_advertises_unbacked_completed_assessment(atlas_db: LocalAtlasDb) -> None:
    recreation = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[
            LiveSourceSnapshot(
                source_id="TaskTrove:tasktrove-nl2bash-rebuilt-v1",
                status=SourceStatus.AVAILABLE,
                task_count=42,
            ),
            LiveSourceSnapshot(
                source_id="TaskTrove:pending-unassessed",
                status=SourceStatus.PENDING,
                pending_reasons=("runtime-pending",),
                task_count=10,
            ),
        ],
    )
    rows = {r["id"]: r for r in project_api_sources(atlas_db, recreation.load_id)["sources"]}
    avail = rows["TaskTrove:tasktrove-nl2bash-rebuilt-v1"]
    assert avail["result"] == "GOOD"
    assert avail["issue_rate"] == 0.0
    assert avail["assessment"]["status"] == "complete"
    served = project_api_assessment(atlas_db, recreation.load_id, "TaskTrove:tasktrove-nl2bash-rebuilt-v1")
    assert served["result"] == "GOOD"

    pending = rows["TaskTrove:pending-unassessed"]
    assert pending["result"] is None
    assert pending["issue_rate"] is None
    assert pending["assessment"] == {"status": "pending"}
    with pytest.raises(KeyError, match="No assessment available"):
        project_api_assessment(atlas_db, recreation.load_id, "TaskTrove:pending-unassessed")


@pytest.mark.parametrize(
    "extra_fields",
    [
        {"assessment": {"status": "complete"}, "result": "GOOD", "issue_rate": 0.0},
        {"assessment": {"status": "complete"}},
        {"result": "GOOD", "assessment": {"status": "pending"}},
    ],
)
def test_compat_probe_blocks_when_advertised_assessment_returns_404(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    extra_fields: dict[str, object],
) -> None:
    sid = "TaskTrove:tasktrove-nl2bash-rebuilt-v1"
    recreation = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[LiveSourceSnapshot(source_id=sid, status=SourceStatus.AVAILABLE, task_count=42)],
    )
    requested_assessment_urls: list[str] = []

    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            row: dict[str, object] = {
                "id": sid,
                "status": "Available",
                "grader_type": "script",
                "task_count": 42,
                "filtration": {"population_count": 42, "admitted_count": 42, "excluded_count": 0},
                "grading_environment": {
                    "shared_vs_separate_grader": "shared",
                    "required_counts": {"shared": 42},
                    "status_counts": {"Available": 42},
                },
                **extra_fields,
            }
            return 200, json.dumps({"sources": [row]}).encode("utf-8")
        if url.endswith("/api/source-statuses"):
            return 200, json.dumps({"sources": [{"source_id": sid, "status": "Available"}]}).encode("utf-8")
        if "/api/assessment?" in url:
            requested_assessment_urls.append(url)
            return 404, json.dumps({"error": "Assessment unavailable"}).encode("utf-8")
        return 200, b"{}"

    with pytest.raises(CompatProbeFailedError, match=r"/api/assessment\?source_id=.*HTTP 404"):
        run_compat_probe(
            db=atlas_db,
            store=object_store,
            asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
            server_factory=FakeEphemeralServerFactory(),
            api_prober=HttpApiProber(http_get=_fake_get),
            playwright=FakePlaywrightRunner(),
            load_id=recreation.load_id,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha="c" * 40,
        )

    assert len(requested_assessment_urls) == 1
    assert "source_id=TaskTrove%3Atasktrove-nl2bash-rebuilt-v1" in requested_assessment_urls[0]


def test_compat_probe_passes_when_advertised_assessment_returns_200(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    sid = "TaskTrove:tasktrove-nl2bash-rebuilt-v1"
    recreation = recreate_catalog_clean_room(
        db=atlas_db,
        snapshots=[LiveSourceSnapshot(source_id=sid, status=SourceStatus.AVAILABLE, task_count=42)],
    )

    def _fake_get(url: str) -> tuple[int, bytes]:
        if url.endswith("/api/sources"):
            row: dict[str, object] = {
                "id": sid,
                "status": "Available",
                "grader_type": "script",
                "task_count": 42,
                "filtration": {"population_count": 42, "admitted_count": 42, "excluded_count": 0},
                "grading_environment": {
                    "shared_vs_separate_grader": "shared",
                    "required_counts": {"shared": 42},
                    "status_counts": {"Available": 42},
                },
                "result": "GOOD",
                "issue_rate": 0.0,
                "assessment": {"status": "complete"},
            }
            return 200, json.dumps({"sources": [row]}).encode("utf-8")
        if url.endswith("/api/source-statuses"):
            return 200, json.dumps({"sources": [{"source_id": sid, "status": "Available"}]}).encode("utf-8")
        if "/api/assessment?source_id=TaskTrove%3Atasktrove-nl2bash-rebuilt-v1" in url:
            return 200, json.dumps({"source": sid, "report": {"scope": "admitted"}}).encode("utf-8")
        return 200, b"{}"

    receipt = run_compat_probe(
        db=atlas_db,
        store=object_store,
        asset_validator=DistMeasurementAssetValidator(Path("infra/marina/apps/rl_data_catalog/dist")),
        server_factory=FakeEphemeralServerFactory(),
        api_prober=HttpApiProber(http_get=_fake_get),
        playwright=FakePlaywrightRunner(),
        load_id=recreation.load_id,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="d" * 40,
    )
    assert receipt.stage == ReleaseStageName.COMPAT_PROBE
