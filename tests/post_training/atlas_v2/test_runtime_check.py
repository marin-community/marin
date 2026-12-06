# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Stage 6 exit invariants, Stage 4 grader_type, and /api/sources UI chips."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

from experiments.post_training.atlas_v2.adapters.marina_release import (
    CANONICAL_GRADER_TYPES,
    DistMeasurementAssetValidator,
    HeadlessPlaywrightSmokeRunner,
    HttpApiProber,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    CompatProbeFailedError,
    GraderType,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.projection import project_api_sources
from experiments.post_training.atlas_v2.release.compat_probe import run_compat_probe
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.dedup import VALID_SHARED_VS_SEPARATE_GRADER
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    FakeEphemeralServerFactory,
    FakePlaywrightRunner,
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)


@pytest.mark.parametrize(
    ("has_reference", "expected_oracle_status"),
    [
        (True, "tested"),
        (False, "not_available"),
    ],
)
def test_stage_6_exit_emits_valid_oracle_status_controls_tested_and_canonical_grader_and_chips(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    has_reference: bool,
    expected_oracle_status: str,
) -> None:
    row: dict[str, object] = {
        "task_id": "t1",
        "prompt": "Compute 2 + 2.",
        "answer": "4",
        "grader_type": GraderType.RULE_BASED.value,
    }
    if has_reference:
        row["reference_solution"] = "4"

    fixture_dir = write_jsonl_fixture(tmp_path / f"fx_{expected_oracle_status}", [row])
    source = make_source(source_id=f"org/stage6-{expected_oracle_status}", repo=f"org/stage6-{expected_oracle_status}")
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={source.upstream.repo: fixture_dir},
        licenses_by_repo={source.upstream.repo: ("MIT",)},
    )
    sha = "1" * 40
    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    assert batch.outcomes[0].final_status == SourceStatus.AVAILABLE

    # Stage 4 dedup must emit a canonical grader_type and shared_vs_separate_grader.
    dedup_receipt = atlas_db.get_valid_receipt(source.source_id, StageName.DEDUP)
    assert dedup_receipt is not None
    assert dedup_receipt.output_ref["grader_type"] in CANONICAL_GRADER_TYPES
    assert dedup_receipt.output_ref["shared_vs_separate_grader"] in VALID_SHARED_VS_SEPARATE_GRADER

    # Stage 6 runtime_check must emit valid oracle_status and controls_tested > 0.
    rt_receipt = atlas_db.get_valid_receipt(source.source_id, StageName.RUNTIME_CHECK)
    assert rt_receipt is not None
    assert rt_receipt.output_ref["oracle_status"] == expected_oracle_status
    assert int(rt_receipt.output_ref["controls_tested"]) > 0

    # Snapshot + /api/sources must map rule_based -> script and never serve blank chips or NaN task_count.
    snap = run_snapshot_db(
        db=atlas_db,
        specs=[source],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=sha,
        main_commit_sha=sha,
    )
    load_id = str(snap.output_ref["load_id"])
    sources_payload = project_api_sources(atlas_db, load_id)
    assert len(sources_payload["sources"]) == 1
    entry = sources_payload["sources"][0]
    assert entry["grader_type"] == "script"
    assert isinstance(entry["task_count"], int) and math.isfinite(entry["task_count"])
    grading_env = entry["grading_environment"]
    assert grading_env["shared_vs_separate_grader"] in VALID_SHARED_VS_SEPARATE_GRADER
    assert grading_env["required_counts"]
    assert grading_env["status_counts"]
    filt = entry["filtration"]
    assert isinstance(filt["population_count"], int)
    assert isinstance(filt["admitted_count"], int)
    assert isinstance(filt["excluded_count"], int)


@pytest.mark.parametrize(
    ("bad_row_patch", "expected_error_fragment"),
    [
        ({"grader_type": ""}, "grader_type"),
        ({"grader_type": None}, "grader_type"),
        ({"grader_type": "Pending"}, "grader_type"),
        ({"task_count": None}, "task_count"),
        ({"filtration": {"population_count": 10, "admitted_count": None, "excluded_count": 0}}, "filtration"),
        ({"grading_environment": None}, "NOT MEASURED"),
        ({"grading_environment": {"required_counts": {}, "status_counts": {"Available": 1}}}, "NOT MEASURED"),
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
            "shared_vs_separate_grader": "shared",
            "required_counts": {"shared": 1},
            "status_counts": {"Available": 1},
        },
        "filtration": {"population_count": 1, "admitted_count": 1, "excluded_count": 0},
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
    html_body = (
        b"<!DOCTYPE html><html><body>"
        b"<div id='metric-sources'>1</div>"
        b"<div id='metric-examples'>10</div>"
        b"<div id='metric-quality'>100%</div>"
        b"<div id='origin-tabs'>All (1)</div>"
        b"<div id='visible-count'>1</div>"
        b"<table><tbody id='rows'>"
        b"<tr><td>src/a</td><td class='grader-cell'>Pending</td><td class='grading-chips'>NOT MEASURED</td></tr>"
        b"</tbody></table>"
        b"</body></html>"
    )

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
