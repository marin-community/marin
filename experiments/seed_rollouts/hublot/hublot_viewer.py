#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone Hublot viewer for #155 seed-task rollouts (non-agentic + agentic).

Hosted in an in-region cw-rno2a Iris task behind the authenticated Iris proxy
(https://iris.oa.dev/proxy/benfeuer.hublot-155.hublot-155/). Incrementally indexes
non-agentic and agentic rollout parquets and shard ledgers from s3://marin-rno2a
into a local SQLite metadata store and reads full transcripts on demand.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import Namespace
from pydantic import BaseModel, Field
from rigging.connect import proxy_path
from rigging.port_lease import allocate_tcp_port

from experiments.seed_rollouts.hublot.checklist import STALE_AFTER, Checklist, checklist_payload
from experiments.seed_rollouts.hublot.store import (
    DEFAULT_AGENTIC_ROOT,
    DEFAULT_NONAGENTIC_ROOT,
    SeedRolloutStore,
    extract_inline_thinking,
    parse_transcript,
)

logger = logging.getLogger("hublot155")
NO_STORE = {"Cache-Control": "no-store"}
MAX_COVERAGE_KEYS = 4096


class TaskCoverageRequest(BaseModel):
    teacher: Annotated[str, Field(min_length=1, max_length=128)]
    keys: Annotated[list[Annotated[str, Field(min_length=1, max_length=512)]], Field(max_length=MAX_COVERAGE_KEYS)]


def create_app(store: SeedRolloutStore, dist_dir: Path, *, checklist: Checklist | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if checklist is not None:
            checklist.start()
        try:
            yield
        finally:
            if checklist is not None:
                checklist.close()

    app = FastAPI(title="Hublot #155 Seed-Task Rollouts", openapi_url=None, lifespan=lifespan)

    @app.get("/api/checklist")
    def get_checklist(mode: Literal["all", "chat", "agentic"] = "all", include_shards: bool = False) -> JSONResponse:
        view = checklist.display() if checklist is not None else None
        return JSONResponse(checklist_payload(view, mode, include_shards=include_shards), headers=NO_STORE)

    @app.get("/api/checklist/source")
    def get_checklist_source() -> JSONResponse:
        live = checklist.read_source() if checklist is not None else None
        return JSONResponse(checklist_payload(live, "all", include_shards=True), headers=NO_STORE)

    @app.get("/api/health")
    def get_health() -> JSONResponse:
        payload = store.get_health()
        payload["dist_ready"] = (dist_dir / "index.html").exists()
        return JSONResponse(payload, headers=NO_STORE)

    @app.get("/api/overview")
    def get_overview(mode: Literal["all", "chat", "agentic"] = "all") -> JSONResponse:
        return JSONResponse(store.get_overview(mode=mode), headers=NO_STORE)

    @app.get("/api/teacher-matrix")
    def get_teacher_matrix() -> JSONResponse:
        matrix = store.get_teacher_matrix()
        published = checklist_payload(checklist.display() if checklist is not None else None, "all")
        shard_counts = published.get("sources")
        for row in matrix["excluded_sft_only"]:
            row["excluded_shards"] = shard_counts.get(row["source"], {}).get("excluded", 0) if shard_counts else None
        return JSONResponse(matrix, headers=NO_STORE)

    @app.post("/api/task-coverage")
    def get_task_coverage(request: TaskCoverageRequest) -> JSONResponse:
        refresh = store.status_dict()["last_refresh_at"]
        if refresh is None:
            return JSONResponse(
                {"error": "Hublot has not completed an index refresh."}, status_code=503, headers=NO_STORE
            )
        return JSONResponse(
            {"indexed_keys": store.indexed_task_keys(request.teacher, request.keys), "refreshed_at": refresh},
            headers=NO_STORE,
        )

    @app.get("/api/claimable-agentic-shards")
    def get_claimable_agentic_shards(
        teacher: Annotated[str, Query(min_length=1, max_length=128)],
        manifest_version: Annotated[int, Query(ge=1)],
    ) -> JSONResponse:
        refresh = store.status_dict()["last_refresh_at"]
        read = checklist.display() if checklist is not None else None
        if refresh is None or read is None or time.time() - read.as_of > STALE_AFTER:
            return JSONResponse(
                {"error": "The canonical checklist is unavailable or stale."}, status_code=503, headers=NO_STORE
            )
        remaining = {
            shard_id: "not_started" if shard.state == "unstarted" else shard.state
            for shard_id, shard in read.shards.items()
            if shard.teacher == teacher and shard.mode == "agentic" and shard.state in {"partial", "unstarted"}
        }
        return JSONResponse(
            {"shards": store.claimable_agentic_shards(teacher, manifest_version, remaining), "refreshed_at": refresh},
            headers=NO_STORE,
        )

    @app.get("/api/tasks")
    def get_tasks(
        q: str = Query("", max_length=512),
        teacher: str = "all",
        source: str = "all",
        mode: Literal["all", "chat", "agentic"] = "all",
        pass_fail: Literal["all", "pass", "fail", "ungraded", "error"] = "all",
        length_stop: Literal["all", "yes", "no"] = "all",
        sort: Literal["teachers", "task_id", "source", "completion_tokens", "turns", "length_stops"] = "teachers",
        order: Literal["asc", "desc"] = "desc",
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
    ) -> JSONResponse:
        data = store.query_tasks(
            q=q,
            teacher=teacher,
            source=source,
            mode=mode,
            pass_fail=pass_fail,
            length_stop=length_stop,
            sort=sort,
            order=order,
            offset=offset,
            limit=limit,
        )
        return JSONResponse(data, headers=NO_STORE)

    @app.get("/api/task")
    def get_task(task: str = Query(..., min_length=1, max_length=512)) -> JSONResponse:
        detail = store.get_task_detail(task)
        if detail is None:
            return JSONResponse(
                {"error": f"Task '{task}' not found in indexed rollouts."}, status_code=404, headers=NO_STORE
            )
        return JSONResponse(detail, headers=NO_STORE)

    @app.post("/api/refresh")
    def post_refresh() -> JSONResponse:
        started = store.trigger_refresh_async()
        return JSONResponse({"started": started, "refresh": store.status_dict()}, headers=NO_STORE)

    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        index_html = dist_dir / "index.html"
        if not index_html.exists():
            return HTMLResponse(
                "<!doctype html><html><body><h1>Hublot #155</h1><p>Static UI bundle missing.</p></body></html>",
                status_code=503,
                headers=NO_STORE,
            )
        return HTMLResponse(index_html.read_text(), headers=NO_STORE)

    return app


def _run_dry_run(dist_dir: Path) -> None:
    """Self-test thinking parser, SQLite indexer, and FastAPI endpoints against local fixtures."""
    from fastapi.testclient import TestClient  # noqa: PLC0415 - used only by the local self-test

    # 1. Thinking extraction unit checks.
    t1, c1, closed1 = extract_inline_thinking("<think>step 1\nstep 2</think>\nFinal answer")
    assert t1 == "step 1\nstep 2" and c1 == "Final answer" and closed1 is True

    t2, c2, closed2 = extract_inline_thinking("<think>ran out of tokens")
    assert t2 == "ran out of tokens" and c2 == "" and closed2 is False

    t3, c3, closed3 = extract_inline_thinking("prefilled thought</think>\n42")
    assert t3 == "prefilled thought" and c3 == "42" and closed3 is True

    t4, c4, closed4 = extract_inline_thinking("[THINK]mistral thought[/THINK]\nDone")
    assert t4 == "mistral thought" and c4 == "Done" and closed4 is True

    prompt_ag, msgs_ag = parse_transcript(
        json.dumps(
            [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": [{"type": "text", "text": "Fix the bug in app.py"}]},
                {
                    "role": "assistant",
                    "content": "Checking file",
                    "reasoning": "Let's read app.py first.",
                    "tool_calls": [
                        {"id": "call_1", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "print('ok')"},
            ]
        ),
        stop_reason="stop",
    )
    assert prompt_ag == "Fix the bug in app.py"
    assert msgs_ag[2]["thinking"]["status"] == "closed"
    assert msgs_ag[2]["thinking"]["text"] == "Let's read app.py first."
    assert msgs_ag[2]["tool_calls"][0]["name"] == "read_file"
    assert msgs_ag[3]["tool_call_id"] == "call_1"

    # 2. Synthetic local non-agentic + agentic parquets and state JSONs.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        na = root / "nonagentic"
        ag = root / "agentic"
        (na / "rollouts").mkdir(parents=True)
        (na / "state" / "slot1").mkdir(parents=True)
        (ag / "rollouts").mkdir(parents=True)
        (ag / "ledger").mkdir(parents=True)

        schema_cols = {
            "task_id": ["t1", "t2"],
            "pool_task_key": ["src:t1", "src:t2"],
            "source": ["TestSource/Math", "TestSource/Math"],
            "teacher_repo": ["deepseek-ai/DeepSeek-V4.1-Flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1214"],
            "teacher_revision": ["rev1", "rev1"],
            "teacher_license": ["mit", "mit"],
            "task_license": ["apache-2.0", "apache-2.0"],
            "harness": ["chat", "chat"],
            "sandbox_org": [None, None],
            "transcript": [
                json.dumps(
                    [
                        {"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "<think>2+2=4</think>\n4"},
                    ]
                ),
                json.dumps(
                    [
                        {"role": "user", "content": "Hard problem"},
                        {"role": "assistant", "content": "<think>long reasoning..."},
                    ]
                ),
            ],
            "stop_reason": ["stop", "length"],
            "prompt_tokens": [10, 15],
            "completion_tokens": [50, 32768],
            "turns": [1, 1],
            "wall_seconds": [2.0, 40.0],
            "error_class": [None, None],
            "grade": [1.0, 0.0],
            "shard_id": ["p1-test__deepseek-v4.1-flash-1214__chat__shard__000"] * 2,
            "outcome": ["graded", "graded"],
            "environment_spec": [None, None],
            "license_lineage": [None, None],
            "atlas_source_id": [None, None],
            "grader_version": [None, None],
            "run_id": ["r1", "r1"],
            "declared_disk_gb": [None, None],
            "applied_disk_gb": [None, None],
        }
        pq.write_table(
            pa.table(schema_cols),
            na / "rollouts" / "p1-test__deepseek-v4.1-flash-1214__chat__shard__000.parquet",
        )
        (na / "state" / "slot1" / "p1-test__deepseek-v4.1-flash-1214__chat__shard__000.json").write_text(
            json.dumps(
                {
                    "shard_id": "p1-test__deepseek-v4.1-flash-1214__chat__shard__000",
                    "teacher": "deepseek-v4.1-flash-1214",
                    "source": "TestSource/Math",
                    "state": "complete",
                    "rows_written": 2,
                    "completion_tokens": 32818,
                    "wall_seconds": 42.0,
                    "length_stops": 1,
                    "updated_at": "2026-12-23T12:00:00Z",
                }
            )
        )

        ag_cols = {
            **{k: [v[0]] for k, v in schema_cols.items()},
            "task_id": ["t3"],
            "pool_task_key": ["ag:t3"],
            "source": ["TestSource/Agentic"],
            "teacher_repo": ["unsloth/Muse-Spark-Open-816B-A42B-NVFP4"],
            "harness": ["opencode"],
            "sandbox_org": ["rl"],
            "transcript": [
                json.dumps(
                    [
                        {"role": "system", "content": "OpenCode"},
                        {"role": "user", "content": "Run tests"},
                        {
                            "role": "assistant",
                            "content": "Running pytest",
                            "reasoning_content": "Let's invoke bash.",
                            "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "1 passed"},
                    ]
                )
            ],
            "stop_reason": ["stop"],
            "completion_tokens": [500],
            "turns": [2],
            "wall_seconds": [10.0],
            "grade": [None],
            "shard_id": ["p1-ag__muse-spark-open-nvfp4__opencode__shard__000"],
            "outcome": ["no_grader"],
        }
        pq.write_table(
            pa.table(ag_cols),
            ag / "rollouts" / "p1-ag__muse-spark-open-nvfp4__opencode__shard__000.parquet",
        )
        (ag / "ledger" / "p1-ag__muse-spark-open-nvfp4__opencode__shard__000.json").write_text(
            json.dumps(
                {
                    "shard_id": "p1-ag__muse-spark-open-nvfp4__opencode__shard__000",
                    "teacher": "muse-spark-open-816b-a42b-nvfp4-h100",
                    "state": "complete",
                    "rows_written": 1,
                    "wall_seconds": 10.0,
                    "updated_at": "2026-12-23T12:00:00Z",
                }
            )
        )

        store = SeedRolloutStore(
            db_path=root / "index.sqlite3",
            nonagentic_root=str(na),
            agentic_root=str(ag),
            configure_s3=False,
        )
        store.refresh()
        client = TestClient(create_app(store, dist_dir))

        h = client.get("/api/health").json()
        assert h["total_rollouts"] == 3 and h["unique_tasks"] == 3, h

        ov = client.get("/api/overview").json()
        assert ov["totals"]["shards_complete"] == 2 and ov["totals"]["length_stops"] == 1, ov

        tm = client.get("/api/teacher-matrix").json()
        assert tm["min_tasks_cap"] == 500 and len(tm["sources"]) == 2, tm
        math_row = next(s for s in tm["sources"] if s["source"] == "TestSource/Math")
        ds_cell = math_row["cells"]["deepseek-v4.1-flash-1214"]
        assert ds_cell["eligible"] is True and ds_cell["mean_reward"] == 0.5, ds_cell

        tasks = client.get("/api/tasks", params={"length_stop": "yes"}).json()
        assert tasks["total_tasks"] == 1 and tasks["rows"][0]["task_id"] == "t2", tasks

        ag_tasks = client.get("/api/tasks", params={"mode": "agentic"}).json()
        assert ag_tasks["total_tasks"] == 1 and ag_tasks["rows"][0]["task_id"] == "t3", ag_tasks

        det = client.get("/api/task", params={"task": "src:t1"}).json()
        assert det["prompt"] == "What is 2+2?"
        assert det["rollouts"][0]["messages"][1]["thinking"]["text"] == "2+2=4"
        assert det["rollouts"][0]["messages"][1]["content"] == "4"

        det_ag = client.get("/api/task", params={"task": "ag:t3"}).json()
        assert det_ag["prompt"] == "Run tests"
        assert det_ag["rollouts"][0]["messages"][2]["tool_calls"][0]["name"] == "bash"

        if (dist_dir / "index.html").exists():
            r_idx = client.get("/")
            assert r_idx.status_code == 200 and "<html" in r_idx.text.lower()

    print("DRY-RUN PASSED: thinking parser, SQLite indexer, overview, filters, task detail, agentic tool calls.")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint-name", default="hublot-155", help="Iris endpoint name to register")
    parser.add_argument("--nonagentic-root", default=DEFAULT_NONAGENTIC_ROOT)
    parser.add_argument("--agentic-root", default=DEFAULT_AGENTIC_ROOT)
    parser.add_argument("--db-path", type=Path, default=Path("/tmp/hublot155_index.sqlite3"))
    parser.add_argument("--shard-sources", type=Path, default=here / "shard_sources.json")
    parser.add_argument("--grade-overlay-manifest", help="Pin an alternate grade overlay manifest for verification")
    parser.add_argument("--dist-dir", type=Path, default=here / "dist")
    parser.add_argument("--refresh-interval", type=int, default=120, help="Seconds between background S3 refreshes")
    parser.add_argument("--refresh-before-register", action="store_true", help="Refresh the index before serving")
    parser.add_argument("--dry-run", action="store_true", help="Run local self-test without Iris or S3")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.dry_run:
        _run_dry_run(args.dist_dir)
        return

    store = SeedRolloutStore(
        db_path=args.db_path,
        nonagentic_root=args.nonagentic_root,
        agentic_root=args.agentic_root,
        shard_sources_path=args.shard_sources,
        grade_overlay_manifest=args.grade_overlay_manifest,
        refresh_interval=args.refresh_interval,
        configure_s3=True,
    )
    if args.refresh_before_register:
        store.refresh()
    store.start_background_refresh()

    ctx = iris_ctx()
    job_info = get_job_info()
    assert job_info is not None and job_info.attempt_uid, "must run inside an Iris task attempt"

    port = allocate_tcp_port(job_info.ports.get(args.endpoint_name, 0))
    address = f"http://{job_info.advertise_host}:{port}"
    endpoint_id = ctx.registry.register(args.endpoint_name, address, {"job_id": ctx.job_id.to_wire()})
    endpoint_path = args.endpoint_name
    if not endpoint_path.startswith("/"):
        endpoint_path = f"/{Namespace.from_job_id(ctx.job_id)}/{endpoint_path}"
    public = proxy_path(endpoint_path)
    logger.info("Hublot #155 serving at %s (Iris proxy URL: https://iris.oa.dev%s/)", address, public)
    try:
        uvicorn.run(
            create_app(store, args.dist_dir, checklist=Checklist(store)),
            host=os.environ.get("IRIS_BIND_HOST", "0.0.0.0"),
            port=port,
            log_level="info",
        )
    finally:
        ctx.registry.unregister(endpoint_id)


if __name__ == "__main__":
    main()
