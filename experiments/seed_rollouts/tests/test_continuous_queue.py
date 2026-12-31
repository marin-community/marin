# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest
from marin.rollouts.shard_queue import TeacherQueue

from experiments.seed_rollouts.agentic import queue_runner
from experiments.seed_rollouts.agentic.teachers import teachers


@pytest.mark.asyncio
async def test_refill_runs_the_next_shard_during_a_tail_and_packs_independently(tmp_path, monkeypatch):
    teacher = teachers()["mistral-5-flash-preview"]
    root = str(tmp_path)
    queue = TeacherQueue(root, "mistral-5-flash-preview", worker_id="continuous-test")
    region = "cw-rno2a"
    entries = []
    for sid, keys in (("first", ["fast", "tail"]), ("second", ["next"])):
        entries.append(
            {
                "shard_id": sid,
                "source": "fixture/source",
                "teacher": queue.teacher,
                "teacher_repo": "fixture/model",
                "teacher_revision": "fixture-revision",
                "teacher_license": "apache-2.0",
                "region": region,
                "agentic": True,
                "harness": "shell",
                "task_ids": keys,
                "task_keys": keys,
                "atlas_source_id": "fixture-source",
                "license_lineage": '{"verdict": "permitted"}',
                "sandbox_org": "data",
                "pool": str(tmp_path / "fixture-pool.parquet"),
                "pool_revision": "fixture-revision",
            }
        )
    queue.publish(entries, release="fixture", source="fixture-manifest.parquet")
    monkeypatch.setattr(queue_runner, "iris_ctx", lambda: SimpleNamespace(job_id="/fixture/feeder"))
    args = Namespace(
        teacher=queue.teacher,
        concurrency=2,
        region=region,
        endpoint="/serve/fixture",
        out_root=root,
        backend="daytona",
        only_source=(),
        prioritize_sources=False,
        release_prefix=None,
        route_stop_marker=None,
        sandbox_org=None,
        allow_blocked_source=False,
        accept_observed_egress=True,
    )
    next_started = asyncio.Event()
    tail_started = asyncio.Event()
    release_tail = asyncio.Event()
    pack_started = asyncio.Event()
    release_pack = asyncio.Event()
    second_packed = asyncio.Event()
    active = set()
    started = []
    peak = 0

    async def fake_run(row, *, trial_scope, report_pending_trials, **kwargs):
        keys = row.shard.task_keys
        pending = len(keys)

        async def trial(key):
            nonlocal pending, peak
            async with trial_scope(key):
                assert key not in active
                active.add(key)
                started.append(key)
                peak = max(peak, len(active))
                if key == "fast":
                    await tail_started.wait()
                if key == "tail":
                    tail_started.set()
                    await release_tail.wait()
                if key == "next":
                    next_started.set()
                    await pack_started.wait()
                active.remove(key)
            pending -= 1
            await report_pending_trials(pending)

        await report_pending_trials(pending)
        await asyncio.gather(*(trial(key) for key in keys))
        if row.shard.shard_id == "first":
            pack_started.set()
            await release_pack.wait()
        else:
            second_packed.set()
        return {"state": "complete", "rows_written": len(keys), "tasks": len(keys)}

    monkeypatch.setattr(queue_runner, "run_shard_row_async", fake_run)
    runner = asyncio.create_task(
        queue_runner.run_continuous(args, teacher, queue, "http://fixture", {"shards": set()}, frozenset(), {}, {}, None)
    )
    try:
        await next_started.wait()
        assert active == {"tail", "next"}
        assert not pack_started.is_set()
        assert queue.report().claimed == 2
        release_tail.set()
        await second_packed.wait()
        assert not runner.done()
    finally:
        release_tail.set()
        release_pack.set()
        completed = await runner
    assert completed == 2
    assert sorted(started) == ["fast", "next", "tail"]
    assert peak == 2
    assert queue.receipt_ids() == {"first", "second"}
