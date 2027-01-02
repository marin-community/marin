# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import sqlite3
import time
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from daytona import DaytonaError, DaytonaTimeoutError
from iris.cluster.types import JobName
from iris.resources.state import JobState
from iris.rpc import job_pb2
from marin.rollouts.shard_queue import MAX_SHARD_ATTEMPTS, QueueConflict, QueueEntry, TeacherQueue
from rigging.filesystem import distributed_lock
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.daytona.connection import Account
from shellbox.backends.daytona.inventory import InventoryChangedError
from shellbox.backends.daytona.usage import AccountUsage, RegionUsage, ResourceCapacity

from experiments.seed_rollouts.agentic import queue_runner
from experiments.seed_rollouts.agentic.daytona_discards import OfflineDiscard, record_discards
from experiments.seed_rollouts.agentic.queue_runner import SandboxDemand, sandbox_demand_path
from experiments.seed_rollouts.agentic.runner import sandbox_claimant_id
from experiments.seed_rollouts.autobalance import autoscaler, feeder
from experiments.seed_rollouts.autobalance.autoscaler import VLLM_TABLE, AliasLoad, TelemetrySnapshot
from experiments.seed_rollouts.autobalance.feeder import (
    ApprovedManifest,
    RateSample,
    Route,
    claimant_reservations,
    decide_streams,
    measured_saturation,
    next_refill,
    owned_jobs,
    queue_candidates,
    rate_between,
    reconcile_queues,
    reservation_credit,
    teacher_sources,
    update_saturation,
)
from experiments.seed_rollouts.autobalance.queue_build import (
    PLAN_COLUMNS,
    hublot_remainder_rows,
    read_reserved_task_keys,
)

MISTRAL = Route("mistral-west", "mistral", "cw-us-west-01a", "/serve/teacher-mistral-west", 16, 6)
WEST_LOAD = AliasLoad(
    workers=2, running=6, waiting=0, kv_cache_usage=0.056, broker_queue=0, queue_time_share=0, generated_tokens=0
)


def test_hublot_refill_preserves_partial_order_and_excludes_owned_or_indexed_keys(tmp_path):
    rows = [
        {"shard_id": "later", "source": "office", "task_ids": ["4", "5", "7"], "task_keys": ["k4", "k5", "k7"]},
        {"shard_id": "partial", "source": "office", "task_ids": ["1", "2", "3"], "task_keys": ["k1", "k2", "k3"]},
        {"shard_id": "held", "source": "postgres", "task_ids": ["6"], "task_keys": ["k6"]},
    ]
    canonical = [rows[1], rows[0], rows[2]]
    remaining = hublot_remainder_rows(
        rows,
        canonical,
        assigned_keys={"k1", "k2", "k3", "k4", "k6", "k7"},
        unavailable_keys={"k1", "k2"},
        held_sources={"postgres"},
        target=1,
    )
    queue = TeacherQueue(str(tmp_path), "mistral")
    queue.publish(remaining, release="hublot-v96", source="manifest.v96.parquet")
    assert [(entry.row["task_ids"], entry.row["task_keys"]) for entry in queue.entries()] == [
        (["3"], ["k3"]),
        (["4"], ["k4"]),
        (["7"], ["k7"]),
    ]
    assert [entry.row["hublot_parent_shard"] for entry in queue.entries()] == ["partial", "later", "later"]


def test_terminal_receipt_releases_a_foreign_manifest_slice_but_a_live_owner_keeps_it():
    owner = "/benfeuer/seed-agentic-teacher-muse-s0"
    manifest = "s3://test/manifest.parquet"
    teacher = "muse-spark-open-816b-a42b-nvfp4-h100"
    region = "cw-us-east-02a"
    receipt = {
        "owner": owner,
        "manifest": manifest,
        "teacher": teacher,
        "region": region,
        "stream": 0,
        "task_terminal": True,
        "pack_receipt": "s3://test/packed.json",
    }
    client = Mock()
    client.job_state.side_effect = ConnectError(Code.NOT_FOUND, "outside the local controller")
    assert feeder.retired_owner_is_terminal(
        client, owner, manifest, teacher, 0, region, receipt, observer_cluster=feeder.RNO_CLUSTER
    )
    assert not feeder.retired_owner_is_terminal(
        client, owner, manifest, teacher, 1, region, receipt, observer_cluster=feeder.RNO_CLUSTER
    )
    assert not feeder.retired_owner_is_terminal(
        client, owner, manifest, teacher, 0, region, receipt, observer_cluster=region
    )
    rno_receipt = {**receipt, "region": feeder.RNO_CLUSTER}
    assert feeder.retired_owner_is_terminal(
        client, owner, manifest, teacher, 0, feeder.RNO_CLUSTER, rno_receipt, observer_cluster=region
    )

    client.job_state.side_effect = None
    client.job_state.return_value = JobState.RUNNING
    assert not feeder.retired_owner_is_terminal(
        client, owner, manifest, teacher, 0, region, receipt, observer_cluster=feeder.RNO_CLUSTER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        DaytonaTimeoutError("Sandbox listing timed out"),
        DaytonaError("Gateway unavailable", status_code=503),
        DaytonaError("Rate limited", status_code=429),
        InventoryChangedError("Sandbox inventory changed while paging"),
    ],
)
async def test_daytona_inventory_recovers_headroom_after_a_listing_failure(monkeypatch, failure):
    attempted = False

    async def account_usage(_connection, limits, **_kwargs):
        nonlocal attempted
        if not attempted:
            attempted = True
            raise failure
        region = RegionUsage(
            region=feeder.DAYTONA_TARGET,
            sandboxes=10,
            compute_sandboxes=10,
            disk_sandboxes=10,
            cpu=ResourceCapacity(quota=2000, used=1360),
            memory_gib=ResourceCapacity(quota=3725, used=2720),
            disk_gib=ResourceCapacity(quota=9313, used=3400),
        )
        return AccountUsage("test-org", limits, (region,), (("started", 10),), "2026-12-28T19:44:27Z")

    monkeypatch.setattr(feeder, "require_secret", lambda _name: "unused-by-test")
    monkeypatch.setattr(feeder, "account_usage", account_usage)
    sleep = AsyncMock()
    monkeypatch.setattr(feeder.asyncio, "sleep", sleep)
    capacity = await feeder.daytona_capacity((Account.DATA,))

    assert capacity[Account.DATA].headroom == 85
    assert capacity[Account.DATA].counts["compute_charged"] == 10
    assert sleep.await_count == 1 and sleep.await_args.args[0] > 0


@pytest.mark.asyncio
async def test_data_capacity_honors_gib_memory_ceiling_when_cpu_has_room(monkeypatch):
    usage = RegionUsage(
        region=feeder.DAYTONA_TARGET,
        sandboxes=10,
        compute_sandboxes=10,
        disk_sandboxes=10,
        cpu=ResourceCapacity(quota=2000, used=1360),
        memory_gib=ResourceCapacity(quota=3725, used=3440),
        disk_gib=ResourceCapacity(quota=9313, used=3400),
    )
    monkeypatch.setattr(feeder, "require_secret", lambda _name: "unused-by-test")
    monkeypatch.setattr(
        feeder,
        "account_usage",
        AsyncMock(return_value=AccountUsage("test-org", feeder.ACCOUNT_LIMITS[Account.DATA], (usage,), (), "")),
    )
    capacity = (await feeder.daytona_capacity((Account.DATA,)))[Account.DATA]

    assert capacity.headroom == 5
    assert capacity.resources["memory_gib"]["available"] == pytest.approx(41.6)
    assert capacity.resources["disk_gib"]["available"] == 5304


@pytest.mark.asyncio
async def test_permanent_daytona_inventory_rejection_propagates_without_retry(monkeypatch):
    account_usage = AsyncMock(side_effect=DaytonaError("Provider response", status_code=403))
    monkeypatch.setattr(feeder, "require_secret", lambda _name: "unused-by-test")
    monkeypatch.setattr(feeder, "account_usage", account_usage)

    with pytest.raises(RuntimeError, match=r"inventory rejected for data .*HTTP 403"):
        await feeder.daytona_capacity((Account.DATA,))

    assert account_usage.await_count == 1


def test_offline_discards_count_receipts_native_events_and_unmirrored_logs(tmp_path):
    job_id = "/benfeuer/feeder-west/feeder-mistral-west-data-aabbccddeeff"
    other_job_id = "/benfeuer/feeder-west/feeder-mistral-west-eval-001122334455"
    log = Mock()
    log.list_namespaces.return_value = [Mock(namespace="telemetry_v1.seed155_feeder")]
    log.query.side_effect = [
        pa.Table.from_pylist(
            [{"job_id": job_id, "body_json": json.dumps({"sandbox_id": "mirrored", "runner_id": "one"})}]
        ),
        pa.Table.from_pylist(
            [
                {"key": f"{job_id}/0:0", "data": "Discarding offline Daytona sandbox=mirrored runner_id=one"},
                {"key": f"{other_job_id}/0:0", "data": "Discarding offline Daytona sandbox=logs-only runner_id=two"},
            ]
        ),
    ]

    root = StoragePath(str(tmp_path))
    OfflineDiscard(1_798_489_599_000, job_id, "mirrored", "one").write(root)
    OfflineDiscard(1_798_489_599_000, other_job_id, "receipt-only", "two").write(root)
    OfflineDiscard(1_798_487_000_000, job_id, "expired", "one").write(root)
    discards = feeder.offline_discards(log, now=1_798_489_600, receipt_root=root)

    assert discards.per_runner == {"one": 2.0, "two": 4.0}
    assert discards.per_account == {Account.DATA: 1, Account.EVAL: 2}


def test_regional_receipts_back_off_only_the_affected_route_and_account(tmp_path):
    now = int(time.time()) + 1
    root = StoragePath(str(tmp_path))
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])
    job_id = "/benfeuer/feeder-west/feeder-mistral-west-data-aabbccddeeff"
    logger = logging.getLogger("shellbox.backends.daytona.machine")
    with record_discards(root, job_id):
        for number in range(feeder.DISCARD_SPIKE):
            logger.warning(
                "Discarding offline Daytona sandbox=%s runner_id=%s probe=OPEN", f"sandbox-{number}", "runner"
            )
    discards = feeder.offline_discards(log, now, root)

    assert discards.backoff(SimpleNamespace(name="mistral-west")) == {Account.DATA}
    assert not discards.backoff(SimpleNamespace(name="muse-west"))


def test_account_selection_moves_off_a_route_with_a_recent_discard(tmp_path):
    root = StoragePath(str(tmp_path))
    job = "/benfeuer/feeder-west/feeder-mistral-west-data-aabbccddeeff"
    OfflineDiscard(1_798_489_599_000, job, "sandbox-one", "runner").write(root)
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])
    discards = feeder.offline_discards(log, now=1_798_489_600, receipt_root=root)
    accounts = (Account.DATA, Account.EVAL)

    assert discards.eligible_accounts(SimpleNamespace(name="mistral-west"), accounts) == tuple(reversed(accounts))
    assert discards.eligible_accounts(SimpleNamespace(name="muse-west"), accounts) == accounts


def test_reservation_credit_matches_actual_sandbox_count():
    reserved = {"same": 5, "overlap": 1, "awaiting_sandbox": 4}
    charged_sandboxes = {"same": 3, "overlap": 4, "outside_reservation": 4}

    assert reservation_credit(reserved, charged_sandboxes) == 4


@pytest.mark.asyncio
async def test_single_shard_releases_unused_allowance_without_reopening_prefetch(tmp_path):
    previous = "/benfeuer/feeder-west-old/feeder-mistral-west-data-001122334455"
    current = "/benfeuer/feeder-west-next/feeder-mistral-west-data-aabbccddeeff"
    current_id = sandbox_claimant_id(current)
    previous_id = sandbox_claimant_id(previous)
    active = [{MISTRAL: [(Mock(job_id=JobName.from_string(root)), Account.DATA) for root in (previous, current)]}]
    widths = claimant_reservations(active, {Account.DATA: {previous_id: 8, current_id: 8}})
    path = sandbox_demand_path(str(tmp_path), current)
    demand = SandboxDemand.start(path, (8,))
    assert demand is not None
    await asyncio.gather(demand.report(0, 2), demand.report(0, 5), demand.report(0, 4))
    takes = feeder.claimant_demand(active, widths, str(tmp_path))[Account.DATA]
    charged_sandboxes = {current_id: 2, previous_id: 6}

    assert sum(takes.values()) - reservation_credit(takes, charged_sandboxes) == 2
    assert takes == {previous_id: 8, current_id: 2}
    assert SandboxDemand.start(path, (8,)) is None


@pytest.mark.asyncio
async def test_demand_releases_only_the_worker_that_finishes(tmp_path):
    marker = sandbox_demand_path(str(tmp_path), "/claimant")
    demand = SandboxDemand.start(marker, (3, 3, 2))
    assert demand is not None
    assert marker.read_text() == "8"

    await asyncio.gather(demand.report(0, 1), demand.report(1, 0))
    assert marker.read_text() == "3"

    await asyncio.gather(demand.report(0, 3), demand.report(2, 1), demand.report(2, 0))
    assert marker.read_text() == "1"
    demand.release_unused(0, 0)
    assert marker.read_text() == "0"


def test_concurrency_reduction_preserves_retiring_claimants_allowance():
    route = replace(MISTRAL, concurrency=4)
    retiring = "/benfeuer/feeder-retiring/feeder-mistral-west-data-aabbccddeeff"
    finished = "/benfeuer/feeder-retiring/feeder-mistral-west-data-001122334455"
    previous = {Account.DATA: {sandbox_claimant_id(retiring): 8, sandbox_claimant_id(finished): 8}}
    job = Mock(job_id=JobName.from_string(retiring))
    reservations = claimant_reservations([{route: [(job, Account.DATA)]}], previous)
    capacity = 10

    decision = decide_streams(
        route,
        WEST_LOAD,
        (),
        starting=False,
        unclaimed_tasks=400,
        headroom={Account.DATA: capacity - sum(reservations[Account.DATA].values())},
        handed_off=False,
    )

    assert reservations == {Account.DATA: {sandbox_claimant_id(retiring): 8}}
    assert decision.reason == "daytona_reserve"


def test_idle_route_uses_org_with_room_for_a_whole_stream():
    decision = decide_streams(
        MISTRAL,
        WEST_LOAD,
        (),
        starting=False,
        unclaimed_tasks=400,
        headroom={Account.RL: 5, Account.DATA: 6},
        handed_off=False,
    )
    assert decision.start is Account.DATA


@pytest.mark.parametrize(
    ("rl", "data", "evaluation", "expected_account", "expected_width"),
    [
        (0, 3, 7, Account.DATA, 3),
        (0, 1, 7, Account.EVAL, 7),
        (0, 1, 1, None, None),
        (0, 8, 3, Account.DATA, None),
        (5, 1, 1, Account.RL, 5),
        (7, 0, 0, Account.RL, 7),
    ],
)
def test_opted_in_route_admits_only_a_width_that_fits_one_account(
    rl, data, evaluation, expected_account, expected_width
):
    route = replace(MISTRAL, concurrency=8, fallback_min_concurrency=2)
    load = replace(WEST_LOAD, workers=1, running=7)
    budget = {Account.RL: rl, Account.DATA: data, Account.EVAL: evaluation}
    priority = (Account.RL, Account.DATA, Account.EVAL)
    decision = feeder.decide_streams(
        route,
        load,
        (),
        starting=False,
        unclaimed_tasks=32,
        headroom=budget,
        handed_off=False,
        account_priority=priority,
    )

    placement = feeder.decide_fallback_stream(
        route,
        load,
        decision,
        budget,
        priority,
        measured_running_per_worker=16,
        active_fallback_slots={},
    )

    assert (placement.start, placement.concurrency) == (expected_account, expected_width)


@pytest.mark.parametrize(
    ("minimum", "running", "waiting", "starting", "active_fallback_slots"),
    [
        (None, 0, 0, False, {}),
        (2, 13, 0, False, {}),
        (2, 0, 1, False, {}),
        (2, 0, 0, True, {}),
        (2, 0, 0, False, {Account.DATA: 7, Account.EVAL: 7}),
    ],
)
def test_bounded_stream_preserves_the_opt_in_and_route_guards(
    minimum, running, waiting, starting, active_fallback_slots
):
    route = replace(MISTRAL, concurrency=8, fallback_min_concurrency=minimum)
    load = replace(WEST_LOAD, workers=1, running=running, waiting=waiting)
    budget = {Account.DATA: 4, Account.EVAL: 7}
    decision = feeder.decide_streams(
        route, load, (), starting=starting, unclaimed_tasks=32, headroom=budget, handed_off=False
    )

    placement = feeder.decide_fallback_stream(
        route,
        load,
        decision,
        budget,
        (Account.DATA, Account.EVAL),
        measured_running_per_worker=16,
        active_fallback_slots=active_fallback_slots,
    )

    assert placement.start is None


def test_bounded_stream_can_use_a_second_account_with_residual_capacity():
    route = replace(MISTRAL, concurrency=8, fallback_min_concurrency=2)
    load = replace(WEST_LOAD, workers=3, running=14)
    budget = {Account.DATA: 3, Account.EVAL: 7}
    priority = (Account.DATA, Account.EVAL)
    standard = decide_streams(route, load, (), starting=False, unclaimed_tasks=32, headroom=budget, handed_off=False)

    placement = feeder.decide_fallback_stream(
        route,
        load,
        standard,
        budget,
        priority,
        measured_running_per_worker=16,
        active_fallback_slots={Account.DATA: 7},
    )

    assert (placement.start, placement.concurrency) == (Account.EVAL, 7)


@pytest.mark.parametrize(("kv_cache_usage", "expected_width"), [(0.08, 7), (0.65, None)])
def test_single_replica_uses_residual_sandbox_capacity_with_low_kv(kv_cache_usage, expected_width):
    route = replace(MISTRAL, concurrency=8, fallback_min_concurrency=2)
    load = replace(WEST_LOAD, workers=1, running=9, kv_cache_usage=kv_cache_usage)
    budget = {Account.EVAL: 7}
    standard = decide_streams(route, load, (), starting=False, unclaimed_tasks=32, headroom=budget, handed_off=False)

    placement = feeder.decide_fallback_stream(
        route, load, standard, budget, (Account.EVAL,), measured_running_per_worker=16, active_fallback_slots={}
    )

    assert placement.concurrency == expected_width


@pytest.mark.parametrize(
    ("running", "waiting", "broker_queue", "expected_width"),
    [(77, 2, 0, 6), (77, 0, 0, 6), (105, 2, 0, None), (77, 9, 0, None), (77, 2, 1, None)],
)
def test_expanded_route_uses_residual_sandboxes_only_with_low_serving_load(
    running, waiting, broker_queue, expected_width
):
    route = replace(MISTRAL, concurrency=8, fallback_min_concurrency=2)
    load = replace(
        WEST_LOAD, workers=13, running=running, waiting=waiting, broker_queue=broker_queue, kv_cache_usage=0.11
    )
    budget = {Account.DATA: 1, Account.EVAL: 6}
    target = 16 if not waiting else running / load.workers
    standard = decide_streams(
        route,
        load,
        (),
        starting=False,
        unclaimed_tasks=256,
        headroom=budget,
        handed_off=False,
        measured_running_per_worker=target,
    )
    placement = feeder.decide_fallback_stream(
        route,
        load,
        standard,
        budget,
        (Account.DATA, Account.EVAL),
        measured_running_per_worker=target,
        active_fallback_slots={},
    )
    assert placement.concurrency == expected_width
    assert placement.start == (Account.EVAL if expected_width else None)


@pytest.mark.parametrize(
    ("unqueued", "kv_cache_usage", "broker_queue", "expected_width"),
    [
        (autoscaler.UnqueuedLoad(2, 59), 0.25, 0, 7),
        (None, 0.25, 0, None),
        (autoscaler.UnqueuedLoad(2, 59), 0.55, 0, None),
        (autoscaler.UnqueuedLoad(2, 59), 0.25, 1, None),
    ],
)
def test_residual_stream_uses_measured_unqueued_workers(unqueued, kv_cache_usage, broker_queue, expected_width):
    route = Route("ergo-rno", "ergo", "cw-rno2a", "/serve/teacher-ergo", 40, 8, fallback_min_concurrency=2)
    load = replace(
        WEST_LOAD,
        workers=6,
        running=163,
        waiting=4,
        unqueued=unqueued,
        kv_cache_usage=kv_cache_usage,
        broker_queue=broker_queue,
    )
    budget = {Account.EVAL: 7}
    standard = decide_streams(route, load, (), starting=False, unclaimed_tasks=32, headroom=budget, handed_off=False)

    placement = feeder.decide_fallback_stream(
        route, load, standard, budget, (Account.EVAL,), measured_running_per_worker=40, active_fallback_slots={}
    )

    assert placement.concurrency == expected_width
    assert placement.start == (Account.EVAL if expected_width else None)


def test_kimi_rno_uses_residual_slots_when_worker_queues_are_empty():
    route = Route("kimi-rno", "kimi", "cw-rno2a", "/serve/teacher-kimi", 16, 8, fallback_min_concurrency=2)
    load = replace(
        WEST_LOAD, workers=5, running=53, waiting=0, unqueued=autoscaler.UnqueuedLoad(5, 53), kv_cache_usage=0.30
    )
    budget = {Account.EVAL: 7}
    standard = decide_streams(route, load, (), starting=False, unclaimed_tasks=32, headroom=budget, handed_off=False)

    placement = feeder.decide_fallback_stream(
        route, load, standard, budget, (Account.EVAL,), measured_running_per_worker=16, active_fallback_slots={}
    )

    assert (placement.start, placement.concurrency) == (Account.EVAL, 7)


@pytest.mark.parametrize(
    ("running", "waiting", "queue_shards", "data", "evaluation", "rl", "eligible", "expected"),
    [
        (62, 1, 12, 5, 0, 21, (Account.DATA, Account.RL), (Account.RL,)),
        (62, 0, 12, 5, 7, 7, (Account.DATA, Account.EVAL, Account.RL), ()),
        (62, 0, 12, 5, 0, 21, (Account.DATA, Account.EVAL), ()),
        (149, 0, 12, 20, 20, 20, (Account.DATA, Account.EVAL, Account.RL), ()),
        (62, 9, 12, 20, 0, 0, (Account.DATA,), ()),
        (62, 0, 0, 20, 20, 20, (Account.DATA, Account.EVAL, Account.RL), ()),
    ],
)
def test_extra_stream_fits_after_the_first_admission_and_other_routes(
    running, waiting, queue_shards, data, evaluation, rl, eligible, expected
):
    route = replace(MISTRAL, concurrency=8, max_starts_per_pass=2)
    load = replace(WEST_LOAD, workers=10, running=running, waiting=waiting)
    budget = {Account.DATA: data, Account.EVAL: evaluation, Account.RL: rl}
    assert feeder.extra_stream_accounts(route, load, 16, queue_shards, budget, eligible) == expected
    assert (
        feeder.extra_stream_accounts(replace(route, max_starts_per_pass=1), load, 16, queue_shards, budget, eligible)
        == ()
    )


def test_multiple_extra_streams_charge_each_slot_and_stop_at_queue_limit():
    route = replace(MISTRAL, concurrency=8, max_starts_per_pass=4)
    load = replace(WEST_LOAD, workers=10, running=62, waiting=1)
    budget = {Account.DATA: 5, Account.EVAL: 16, Account.RL: 8}
    order = (Account.DATA, Account.EVAL, Account.RL)

    assert feeder.extra_stream_accounts(route, load, 16, 8, budget, order) == (Account.EVAL, Account.EVAL, Account.RL)
    assert feeder.extra_stream_accounts(route, load, 16, 2, budget, order) == (Account.EVAL, Account.EVAL)


def test_admission_kv_limit_pauses_new_starts_without_fencing_the_live_claimant():
    route = replace(MISTRAL, admission_kv_limit=0.8, max_starts_per_pass=2)
    claimant = ("existing-stream",)
    inputs = dict(starting=False, unclaimed_tasks=100, headroom={Account.EVAL: 30}, handed_off=False)
    high = decide_streams(route, replace(WEST_LOAD, kv_cache_usage=0.8), claimant, **inputs)
    lower = decide_streams(route, replace(WEST_LOAD, kv_cache_usage=0.79), claimant, **inputs)

    assert high.start is None
    assert not high.fence
    assert lower.start == Account.EVAL


def test_handoff_can_refill_a_replica_already_serving_above_the_startup_target():
    route = replace(MISTRAL, running_per_worker=16, concurrency=8)
    inherited = replace(WEST_LOAD, workers=1, running=74, waiting=0, kv_cache_usage=0.60)
    before_metrics = update_saturation(route, None, None)
    target = update_saturation(route, inherited, before_metrics)
    after_drain = replace(inherited, running=61)
    decision = decide_streams(
        route,
        after_drain,
        (),
        starting=False,
        unclaimed_tasks=256,
        headroom={Account.EVAL: 8},
        handed_off=False,
        measured_running_per_worker=target.running_per_worker,
    )

    assert decision.start is Account.EVAL

    cache_pressure = replace(inherited, kv_cache_usage=feeder.HIGH_KV)
    assert update_saturation(route, cache_pressure, None).running_per_worker == 16


def test_unpressured_route_recovers_low_target_under_the_sandbox_reserve():
    route = replace(MISTRAL, running_per_worker=35, concurrency=8)
    load = replace(WEST_LOAD, workers=1, running=12, kv_cache_usage=0.24)
    pressured = replace(load, waiting=1)
    target = update_saturation(route, pressured, None)
    options = dict(starting=False, unclaimed_tasks=256, headroom={Account.DATA: 3, Account.EVAL: 8}, handed_off=False)

    for _ in range(2):
        target = update_saturation(route, load, target)
        before = decide_streams(route, load, (), measured_running_per_worker=target.running_per_worker, **options)
        assert before.reason == "near_saturation"

    target = update_saturation(route, load, target)
    after = decide_streams(route, load, (), measured_running_per_worker=target.running_per_worker, **options)
    pressure_returns = decide_streams(
        route,
        pressured,
        ("/benfeuer/feeder-existing",),
        measured_running_per_worker=target.running_per_worker,
        **options,
    )
    assert after.start is Account.EVAL
    assert pressure_returns.fence == ("/benfeuer/feeder-existing",)


def test_fleet_account_order_uses_eval_when_data_is_short_and_never_admits_rl():
    headroom = {Account.RL: 200, Account.DATA: 5, Account.EVAL: 6}
    options = {
        "starting": False,
        "unclaimed_tasks": 400,
        "headroom": headroom,
        "handed_off": False,
        "account_priority": (Account.DATA, Account.EVAL),
    }
    assert decide_streams(MISTRAL, WEST_LOAD, (), **options).start is Account.EVAL
    headroom[Account.DATA] += 1
    assert decide_streams(MISTRAL, WEST_LOAD, (), **options).start is Account.DATA
    headroom[Account.DATA] -= 1
    headroom[Account.EVAL] -= 1
    assert decide_streams(MISTRAL, WEST_LOAD, (), **options).reason == "daytona_reserve"


def test_published_backlog_prefers_local_queues_in_approval_order():
    def pool(release: str, cluster: str) -> dict[str, str]:
        return {"release": release, "cluster": cluster, "source": "spreadsheet", "receipt": f"/{release}/receipt.json"}

    backlog = [
        pool("west-earlier", "cw-us-west-01a"),
        pool("east", "cw-us-east-02a"),
        pool("west-later", "cw-us-west-01a"),
    ]
    config = {"feeder": {"queues": {"mistral": {"backlog": backlog}}}}
    candidates = queue_candidates(config, MISTRAL, frozenset())
    assert [candidate.queue_receipt for candidate in candidates] == [
        "/west-earlier/receipt.json",
        "/west-later/receipt.json",
        None,
    ]
    assert all(candidate.endpoint == MISTRAL.endpoint for candidate in candidates)


@pytest.mark.parametrize(
    ("cluster", "priority_band"),
    [
        ("cw-us-west-01a", job_pb2.PRIORITY_BAND_BATCH),
        ("cw-us-east-08a", job_pb2.PRIORITY_BAND_BATCH),
        ("cw-us-east-02a", job_pb2.PRIORITY_BAND_INTERACTIVE),
        ("cw-rno2a", job_pb2.PRIORITY_BAND_INTERACTIVE),
    ],
)
def test_claimant_uses_route_bundle_and_regional_priority(cluster, priority_band):
    bundle = f"s3://regional-bucket/pi-bundles/{'a' * 64}.tar.gz"
    route = replace(MISTRAL, pi_bundle=bundle, cluster=cluster)
    client = Mock()
    common = {"queue_root": "/queue", "teacher": "mistral", "out_root": "/rollouts"}

    feeder.start_stream(client, "feeder-mistral-data-aabbccddeeff", route, Account.DATA, common, (), None, shard_count=4)

    command = client.submit.call_args.args[0].command
    assert command[command.index("--pi-bundle") + 1] == bundle
    assert command[command.index("--concurrency") + 1] == str(route.concurrency)
    assert command[command.index("--shards-in-flight") + 1] == "4"
    assert command[command.index("--max-shards") + 1] == "4"
    assert "--report-sandbox-demand" in command
    assert client.submit.call_args.kwargs["egress_allow"] == ("api.together.xyz:443",)
    assert client.submit.call_args.kwargs["priority_band"] == priority_band


def test_pending_claimant_prevents_another_launch_and_handoff_drains_it():
    root = MISTRAL.prefix + "rl-123456789abc"
    parameters = {"starting": True, "unclaimed_tasks": 400, "headroom": {Account.RL: 100, Account.DATA: 0}}
    assert decide_streams(MISTRAL, WEST_LOAD, (root,), **parameters, handed_off=False).start is None
    decision = decide_streams(MISTRAL, None, (root,), **parameters, handed_off=True)
    assert decision.fence == (root,)
    assert decision.start is None


@pytest.mark.parametrize(
    ("draining", "provider_slots", "fallback_min", "shards_per_claimant", "tail_demand", "decision", "remaining"),
    [
        (True, 8, None, 1, None, "spare_serving_capacity", 0),
        (True, 7, None, 1, None, "daytona_reserve", 5),
        (True, 7, 2, 1, None, "bounded_spare_capacity", 0),
        (False, 12, None, 1, None, "claimant_starting", 6),
        (False, 7, 2, 1, 2, "bounded_spare_capacity", 0),
        (False, 7, 2, 2, 2, "daytona_reserve", 5),
    ],
)
def test_pass_refills_around_claimants_near_a_shard_boundary(
    tmp_path,
    monkeypatch,
    capsys,
    draining,
    provider_slots,
    fallback_min,
    shards_per_claimant,
    tail_demand,
    decision,
    remaining,
):
    route = replace(
        MISTRAL,
        concurrency=8 if tail_demand is not None else MISTRAL.concurrency,
        fallback_min_concurrency=fallback_min,
        shards_per_claimant=shards_per_claimant,
    )
    parent = JobName.from_string("/benfeuer/feeder-west-test")
    child = parent.child(f"{MISTRAL.prefix}eval-123456789abc")
    state = JobState.RUNNING if draining or tail_demand is not None else JobState.PENDING
    started_at = Mock(epoch_ms=lambda: 0) if tail_demand is not None else None
    job = Mock(job_id=child, state=state, started_at=started_at)
    client = Mock()
    client.list_jobs.side_effect = lambda *, prefix, state: [job] if state == job.state else []
    client.list_endpoints.return_value = []
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])
    provider = feeder.DaytonaCapacity(provider_slots, {"total": 0, "compute_charged": 0, "disk_charged": 0}, {})
    monkeypatch.setattr(feeder, "daytona_capacity", AsyncMock(return_value={Account.EVAL: provider}))
    monkeypatch.setattr(feeder, "read_route_load", lambda *_args: WEST_LOAD)

    queue_root = str(tmp_path / "queue")
    out_root = str(tmp_path / "rollouts")
    queue = TeacherQueue(queue_root, MISTRAL.teacher)
    queue.publish(
        [{"shard_id": f"shard-{i}", "source": "approved", "task_keys": [f"key-{i}"]} for i in range(2)],
        release="base",
        source="approved.parquet",
    )
    if state is JobState.RUNNING:
        assert queue.claim_next(owner=str(child)) is not None
        demand = sandbox_demand_path(out_root, str(child))
        demand.parent.mkdirs()
        demand.write_text(str(tail_demand if tail_demand is not None else 2))
    if draining:
        marker = feeder.stop_marker(out_root, str(child))
        marker.parent.mkdirs()
        marker.write_text("daytona_discard_spike\n")
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({MISTRAL.teacher: {"digest": queue.plan.digest, "covered_shards": []}}))
    config = {
        "queue_root": queue_root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "out_root": out_root,
            "queues": {MISTRAL.teacher: {"queue": MISTRAL.teacher, "backlog": [{"source": "approved"}]}},
            "routes": [asdict(route)],
            "sandbox_accounts": [Account.EVAL],
        },
    }
    directory = StoragePath(str(tmp_path))
    if fallback_min is not None:
        reservations = tmp_path / "reservations"
        reservations.mkdir()
        (reservations / f"{route.cluster}.json").write_text(
            json.dumps(
                {
                    "time": 0,
                    "slots": {},
                    "claimants": {},
                    "launch_widths": {Account.EVAL: {sandbox_claimant_id(str(child)): route.concurrency - 1}},
                }
            )
        )

    feeder.run_pass(
        client,
        log,
        config,
        (route,),
        directory,
        [],
        {},
        dry_run=True,
        cluster=MISTRAL.cluster,
        parent=parent,
        retiring=(),
        shared=directory,
        source_selection={MISTRAL.teacher: frozenset()},
        legacy_reserved=Counter(),
        lease=None,
    )

    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["routes"][0]["decision"]["reason"] == decision
    assert report["daytona_remaining_budget"][Account.EVAL] == remaining
    assert report["teachers"][MISTRAL.teacher]["leased"] == int(state is JobState.RUNNING)


def test_pass_reserves_the_approved_global_legacy_rl_demand(tmp_path, monkeypatch, capsys):
    shared = StoragePath(str(tmp_path))
    counts = {"total": 0, "compute_charged": 0, "disk_charged": 0}
    provider = feeder.DaytonaCapacity(42, counts, {})
    monkeypatch.setattr(feeder, "daytona_capacity", AsyncMock(return_value={Account.RL: provider}))
    client = Mock()
    client.list_jobs.return_value = []
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])
    coverage = shared / "coverage.json"
    coverage.write_text("{}")
    config = {
        "queue_root": str(shared / "queue"),
        "feeder": {
            "coverage_receipt": str(coverage),
            "out_root": str(shared / "rollouts"),
            "queues": {},
            "routes": [],
            "sandbox_accounts": [Account.RL],
        },
    }
    approved = {**config, "feeder": {**config["feeder"], "canonical_refill": {"legacy_rl_slots": 37}}}
    (shared / feeder.FLEET_FILE).write_text(json.dumps(approved))
    config = feeder.read_approved_fleet(config, shared)

    feeder.run_pass(
        client,
        log,
        config,
        (),
        shared,
        [],
        {},
        dry_run=True,
        cluster=MISTRAL.cluster,
        parent=JobName.from_string("/benfeuer/feeder-west-test"),
        retiring=(),
        shared=shared,
        source_selection={},
        legacy_reserved=Counter({Account.RL: 6}),
        lease=None,
    )

    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["daytona_remaining_budget"][Account.RL] == 5


def test_pass_uses_residual_capacity_in_two_accounts(tmp_path, monkeypatch, capsys):
    mistral = replace(MISTRAL, concurrency=8, fallback_min_concurrency=2)
    muse = replace(mistral, name="muse-west", teacher="muse", endpoint="/serve/teacher-muse-west")
    routes = (mistral, muse)
    counts = {"total": 0, "compute_charged": 0, "disk_charged": 0}
    providers = {
        Account.DATA: feeder.DaytonaCapacity(5, counts, {}),
        Account.EVAL: feeder.DaytonaCapacity(7, counts, {}),
    }
    monkeypatch.setattr(feeder, "daytona_capacity", AsyncMock(return_value=providers))
    monkeypatch.setattr(feeder, "read_route_load", lambda *_args: WEST_LOAD)
    client = Mock()
    client.list_jobs.return_value = []
    client.list_endpoints.return_value = []
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])

    queue_root = str(tmp_path / "queue")
    receipt = {}
    queues = {}
    for route in routes:
        queue = TeacherQueue(queue_root, route.teacher)
        queue.publish(
            [{"shard_id": route.teacher, "source": "approved", "task_keys": [route.teacher]}],
            release="base",
            source="approved.parquet",
        )
        receipt[route.teacher] = {"digest": queue.plan.digest, "covered_shards": []}
        queues[route.teacher] = {"queue": route.teacher, "backlog": [{"source": "approved"}]}
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps(receipt))
    config = {
        "queue_root": queue_root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "out_root": str(tmp_path / "rollouts"),
            "queues": queues,
            "routes": [asdict(route) for route in routes],
            "sandbox_accounts": list(providers),
        },
    }
    directory = StoragePath(str(tmp_path))

    feeder.run_pass(
        client,
        log,
        config,
        routes,
        directory,
        [],
        {},
        dry_run=True,
        cluster=mistral.cluster,
        parent=JobName.from_string("/benfeuer/feeder-west-test"),
        retiring=(),
        shared=directory,
        source_selection={route.teacher: frozenset() for route in routes},
        legacy_reserved=Counter(),
        lease=None,
    )

    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    decisions = [(entry["decision"]["start"], entry["decision"]["concurrency"]) for entry in report["routes"]]
    assert set(decisions) == {(Account.DATA, 5), (Account.EVAL, 7)}
    assert report["daytona_remaining_budget"] == {Account.DATA: 0, Account.EVAL: 0, Account.RL: 0}


@pytest.mark.parametrize("dry_run", [True, False])
def test_sparse_waiting_at_low_kv_refills_multiple_streams(tmp_path, monkeypatch, capsys, dry_run):
    route = replace(MISTRAL, name="deepseek-west", teacher="deepseek", concurrency=8, adaptive_admission=True)
    load = replace(
        WEST_LOAD, workers=10, running=50, waiting=10, average_waiting=4.0, kv_cache_usage=0.04, sequence_capacity=160
    )
    holding_admission = False

    def observe_load(*_args):
        assert not holding_admission
        return load

    def read_queue(*args, **kwargs):
        assert not holding_admission
        return reconcile_queues(*args, **kwargs)

    @contextmanager
    def acquire_admission():
        nonlocal holding_admission
        admission = feeder.create_lock(str(directory / "admission.json"))
        assert admission.try_acquire()
        holding_admission = True
        try:
            yield admission, feeder.ControllerOwnership("/benfeuer/feeder-west-test"), time.monotonic()
        finally:
            holding_admission = False
            admission.release()

    monkeypatch.setattr(feeder, "reconcile_queues", read_queue)
    counts = {"total": 0, "compute_charged": 0, "disk_charged": 0}
    monkeypatch.setattr(
        feeder, "daytona_capacity", AsyncMock(return_value={Account.EVAL: feeder.DaytonaCapacity(24, counts, {})})
    )
    monkeypatch.setattr(feeder, "read_route_load", observe_load)
    directory = StoragePath(str(tmp_path))
    queue = TeacherQueue(str(directory / "queue"), route.teacher)
    queue.publish(
        [
            {
                "shard_id": f"shard-{index}",
                "source": "approved",
                "task_keys": [f"key-{index}-{task}" for task in range(8)],
            }
            for index in range(8)
        ],
        release="base",
        source="approved.parquet",
    )
    coverage = directory / "coverage.json"
    coverage.write_text(json.dumps({route.teacher: {"digest": queue.plan.digest, "covered_shards": []}}))
    config = {
        "queue_root": queue.root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "out_root": str(directory / "rollouts"),
            "queues": {route.teacher: {"queue": route.teacher, "backlog": [{"source": "approved"}]}},
            "routes": [asdict(route)],
            "sandbox_accounts": [Account.EVAL],
        },
    }
    client = Mock()
    client.list_jobs.return_value = []
    client.list_endpoints.return_value = []
    log = Mock()
    log.list_namespaces.return_value = []
    log.query.return_value = pa.Table.from_pylist([])
    saturation = {route.name: feeder.SaturationEstimate(5.0)}

    def submit_after_reservation(_client, name, _route, account, *_args, **_kwargs):
        assert not holding_admission
        reserved = feeder.read_shared_snapshot(directory / "reservations" / f"{route.cluster}.json")
        assert reserved["slots"][account] == 24
        assert sorted(reserved["claimants"][account].values()) == [8, 8, 8]
        return name

    monkeypatch.setattr(feeder, "start_stream", submit_after_reservation)
    with feeder.regional_lease(
        directory, dry_run=dry_run, wait=False, filename=feeder.DISPATCH_LOCK_FILE
    ) as dispatch_lease:
        launched = feeder.run_pass(
            client,
            log,
            config,
            (route,),
            directory,
            [],
            saturation,
            dry_run=dry_run,
            cluster=route.cluster,
            parent=JobName.from_string("/benfeuer/feeder-west-test"),
            retiring=(),
            shared=directory,
            source_selection={route.teacher: frozenset()},
            legacy_reserved=Counter(),
            lease=None,
            dispatch_lease=dispatch_lease,
            acquire_admission=None if dry_run else acquire_admission,
        )

    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    starts = [row for row in records if row.get("kind") == "launch-plans"]
    assert [row["concurrency"] for row in starts] == [8, 8, 8]
    assert len(launched) == (0 if dry_run else 3)
    report = records[-1]
    assert report["routes"][0]["target_running_per_worker"] == 16
    assert report["daytona_remaining_budget"][Account.EVAL] == 0
    assert report["phase_seconds"]["lock_wait"] >= 0
    assert report["phase_seconds"]["lock_hold"] >= 0


@pytest.mark.parametrize(("running", "kv"), [(17, 0.004), (50, 0.04)])
def test_adaptive_growth_starts_from_configured_running_floor(running, kv):
    route = replace(MISTRAL, running_per_worker=16, concurrency=8, adaptive_admission=True)
    load = replace(WEST_LOAD, workers=10, running=running, waiting=0, kv_cache_usage=kv, sequence_capacity=10_240)
    target = feeder.update_saturation(route, load, None)
    assert feeder.adaptive_start_gap(load, target.running_per_worker) >= 160 - running
    decision = feeder.decide_streams(
        route,
        load,
        (),
        starting=False,
        draining=False,
        unclaimed_tasks=500,
        handed_off=False,
        headroom={Account.EVAL: 7},
        account_priority=(Account.EVAL,),
        measured_running_per_worker=target.running_per_worker,
    )
    assert decision.start == Account.EVAL
    assert decision.concurrency == 7


def test_route_load_adds_each_dp_engines_capacity_and_averages_waiting():
    root = "/unit/deepseek"
    log = Mock()
    log.query.return_value = pa.Table.from_pylist(
        [
            {
                "job_id": root,
                "engine": engine,
                "name": name,
                "value": value,
                "recent_average": average,
                "recent_samples": 3,
            }
            for engine, cap in (("0", 24.0), ("1", 32.0))
            for name, value, average in (
                ("num_requests_running", 5.0, 5.0),
                ("num_requests_waiting", 2.0, 0.4),
                ("kv_cache_usage_perc", 0.04, 0.04),
                ("max_num_seqs", cap, cap),
            )
        ]
    )

    load = TelemetrySnapshot(log, "cw-rno2a", (), 100_000).load_for_roots({root}, regional=True, per_engine=True)
    assert load is not None
    assert (load.workers, load.running, load.waiting, load.average_waiting, load.sequence_capacity) == (
        2,
        10,
        4,
        0.8,
        56,
    )


def test_sequence_limit_receipt_matches_exact_engine_jobs():
    root = "/unit/ergo"
    worker = f"{root}/worker"
    log = Mock()
    log.query.return_value = pa.Table.from_pylist(
        [
            {"job_id": worker, "engine": engine, "name": name, "value": value}
            for engine in ("0", "1")
            for name, value in (("num_requests_running", 5), ("num_requests_waiting", 0), ("kv_cache_usage_perc", 0.04))
        ]
    )
    scoped = TelemetrySnapshot(log, "cw-rno2a", (), 100_000, {worker: 1024})
    unrelated = TelemetrySnapshot(log, "cw-rno2a", (), 100_000, {f"{worker}-replaced": 1024, root: 64})

    verified_load = scoped.load_for_roots({root}, regional=True, per_engine=True)
    unknown_load = unrelated.load_for_roots({root}, regional=True, per_engine=True)

    assert verified_load is not None and verified_load.sequence_capacity == 2048
    assert unknown_load is not None and unknown_load.sequence_capacity is None


def test_caps_follow_live_same_pin_registrations_across_job_replacements():
    alias = "/serve/teacher-deepseek"
    model = "deepseek-v4.1-flash-1214"
    automatic = "/unit/autobalance-rno2a/teacher-deepseek-auto-20261229-1356"
    replacement = "/unit/teacher-deepseek-rno-connection-recovery-lead-v2-0910-02"
    different_build = "/unit/teacher-deepseek-rno-connection-recovery-lead-v2-0910-01"
    registrations = [
        SimpleNamespace(
            name=alias, task_id=job + "/0", endpoint_id=f"registration-{index}", address=f"http://engine{index}"
        )
        for index, job in enumerate((automatic, replacement, different_build))
    ]
    known_version = "0.0.0.dev20261118+marin.47a8e415bff1"
    logs = Mock()
    logs.query.return_value = pa.Table.from_pylist(
        [
            {"key": job + "/0:2", "data": f"Initializing a V1 LLM engine (v{version}) with config:"}
            for job, version in ((replacement, known_version), (different_build, "0.34.0"))
        ]
    )
    cache = {}

    limits = feeder.registered_sequence_limits(logs, registrations, {alias: model}, {automatic: 1024}, cache)

    assert limits == {automatic: 1024, automatic + "/0": 1024, replacement: 1024, replacement + "/0": 1024}
    assert set(cache.values()) == {1024}
    assert different_build in logs.query.call_args.args[0]
    assert automatic not in logs.query.call_args.args[0]


def test_refill_snapshot_cannot_offer_reserved_shards_or_outlive_its_queue_policy():
    first = QueueEntry("first", {"task_keys": ["first-key"], "source": "first-source"})
    second = QueueEntry("second", {"task_keys": ["key-two", "key-three"], "source": "second-source"})
    runway = feeder.QueueRunway("teacher", "/queue", "/receipt", (), (), 2, 0, 0, 3, None, None)
    snapshot = feeder.QueueAdmissionSnapshot(200, "policy-a", {"teacher": runway}, {"teacher": [first, second]})

    snapshot.consume({("/queue", first.shard_id), ("/another-queue", second.shard_id)})
    remaining = snapshot.available()["teacher"]

    assert snapshot.current(260, "policy-a")
    assert (remaining.unclaimed, remaining.unclaimed_tasks, remaining.unclaimed_sources) == (1, 2, ("second-source",))
    assert not snapshot.current(260, "policy-b")
    assert not snapshot.current(200 + feeder.QUEUE_RECONCILE_INTERVAL, "policy-a")
    snapshot.consume({("/queue", second.shard_id)})
    assert not snapshot.current(261, "policy-a")


def test_sustained_waiting_pauses_adaptive_claims_without_a_downward_ratchet():
    route = replace(MISTRAL, concurrency=8, adaptive_admission=True)
    low_kv = replace(WEST_LOAD, workers=4, running=20, kv_cache_usage=0.04, sequence_capacity=64)
    queueing = replace(low_kv, waiting=8, average_waiting=6)
    target = update_saturation(route, queueing, feeder.SaturationEstimate(5.0))
    stopped = decide_streams(
        route,
        queueing,
        ("live-claimant",),
        starting=False,
        unclaimed_tasks=64,
        headroom={Account.EVAL: 24},
        handed_off=False,
        measured_running_per_worker=target.running_per_worker,
    )

    assert stopped.start is None and stopped.fence == ()
    assert update_saturation(route, low_kv, target).running_per_worker == 16
    capped = replace(low_kv, sequence_capacity=24)
    assert update_saturation(route, capped, target).running_per_worker == 6


def test_idle_route_gets_normal_width_before_active_load_uses_the_budget():
    empty_muse = replace(MISTRAL, name="muse-w2", teacher="muse", concurrency=8)
    serving_deepseek = replace(MISTRAL, name="deepseek-west", teacher="deepseek", concurrency=2)
    idle = replace(WEST_LOAD, workers=1, running=0)
    busy = replace(WEST_LOAD, workers=1, running=12)
    work = feeder.QueueRunway("teacher", "/queue", "/receipt", (), (), 10, 0, 0, 320, None, None)
    eligible = [(serving_deepseek, busy), (empty_muse, idle)]
    headroom = {Account.EVAL: 9}
    starts = []
    for route, load in sorted(eligible, key=lambda item: feeder.admission_priority(*item, work, 0, 0)):
        decision = decide_streams(
            route,
            load,
            (),
            starting=False,
            unclaimed_tasks=work.unclaimed_tasks,
            headroom=headroom,
            handed_off=False,
            account_priority=(Account.EVAL,),
        )
        if decision.start is not None:
            starts.append(route.name)
            headroom[decision.start] -= route.concurrency

    assert starts == ["muse-w2"]
    assert feeder.admission_priority(serving_deepseek, busy, replace(work, unclaimed_archive_resumes=1), 0, 0) < (
        feeder.admission_priority(empty_muse, idle, work, 0, 0)
    )
    assert feeder.admission_priority(empty_muse, idle, work, 0, 1) < feeder.admission_priority(
        empty_muse, idle, work, 0, 2
    )


@pytest.mark.parametrize(
    ("teacher", "workers", "running", "worker_target", "expected"),
    [
        ("ergo", 1, 13, 35, "mistral"),
        ("inkling", 1, 1, 16, "inkling"),
    ],
)
def test_admission_fills_the_less_loaded_teacher_replicas(teacher, workers, running, worker_target, expected):
    wide_mistral = replace(MISTRAL, running_per_worker=16, concurrency=8)
    challenger = replace(MISTRAL, teacher=teacher, running_per_worker=worker_target, concurrency=8)
    wide_load = replace(WEST_LOAD, workers=4, running=17, waiting=0)
    challenger_load = replace(WEST_LOAD, workers=workers, running=running, waiting=0)
    work = feeder.QueueRunway("teacher", "/queue", "/receipt", (), (), 10, 0, 0, 320, None, None)

    eligible = [(challenger, challenger_load, 1), (wide_mistral, wide_load, 2)]
    route, load, _ = min(eligible, key=lambda item: feeder.admission_priority(item[0], item[1], work, item[2], 0))
    decision = decide_streams(
        route,
        load,
        (),
        starting=False,
        unclaimed_tasks=work.unclaimed_tasks,
        headroom={Account.EVAL: 8},
        handed_off=False,
        account_priority=(Account.EVAL,),
    )

    assert route.teacher == expected
    assert decision.start is Account.EVAL


def test_waiting_requests_fence_one_owned_stream():
    old = MISTRAL.prefix + "rl-123456789abc"
    new = MISTRAL.prefix + "data-56789abcdef0"
    decision = decide_streams(
        MISTRAL,
        replace(WEST_LOAD, running=26, waiting=1),
        (old, new),
        starting=False,
        unclaimed_tasks=400,
        headroom={Account.RL: 100, Account.DATA: 10},
        handed_off=False,
    )
    assert decision.fence == (new,)
    assert decision.start is None


@pytest.mark.parametrize(("running", "kv"), [(18, 0.147), (29, 0.039)])
def test_one_waiting_request_on_multiworker_route_preserves_existing_streams(running, kv):
    route = replace(MISTRAL, concurrency=8)
    snapshot = replace(WEST_LOAD, workers=4, running=running, waiting=1, kv_cache_usage=kv)
    roots = tuple(f"/unit/feeder/claimant-{number}" for number in range(4))
    options = dict(starting=False, unclaimed_tasks=256, headroom={Account.EVAL: 8}, handed_off=False)

    target = update_saturation(route, snapshot, None)
    waiting = decide_streams(route, snapshot, roots, measured_running_per_worker=target.running_per_worker, **options)
    refilled = decide_streams(
        route, replace(snapshot, waiting=0), roots, measured_running_per_worker=target.running_per_worker, **options
    )

    assert waiting.start is Account.EVAL
    assert waiting.fence == ()
    assert refilled.start is Account.EVAL

    sustained = replace(snapshot, waiting=4)
    pressured = decide_streams(route, sustained, roots, **options)
    assert measured_saturation(route, sustained) == running / 4
    assert pressured.start is None
    assert pressured.fence == roots[-1:]


def test_single_waiting_request_at_low_load_does_not_prevent_refill_after_drain():
    route = replace(MISTRAL, concurrency=8)
    spike = replace(WEST_LOAD, workers=3, running=2, waiting=1)
    idle = replace(spike, running=0, waiting=0)
    decision = decide_streams(
        route,
        idle,
        (),
        starting=False,
        unclaimed_tasks=64,
        headroom={Account.RL: 0, Account.DATA: 54},
        handed_off=False,
        measured_running_per_worker=measured_saturation(route, spike),
    )
    assert decision.start is Account.DATA
    assert measured_saturation(route, replace(spike, running=24)) is None
    assert measured_saturation(route, replace(spike, running=25)) == 25 / 3


@pytest.mark.parametrize(
    ("workers", "running", "waiting", "kv", "broker_queue", "account_slots", "reason"),
    [
        (12, 89, 4, 0.125, 0, 14, "spare_serving_capacity"),
        (8, 47, 3, 0.070, 0, 8, "spare_serving_capacity"),
        (12, 89, 4, 0.125, 0, 7, "daytona_reserve"),
        (12, 89, 4, 0.125, 1, 14, "serving_pressure"),
        (12, 89, 4, 0.650, 0, 14, "serving_pressure"),
        (6, 54, 7, 0.080, 0, 14, "serving_pressure"),
    ],
)
def test_rno_admits_when_unqueued_workers_can_hold_a_full_stream(
    workers, running, waiting, kv, broker_queue, account_slots, reason
):
    route = replace(MISTRAL, concurrency=8)
    load = replace(
        WEST_LOAD, workers=workers, running=running, waiting=waiting, kv_cache_usage=kv, broker_queue=broker_queue
    )
    decision = decide_streams(
        route,
        load,
        ("existing-stream",),
        starting=False,
        unclaimed_tasks=256,
        headroom={Account.EVAL: account_slots},
        handed_off=False,
        measured_running_per_worker=running / workers,
    )

    assert decision.reason == reason
    assert decision.start == (Account.EVAL if reason == "spare_serving_capacity" else None)
    assert decision.fence == (("existing-stream",) if reason == "serving_pressure" else ())


def test_queue_pressure_waits_for_a_boundary_drain_before_fencing_again():
    route = replace(MISTRAL, concurrency=8, running_per_worker=16)
    pressured = replace(WEST_LOAD, workers=6, running=101, waiting=2, kv_cache_usage=0.15)
    options = dict(starting=False, unclaimed_tasks=256, headroom={Account.DATA: 16}, handed_off=False)
    roots = ("earlier-stream", "newest-stream")

    first = decide_streams(route, pressured, roots, **options)
    assert first.fence == ("newest-stream",)

    during_drain = decide_streams(route, pressured, roots[:-1], draining=True, **options)
    assert during_drain.fence == ()
    assert during_drain.start is None

    critical = decide_streams(route, replace(pressured, kv_cache_usage=0.95), roots[:-1], draining=True, **options)
    assert critical.fence == ("earlier-stream",)

    recovered = decide_streams(route, replace(pressured, running=72, waiting=0), roots[:-1], draining=True, **options)
    assert recovered.start == Account.DATA


def test_account_handoff_drains_only_the_closed_account():
    rl = MISTRAL.prefix + "rl-123456789abc"
    data = MISTRAL.prefix + "data-56789abcdef0"
    decision = decide_streams(
        MISTRAL,
        None,
        (rl, data),
        starting=True,
        unclaimed_tasks=400,
        headroom={Account.RL: 0, Account.DATA: 10},
        handed_off=False,
        closed_account_roots=(rl,),
    )
    assert decision.fence == (rl,)
    assert decision.start is None


def test_source_runway_excludes_old_shard_family_and_pool_revision(tmp_path):
    queue_root = str(tmp_path / "queues")
    queue = TeacherQueue(queue_root, "mistral")
    queue.publish(
        [
            {"shard_id": "old-1", "source": "repair", "pool_revision": "accepted", "task_keys": ["old-a"]},
            {"shard_id": "new-1", "source": "repair", "pool_revision": "superseded", "task_keys": ["old-b"]},
            {"shard_id": "new-2", "source": "repair", "pool_revision": "accepted", "task_keys": ["usable"]},
        ],
        release="base",
        source="base.parquet",
    )
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"mistral": {"digest": queue.plan.digest, "covered_shards": []}}))
    config = {
        "queue_root": queue_root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "queues": {
                "mistral": {
                    "queue": "mistral",
                    "source_pins": {"repair": {"pool_revision": "accepted", "shard_prefix": "new-"}},
                    "backlog": [{"source": "repair"}],
                }
            },
        },
    }

    reports = reconcile_queues(
        config,
        (MISTRAL,),
        set(),
        {},
        StoragePath(str(tmp_path)),
        dry_run=True,
        source_selection={"mistral": frozenset({"repair"})},
        lease=None,
    )

    assert reports["mistral"].unclaimed_tasks == 1


def test_dedicated_queue_uses_its_published_plan_and_existing_claims(tmp_path):
    shared = TeacherQueue(str(tmp_path / "shared"), "mistral")
    shared.publish([{"shard_id": "base", "source": "base", "task_keys": ["a"]}], release="base", source="base.parquet")
    base_receipt = tmp_path / "coverage.json"
    base_receipt.write_text(json.dumps({"mistral": {"digest": shared.plan.digest, "covered_shards": []}}))
    dedicated = TeacherQueue(str(tmp_path / "dedicated"), "mistral")
    dedicated.publish(
        [{"shard_id": "followup", "source": "approved", "task_keys": ["b", "c"]}],
        release="approved",
        source="approved.parquet",
    )
    receipt_path = tmp_path / "published.json"
    receipt = {
        "queue": dedicated.root,
        "teacher": dedicated.teacher,
        "region": MISTRAL.cluster,
        "queue_digest": dedicated.plan.digest,
        "staged_manifest": "approved.parquet",
        "source": "approved",
    }
    receipt_path.write_text(json.dumps(receipt))
    assigned = replace(MISTRAL, name="mistral-followup", queue_receipt=str(receipt_path))
    config = {
        "queue_root": shared.root,
        "feeder": {
            "coverage_receipt": str(base_receipt),
            "queues": {"mistral": {"queue": "mistral", "backlog": [{"source": "base"}]}},
        },
    }
    held = dedicated.claim_next(owner="/manual/claimant")
    assert held is not None
    options = {"dry_run": True, "source_selection": {"mistral": frozenset()}, "lease": None}
    reports = reconcile_queues(config, (MISTRAL, assigned), set(), {}, StoragePath(str(tmp_path)), **options)
    assert reports["mistral"].unclaimed_tasks == 1
    assert reports[assigned.name].leased == 1
    assert reports[assigned.name].unclaimed_tasks == 0

    receipt_path.write_text(json.dumps({**receipt, "queue_digest": shared.plan.digest}))
    with pytest.raises(ValueError, match="Publication receipt does not match"):
        reconcile_queues(config, (MISTRAL, assigned), set(), {}, StoragePath(str(tmp_path)), **options)


def test_reconcile_reused_queue_observes_new_plan_appends_and_leases(tmp_path):
    root = str(tmp_path / "queue")
    publisher = TeacherQueue(root, "mistral")
    coverage = tmp_path / "coverage.json"
    config = {
        "queue_root": root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "queues": {"mistral": {"queue": "mistral", "backlog": [{"source": "source"}]}},
        },
    }
    readers = {}

    def rows_ready():
        report = reconcile_queues(
            config,
            (MISTRAL,),
            set(),
            {},
            StoragePath(str(tmp_path)),
            dry_run=True,
            source_selection={"mistral": frozenset()},
            lease=None,
            queue_readers=readers,
        )
        return report["mistral"]

    def publish(shard_id, keys, *, replace_plan=False):
        plan = publisher.publish(
            [{"shard_id": shard_id, "source": "source", "task_keys": keys}],
            release=shard_id,
            source="source.parquet",
            replace=replace_plan,
        )
        coverage.write_text(json.dumps({"mistral": {"digest": plan.digest, "covered_shards": []}}))

    publish("first", ["a"])
    assert rows_ready().unclaimed_tasks == 1

    publish("replacement", ["b", "c"], replace_plan=True)
    assert rows_ready().unclaimed_tasks == 2
    publisher.append(
        [{"shard_id": "followup", "source": "source", "task_keys": ["d"]}],
        release="followup",
        source="source.parquet",
    )
    assert rows_ready().unclaimed_tasks == 3
    lease = publisher.claim_next(owner="/manual/claimant")
    assert lease is not None
    assert rows_ready().unclaimed_tasks == 1
    lease.release()
    assert rows_ready().unclaimed_tasks == 3


def test_refill_uses_index_refresh_interval_and_approval_order():
    start = RateSample("2026-12-27T13:30:00+00:00", {"mistral": 2000})
    end = RateSample("2026-12-27T14:00:00+00:00", {"mistral": 2240})
    manifest = ApprovedManifest("approved-finance", "finance.parquet", "finance")
    later = ApprovedManifest("approved-toolscale", "toolscale.parquet", "toolscale")
    rate = rate_between(start, end)["mistral"]
    assert rate == 480
    assert rate_between(end, end) == {}
    assert next_refill((manifest, later), set(), 1440, rate) is None
    assert next_refill((manifest, later), set(), 1439, rate) == manifest
    assert next_refill((manifest, later), {manifest.release}, 0, None) == later


def test_refill_publishes_first_pending_manifest_into_the_shared_queue(tmp_path, monkeypatch):
    queue = TeacherQueue(str(tmp_path / "queue"), "mistral")
    queue.publish(
        [{"shard_id": "base", "source": "base", "task_keys": ["key-a"]}], release="base", source="base.parquet"
    )
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"mistral": {"digest": queue.plan.digest, "covered_shards": ["base"]}}))
    manifest = tmp_path / "approved.parquet"
    row = dict.fromkeys(PLAN_COLUMNS) | {
        "shard_id": "spreadsheet-1",
        "teacher": "mistral",
        "source": "spreadsheet",
        "task_keys": ["key-b"],
        "pass": 1,
        "queue_position": 0,
    }
    pq.write_table(pa.Table.from_pylist([row]), manifest)
    config = {
        "queue_root": queue.root,
        "feeder": {
            "coverage_receipt": str(coverage),
            "queues": {
                "mistral": {
                    "queue": "mistral",
                    "backlog": [
                        {"source": "base"},
                        {"release": "approved-1", "source": "spreadsheet", "manifest": str(manifest)},
                    ],
                }
            },
        },
    }
    records = Mock()
    monkeypatch.setattr(feeder, "record", records)
    options = {"source_selection": {"mistral": frozenset()}, "lease": None}
    arguments = (config, (MISTRAL,), set(), {}, StoragePath(str(tmp_path)))
    report = reconcile_queues(*arguments, **options, dry_run=False)["mistral"]
    assert report.unclaimed_tasks == 1
    assert report.sources == ("base", "spreadsheet")
    claim = queue.claim_next(owner="feeder", eligible=lambda entry: entry.row["source"] == "spreadsheet")
    assert claim is not None and claim.shard_id == "spreadsheet-1"
    reconcile_queues(*arguments, **options, dry_run=False)
    records.assert_called_once()
    assert records.call_args.args[2]["receipt"]["release"] == "approved-1"


def test_canonical_refill_publishes_new_work_and_reuses_existing_shard(tmp_path, monkeypatch):
    def manifest_row(shard, source, keys):
        return dict.fromkeys(PLAN_COLUMNS) | {
            "shard_id": shard,
            "source": source,
            "teacher": "mistral",
            "pool_revision": "sample-pin",
            "task_ids": keys,
            "task_keys": keys,
        }

    base = manifest_row("existing", "spreadsheet", ["existing-key"])
    exhausted = manifest_row("retry-exhausted", "spreadsheet", ["exhausted-key"])
    discarded = manifest_row("obsolete", "spreadsheet", ["obsolete-key"])
    partial = manifest_row("partial-parent", "spreadsheet", ["indexed-key", "legacy-key", "remaining-key"])
    postgres = manifest_row("held-parent", feeder.POSTGRES_HOLD_SOURCE, ["held-key"])
    queue = TeacherQueue(str(tmp_path / "queue"), "mistral")
    queue.publish([base, exhausted, discarded], release="base", source="original.parquet")
    for _ in range(MAX_SHARD_ATTEMPTS):
        claim = queue.claim_next(owner="feeder", eligible=lambda entry: entry.shard_id == "retry-exhausted")
        assert claim is not None
        queue.complete(
            claim, rollout_parquet="partial.parquet", rows_written=0, region=feeder.RNO_CLUSTER, state="partial"
        )
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({"mistral": {"digest": queue.plan.digest, "covered_shards": []}}))
    manifest = tmp_path / "manifest.v96.parquet"
    pq.write_table(pa.Table.from_pylist([base, exhausted, partial, postgres]), manifest)
    assignments = tmp_path / "assignments.parquet"
    keys = ["existing-key", "exhausted-key", "indexed-key", "legacy-key", "remaining-key", "held-key"]
    pq.write_table(pa.table({"teacher": ["mistral"] * len(keys), "pool_task_key": keys}), assignments)
    owners = tmp_path / "owners.json"
    legacy_manifest = tmp_path / "legacy.parquet"
    pq.write_table(pa.Table.from_pylist([manifest_row("legacy", "spreadsheet", ["legacy-key"])]), legacy_manifest)
    owners.write_text(json.dumps([[str(legacy_manifest), "mistral", 0, "/benfeuer/legacy"]]))
    config = {
        "queue_root": queue.root,
        "log_root": str(tmp_path),
        "feeder": {
            "coverage_receipt": str(coverage),
            "out_root": str(tmp_path / "rollouts"),
            "routes": [],
            "queues": {"mistral": {"queue": "mistral", "backlog": []}},
            "canonical_refill": {
                "teachers": ["mistral"],
                "manifest": str(manifest),
                "manifest_version": 96,
                "assignments": str(assignments),
                "active_slots": str(owners),
                "held_sources": [],
                "teacher_holds": {},
            },
        },
    }

    def canonical_lookup(request):
        refresh = "2026-12-28T22:00:00Z"
        if request.method == "POST":
            assert json.loads(request.content)["keys"] == [
                "exhausted-key",
                "existing-key",
                "indexed-key",
                "remaining-key",
            ]
            return httpx.Response(200, json={"refreshed_at": refresh, "indexed_keys": ["indexed-key"]})
        return httpx.Response(
            200,
            json={
                "refreshed_at": refresh,
                "shards": [
                    {"shard_id": "retry-exhausted", "source": "spreadsheet", "state": "partial"},
                    {"shard_id": "partial-parent", "source": "spreadsheet", "state": "partial"},
                    {"shard_id": "existing", "source": "spreadsheet", "state": "not_started"},
                    {"shard_id": "held-parent", "source": feeder.POSTGRES_HOLD_SOURCE, "state": "not_started"},
                ],
            },
        )

    endpoint = SimpleNamespace(url="http://hublot.local", metadata={"job_id": feeder.HUBLOT_CANONICAL_PREFIX + "test"})
    resolver = SimpleNamespace(resolve=lambda _: SimpleNamespace(endpoints=[endpoint]))
    iris_client = SimpleNamespace(job_state=lambda _: JobState.RUNNING)
    monkeypatch.setattr(feeder, "iris_ctx", lambda: SimpleNamespace(resolver=resolver, client=iris_client))
    client = httpx.Client(transport=httpx.MockTransport(canonical_lookup))
    monkeypatch.setattr(feeder.httpx, "Client", lambda **_: client)
    route = replace(MISTRAL, cluster=feeder.RNO_CLUSTER)
    report = reconcile_queues(
        config,
        (route,),
        set(),
        {},
        StoragePath(str(tmp_path / "receipts")),
        dry_run=False,
        source_selection={"mistral": frozenset()},
        lease=None,
    )["mistral"]
    assert report.unclaimed_tasks == 2
    snapshot = json.loads(StoragePath(report.canonical_shards).read_text())
    assert snapshot["shards"] == ["existing"]
    assert snapshot["partial_shards"] == []
    appended = [entry for entry in queue.entries() if entry.plan_release]
    assert len(appended) == 1
    assert appended[0].row["task_keys"] == ["remaining-key"]
    assert appended[0].row["hublot_parent_shard"] == "partial-parent"


@pytest.mark.parametrize("task_terminal", [False, True])
def test_legacy_handoff_keeps_interrupted_parent_reserved(tmp_path, task_terminal):
    queue = TeacherQueue(str(tmp_path / "queue"), "mistral")
    manifest = tmp_path / "legacy.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"shard_id": "interrupted", "teacher": "mistral", "task_keys": ["pending"]},
                {"shard_id": "untouched", "teacher": "mistral", "task_keys": ["ready"]},
            ]
        ),
        manifest,
    )
    owner = "/benfeuer/legacy"
    slots = tmp_path / "active.json"
    slots.write_text(json.dumps([[str(manifest), "mistral", 0, owner]]))
    receipt = tmp_path / "retirement.json"
    receipt.write_text(
        json.dumps(
            {
                "owner": owner,
                "manifest": str(manifest),
                "task_terminal": task_terminal,
                "protected_shards": ["interrupted"],
                "packed_task_keys": ["archived"],
            }
        )
    )
    config = {
        "feeder": {
            "canonical_refill": {"active_slots": str(slots), "retirement_receipts": {owner: str(receipt)}},
            "queues": {"mistral": {"backlog": []}},
            "routes": [],
        }
    }
    client = Mock()
    client.job_state.return_value = JobState.KILLED
    expected = {"pending", "archived"} if task_terminal else {"pending", "ready"}
    assert feeder.hublot_reserved_keys(config, MISTRAL, queue, client) == expected


def test_verified_legacy_slot_reserves_exact_region_and_stream_zero(tmp_path):
    manifest = tmp_path / "legacy.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {
                "teacher": ["mistral"] * 3,
                "region": ["cw-rno2a", "cw-rno2a", "cw-us-west-01a"],
                "runner_stream": [0, 1, 0],
                "task_keys": [["rno-zero"], ["rno-one"], ["west-zero"]],
            }
        ),
        manifest,
    )
    assert read_reserved_task_keys(str(manifest), "mistral", 0, region="cw-rno2a") == {"rno-zero"}
    assert read_reserved_task_keys(str(manifest), "mistral", 0) == {"rno-zero", "rno-one", "west-zero"}
    assert read_reserved_task_keys(str(manifest), "mistral", 0, region="cw-rno2a", shard_ids=[]) == set()


def test_source_priority_falls_back_when_the_earlier_pool_is_leased(tmp_path):
    queue = TeacherQueue(str(tmp_path), "muse")
    queue.publish(
        [
            {"shard_id": "spreadsheet", "source": "spreadsheet", "task_keys": ["key-a"]},
            {"shard_id": "math", "source": "math_tir", "task_keys": ["key-b"]},
        ],
        release="approved",
        source="approved.parquet",
    )

    def priority(entry):
        return int(entry.row["source"] != "math_tir")

    earlier = queue.claim_next(owner="feeder-first", priority=priority)
    assert earlier is not None and earlier.shard_id == "math"
    fallback = queue.claim_next(owner="feeder-second", priority=priority)
    assert fallback is not None and fallback.shard_id == "spreadsheet"


@pytest.mark.parametrize(
    ("preferred", "expected"),
    [
        (["blank"], ["blank", "partial", "regular"]),
        ([], ["partial", "regular", "blank"]),
    ],
)
def test_matrix_priority_prefers_blank_sources_and_keeps_normal_work_available(
    tmp_path, monkeypatch, preferred, expected
):
    queue = TeacherQueue(str(tmp_path / "queue"), "muse")
    rows = []
    for source in ("partial", "regular", "blank", "held"):
        rows.append(
            {
                "shard_id": source,
                "source": source,
                "teacher": "muse",
                "teacher_repo": "test/repo",
                "teacher_revision": "test-revision",
                "teacher_license": "mit",
                "region": "cw-rno2a",
                "agentic": True,
                "harness": "shell",
                "task_ids": [source],
                "task_keys": [f"key-{source}"],
                "pool": "test-pool.parquet",
                "pool_revision": "pool-revision",
                "hublot_state": "partial" if source == "partial" else "not_started",
            }
        )
    queue.publish(rows, release="hublot-v96-test", source="test-pool.parquet")
    control = tmp_path / "rollouts" / "control"
    control.mkdir(parents=True)
    (control / "matrix-source-priority.json").write_text(
        json.dumps({"preferred_sources": preferred, "held_sources": ["held"]})
    )
    arguments = SimpleNamespace(
        out_root=str(control.parent),
        teacher="muse",
        only_source=["partial", "regular", "blank", "held"],
        allow_blocked_source=False,
        release_prefix="hublot-v",
        prioritize_sources=True,
        route_stop_marker=None,
        sandbox_org=None,
        backend="daytona",
        endpoint="/serve/test-muse",
        accept_observed_egress=False,
        region="cw-rno2a",
    )
    observed = []

    def finish(row, **kwargs):
        observed.append(row.shard.source)
        return {"state": "complete", "rows_written": 1, "tasks": 1}

    monkeypatch.setattr(queue_runner, "iris_ctx", lambda: SimpleNamespace(job_id="/test/claimant"))
    monkeypatch.setattr(queue_runner, "run_shard_row", finish)

    canonical = {"partial": 0, "regular": 1, "blank": 1, "held": 1}
    count = queue_runner.run_worker(
        arguments, None, queue, "endpoint", 4, 0, 4, {"shards": set()}, frozenset(), {}, canonical
    )

    assert count == len(expected)
    assert observed == expected
    assert queue.receipt_ids() == set(expected)


def test_controller_handoff_keeps_existing_claims_and_bypasses_the_legacy_lease(tmp_path, monkeypatch):
    directory = StoragePath(str(tmp_path))
    old = JobName.from_string("/benfeuer/feeder-outgoing")
    new = JobName.from_string("/benfeuer/feeder-incoming")
    old_child = JobName.from_string(f"{old}/feeder-mistral-rno-data-0123456789ab")
    new_child = JobName.from_string(f"{new}/feeder-mistral-rno-data-123456789abc")
    route = {
        "name": "mistral-rno",
        "teacher": "mistral",
        "cluster": "cw-rno2a",
        "endpoint": "/serve/mistral",
        "running_per_worker": 16,
        "concurrency": 8,
    }
    config = {"feeder": {"out_root": str(directory), "routes": [route]}}
    client = Mock()

    def list_jobs(*, prefix, state):
        if state is not JobState.RUNNING:
            return []
        return [
            SimpleNamespace(job_id=root, submitted_at=None)
            for root in (old_child, new_child)
            if str(root).startswith(prefix)
        ]

    client.list_jobs.side_effect = list_jobs
    client.job_state.return_value = JobState.RUNNING
    monkeypatch.setattr(feeder, "record", Mock())
    admission = distributed_lock.create_lock(str(directory / "admission.json"))
    assert admission.try_acquire()
    first = feeder.claim_controller(client, directory, old, None, admission, directory, config)
    assert first == feeder.ControllerOwnership(str(old))
    legacy = distributed_lock.create_lock(str(directory / "controller.json"))
    assert legacy.try_acquire()

    queue = TeacherQueue(str(tmp_path / "shared"), "mistral")
    queue.publish(
        [{"shard_id": "leased", "task_keys": ["a"]}, {"shard_id": "unleased", "task_keys": ["b"]}],
        release="approved",
        source="approved.parquet",
    )
    old_claim = queue.claim_next(owner=str(old_child))
    assert old_claim is not None and old_claim.shard_id == "leased"
    assert feeder.claim_controller(client, directory, new, None, admission, directory, config) == first
    with pytest.raises(ValueError, match="expected /benfeuer/feeder-unrelated"):
        feeder.claim_controller(client, directory, new, "/benfeuer/feeder-unrelated", admission, directory, config)

    old_stop = queue_runner.stop_marker(str(directory), str(old_child))
    new_stop = queue_runner.stop_marker(str(directory), str(new_child))
    assert not old_stop.exists()
    transferred = feeder.claim_controller(client, directory, new, str(old), admission, directory, config)
    assert old_stop.exists()
    assert not new_stop.exists()
    assert transferred == feeder.ControllerOwnership(str(new), (str(old),))
    assert feeder.claim_controller(client, directory, old, None, admission, directory, config) == transferred
    new_claim = queue.claim_next(owner=str(new_child))
    assert new_claim is not None and new_claim.shard_id == "unleased"
    assert queue.report().claimed == 2
    legacy.release()
    admission.release()


def test_admission_check_rejects_a_lost_lease(tmp_path):
    path = str(tmp_path / "admission.json")
    lease = distributed_lock.create_lock(path, worker_id="outgoing")
    replacement = distributed_lock.create_lock(path, worker_id="incoming")
    assert lease.try_acquire()
    feeder.check_admission(lease)
    lease.release()
    assert replacement.try_acquire()
    with pytest.raises(distributed_lock.LeaseLostError):
        feeder.check_admission(lease)
    assert replacement.active_holder_id() == "incoming"
    replacement.release()


def test_controller_reads_the_new_backlog_and_keeps_its_deployed_routes(tmp_path, monkeypatch):
    path = tmp_path / "fleet.json"
    shared = StoragePath(str(tmp_path))
    deployed = {
        "queue_root": "/queues",
        "feeder": {
            "out_root": "/rollouts",
            "coverage_receipt": "/coverage.json",
            "routes": ["existing-route"],
            "queues": {"mistral": {"queue": "mistral", "backlog": [{"source": "base"}]}},
        },
    }
    assert feeder.read_approved_fleet(deployed, shared) == deployed
    updated = json.loads(json.dumps(deployed))
    updated["feeder"]["routes"] = ["new-route"]
    updated["feeder"]["queues"]["mistral"]["backlog"].append(
        {"source": "spreadsheet", "release": "approved-1", "manifest": "/approved.parquet"}
    )
    receipts = Mock()
    monkeypatch.setattr(feeder, "record", receipts)
    feeder.publish_approved_fleet(updated, shared, "cw-rno2a")
    feeder.publish_approved_fleet(updated, shared, "cw-rno2a")
    receipts.assert_called_once()
    active = feeder.read_approved_fleet(deployed, shared)["feeder"]
    assert active["queues"] == updated["feeder"]["queues"]
    assert active["routes"] == ["existing-route"]

    updated["queue_root"] = "/different-queues"
    path.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="deployed queues and coverage receipt"):
        feeder.read_approved_fleet(deployed, shared)


def test_hublot_sample_follows_the_canonical_production_registration(monkeypatch):
    context = Mock()
    overlay = Mock(url="http://overlay", metadata={"job_id": "/benfeuer/hublot-155-main-overlay"})
    production = Mock(url="http://production", metadata={"job_id": "/benfeuer/hublot-155-canonical-production-0205-v2"})
    context.resolver.resolve.return_value.endpoints = [overlay, production]
    monkeypatch.setattr(feeder, "iris_ctx", lambda: context)

    def overview(url, **_):
        indexed = 2240 if url.startswith(production.url) else 1000
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "refresh": {"last_refresh_at": "2026-12-28T07:35:14Z"},
                "teachers": [{"teacher": "mistral", "indexed_rows": indexed, "graded_rows": 970}],
            },
        )

    monkeypatch.setattr(feeder.httpx, "get", overview)

    assert feeder.hublot_sample() == RateSample("2026-12-28T07:35:14Z", {"mistral": 2240}, {"mistral": 970})


def test_throughput_snapshot_does_not_regress_when_a_waiting_controller_publishes(tmp_path):
    shared = StoragePath(str(tmp_path))
    publisher_window = []
    reader_window = []
    initial = RateSample("2026-12-28T00:00:00+00:00", {"mistral": 1000})
    stale = RateSample("2026-12-28T00:15:00+00:00", {"mistral": 1100})
    fresh = RateSample("2026-12-28T00:30:00+00:00", {"mistral": 1300})

    feeder.update_throughput(shared, publisher_window, initial, dry_run=False)
    feeder.update_throughput(shared, reader_window, None, dry_run=False)
    feeder.update_throughput(shared, publisher_window, fresh, dry_run=False)
    rates = feeder.update_throughput(shared, publisher_window, stale, dry_run=False)

    assert rates == {"mistral": 600}
    assert feeder.update_throughput(shared, reader_window, None, dry_run=False) == rates


def test_held_shard_does_not_block_an_appended_successor(tmp_path, monkeypatch):
    queue = TeacherQueue(str(tmp_path), "mistral", worker_id="first")
    worker = TeacherQueue(str(tmp_path), "mistral", worker_id="second")
    queue.publish([{"shard_id": "held", "task_keys": ["h"]}], release="base", source="base.parquet")

    held = queue.claim_next(owner="/manual/claimant")
    assert held is not None
    assert worker.claim_next(owner="/feeder/claimant") is None
    rows = [{"shard_id": "new", "task_keys": ["a", "b"]}]
    appended = queue.append(rows, release="next", source="approved.parquet")
    assert worker.append(rows, release="next", source="approved.parquet") == appended
    with pytest.raises(QueueConflict):
        queue.append(rows, release="another", source="other.parquet")

    report = worker.report()
    assert (report.claimed, report.unclaimed, report.unclaimed_tasks) == (1, 1, 2)
    successor = worker.claim_next(owner="/feeder/claimant")
    assert successor is not None and successor.shard_id == "new"
    worker.complete(successor, rollout_parquet="new.parquet", rows_written=2, region="test")

    now = distributed_lock.time.time()
    monkeypatch.setattr(distributed_lock.time, "time", lambda: now + distributed_lock.HEARTBEAT_TIMEOUT + 1)
    replacement = worker.claim_next(owner="/feeder/replacement")
    assert replacement is not None and replacement.shard_id == "held"
    assert replacement.root == "/feeder/replacement"


def test_route_uses_measured_unqueued_workers_with_local_pressure():
    route = replace(MISTRAL, running_per_worker=16, concurrency=8)
    load = replace(
        WEST_LOAD, workers=14, running=133, waiting=11, kv_cache_usage=0.18, unqueued=feeder.UnqueuedLoad(7, 63)
    )
    options = dict(
        starting=False,
        unclaimed_tasks=128,
        headroom={Account.RL: 250},
        handed_off=False,
        account_priority=(Account.RL,),
    )
    placement = decide_streams(route, load, (), **options)
    assert placement.start == Account.RL
    assert feeder.spare_on_unqueued_workers(route, load) == 49
    assert decide_streams(route, replace(load, unqueued=None), (), **options).reason == "serving_pressure"
    assert decide_streams(route, replace(load, broker_queue=1), (), **options).reason == "serving_pressure"


@pytest.mark.parametrize(
    ("queued_cache", "idle_cache", "admit"), [(0.55, 0.25, True), (0.55, 0.55, False), (0.91, 0.25, False)]
)
def test_admission_uses_local_cache_headroom_on_unqueued_replicas(queued_cache, idle_cache, admit):
    root = "/unit/kimi-rno"
    log = Mock()
    log.query.return_value = pa.Table.from_pylist(
        [
            {"job_id": worker, "name": name, "value": value}
            for worker, running, waiting, cache in (
                (root + "/worker-0", 10.0, 1.0, queued_cache),
                (root + "/worker-1", 6.0, 0.0, idle_cache),
                (root + "/worker-2", 7.0, 0.0, 0.60),
            )
            for name, value in (
                ("num_requests_running", running),
                ("num_requests_waiting", waiting),
                ("kv_cache_usage_perc", cache),
            )
        ]
    )
    load = TelemetrySnapshot(log, "cw-rno2a", (), 100_000).load_for_roots({root}, regional=True)
    assert load is not None
    route = Route("kimi-rno", "kimi", "cw-rno2a", "/serve/teacher-kimi", 16, 8)
    decision = decide_streams(
        route,
        load,
        (),
        starting=False,
        unclaimed_tasks=32,
        headroom={Account.DATA: 8},
        handed_off=False,
    )
    assert decision.start == (Account.DATA if admit else None)


def test_route_load_excludes_gauges_duplicated_by_broker():
    root = "/benfeuer/teacher-mistral-west"
    finelog = Mock()
    finelog.query.return_value = pa.Table.from_pylist(
        [
            {"job_id": job, "name": name, "value": value}
            for job, running, kv in ((root, 6, 0.1), (root + "/worker-0", 6, 0.1), (root + "/worker-1", 17, 0.2))
            for name, value in (
                ("num_requests_running", float(running)),
                ("num_requests_waiting", 0.0),
                ("kv_cache_usage_perc", kv),
            )
        ]
    )
    snapshot = TelemetrySnapshot(finelog, "cw-us-west-01a", (), 100_000)
    load = snapshot.load_for_roots({root}, regional=True)
    assert load is not None
    assert (load.workers, load.running, load.kv_cache_usage) == (2, 23, 0.2)
    assert load.unqueued == feeder.UnqueuedLoad(2, 23)


@pytest.mark.parametrize("broker_gauge_present", [False, True])
def test_partial_regional_route_load_uses_worker_gauges_and_preserves_pressure(monkeypatch, broker_gauge_present):
    broker = "/unit/inkling-broker"
    single = "/unit/inkling-single"
    route = Route("inkling-east", "inkling", "cw-us-east-02a", "/serve/teacher-inkling", 16, 12)
    primary = [
        SimpleNamespace(name=route.endpoint, task_id=f"{broker}/0", address="http://broker.test"),
        SimpleNamespace(name=route.endpoint, task_id=f"{single}/0", address="http://single.test"),
    ]
    auxiliaries = [
        SimpleNamespace(
            name=f"/serve/{worker}-auxiliary", task_id=f"{broker}/{worker}/0", address=f"http://{worker}.test"
        )
        for worker in ("worker-a", "worker-b")
    ]
    visible_roots = [single, broker] if broker_gauge_present else [single]
    finelog = Mock()
    finelog.query.return_value = pa.Table.from_pylist(
        [
            {"job_id": f"{root}/0", "name": name, "value": value}
            for root in visible_roots
            for name, value in (
                ("num_requests_running", 4.0),
                ("num_requests_waiting", 0.0),
                ("kv_cache_usage_perc", 0.1),
                ("queue_depth", 2.0 if root == single else 0.0),
            )
        ]
    )
    probes = {
        ("http://worker-a.test", "http://worker-b.test"): replace(WEST_LOAD, workers=2, running=23, waiting=4),
        ("http://single.test",): replace(WEST_LOAD, workers=1, running=10, waiting=0),
    }
    monkeypatch.setattr(feeder, "probe_vllm", lambda addresses: probes[tuple(addresses)])

    load = feeder.read_route_load(finelog, route, 100, [*primary, *auxiliaries])

    assert load is not None
    assert (load.workers, load.running, load.waiting, load.broker_queue, load.observed_roots) == (3, 33, 4, 2, 2)
    decision = decide_streams(
        route, load, (), starting=False, unclaimed_tasks=32, headroom={Account.DATA: 12}, handed_off=False
    )
    assert decision.reason == "serving_pressure"


def test_direct_dp_gauges_use_only_the_exact_verified_worker_cap(monkeypatch):
    route = replace(MISTRAL, adaptive_admission=True)
    broker = "/unit/mistral"
    worker = f"{broker}/worker"
    registrations = [
        SimpleNamespace(name=route.endpoint, task_id=f"{broker}/0", address="http://broker.test"),
        SimpleNamespace(name=f"{route.endpoint}-auxiliary", task_id=f"{worker}/0", address="http://worker.test"),
    ]
    metrics = "\n".join(
        f'vllm:{metric}{{engine="{engine}"}} {value}'
        for engine in (0, 1)
        for metric, value in (("num_requests_running", 3), ("num_requests_waiting", 0), ("kv_cache_usage_perc", 0.2))
    )
    http = Mock(
        return_value=httpx.Response(200, text=metrics, request=httpx.Request("GET", "http://worker.test/metrics"))
    )
    monkeypatch.setattr(httpx, "get", http)
    finelog = Mock()
    finelog.query.return_value = pa.Table.from_pylist([])

    load = feeder.read_route_load(finelog, route, 100, registrations, {worker: 1024, broker: 64})

    assert load is not None and (load.workers, load.running, load.sequence_capacity) == (2, 6, 2048)
    http.assert_called_once_with("http://worker.test/metrics", timeout=5.0)


def test_nested_teacher_load_ignores_sibling_workers_and_queue(monkeypatch):
    parent = "/unit/rno-autobalance"
    servo = f"{parent}/teacher-ergo"
    sibling = f"{parent}/teacher-kimi"
    route = Route("ergo-rno", "ergo", "cw-rno2a", "/serve/teacher-ergo", 40, 8)
    endpoints = [
        SimpleNamespace(name=route.endpoint, task_id=f"{servo}/0", address="http://ergo.test"),
        SimpleNamespace(name="/serve/teacher-kimi", task_id=f"{sibling}/0", address="http://kimi.test"),
        SimpleNamespace(
            name="/serve/ergo-worker-auxiliary", task_id=f"{servo}/worker/0", address="http://ergo-worker.test"
        ),
        SimpleNamespace(
            name="/serve/kimi-worker-auxiliary", task_id=f"{sibling}/worker/0", address="http://kimi-worker.test"
        ),
    ]

    with closing(sqlite3.connect(":memory:")) as database:
        database.row_factory = sqlite3.Row
        database.create_function("json_get", 2, lambda payload, key: json.loads(payload).get(key))
        database.create_function("starts_with", 2, str.startswith)
        database.execute(
            f'CREATE TABLE "{VLLM_TABLE}" (job_id TEXT, name TEXT, value REAL, '
            "timestamp_ms INTEGER, seq INTEGER, cluster TEXT, attributes_json TEXT)"
        )
        database.executemany(
            f'INSERT INTO "{VLLM_TABLE}" VALUES (?, ?, ?, 99999, 0, ?, ?)',
            [
                (job, name, value, route.cluster, "{}")
                for job, name, value in (
                    (f"{servo}/0", "queue_depth", 0.0),
                    (f"{sibling}/worker/0", "num_requests_running", 12.0),
                    (f"{sibling}/worker/0", "num_requests_waiting", 6.0),
                    (f"{sibling}/worker/0", "kv_cache_usage_perc", 0.4),
                )
            ],
        )
        finelog = Mock()
        finelog.query.side_effect = lambda sql: pa.Table.from_pylist([dict(row) for row in database.execute(sql)])
        probe = Mock(return_value=replace(WEST_LOAD, workers=1, running=5, waiting=0))
        monkeypatch.setattr(feeder, "probe_vllm", probe)
        load = feeder.read_route_load(finelog, route, 100, endpoints)

    probe.assert_called_once_with(["http://ergo-worker.test"])
    assert load is not None
    assert (load.workers, load.running, load.waiting, load.broker_queue) == (1, 5, 0, 0)
    decision = decide_streams(
        route, load, (), starting=False, unclaimed_tasks=32, headroom={Account.DATA: 8}, handed_off=False
    )
    assert decision.start is Account.DATA


@pytest.mark.parametrize("warming_replicas", [0, 1])
def test_autoscaler_counts_nested_serving_replicas_once(warming_replicas):
    endpoint = "/serve/teacher-kimi"
    manual = "/test/teacher-kimi"
    first = "/test/autoscaler/teacher-kimi-auto-1"
    second = "/test/autoscaler/teacher-kimi-auto-2"
    pending = "/test/autoscaler/teacher-kimi-auto-3"
    registrations = [f"{manual}/0", f"{first}/worker/0", f"{first}/worker/1", f"{second}/0"]
    client = Mock()
    client.list_endpoint_instances.return_value = [SimpleNamespace(task_id=task) for task in registrations]
    teacher = autoscaler.Teacher("kimi", "kimi", endpoint, "kimi.yaml", "cw-rno2a", 1, 8)
    config = autoscaler.Config("unused", "unused", (teacher,))
    load = AliasLoad(3, 35, 6, 0.6, 0, 0.15, 1200)
    state = autoscaler.TeacherState(auto_roots=[first, second, *([pending] if warming_replicas else [])])

    signal, _ = autoscaler.observe(client, config, teacher, load, state)

    assert signal.replicas == 3 + warming_replicas


def test_telemetry_export_queue_cannot_block_an_idle_teacher():
    root = "/benfeuer/teacher-muse-w2-mm"
    region = "cw-us-west-01a"
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        connection.create_function("json_get", 2, lambda payload, key: json.loads(payload).get(key))
        connection.create_function("starts_with", 2, str.startswith)
        connection.execute(
            f'CREATE TABLE "{VLLM_TABLE}" (job_id TEXT, name TEXT, value REAL, '
            "timestamp_ms INTEGER, seq INTEGER, cluster TEXT, attributes_json TEXT)"
        )
        connection.executemany(
            f'INSERT INTO "{VLLM_TABLE}" VALUES (?, ?, ?, 99999, 0, ?, ?)',
            [
                (root, name, value, region, json.dumps(attributes))
                for name, value, attributes in (
                    ("num_requests_running", 0, {}),
                    ("num_requests_waiting", 0, {}),
                    ("kv_cache_usage_perc", 0.01, {}),
                    ("queue_depth", 137, {"queue_kind": "telemetry_export"}),
                )
            ],
        )
        finelog = Mock()
        finelog.query.side_effect = lambda sql: pa.Table.from_pylist([dict(row) for row in connection.execute(sql)])
        snapshot = TelemetrySnapshot(finelog, region, (), 100_000)
        load = snapshot.load_for_roots({root}, regional=True)
        params = dict(starting=False, unclaimed_tasks=320, headroom={Account.DATA: 12}, handed_off=False)
        assert decide_streams(MISTRAL, load, (), **params).start == Account.DATA

        connection.execute(f'UPDATE "{VLLM_TABLE}" SET value=1 WHERE name="num_requests_waiting"')
        load = snapshot.load_for_roots({root}, regional=True)
        assert decide_streams(MISTRAL, load, (), **params).reason == "serving_pressure"


def test_controller_owns_only_its_direct_route_claimants():
    parent = JobName.from_string("/benfeuer/feeder-mistral-west-pilot")
    claimant = f"{MISTRAL.prefix}data-123456789abc"
    own = Mock(job_id=parent.child(claimant), submitted_at=None)
    other_parent = JobName.from_string("/benfeuer/feeder-other-west")
    legacy = Mock(job_id=other_parent.child(claimant), submitted_at=None)
    nested = Mock(job_id=parent.child("stray").child(claimant), submitted_at=None)
    assert owned_jobs([legacy, nested, own], MISTRAL, parent) == [(own, Account.DATA)]


def test_teacher_sources_allow_distinct_slices_on_one_controller():
    sources = teacher_sources(
        ["mistral=math_tir", "deepseek=TaskTrove:laion__toolscale-v4"],
        {"mistral", "deepseek"},
    )
    assert sources == {
        "mistral": {"math_tir"},
        "deepseek": {"TaskTrove:laion__toolscale-v4"},
    }
