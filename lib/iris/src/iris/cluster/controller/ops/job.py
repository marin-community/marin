# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate-scoped commands for jobs: submit, cancel, complete, remove_finished."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from rigging.timing import Timestamp
from sqlalchemy import Integer, bindparam, cast, func, insert, select

from iris.cluster.controller import observability_rows, reads, writes
from iris.cluster.controller.audit_logging import log_event
from iris.cluster.controller.codec import (
    constraints_to_json,
    entrypoint_to_json,
    proto_to_json,
)
from iris.cluster.controller.db import Tx
from iris.cluster.controller.projections.endpoints import EndpointsProjection
from iris.cluster.controller.projections.run_templates import RunTemplatesProjection
from iris.cluster.controller.reconcile import ReconcileState
from iris.cluster.controller.reconcile.commit import commit_effects
from iris.cluster.controller.reconcile.effects import ControllerEffects
from iris.cluster.controller.reconcile.loader import load_closed_snapshot
from iris.cluster.controller.reconcile.policy import (
    MAX_REPLICAS_PER_JOB,
)
from iris.cluster.controller.schema import (
    job_config_table,
    job_workdir_files_table,
    jobs_table,
)
from iris.cluster.egress import format_egress_rule
from iris.cluster.types import LOCAL_ADMIN_SUBMITTER, LOCAL_CLUSTER, TERMINAL_JOB_STATES, JobName, job_tags_dict
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.proto_display import priority_band_rank
from iris.time_proto import duration_from_proto


def _extract_resource_cols(resources: job_pb2.ResourceSpecProto | None) -> tuple[int, int, int, str | None]:
    """Return ``(cpu_millicores, memory_bytes, disk_bytes, device_json)`` columns.

    Missing resources map to zeros and a NULL device json.
    """
    if resources is None:
        return 0, 0, 0, None
    return (
        int(resources.cpu_millicores),
        int(resources.memory_bytes),
        int(resources.disk_bytes),
        proto_to_json(resources.device),
    )


def _materialize_tasks(
    cur: Tx,
    *,
    job_id: JobName,
    num_tasks: int,
    submitted_at_ms: int,
    max_retries_failure: int,
    max_retries_preemption: int,
    priority_root_submitted_ms: int,
    priority_band: int,
) -> None:
    """Insert ``num_tasks`` PENDING task rows for ``job_id``.

    Reserves a contiguous ``priority_insertion`` block so the job's tasks sort together.
    """
    insertion_base = writes.reserve_priority_insertion_base(cur)
    rows = [
        writes.task_row(
            task_id=job_id.task(idx),
            job_id=job_id,
            task_index=idx,
            state=job_pb2.TASK_STATE_PENDING,
            submitted_at_ms=submitted_at_ms,
            max_retries_failure=max_retries_failure,
            max_retries_preemption=max_retries_preemption,
            priority_neg_depth=-job_id.depth,
            priority_root_submitted_ms=priority_root_submitted_ms,
            priority_insertion=insertion_base + idx,
            priority_band=priority_band,
        )
        for idx in range(num_tasks)
    ]
    writes.bulk_insert_tasks(cur, rows)


def resolve_priority_band(requested_band: int, inherited_band: int | None, max_band: int) -> job_pb2.PriorityBand:
    """Resolve ``PRIORITY_BAND_INHERIT`` to a real band. Call at ingestion only.

    Args:
        requested_band: The band on the launch request; INHERIT means the client asked for none.
        inherited_band: The parent job's stored band, or ``None`` for a root job.
        max_band: The job owner's highest submittable band. A root job that asks for no band
            gets INTERACTIVE, or ``max_band`` when it ranks below INTERACTIVE.
    """
    if requested_band != job_pb2.PRIORITY_BAND_INHERIT:
        return job_pb2.PriorityBand.ValueType(requested_band)
    if inherited_band:
        return job_pb2.PriorityBand.ValueType(inherited_band)
    if priority_band_rank(max_band) > priority_band_rank(job_pb2.PRIORITY_BAND_INTERACTIVE):
        return job_pb2.PriorityBand.ValueType(max_band)
    return job_pb2.PRIORITY_BAND_INTERACTIVE


@dataclass(frozen=True)
class JobInsertResult:
    """What :func:`insert_job_and_config` computed, for the task-materialization
    and audit steps the caller runs next."""

    replicas: int
    effective_submission_ms: int
    root_submitted_ms: int
    validation_error: str | None


def submit(
    cur: Tx,
    *,
    job_id: JobName,
    request: controller_pb2.Controller.LaunchJobRequest,
    ts: Timestamp,
    priority_band: int,
    submitting_user: str | None = None,
    managed_storage_credentials: bool = False,
) -> None:
    """Insert the job row and expand its tasks. Caller owns the transaction.

    ``priority_band`` must already be resolved — see :func:`resolve_priority_band`.
    ``submitting_user`` is the authenticated principal for a root submission; a
    child ignores it and inherits its root's value (see :func:`insert_job_and_config`).
    """
    inserted = insert_job_and_config(
        cur,
        job_id=job_id,
        request=request,
        ts=ts,
        priority_band=priority_band,
        submitting_user=submitting_user,
        managed_storage_credentials=managed_storage_credentials,
    )
    if inserted.validation_error is None:
        _materialize_tasks(
            cur,
            job_id=job_id,
            num_tasks=inserted.replicas,
            submitted_at_ms=inserted.effective_submission_ms,
            max_retries_failure=int(request.max_retries_failure),
            max_retries_preemption=int(request.max_retries_preemption),
            priority_root_submitted_ms=inserted.root_submitted_ms,
            priority_band=priority_band,
        )
    cur.register(
        lambda: log_event(
            "job_submitted",
            job_id.to_wire(),
            num_tasks=inserted.replicas,
            error=inserted.validation_error,
        )
    )


def insert_job_and_config(
    cur: Tx,
    *,
    job_id: JobName,
    request: controller_pb2.Controller.LaunchJobRequest,
    ts: Timestamp,
    priority_band: int,
    cluster: str = LOCAL_CLUSTER,
    submitting_user: str | None = None,
    managed_storage_credentials: bool = False,
) -> JobInsertResult:
    """Insert the ``jobs`` + ``job_config`` (+ workdir file) rows for one job.

    Does NOT materialize tasks — :func:`submit` adds them for a local job; a
    federated handoff (``cluster`` set to a peer) has no local tasks (the peer
    creates them; the sync mirrors them back). Caller owns the transaction.

    ``priority_band`` must already be resolved by :func:`resolve_priority_band`, so
    ``job_config.priority_band`` never holds INHERIT and no reader re-derives a band.
    ``submitting_user`` — the authenticated principal — is required for a root and
    stored verbatim. A child ignores it and inherits its root's stored value, so a
    federated subtree keeps the root's submitter no matter who spawns each child.
    """
    assert request.HasField("termination_grace"), "termination_grace must be resolved before persistence"
    assert (
        priority_band != job_pb2.PRIORITY_BAND_INHERIT
    ), f"Job {job_id} would store an unresolved priority band; resolve it at ingestion"

    submitted_ms = ts.epoch_ms()

    # Derive monotone submission timestamp from MAX(jobs.submitted_at_ms)
    # instead of a separate meta-table key. O(log n) with the existing index.
    # Cast to Integer to bypass TimestampMsType's result-value hook so we get
    # a plain int (needed for arithmetic below).
    last_ms: int = cur.execute(
        select(func.coalesce(func.max(cast(jobs_table.c.submitted_at_ms, Integer)), 0))
    ).scalar_one()
    effective_submission_ms = max(submitted_ms, last_ms + 1)

    parent_job_id = job_id.parent.to_wire() if job_id.parent is not None else None
    root_submitted_ms = effective_submission_ms
    tags = job_tags_dict(request.tags)
    if job_id.parent is not None:
        parent_row = cur.execute(
            select(jobs_table.c.root_submitted_at_ms, jobs_table.c.submitting_user, job_config_table.c.tags_json)
            .select_from(jobs_table.outerjoin(job_config_table, job_config_table.c.job_id == jobs_table.c.job_id))
            .where(jobs_table.c.job_id == bindparam("job_id")),
            {"job_id": job_id.parent},
        ).first()
        if parent_row is None:
            raise ValueError(f"Cannot submit job {job_id}: parent {parent_job_id} is absent from the database")
        root_submitted_ms = parent_row.root_submitted_at_ms.epoch_ms()
        # A child inherits its root's submitter, never re-resolving to the acting
        # caller: a federated subtree stays attributed to the principal that
        # launched the root.
        submitting_user = parent_row.submitting_user
        # Each tag the child leaves empty comes from its parent.
        if parent_row.tags_json is not None:
            tags = {**json.loads(parent_row.tags_json), **tags}
    elif submitting_user is None:
        # A root with no resolved principal is an identity-less direct/loopback
        # submit — the same case the submit-time resolver attributes to local_admin.
        submitting_user = LOCAL_ADMIN_SUBMITTER

    deadline_epoch_ms: int | None = None
    if request.HasField("scheduling_timeout") and request.scheduling_timeout.milliseconds > 0:
        deadline_epoch_ms = (
            Timestamp.from_ms(effective_submission_ms).add(duration_from_proto(request.scheduling_timeout)).epoch_ms()
        )

    replicas = int(request.replicas)
    validation_error: str | None = None
    if replicas < 1:
        validation_error = f"Job {job_id} has invalid replicas={replicas}; must be >= 1"
        replicas = 0
    elif replicas > MAX_REPLICAS_PER_JOB:
        validation_error = f"Job {job_id} replicas={replicas} exceeds max {MAX_REPLICAS_PER_JOB}"
        replicas = 0

    state = job_pb2.JOB_STATE_PENDING if validation_error is None else job_pb2.JOB_STATE_FAILED
    finished_ms = None if validation_error is None else effective_submission_ms

    res = request.resources if request.HasField("resources") else None
    res_cpu, res_mem, res_disk, res_device = _extract_resource_cols(res)
    constraints_json = constraints_to_json(list(request.constraints))
    has_cosched = 1 if request.HasField("coscheduling") else 0
    cosched_group = request.coscheduling.group_by if has_cosched else ""
    sched_timeout: int | None = (
        int(request.scheduling_timeout.milliseconds)
        if request.HasField("scheduling_timeout") and request.scheduling_timeout.milliseconds > 0
        else None
    )
    max_failures = int(request.max_task_failures)
    entrypoint_json = entrypoint_to_json(request.entrypoint)
    environment_json = proto_to_json(request.environment)
    ports_json = list(request.ports)
    timeout_ms: int | None = int(request.timeout.milliseconds) if request.timeout.milliseconds > 0 else None

    job_name_lower = request.name.lower()
    writes.insert_job(
        cur,
        job_id=job_id,
        user_id=job_id.user,
        submitting_user=submitting_user,
        parent_job_id=parent_job_id,
        root_job_id=job_id.root_job.to_wire(),
        depth=job_id.depth,
        state=state,
        submitted_at_ms=effective_submission_ms,
        root_submitted_at_ms=root_submitted_ms,
        started_at_ms=None,
        finished_at_ms=finished_ms,
        scheduling_deadline_epoch_ms=deadline_epoch_ms,
        error=validation_error,
        exit_code=None,
        num_tasks=replicas,
        name=job_name_lower,
        cluster=cluster,
    )
    writes.insert_job_config(
        cur,
        job_id=job_id,
        name=job_name_lower,
        res_cpu_millicores=res_cpu,
        res_memory_bytes=res_mem,
        res_disk_bytes=res_disk,
        res_device_json=res_device,
        constraints_json=constraints_json,
        has_coscheduling=bool(has_cosched),
        coscheduling_group_by=cosched_group,
        coscheduling_group_sizes=request.coscheduling.group_sizes,
        scheduling_timeout_ms=sched_timeout,
        max_task_failures=max_failures,
        entrypoint_json=entrypoint_json,
        environment_json=environment_json,
        bundle_id=request.bundle_id,
        ports_json=ports_json,
        max_retries_failure=int(request.max_retries_failure),
        max_retries_preemption=int(request.max_retries_preemption),
        timeout_ms=timeout_ms,
        termination_grace_ms=int(request.termination_grace.milliseconds),
        preemption_policy=int(request.preemption_policy),
        existing_job_policy=int(request.existing_job_policy),
        priority_band=priority_band,
        task_image=request.task_image,
        container_profile=int(request.container_profile),
        egress_policy=int(request.egress_policy),
        egress_allow_json=[format_egress_rule(rule) for rule in request.egress_allow],
        submit_argv_json=list(request.submit_argv),
        fail_if_exists=bool(request.fail_if_exists),
        tags_json=json.dumps(tags) if tags else None,
        description=request.description or None,
        managed_storage_credentials=managed_storage_credentials,
    )
    observability_rows.record_job_submit(cur, job_id)

    workdir_files = dict(request.entrypoint.workdir_files)
    if workdir_files:
        cur.execute(
            insert(job_workdir_files_table),
            [{"job_id": job_id, "filename": name, "data": data} for name, data in workdir_files.items()],
        )

    # A received handoff runs as an ordinary local job, but is recorded as a
    # RECEIVED federated_jobs row (after the jobs row, per the FK) naming the
    # requester, so FederationSync reports it back only to that requester and the
    # changelog events below (and its tasks') resolve their requester from it.
    if request.HasField("federation"):
        writes.insert_received_handle(
            cur,
            job_id=job_id,
            requester_id=request.federation.requester_id,
            owner_principal=request.federation.owner_principal,
            handoff_nonce=request.federation.handoff_nonce,
        )

    # Record the job-level creation for any requester federating with this peer (a
    # no-op unless this job's root was received via handoff).
    writes.record_federation_change(cur, job_id)

    # Invalidate post-commit so a concurrent reader cannot refill the template
    # cache from the pre-commit snapshot and have that stale value persist past
    # the new row's commit.
    cur.caches[RunTemplatesProjection].invalidate_for_job(cur, job_id)

    return JobInsertResult(
        replicas=replicas,
        effective_submission_ms=effective_submission_ms,
        root_submitted_ms=root_submitted_ms,
        validation_error=validation_error,
    )


def _apply_job_transition(
    cur: Tx,
    *,
    job_id: JobName,
    transition: Callable[[ReconcileState, Timestamp], ControllerEffects],
) -> None:
    """Apply one reconcile transition and remove endpoints for its subtree."""
    now = Timestamp.now()
    snapshot = load_closed_snapshot(cur, now=now, seed_job_ids=[job_id])
    if job_id not in snapshot.job_configs:
        return
    effects = transition(ReconcileState.open(snapshot), now)
    commit_effects(cur, effects)
    subtree = [job_id, *snapshot.job_descendants[job_id].descendants]
    cur.caches[EndpointsProjection].remove_by_job_ids(cur, subtree)


def cancel(cur: Tx, *, job_id: JobName, reason: str) -> None:
    """Cancel ``job_id`` and its descendant subtree through the kernel.

    Loads a snapshot covering every job in the subtree and all their active
    tasks (so the kernel can fire coscheduled-peer cascades on killed tasks),
    runs :meth:`ReconcileState.cancel_job`, then applies the resulting effects.

    Fixes the latent coscheduled-skip bug in the legacy direct-SQL cancel:
    when one half of an atomic coscheduled group is cancelled, the kernel
    cascades termination to the surviving peers instead of stranding them.
    """
    _apply_job_transition(
        cur,
        job_id=job_id,
        transition=lambda state, now: state.cancel_job(job_id, reason, now),
    )


def complete(cur: Tx, *, job_id: JobName) -> None:
    """Complete ``job_id`` successfully and stop its unfinished task attempts."""
    _apply_job_transition(
        cur,
        job_id=job_id,
        transition=lambda state, now: state.complete_job(job_id, now),
    )


def remove_finished(
    cur: Tx,
    job_id: JobName,
    *,
    record_tombstone: bool = True,
) -> bool:
    """Remove a finished job and its tasks from state.

    Only removes jobs that are in a terminal state. Returns True if removed,
    False if the job does not exist or is not finished. ``record_tombstone=False``
    is for a federated resubmission replacing a finished run in place — the
    parent must see the fresh submission's changelog row, not a tombstone.
    """
    job_state = reads.get_job_state(cur, job_id)
    if job_state is None:
        return False
    if job_state not in TERMINAL_JOB_STATES:
        return False
    writes.delete_job(cur, job_id, record_tombstone=record_tombstone)
    cur.register(
        lambda: log_event(
            "job_removed",
            job_id.to_wire(),
            state=job_state,
        )
    )
    return True
