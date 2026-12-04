# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The finelog stats catalog: every ``iris.*`` namespace and its row schema.

Time-series measurements live in these namespaces rather than the controller
SQLite DB (see AGENTS.md "Decisions vs measurements"). This module is the single
home for the wire contract — namespace names, row dataclasses, storage policies —
that dashboards, Grafana alert rules, and the federation hub key on. Producers
live next to their mechanism (the worker daemon, the k8s backend's task collectors,
the autoscaler, the controller's task-state emitter) and import their row types
from here; ``LogStack`` resolves every table from this catalog.

- ``iris.worker`` / ``iris.task`` — host and per-attempt resource rows. Worker
  daemons emit both on VM/TPU backends; Kubernetes node agents derive task rows
  from kubelet resource metrics and publish hardware through normalized telemetry.
- ``iris.task_status`` — markdown status text pushed from inside a running task
  via ``RemoteClusterClient.report_task_status_text``.
- ``iris.task_event`` — backend events and controller actions per task attempt.
- ``iris.profile`` — per-capture profile blobs (capture machinery:
  ``iris.cluster.runtime.profile``).
- ``iris.provisioning`` — one row per slice provisioning outcome (producer:
  the autoscaler).
- ``iris.task_state`` — periodic per-root-job task-state aggregates (producer:
  ``iris.cluster.controller.task_state_stats``).
- ``iris.controller_db__{jobs,job_config,tasks,task_attempts}`` — durable copies of
  the controller DB tables of the same names: one ``job_config`` row per job, at
  submit, and one job, task or attempt row per change, written by the controller
  that executes the work (producer: ``iris.cluster.controller.observability_rows``).
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import ClassVar

from finelog.client import StoragePolicy
from rigging.timing import Timestamp

from iris.rpc import job_pb2

WORKER_STATS_NAMESPACE = "iris.worker"
TASK_STATS_NAMESPACE = "iris.task"
TASK_STATUS_NAMESPACE = "iris.task_status"
TASK_EVENT_NAMESPACE = "iris.task_event"
PROFILE_NAMESPACE = "iris.profile"
PROVISIONING_NAMESPACE = "iris.provisioning"
TASK_STATE_NAMESPACE = "iris.task_state"
CONTROLLER_JOB_NAMESPACE = "iris.controller_db__jobs"
CONTROLLER_JOB_CONFIG_NAMESPACE = "iris.controller_db__job_config"
CONTROLLER_TASK_ATTEMPT_NAMESPACE = "iris.controller_db__task_attempts"
CONTROLLER_TASK_NAMESPACE = "iris.controller_db__tasks"


class TaskEventSeverity(StrEnum):
    NORMAL = "Normal"
    WARNING = "Warning"


# Task status rows are only useful while a task is still running — once
# the job ends the data is dead weight on the finelog server. Cap the
# namespace at ~1 hour of history or 100 MiB, whichever fires first.
# Worker / task stats keep the cluster-wide defaults so historical
# resource-usage queries continue to work.
TASK_STATUS_STORAGE_POLICY = StoragePolicy(
    max_bytes=100 * 1024 * 1024,
    max_age_seconds=3600,
)

# Backend events and controller actions are a compact diagnostic history. The
# producers only append when a verdict or controller decision changes, so 30
# days gives operators time to investigate without retaining high-volume pod
# telemetry.
TASK_EVENT_STORAGE_POLICY = StoragePolicy(
    max_bytes=1024 * 1024 * 1024,
    max_age_seconds=30 * 24 * 60 * 60,
)


# The iris.controller_db__* namespaces outlive the controller DB's 7-day
# window. Their history stays in the archive (remote retention is retain_forever);
# these policies only bound the hub's local copy, and older segments are read
# back from the archive.
_OBSERVABILITY_ROWS_MAX_AGE = 5 * 365 * 24 * 60 * 60
CONTROLLER_JOB_STORAGE_POLICY = StoragePolicy(max_bytes=4 * 1024**3, max_age_seconds=_OBSERVABILITY_ROWS_MAX_AGE)
CONTROLLER_JOB_CONFIG_STORAGE_POLICY = StoragePolicy(max_bytes=4 * 1024**3, max_age_seconds=_OBSERVABILITY_ROWS_MAX_AGE)
CONTROLLER_TASK_ATTEMPT_STORAGE_POLICY = StoragePolicy(
    max_bytes=8 * 1024**3, max_age_seconds=_OBSERVABILITY_ROWS_MAX_AGE
)
CONTROLLER_TASK_STORAGE_POLICY = StoragePolicy(max_bytes=8 * 1024**3, max_age_seconds=_OBSERVABILITY_ROWS_MAX_AGE)


def stats_timestamp() -> datetime:
    """Current tz-naive UTC datetime for the stats namespaces' ``ts`` segment key.

    Worker and task stats schemas key their parquet segments on a ``ts``
    datetime column (stored as TIMESTAMP_MS by finelog). Built from rigging's
    ``Timestamp.now()`` so the time source stays consistent with the rest of iris.
    """
    return Timestamp.now().as_naive_utc()


class WorkerStatus(StrEnum):
    """Worker-reported lifecycle state. The controller's liveness verdict is independent."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"


def _attr_string(metadata: job_pb2.WorkerMetadata, key: str) -> str:
    av = metadata.attributes.get(key)
    if av is None:
        return ""
    return av.string_value or ""


@dataclass
class IrisWorkerStat:
    """One row per worker heartbeat (host-level utilization + identity)."""

    # Dashboard reads cluster heartbeats one worker at a time (worker detail page,
    # per-worker task assignment lookups). Clustering by worker_id lets parquet
    # row-group min/max prune scans to a handful of groups; the original ts
    # ordering was correct for the workload but produced wide worker_id ranges
    # in every row group.
    key_column: ClassVar[str] = "worker_id"

    # identity
    worker_id: str
    ts: datetime
    status: str
    address: str
    # per-tick utilization (host-level, from HostMetricsCollector)
    cpu_pct: float
    mem_bytes: int
    mem_total_bytes: int
    disk_used_bytes: int
    disk_total_bytes: int
    running_task_count: int
    total_process_count: int
    net_recv_bytes: int
    net_sent_bytes: int
    # static metadata (replicated each tick — keeps the table self-contained)
    device_type: str
    device_variant: str
    cpu_count: int
    memory_bytes: int
    tpu_name: str
    gce_instance_name: str
    zone: str
    # Aggregate GPU hardware readings across the host's accelerators, summed
    # (HBM, power) or reduced (mean utilization, hottest temperature) across the
    # devices. None on a host with no accelerator or whose device exporter did
    # not answer. Populated for k8s nodes from the cluster's dcgm-exporter (a
    # worker daemon leaves these unset — its accelerators are reported through
    # process telemetry instead).
    gpu_count: int | None = None
    hbm_used_bytes: int | None = None
    hbm_total_bytes: int | None = None
    gpu_util_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_power_limit_w: float | None = None


@dataclass
class IrisTaskStat:
    """One row per attempt resource update."""

    # Finelog derives the dashboard IN list's shared task prefix into a range.
    # Sorting compacted segments by task_id (with seq as the secondary key,
    # monotonic with ts because seq is allocated at the insertion lock) lets
    # that range prune parquet row groups while preserving in-task time order.
    key_column: ClassVar[str] = "task_id"

    task_id: str
    attempt_id: int
    worker_id: str
    ts: datetime
    cpu_millicores: int
    memory_mb: int
    disk_mb: int
    memory_peak_mb: int
    accelerator_util_pct: float | None = None
    accelerator_mem_bytes: int | None = None
    # The controller's attempt key (``iris.controller_db__task_attempts.attempt_uid``); NULL when the
    # writer did not know it and in rows written before the column existed. Kept last: Finelog adopts an
    # appended column as nullable.
    attempt_uid: str | None = None


@dataclass
class TaskStatusRow:
    """One row per ``report_task_status_text`` push from a running task.

    ``attempt_id`` tiebreaks two attempts colliding within a single millisecond
    during preemption so the newer attempt wins deterministically.
    """

    key_column: ClassVar[str] = "task_id"

    task_id: str
    attempt_id: int
    ts: datetime
    status_text_detail_md: str
    status_text_summary_md: str


@dataclass(kw_only=True)
class TaskEventDiagnostics:
    """Kubernetes disruption evidence retained after the Pod is deleted."""

    pod_name: str | None = None
    pod_uid: str | None = None
    pod_deletion_timestamp: str | None = None
    node_name: str | None = None
    node_uid: str | None = None
    node_provider_id: str | None = None
    node_boot_id: str | None = None
    node_system_uuid: str | None = None
    node_unschedulable: bool | None = None
    pod_tolerations_json: str | None = None
    pod_conditions_json: str | None = None
    node_taints_json: str | None = None
    node_conditions_json: str | None = None
    node_labels_json: str | None = None
    node_annotations_json: str | None = None


@dataclass
class TaskEventRow(TaskEventDiagnostics):
    """One retained backend verdict or controller action for a task attempt.

    ``type``, ``reason``, ``source``, and ``count`` follow Kubernetes event
    terminology. Disruption rows add stable pod/node identity and JSON snapshots
    of the ephemeral Kubernetes evidence.
    """

    key_column: ClassVar[str] = "task_id"

    task_id: str
    attempt_id: int
    attempt_uid: str | None
    ts: datetime
    type: str
    reason: str
    message: str
    source: str
    count: int


@dataclass
class IrisJob:
    """A snapshot of one controller ``jobs`` row, written whenever a write path changes the job.

    Rows are appended, never replaced: the job's current state is its row with
    the latest ``(ts, seq)``. A job is identified by ``(cluster, root_job_id,
    root_submitted_at_ms, job_id, submitted_at_ms)``, because job ids are reused
    once a job ends, and a live parent can resubmit a child under the same name.
    """

    key_column: ClassVar[str] = "root_job_id"

    cluster: str
    root_job_id: str
    root_submitted_at_ms: int
    job_id: str
    submitted_at_ms: int
    parent_job_id: str | None
    depth: int
    name: str
    user_id: str
    submitting_user: str
    state: str
    started_at: datetime | None
    finished_at: datetime | None
    exit_code: int | None
    error: str | None
    num_tasks: int
    scheduling_deadline_at: datetime | None
    backend_id: str
    # The controller DB's jobs.cluster: "local", or the peer the job was handed to.
    # Named placement because this table's cluster is the writing controller.
    placement: str
    ts: datetime


@dataclass
class IrisJobConfig:
    """A job's config, written once when the job is submitted.

    Copies the controller ``job_config`` columns whose values the controller or
    a fixed vocabulary writes, and the job's tags and description. Other text the user wrote is not copied: the
    environment, command lines, setup scripts, egress hosts, ports and bundle id.
    From the environment only the launch's git identity is kept, as the
    ``provenance_*`` columns. ``docs/observability-rows.md`` lists each excluded
    column.
    """

    key_column: ClassVar[str] = "root_job_id"

    cluster: str
    root_job_id: str
    root_submitted_at_ms: int
    job_id: str
    submitted_at_ms: int
    res_cpu_millicores: int
    res_memory_bytes: int
    res_disk_bytes: int
    res_device_json: str | None
    # Flattened from res_device_json: "gpu" or "tpu", the variant (e.g. "H100",
    # "v5p-64") and the count per task, which iris.controller_db__jobs.num_tasks multiplies for the
    # whole job. A CPU-only job has NULL, NULL and 0.
    accelerator_kind: str | None
    accelerator_type: str | None
    accelerators_per_task: int
    constraints_json: str | None
    has_coscheduling: bool
    # The worker attribute coscheduled tasks share, such as "tpu-name".
    coscheduling_group_by: str
    # The requested locality group sizes as a JSON list of task counts; "[]" when
    # the job asks for none.
    coscheduling_group_sizes: str
    priority_band: str
    preemption_policy: str
    existing_job_policy: str
    max_retries_failure: int
    max_retries_preemption: int
    max_task_failures: int
    timeout_ms: int | None
    scheduling_timeout_ms: int | None
    termination_grace_ms: int
    task_image: str
    fail_if_exists: bool
    container_profile: str
    egress_policy: str
    # The launch's git identity from its MARIN_PROVENANCE environment variable:
    # the commit, the content hash of the tree it ran, whether the tree had
    # uncommitted changes, and the branch (token-like strings redacted). All NULL
    # when the variable is unset or malformed; the branch is also NULL for a
    # detached HEAD.
    provenance_base_commit: str | None
    provenance_tree_hash: str | None
    provenance_dirty: bool | None
    provenance_branch: str | None
    ts: datetime
    # JobTags as JSON without empty fields, copied as written; NULL when untagged.
    tags: str | None = None
    # The job's own description, copied as written; NULL when it has none.
    description: str | None = None


@dataclass
class IrisTask:
    """A snapshot of one controller ``tasks`` row, plus the job key.

    Every column except the scheduler's queue order (``priority_neg_depth``,
    ``priority_insertion``) and ``current_worker_address``, which ``iris.worker``
    records per worker.

    Written at submit and whenever the task's state, current attempt, current
    worker, error or exit code changes. Unlike the other observability rows, a change
    to any other column alone writes no row: Kubernetes rewrites the pending
    reason (``status_message``) on every reconcile. So every column other than
    those five (``status_message``, ``container_id``, ``backend_id``, ...) holds
    its value as of the task's last written change.
    """

    key_column: ClassVar[str] = "task_id"

    cluster: str
    root_job_id: str
    root_submitted_at_ms: int
    job_id: str
    submitted_at_ms: int
    task_id: str
    task_index: int
    state: str
    error: str | None
    exit_code: int | None
    task_submitted_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    max_retries_failure: int
    max_retries_preemption: int
    current_attempt_id: int
    priority_root_submitted_ms: int
    priority_band: str
    container_id: str | None
    # The backend's reason a task is not running yet, as of this row's change.
    status_message: str | None
    current_worker_id: str | None
    backend_id: str
    # The controller DB's tasks.cluster, named as on iris.controller_db__jobs.
    placement: str
    ts: datetime


@dataclass
class IrisTaskAttempt:
    """A snapshot of one controller ``task_attempts`` row, written when the attempt changes.

    An attempt is identified by ``attempt_uid``. ``(task_id, attempt_id)`` repeats
    when a job name is reused, so a join to ``iris.task_event`` or ``iris.task`` also
    matches their ``attempt_uid``. An ``iris.task`` row's uid is NULL when its writer did
    not know it (rows from before the column existed, a pod without the uid label); for
    such rows the join needs ``ts`` between ``started_at`` and ``finished_at`` instead. ``(cluster, root_job_id,
    root_submitted_at_ms, job_id, submitted_at_ms)`` joins ``iris.controller_db__jobs``. ``node_name`` (Kubernetes)
    or ``worker_id`` (worker VMs) places the attempt on a machine.
    """

    key_column: ClassVar[str] = "task_id"

    cluster: str
    root_job_id: str
    root_submitted_at_ms: int
    job_id: str
    submitted_at_ms: int
    task_id: str
    attempt_id: int
    attempt_uid: str
    state: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    exit_code: int | None
    error: str | None
    terminal_reason: str
    worker_id: str | None
    node_name: str
    pod_name: str
    pod_uid: str
    backend_id: str
    # The topology domains the scheduler selected, keyed by node label, as a JSON
    # object; "{}" until assigned or when the backend exposes none.
    topology_json: str
    ts: datetime


class ProfileType(StrEnum):
    CPU = "cpu"
    MEMORY = "memory"
    THREAD = "thread"


class ProfileFormat(StrEnum):
    # CPU
    RAW = "raw"
    FLAMEGRAPH = "flamegraph"
    SPEEDSCOPE = "speedscope"
    # Memory
    HTML = "html"
    TABLE = "table"
    STATS = "stats"


class ProfileTrigger(StrEnum):
    PERIODIC = "periodic"
    ON_DEMAND = "on_demand"


@dataclass
class IrisProfile:
    """One row per profile capture. Written by worker / k8s provider / controller; read by dashboard."""

    # The dashboard lists captures per source (a task, a worker, or every task
    # under a job via a source prefix) ordered by captured_at. Clustering segments
    # by source lets parquet row-group min/max prune to the few segments holding
    # that source instead of scanning the whole namespace.
    key_column: ClassVar[str] = "source"

    source: str
    attempt_id: int | None
    vm_id: str
    captured_at: datetime
    duration_seconds: int
    type: str
    format: str
    trigger: str
    rate_hz: int | None = None
    native: bool | None = None
    leaks: bool | None = None
    locals_dump: bool | None = None
    profile_data: bytes = b""

    def __post_init__(self) -> None:
        ProfileType(self.type)
        ProfileFormat(self.format)
        ProfileTrigger(self.trigger)


class ProvisioningOutcome(StrEnum):
    """How a slice's provisioning attempt ended.

    One flat outcome rather than an outcome+cause pair: the create failure modes
    (``STOCKOUT``/``ERROR``) and the runtime death (``PREEMPTED``) are the
    distinctions consumers actually split on. Success rate is
    ``READY / (READY + STOCKOUT + ERROR)``; ``PREEMPTED`` is a post-ready death,
    excluded from it.
    """

    READY = "ready"  # bootstrap succeeded
    STOCKOUT = "stockout"  # create failed: no capacity in the zone
    ERROR = "error"  # create failed: a fault other than stockout
    PREEMPTED = "preempted"  # reached ready, then lost at runtime


@dataclass
class IrisProvisioning:
    """One slice provisioning outcome.

    ``outcome`` is stored as a string (finelog columns are primitive) but always
    holds a :class:`ProvisioningOutcome` value.
    """

    # Pool-level queries (per scale group over time) dominate; clustering parquet
    # by scale_group lets row-group min/max prune scans to a few groups.
    key_column: ClassVar[str] = "scale_group"

    ts: datetime
    resource_type: str  # "tpu" | "gpu" | "cpu"
    scale_group: str  # full authoritative pool name, e.g. tpu_v6e-preemptible_8-europe-west4-a
    zone: str
    accelerator_variant: str  # e.g. "v6e" ("" for cpu)
    outcome: str  # ProvisioningOutcome value
    error_message: str
    worker_count: int
    provision_latency_ms: int  # create→ready wall time; 0 for non-ready outcomes


# ``root_job_id`` of the per-cluster rollup row (the sum over every root job).
CLUSTER_ROLLUP_ROOT_JOB = ""


@dataclass
class IrisTaskState:
    """One aggregate of a root job's waiting/running tasks per tick.

    ``oldest_pending_age_ms`` measures the oldest PENDING task from its last
    requeue (or submission for a first attempt); ``oldest_building_age_ms``
    measures the oldest ASSIGNED-or-BUILDING task from its current attempt's
    creation — time since dispatch without reaching RUNNING, the "tasks stuck
    in BUILDING" alert quantity. Both are 0 when no task is in those states.
    A fully finished root job stops producing rows; terminal history stays
    queryable in the controller DB rather than being re-emitted every tick.
    """

    # Fleet queries slice one root job's history at a time; clustering parquet by
    # root_job_id lets row-group min/max prune the scan.
    key_column: ClassVar[str] = "root_job_id"

    root_job_id: str  # wire job id, or "" for the per-cluster rollup row
    ts: datetime
    pending: int
    assigned: int
    building: int
    running: int
    oldest_pending_age_ms: int
    oldest_building_age_ms: int


def build_worker_stat(
    *,
    worker_id: str,
    status: str,
    address: str,
    snapshot: job_pb2.WorkerResourceSnapshot,
    metadata: job_pb2.WorkerMetadata,
    ts: datetime | None = None,
) -> IrisWorkerStat:
    """Build a heartbeat row from the per-tick snapshot and worker metadata.

    ``ts`` defaults to :func:`stats_timestamp` (current UTC, tz-naive).
    """
    return IrisWorkerStat(
        worker_id=worker_id,
        ts=ts if ts is not None else stats_timestamp(),
        status=status,
        address=address,
        cpu_pct=float(snapshot.host_cpu_percent),
        mem_bytes=int(snapshot.memory_used_bytes),
        mem_total_bytes=int(snapshot.memory_total_bytes),
        disk_used_bytes=int(snapshot.disk_used_bytes),
        disk_total_bytes=int(snapshot.disk_total_bytes),
        running_task_count=int(snapshot.running_task_count),
        total_process_count=int(snapshot.total_process_count),
        net_recv_bytes=int(snapshot.net_recv_bytes),
        net_sent_bytes=int(snapshot.net_sent_bytes),
        device_type=_attr_string(metadata, "device-type"),
        device_variant=_attr_string(metadata, "device-variant"),
        cpu_count=int(metadata.cpu_count),
        memory_bytes=int(metadata.memory_bytes),
        tpu_name=metadata.tpu_name or "",
        gce_instance_name=metadata.gce_instance_name or "",
        zone=metadata.gce_zone or _attr_string(metadata, "zone"),
    )


def build_task_stat(
    *,
    task_id: str,
    attempt_id: int,
    attempt_uid: str,
    worker_id: str,
    usage: job_pb2.ResourceUsage,
    ts: datetime | None = None,
    accelerator_util_pct: float | None = None,
    accelerator_mem_bytes: int | None = None,
) -> IrisTaskStat:
    """Build a per-attempt resource row from a ResourceUsage proto.

    ``ts`` defaults to :func:`stats_timestamp` (current UTC, tz-naive). An empty
    ``attempt_uid`` is stored as NULL, so an unknown uid never matches in a join.
    """
    return IrisTaskStat(
        task_id=task_id,
        attempt_id=attempt_id,
        worker_id=worker_id,
        ts=ts if ts is not None else stats_timestamp(),
        cpu_millicores=int(usage.cpu_millicores),
        memory_mb=int(usage.memory_mb),
        disk_mb=int(usage.disk_mb),
        memory_peak_mb=int(usage.memory_peak_mb),
        accelerator_util_pct=accelerator_util_pct,
        accelerator_mem_bytes=accelerator_mem_bytes,
        attempt_uid=attempt_uid or None,
    )
