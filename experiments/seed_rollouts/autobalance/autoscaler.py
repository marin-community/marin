# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Autoscale teacher-serving replicas in one region from queueing telemetry and remaining work.

Runs as a small in-region CPU job on ``cw-us-east-02a``. Every pass it reads, per teacher:

- vLLM telemetry from Finelog `marin-cw` / ``telemetry_v1.vllm``: requests running and waiting, KV-cache
  usage, broker queue depth, and the counter deltas for request queue time, end-to-end latency and
  generated tokens;
- the teacher's shared shard queue: unclaimed work (``marin.rollouts.shard_queue``);
- the alias's live registrations in this region, so the replica count is the region's own.

It then applies ``marin.rollouts.replica_scaling.decide_scale``: add one replica of a teacher whose alias
queues while unclaimed work remains, retire one replica of a teacher with no unclaimed work that has been
completely idle for three passes. A replica is a whole single-instance root behind the same endpoint name,
submitted at interactive priority so it settles on free nodes first and only preempts batch or scavenger
work. The job never cancels a root it did not create: every auto root lives in this region's state object.

Example, from a checkout that carries both the Marin tree and the #155 logbooks tree::

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --job-name autobalance-02a \\
      --cpu 2 --memory 8GB --disk 5g --priority interactive --enable-extra-resources --no-wait \\
      --secret-behavior isolate --secret-ref secret/tasks/users/me/hf \\
      -- uv run --no-sync python -c "$(cat experiments/seed_rollouts/autobalance/autoscaler.py)" \\
         --cluster cw-us-east-02a \\
         --serve-teacher experiments/seed_rollouts/autobalance/serve_teacher.py \\
         --once --dry-run
"""

import argparse
import importlib.util
import json
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finelog.client.log_client import LogClient
from iris.client.client import IrisClient, iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.inference.metrics import gauge_max, gauge_sum, gauge_values
from marin.rollouts.replica_scaling import (
    ReplicaSignal,
    ScaleDecision,
    ScalePolicy,
    ScaleStreak,
    advance_streak,
    decide_scale,
)
from marin.rollouts.shard_queue import QueueReport, TeacherQueue
from rigging import telemetry
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("experiments/seed_rollouts/autobalance/fleet.json")
MODEL_CONFIG_DIR = Path("experiments/evaluation/serve/models")
HF_SECRET_REF = "secret/tasks/users/me/hf"
ACTION_PREFIX = "actions"
RUNNING = "num_requests_running"
WAITING = "num_requests_waiting"
KV_USAGE = "kv_cache_usage_perc"
RECOVERY_KV_LIMIT = 0.50
BROKER_QUEUE = "queue_depth"
SERVING_GAUGE_FILTER = (
    f"(name <> '{BROKER_QUEUE}' OR coalesce(json_get(attributes_json, 'queue_kind'), '') <> 'telemetry_export')"
)
GENERATED = "generation_tokens_total"
QUEUE_TIME = "request_queue_time_seconds_sum"
E2E_LATENCY = "e2e_request_latency_seconds_sum"
GAUGE_NAMES = (RUNNING, WAITING, KV_USAGE, BROKER_QUEUE)
COUNTER_NAMES = (GENERATED, QUEUE_TIME, E2E_LATENCY)
GAUGE_WINDOW_MS = 15 * 60 * 1000
COUNTER_WINDOW_MS = 20 * 60 * 1000
ALLOWED_CLUSTERS = ("cw-us-east-02a",)
ALLOWED_WORKER_REGION = "US-EAST-02A"
VLLM_TABLE = "telemetry_v1.vllm"
PASS_FAILURES = telemetry.counter("autobalance_pass_failures", unit="{failure}")


@dataclass(frozen=True)
class Teacher:
    """One teacher this region can scale."""

    teacher: str
    model_name: str
    endpoint: str
    model_config: str
    cluster: str
    min_replicas: int
    max_replicas: int
    queue: str | None = None
    model_location: str | None = None
    worker_env: tuple[str, ...] = ()


@dataclass
class TeacherState:
    """Durable per-teacher autoscaler state."""

    auto_roots: list[str] = field(default_factory=list)
    streak: ScaleStreak = field(default_factory=ScaleStreak)
    last_action_at: float = 0.0


@dataclass(frozen=True)
class ActionRecord:
    """One replica change, written to the action log."""

    cluster: str
    signal: ReplicaSignal
    decision: str
    reason: str
    unclaimed_shards: int | None
    auto_roots: tuple[str, ...]
    dry_run: bool
    observed_at: str
    submitted: str | None = None
    cancelled: str | None = None


@dataclass(frozen=True)
class UnqueuedLoad:
    """Worker count and running requests on unqueued replicas below the cache recovery limit."""

    workers: int
    running: float


@dataclass(frozen=True)
class AliasLoad:
    """Telemetry aggregate for one alias in this region."""

    workers: int
    running: float
    waiting: float
    kv_cache_usage: float
    broker_queue: float
    queue_time_share: float
    generated_tokens: float
    observed_roots: int = 0
    unqueued: UnqueuedLoad | None = None
    average_waiting: float | None = None
    average_broker_queue: float | None = None
    average_kv_cache_usage: float | None = None
    sequence_capacity: int | None = None


# Pinned API engine limits verified against startup logs and the matching scheduler defaults.
VERIFIED_SEQUENCE_LIMITS = {
    ("deepseek-v4.1-flash-1214", "0.0.0.dev20261118+marin.47a8e415bff1"): 1024,
    ("amazon-ergo-1.0", "0.36.0rc1.dev373+g4bbd03628"): 1024,
    ("muse-spark-open-816b-a42b-nvfp4-h100", "0.36.0rc1.dev373+g4bbd03628"): 1024,
}
VLLM_STARTUP_VERSION = re.compile(
    r"(?:\bvLLM (?:API server )?version(?::|=|\s)+|Initializing a V1 LLM engine \()v?([0-9][0-9A-Za-z.+-]*)",
    re.I,
)


def observed_vllm_versions(log: LogClient, task_ids: set[str]) -> dict[str, str]:
    """Read startup versions for the exact live task registrations."""
    if not task_ids:
        return {}
    prefixes = [repr(f"{task}:") for task in sorted(task_ids)]
    predicate = " OR ".join(f'starts_with("key", {prefix})' for prefix in prefixes)
    rows = log.query(
        f"""SELECT "key", data FROM "log" WHERE ({predicate})
          AND (contains(data, 'vLLM API server version') OR contains(data, 'vLLM version')
               OR contains(data, 'Initializing a V1 LLM engine'))
          ORDER BY epoch_ms DESC LIMIT {4 * len(task_ids)}"""
    ).to_pylist()
    versions = {}
    for row in rows:
        if match := VLLM_STARTUP_VERSION.search(row["data"]):
            task = row["key"].rsplit(":", 1)[0]
            if task in task_ids:
                versions.setdefault(task, match[1])
    return versions


@dataclass(frozen=True)
class Config:
    """The region's autoscaler configuration, read from ``fleet.json``."""

    log_root: str
    queue_root: str
    teachers: tuple[Teacher, ...]

    def for_cluster(self, cluster: str) -> "Config":
        return Config(self.log_root, self.queue_root, tuple(t for t in self.teachers if t.cluster == cluster))


def load_config(path: Path, cluster: str) -> Config:
    document = json.loads(path.read_text())
    teachers = tuple(
        Teacher(
            teacher=entry["teacher"],
            model_name=entry["model_name"],
            endpoint=entry["endpoint"],
            model_config=entry["model_config"],
            cluster=entry["cluster"],
            min_replicas=int(entry["min_replicas"]),
            max_replicas=int(entry["max_replicas"]),
            queue=entry.get("queue"),
            model_location=entry.get("model_location"),
            worker_env=tuple(entry.get("worker_env", ())),
        )
        for entry in document["teachers"]
    )
    return Config(log_root=document["log_root"], queue_root=document["queue_root"], teachers=teachers).for_cluster(
        cluster
    )


def _quoted(names: tuple[str, ...]) -> str:
    return ", ".join(repr(name) for name in names)


class TelemetrySnapshot:
    """Every vLLM reading the autoscaler needs from one region and one point in time."""

    def __init__(
        self,
        client: LogClient,
        cluster: str,
        model_names: tuple[str, ...],
        now_ms: int,
        sequence_limits: Mapping[str, int] | None = None,
    ) -> None:
        self._client = client
        self._cluster = cluster
        self._model_names = model_names
        self._now_ms = now_ms
        self._sequence_limits = sequence_limits or {}

    def _query(self, sql: str) -> list[dict]:
        return self._client.query(sql).to_pylist()

    def _gauges(self) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
        """Latest value per worker and metric, aggregated per alias, and each alias's worker count."""
        rows = self._query(
            f"""
            WITH latest AS (
              SELECT json_get(attributes_json, 'model_name') AS model_name,
                     job_id, name, value,
                     row_number() OVER (PARTITION BY job_id, name ORDER BY timestamp_ms DESC, seq DESC) AS rn
              FROM "{VLLM_TABLE}"
              WHERE timestamp_ms >= {self._now_ms - GAUGE_WINDOW_MS}
                AND (cluster = '{self._cluster}' OR coalesce(cluster, '') = '')
                AND name IN ({_quoted(GAUGE_NAMES)})
                AND {SERVING_GAUGE_FILTER}
            )
            SELECT model_name, job_id, name, value FROM latest WHERE rn = 1
            """
        )
        loads: dict[str, dict[str, float]] = {}
        workers: dict[str, set[str]] = {}
        for row in rows:
            alias = row["model_name"]
            if alias not in self._model_names:
                continue
            loads.setdefault(alias, {})
            loads[alias][row["name"]] = loads[alias].get(row["name"], 0.0) + float(row["value"] or 0.0)
            workers.setdefault(alias, set()).add(row["job_id"])
        return loads, {alias: len(ids) for alias, ids in workers.items()}

    def _counters(self) -> dict[str, dict[str, float]]:
        """Cumulative counter deltas over the window, per alias."""
        rows = self._query(
            f"""
            SELECT json_get(attributes_json, 'model_name') AS model_name, job_id, name,
                   max(value) - min(value) AS delta
            FROM "{VLLM_TABLE}"
            WHERE timestamp_ms >= {self._now_ms - COUNTER_WINDOW_MS}
              AND (cluster = '{self._cluster}' OR coalesce(cluster, '') = '')
              AND name IN ({_quoted(COUNTER_NAMES)})
            GROUP BY 1, 2, 3
            """
        )
        totals: dict[str, dict[str, float]] = {}
        for row in rows:
            alias = row["model_name"]
            if alias not in self._model_names:
                continue
            totals.setdefault(alias, {})
            totals[alias][row["name"]] = totals[alias].get(row["name"], 0.0) + max(float(row["delta"] or 0.0), 0.0)
        return totals

    def loads(self) -> dict[str, AliasLoad]:
        """One combined load per alias."""
        gauges, workers = self._gauges()
        counters = self._counters()
        loads: dict[str, AliasLoad] = {}
        for alias, values in gauges.items():
            deltas = counters.get(alias, {})
            e2e = deltas.get(E2E_LATENCY, 0.0)
            loads[alias] = AliasLoad(
                workers=workers[alias],
                running=values.get(RUNNING, 0.0),
                waiting=values.get(WAITING, 0.0),
                kv_cache_usage=values.get(KV_USAGE, 0.0),
                broker_queue=values.get(BROKER_QUEUE, 0.0),
                queue_time_share=(deltas.get(QUEUE_TIME, 0.0) / e2e) if e2e > 0 else 0.0,
                generated_tokens=deltas.get(GENERATED, 0.0),
            )
        return loads

    def load_for_roots(self, roots: set[str], *, regional: bool, per_engine: bool = False) -> AliasLoad | None:
        """Read fresh vLLM gauges for the workers of the route's live registrations."""
        if not roots:
            return None
        prefixes = []
        for root in sorted(roots):
            root = root.replace("'", "''")
            prefixes.append(f"(job_id = '{root}' OR starts_with(job_id, '{root}/'))")
        cluster = f"cluster = '{self._cluster}'"
        if regional:
            cluster += " OR coalesce(cluster, '') = ''"
        gauges = (RUNNING, WAITING, KV_USAGE, BROKER_QUEUE, "max_num_seqs")
        engine = (
            "coalesce(json_get(attributes_json, 'engine'), json_get(attributes_json, 'data_parallel_rank'), '')"
            if per_engine
            else "''"
        )
        rows = self._query(
            f"""
            WITH latest AS (
              SELECT job_id, {engine} AS engine, name, value,
                     avg(CASE WHEN timestamp_ms >= {self._now_ms - 60_000} THEN value END)
                       OVER (PARTITION BY job_id, {engine}, name) AS recent_average,
                     count(CASE WHEN timestamp_ms >= {self._now_ms - 60_000} THEN 1 END)
                       OVER (PARTITION BY job_id, {engine}, name) AS recent_samples,
                     row_number() OVER (PARTITION BY job_id, {engine}, name ORDER BY timestamp_ms DESC, seq DESC) AS rn
              FROM "{VLLM_TABLE}"
              WHERE timestamp_ms >= {self._now_ms - 3 * 60 * 1000}
                AND timestamp_ms <= {self._now_ms}
                AND ({cluster}) AND ({' OR '.join(prefixes)})
                AND name IN ({_quoted(gauges)})
                AND {SERVING_GAUGE_FILTER}
            )
            SELECT job_id, engine, name, value, recent_average, recent_samples FROM latest WHERE rn = 1
            """
        )
        workers: dict[tuple[str, str], dict[str, float]] = {}
        averages: dict[tuple[str, str], dict[str, float]] = {}
        for row in rows:
            if row["value"] is not None:
                worker = row["job_id"], row.get("engine", "")
                workers.setdefault(worker, {})[row["name"]] = float(row["value"])
                if row.get("recent_samples", 0) >= 2 and row.get("recent_average") is not None:
                    averages.setdefault(worker, {})[row["name"]] = float(row["recent_average"])
        vllm_by_job = {
            worker: values
            for worker, values in workers.items()
            if all(name in values for name in (RUNNING, WAITING, KV_USAGE))
        }
        # A broker may publish gauges for the same workers that export their own series.
        vllm = {
            worker: values
            for worker, values in vllm_by_job.items()
            if not any(other.startswith(f"{worker[0]}/") for other, _ in vllm_by_job)
        }
        if not vllm:
            return None
        sequence_limits = [
            int(values.get("max_num_seqs", 0)) or self._sequence_limits.get(job, 0) for (job, _), values in vllm.items()
        ]
        available = [
            values for values in vllm.values() if values[WAITING] == 0.0 and values[KV_USAGE] < RECOVERY_KV_LIMIT
        ]
        return AliasLoad(
            workers=len(vllm),
            running=sum(values[RUNNING] for values in vllm.values()),
            waiting=sum(values[WAITING] for values in vllm.values()),
            kv_cache_usage=max(values[KV_USAGE] for values in vllm.values()),
            broker_queue=sum(values.get(BROKER_QUEUE, 0.0) for values in workers.values()),
            queue_time_share=0.0,
            generated_tokens=0.0,
            observed_roots=sum(any(job == root or job.startswith(f"{root}/") for job, _ in vllm) for root in roots),
            unqueued=UnqueuedLoad(len(available), sum(values[RUNNING] for values in available)),
            average_waiting=(
                sum(averages[worker][WAITING] for worker in vllm)
                if all(WAITING in averages.get(worker, {}) for worker in vllm)
                else None
            ),
            average_broker_queue=(
                sum(averages[worker][BROKER_QUEUE] for worker, values in workers.items() if BROKER_QUEUE in values)
                if all(
                    BROKER_QUEUE in averages.get(worker, {})
                    for worker, values in workers.items()
                    if BROKER_QUEUE in values
                )
                else None
            ),
            average_kv_cache_usage=(
                max(averages[worker][KV_USAGE] for worker in vllm)
                if all(KV_USAGE in averages.get(worker, {}) for worker in vllm)
                else None
            ),
            sequence_capacity=sum(sequence_limits) if all(limit > 0 for limit in sequence_limits) else None,
        )


def probe_alias(client: IrisClient, endpoint: str) -> AliasLoad | None:
    """Read an alias's registrations directly when Finelog has no recent series for it.

    Works for direct registrations only; a brokered alias exposes one proxy, so its numbers describe the
    proxy. The fallback keeps the controller useful on a cluster whose Finelog export is sparse.
    """
    return probe_vllm([instance.address for instance in client.list_endpoint_instances(endpoint)])


def probe_vllm(
    addresses: list[str],
    *,
    per_engine: bool = False,
    sequence_limits: Mapping[str, int] | None = None,
) -> AliasLoad | None:
    """Read complete vLLM gauge sets from addressable registrations."""
    loads = []
    for registration in dict.fromkeys(addresses):
        address = registration.rstrip("/")
        if not address.startswith(("http://", "https://")):
            address = f"http://{address}"
        try:
            response = httpx.get(f"{address}/metrics", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError:
            continue
        running = gauge_sum(response.text, "vllm:num_requests_running")
        waiting = gauge_sum(response.text, "vllm:num_requests_waiting")
        kv = gauge_max(response.text, "vllm:kv_cache_usage_perc")
        if running is not None and waiting is not None and kv is not None:
            engines = len(gauge_values(response.text, "vllm:num_requests_running")) if per_engine else 1
            cap = gauge_values(response.text, "vllm:max_num_seqs")
            verified = sequence_limits.get(registration) if sequence_limits else None
            capacity = int(sum(cap)) if len(cap) == engines else engines * verified if verified else None
            loads.append((running, waiting, kv, engines, capacity))
    if not loads:
        return None
    available = [
        (running, engines) for running, waiting, kv, engines, _ in loads if waiting == 0 and kv < RECOVERY_KV_LIMIT
    ]
    return AliasLoad(
        workers=sum(item[3] for item in loads),
        running=sum(item[0] for item in loads),
        waiting=sum(item[1] for item in loads),
        kv_cache_usage=max(item[2] for item in loads),
        broker_queue=0.0,
        queue_time_share=0.0,
        generated_tokens=0.0,
        unqueued=UnqueuedLoad(sum(engines for _, engines in available), sum(running for running, _ in available)),
        sequence_capacity=sum(item[4] or 0 for item in loads) if all(item[4] is not None for item in loads) else None,
    )


def alias_roots(client: IrisClient, endpoint: str, auto_roots: list[str]) -> set[str]:
    """Resolve registrations to their serving roots, including nested automatic replicas."""
    automatic = [JobName.from_string(root) for root in auto_roots]
    roots = set()
    for instance in client.list_endpoint_instances(endpoint):
        task = JobName.from_string(str(instance.task_id))
        root = next((job for job in automatic if job.is_ancestor_of(task)), task.root_job)
        roots.add(str(root))
    return roots


def read_queue(queue_root: str, teacher: Teacher) -> QueueReport | None:
    """The teacher's queue report, or None when the teacher has no published shared queue."""
    if teacher.queue is None:
        return None
    queue = TeacherQueue(queue_root, teacher.queue)
    if not queue.has_plan():
        logger.warning("%s: no published queue at %s/queue/%s", teacher.teacher, queue_root, teacher.queue)
        return None
    return queue.report()


def region_state_path(log_root: str, cluster: str) -> StoragePath:
    return StoragePath(log_root) / "state" / f"{cluster}.json"


def load_state(path: StoragePath) -> dict[str, TeacherState]:
    if not path.exists():
        return {}
    document = json.loads(path.read_text())
    states: dict[str, TeacherState] = {}
    for teacher, entry in document.get("teachers", {}).items():
        streak = ScaleStreak(**entry.pop("streak", {}))
        states[teacher] = TeacherState(streak=streak, **entry)
    return states


def save_state(path: StoragePath, states: dict[str, TeacherState]) -> None:
    document = {
        "updated_at": datetime.now(UTC).isoformat(),
        "teachers": {teacher: asdict(state) for teacher, state in sorted(states.items())},
    }
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")


def record_action(log_root: str, cluster: str, record: ActionRecord) -> None:
    """Write one action record, so every change has a receipt."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = StoragePath(log_root) / ACTION_PREFIX / cluster / f"{stamp}-{record.signal.teacher}-{record.decision}.json"
    path.write_text(json.dumps(asdict(record), indent=1, sort_keys=True) + "\n")


def load_serve_module(path: Path):
    """Load the teacher launcher the fleet uses, so automatic replicas lower identically."""
    spec = importlib.util.spec_from_file_location("serve_teacher", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def submit_replica(client: IrisClient, teacher: Teacher, root_name: str, serve) -> str:
    """Submit one single-instance replica behind the teacher's existing endpoint name."""
    if teacher.cluster not in ALLOWED_CLUSTERS:
        raise ValueError(f"Autoscaling is disabled for {teacher.cluster}")
    model_config = MODEL_CONFIG_DIR / teacher.model_config
    service, submission = serve._service_for(
        model_config,
        cluster=teacher.cluster,
        endpoint_name=teacher.endpoint,
        instances=1,
        priority="interactive",
        preemptible=False,
        secret_refs=(HF_SECRET_REF,),
        broker=None,
        model_location=teacher.model_location,
        worker_env=dict(pair.split("=", 1) for pair in teacher.worker_env),
    )
    # A task token can only launch descendants, so an automatic replica is a child of this controller.
    # Drop the submission's cluster/region pins: a child of a job that is already on this peer must
    # inherit its placement rather than pin it again.
    submission = replace(submission, target_cluster=None, regions=None)
    job = serve.submit_service(
        client,
        service,
        submission,
        secret_refs=(HF_SECRET_REF,),
        job_name=root_name,
        description=f"autobalance: {teacher.teacher} automatic replica ({teacher.cluster})",
    )
    identifier = str(job)
    return identifier if identifier.startswith("/") else f"/benfeuer/{identifier}"


def root_gone(client: IrisClient, root: str) -> bool:
    """Whether a root is known to be terminal.

    A controller error keeps ownership: dropping a live replica from the state would strand a node the
    autoscaler can no longer retire.
    """
    try:
        state = client.job_state(JobName.from_string(root))
    except ConnectError as error:
        if error.code is Code.NOT_FOUND:
            return True
        logger.warning("Could not read %s while reconciling: %s", root, error)
        return False
    return state not in {JobState.PENDING, JobState.BUILDING, JobState.RUNNING}


def reconcile_auto_roots(client: IrisClient, config: Config, states: dict[str, TeacherState]) -> None:
    for teacher in config.teachers:
        state = states.setdefault(teacher.teacher, TeacherState())
        alive = [root for root in state.auto_roots if not root_gone(client, root)]
        if alive != state.auto_roots:
            logger.info("%s: dropped %d auto roots that are gone", teacher.teacher, len(state.auto_roots) - len(alive))
            state.auto_roots = alive


def observe(
    client: IrisClient, config: Config, teacher: Teacher, load: AliasLoad, state: TeacherState
) -> tuple[ReplicaSignal, QueueReport | None]:
    """Build the teacher's signal and queue state for this pass."""
    roots = alias_roots(client, teacher.endpoint, state.auto_roots)
    starting = sum(1 for root in state.auto_roots if root not in roots)
    return (
        ReplicaSignal(
            teacher=teacher.teacher,
            alias=teacher.endpoint,
            replicas=len(roots) + starting,
            running=load.running,
            waiting=load.waiting,
            kv_cache_usage=load.kv_cache_usage,
            queue_time_share=load.queue_time_share,
            generated_tokens=load.generated_tokens,
        ),
        read_queue(config.queue_root, teacher),
    )


def apply_decision(
    client: IrisClient,
    teacher: Teacher,
    state: TeacherState,
    record: ActionRecord,
    *,
    now: float,
    dry_run: bool,
    serve,
) -> ActionRecord:
    """Turn one decision into a submitted or retired replica and return the record to log."""
    if record.decision == str(ScaleDecision.SCALE_UP):
        if dry_run:
            return record
        root = f"{teacher.endpoint.rsplit('/', 1)[-1]}-auto-{datetime.now(UTC).strftime('%Y%m%d-%H%M')}"
        submitted = submit_replica(client, teacher, root, serve)
        state.auto_roots.append(submitted)
        state.last_action_at = now
        state.streak = replace(state.streak, queueing_passes=0)
        return replace(record, submitted=submitted)
    if record.decision == str(ScaleDecision.SCALE_DOWN) and state.auto_roots:
        if dry_run:
            return record
        root = state.auto_roots[0]
        client.cancel_job(JobName.from_string(root))
        state.auto_roots.remove(root)
        state.last_action_at = now
        state.streak = replace(state.streak, idle_passes=0)
        return replace(record, cancelled=root)
    return record


def autoscale_pass(
    client: IrisClient,
    log_client: LogClient,
    config: Config,
    states: dict[str, TeacherState],
    *,
    cluster: str,
    now: float,
    dry_run: bool,
    serve,
    on_action=lambda: None,
) -> list[ActionRecord]:
    """Run one autoscaler pass and return the action records it produced."""
    reconcile_auto_roots(client, config, states)
    loads = TelemetrySnapshot(
        log_client, cluster, tuple(teacher.model_name for teacher in config.teachers), int(time.time() * 1000)
    ).loads()
    actions: list[ActionRecord] = []
    for teacher in config.teachers:
        load = loads.get(teacher.model_name) or probe_alias(client, teacher.endpoint)
        if load is None:
            logger.info("%s: no telemetry and no answering registration in this region", teacher.teacher)
            continue
        state = states.setdefault(teacher.teacher, TeacherState())
        signal, report = observe(client, config, teacher, load, state)
        policy = ScalePolicy(min_replicas=teacher.min_replicas, max_replicas=teacher.max_replicas)
        unclaimed = report.unclaimed if report is not None else None
        state.streak = advance_streak(state.streak, signal, unclaimed=unclaimed, policy=policy)
        since = now - state.last_action_at if state.last_action_at else float("inf")
        decision, reason = decide_scale(
            signal,
            unclaimed=unclaimed,
            streak=state.streak,
            policy=policy,
            since_last_action_seconds=since,
        )
        logger.info(
            "%s: replicas=%d running=%.0f waiting=%.0f kv=%.2f queue_share=%.0f%% unclaimed=%s decision=%s (%s)",
            teacher.teacher,
            signal.replicas,
            load.running,
            load.waiting,
            load.kv_cache_usage,
            load.queue_time_share * 100,
            unclaimed if unclaimed is not None else "?",
            decision,
            reason,
        )
        if decision is ScaleDecision.HOLD:
            continue
        record = ActionRecord(
            cluster=cluster,
            signal=signal,
            decision=str(decision),
            reason=reason,
            unclaimed_shards=unclaimed,
            auto_roots=tuple(state.auto_roots),
            dry_run=dry_run,
            observed_at=datetime.now(UTC).isoformat(),
        )
        record = apply_decision(client, teacher, state, record, now=now, dry_run=dry_run, serve=serve)
        actions.append(record)
        record_action(config.log_root, cluster, record)
        if not dry_run:
            on_action()
    return actions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", required=True, help="this region's cluster, e.g. cw-us-east-02a")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="teacher fleet configuration, resolved from the job's workspace root",
    )
    parser.add_argument(
        "--serve-teacher",
        type=Path,
        default=None,
        help="the fleet's serve_teacher.py, so an automatic replica is lowered by the same launcher;"
        " required unless --dry-run",
    )
    parser.add_argument(
        "--log-server-url",
        default=None,
        help="Finelog URL; defaults to this cluster's /system/log-server registration",
    )
    parser.add_argument("--interval", type=float, default=180.0, help="seconds between passes")
    parser.add_argument("--once", action="store_true", help="run one pass and exit")
    parser.add_argument("--dry-run", action="store_true", help="report decisions without submitting or cancelling")
    parser.add_argument("--plan", action="store_true", help="check the fleet and launcher configuration offline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cluster not in ALLOWED_CLUSTERS:
        parser.error(f"autoscaling is limited to {', '.join(ALLOWED_CLUSTERS)}")
    if args.serve_teacher is None and not (args.dry_run or args.plan):
        parser.error("--serve-teacher is required unless --dry-run is set")

    config = load_config(args.config, args.cluster)
    if not config.teachers:
        parser.error(f"no teacher for {args.cluster} in {args.config}")
    if args.plan:
        if args.serve_teacher is not None:
            load_serve_module(args.serve_teacher)
        print(json.dumps({"cluster": args.cluster, "endpoints": [teacher.endpoint for teacher in config.teachers]}))
        return 0

    job_info = get_job_info()
    if job_info is None or job_info.worker_region != ALLOWED_WORKER_REGION:
        parser.error(f"run the autoscaler inside an Iris task on {ALLOWED_WORKER_REGION}")

    configure_coreweave_s3()
    state_path = region_state_path(config.log_root, args.cluster)
    client = iris_ctx().client
    log_client = LogClient.connect(args.log_server_url or _log_server_url(client))
    serve = None if args.serve_teacher is None else load_serve_module(args.serve_teacher)
    logger.info("autobalance %s: %d teachers, state at %s", args.cluster, len(config.teachers), state_path)
    try:
        return run_loop(
            client,
            log_client,
            config,
            state_path,
            cluster=args.cluster,
            interval=args.interval,
            once=args.once,
            dry_run=args.dry_run,
            serve=serve,
        )
    finally:
        log_client.close()


def run_loop(
    client: IrisClient,
    log_client: LogClient,
    config: Config,
    state_path: StoragePath,
    *,
    cluster: str,
    interval: float,
    once: bool,
    dry_run: bool,
    serve,
) -> int:
    """Poll the fleet until stopped, persisting ownership after every applied action."""
    while True:
        states = load_state(state_path)
        try:
            actions = autoscale_pass(
                client,
                log_client,
                config,
                states,
                cluster=cluster,
                now=time.time(),
                dry_run=dry_run,
                serve=serve,
                on_action=lambda current=states: save_state(state_path, current),
            )
            if not dry_run:
                save_state(state_path, states)
            for action in actions:
                print(json.dumps(asdict(action), sort_keys=True), flush=True)
        except Exception:
            PASS_FAILURES.add(1, attributes={"cluster": cluster})
            logger.exception("autobalance pass failed; keeping the loop alive")
            if once:
                raise
        if once:
            return 0
        time.sleep(interval)


def _log_server_url(client: IrisClient) -> str:
    """The regional Finelog endpoint, so the job reads telemetry without leaving the cluster."""
    for instance in client.list_endpoint_instances("/system/log-server"):
        return instance.address
    raise RuntimeError("No /system/log-server endpoint registered")


if __name__ == "__main__":
    raise SystemExit(main())
