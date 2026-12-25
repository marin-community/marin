# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Autoscale teacher-serving replicas in one region from live queueing and remaining work.

Runs as a small in-region CPU job on ``cw-rno2a`` or ``cw-us-east-02a``. Every pass it reads, per teacher:

- vLLM telemetry from Finelog `marin-cw` / ``telemetry_v1.vllm``: requests running and waiting, KV-cache
  usage, broker queue depth, and the counter deltas for request queue time, end-to-end latency and
  generated tokens;
- the teacher's shared shard queue: unclaimed work (``marin.rollouts.shard_queue``);
- the alias's live registrations in this region, so the replica count is the region's own.

It then applies ``marin.rollouts.replica_scaling.decide_scale``: add one replica of a teacher whose alias
queues while unclaimed work remains, retire one replica of a teacher with no unclaimed work that has been
completely idle for three passes. A replica is a whole single-instance root behind the same endpoint name
(the overlap-root swap fleet-widen-2 uses), submitted at interactive priority so it settles on free nodes
first and only preempts batch or scavenger work. The job never cancels a root it did not create: every
auto root lives in this region's state object.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --job-name autobalance-rno2a \
      --cpu 2 --memory 8GB --disk 5g --priority interactive --enable-extra-resources --no-wait \
      --secret-behavior isolate --secret-ref secret/tasks/users/me/hf \
      -- uv run --no-sync python -c "$(cat logbooks/155-seed-task-rollouts/autobalance/autoscaler.py)" \
         --cluster cw-rno2a --once --dry-run
"""

import argparse
import importlib.util
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
from finelog.client.log_client import LogClient
from iris.client.client import IrisClient, iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.rollouts.replica_scaling import (
    ReplicaSignal,
    ScaleDecision,
    ScalePolicy,
    ScaleStreak,
    decide_scale,
    idle,
    queued,
)
from marin.rollouts.shard_queue import QueueReport, TeacherQueue
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
HF_SECRET_REF = "secret/tasks/users/me/hf"
ACTION_PREFIX = "actions"
STATE_FILE = "state.json"
GAUGE_NAMES = (
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "queue_depth",
)
COUNTER_NAMES = (
    "generation_tokens_total",
    "request_queue_time_seconds_sum",
    "e2e_request_latency_seconds_sum",
)
GAUGE_WINDOW_MS = 5 * 60 * 1000
COUNTER_WINDOW_MS = 10 * 60 * 1000
# A submitted root needs this long before its registration can be expected; counting it twice would
# over-scale during startup.
STARTUP_GRACE_SECONDS = 900.0


@dataclass(frozen=True)
class Teacher:
    """One teacher this region can scale."""

    teacher: str
    model_name: str
    endpoint: str
    model_config: str
    cluster: str
    queue: str | None = None
    min_replicas: int = 1
    max_replicas: int = 3
    model_location: str | None = None
    worker_env: tuple[str, ...] = ()


@dataclass
class TeacherState:
    """Durable per-teacher autoscaler state."""

    auto_roots: list[str] = field(default_factory=list)
    queueing_passes: int = 0
    idle_passes: int = 0
    last_action_at: float = 0.0

    def streak(self) -> ScaleStreak:
        return ScaleStreak(queueing_passes=self.queueing_passes, idle_passes=self.idle_passes)


@dataclass(frozen=True)
class Config:
    """The region's autoscaler configuration, read from ``fleet.json``."""

    log_root: str
    queue_root: str
    teachers: tuple[Teacher, ...]

    def for_cluster(self, cluster: str) -> "Config":
        return Config(self.log_root, self.queue_root, tuple(t for t in self.teachers if t.cluster == cluster))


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


def load_config(path: Path, cluster: str) -> Config:
    document = json.loads(path.read_text())
    teachers = tuple(
        Teacher(
            teacher=entry["teacher"],
            model_name=entry["model_name"],
            endpoint=entry["endpoint"],
            model_config=entry["model_config"],
            cluster=entry["cluster"],
            queue=entry.get("queue"),
            min_replicas=int(entry.get("min_replicas", 1)),
            max_replicas=int(entry.get("max_replicas", 3)),
            model_location=entry.get("model_location"),
            worker_env=tuple(entry.get("worker_env", ())),
        )
        for entry in document["teachers"]
    )
    return Config(log_root=document["log_root"], queue_root=document["queue_root"], teachers=teachers).for_cluster(
        cluster
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


def _rows(table: pa.Table) -> list[dict]:
    return table.to_pylist()


def read_gauges(client: LogClient, cluster: str, model_names: tuple[str, ...], now_ms: int) -> dict[str, AliasLoad]:
    """Latest gauge value per worker and metric, aggregated per alias."""
    sql = f"""
        WITH latest AS (
          SELECT json_get(attributes_json, 'model_name') AS model_name,
                 job_id, name, value,
                 row_number() OVER (PARTITION BY job_id, name ORDER BY timestamp_ms DESC, seq DESC) AS rn
          FROM "telemetry_v1.vllm"
          WHERE timestamp_ms >= {now_ms - GAUGE_WINDOW_MS}
            AND cluster = '{cluster}'
            AND name IN ({", ".join(repr(name) for name in GAUGE_NAMES)})
        )
        SELECT model_name, job_id, name, value FROM latest WHERE rn = 1
    """
    loads: dict[str, dict[str, float]] = {}
    workers: dict[str, set[str]] = {}
    for row in _rows(client.query(sql)):
        alias = row["model_name"]
        if alias not in model_names:
            continue
        loads.setdefault(alias, {}).setdefault(row["name"], 0.0)
        loads[alias][row["name"]] += float(row["value"] or 0.0)
        workers.setdefault(alias, set()).add(row["job_id"])
    return {
        alias: AliasLoad(
            workers=len(workers.get(alias, ())),
            running=loads[alias].get("num_requests_running", 0.0),
            waiting=loads[alias].get("num_requests_waiting", 0.0),
            kv_cache_usage=loads[alias].get("kv_cache_usage_perc", 0.0),
            broker_queue=loads[alias].get("queue_depth", 0.0),
            queue_time_share=0.0,
            generated_tokens=0.0,
        )
        for alias in loads
    }


def read_counters(
    client: LogClient, cluster: str, model_names: tuple[str, ...], now_ms: int, gauges: dict[str, AliasLoad]
) -> dict[str, AliasLoad]:
    """Counter deltas over the window, folded into queue-time share and generated tokens per alias."""
    sql = f"""
        SELECT json_get(attributes_json, 'model_name') AS model_name, job_id, name,
               max(value) - min(value) AS delta
        FROM "telemetry_v1.vllm"
        WHERE timestamp_ms >= {now_ms - COUNTER_WINDOW_MS}
          AND cluster = '{cluster}'
          AND name IN ({", ".join(repr(name) for name in COUNTER_NAMES)})
        GROUP BY 1, 2, 3
    """
    totals: dict[str, dict[str, float]] = {}
    for row in _rows(client.query(sql)):
        alias = row["model_name"]
        if alias not in model_names:
            continue
        totals.setdefault(alias, {}).setdefault(row["name"], 0.0)
        totals[alias][row["name"]] += max(float(row["delta"] or 0.0), 0.0)
    folded: dict[str, AliasLoad] = {}
    for alias, load in gauges.items():
        counters = totals.get(alias, {})
        e2e = counters.get("e2e_request_latency_seconds_sum", 0.0)
        folded[alias] = AliasLoad(
            workers=load.workers,
            running=load.running,
            waiting=load.waiting,
            kv_cache_usage=load.kv_cache_usage,
            broker_queue=load.broker_queue,
            queue_time_share=(counters.get("request_queue_time_seconds_sum", 0.0) / e2e) if e2e > 0 else 0.0,
            generated_tokens=counters.get("generation_tokens_total", 0.0),
        )
    return folded


def alias_roots(client: IrisClient, endpoint: str) -> set[str]:
    """Root jobs registering the alias in this cluster, from the endpoint rows' task ids."""
    roots = set()
    for instance in client.list_endpoint_instances(endpoint):
        parts = str(instance.task_id).strip("/").split("/")
        if len(parts) >= 2:
            roots.add("/" + "/".join(parts[:2]))
    return roots


def read_queue(queue_root: str, teacher: Teacher) -> QueueReport | None:
    if teacher.queue is None:
        return None
    try:
        return TeacherQueue(queue_root, teacher.queue).report()
    except FileNotFoundError:
        return None


def region_state_path(log_root: str, cluster: str) -> StoragePath:
    return StoragePath(f"{log_root}/state/{cluster}.json")


def load_state(path: StoragePath) -> dict[str, TeacherState]:
    if not path.exists():
        return {}
    document = json.loads(path.read_text())
    return {
        teacher: TeacherState(
            auto_roots=list(entry.get("auto_roots", [])),
            queueing_passes=int(entry.get("queueing_passes", 0)),
            idle_passes=int(entry.get("idle_passes", 0)),
            last_action_at=float(entry.get("last_action_at", 0.0)),
        )
        for teacher, entry in document.get("teachers", {}).items()
    }


def save_state(path: StoragePath, states: dict[str, TeacherState]) -> None:
    document = {
        "updated_at": datetime.now(UTC).isoformat(),
        "teachers": {
            teacher: {
                "auto_roots": state.auto_roots,
                "queueing_passes": state.queueing_passes,
                "idle_passes": state.idle_passes,
                "last_action_at": state.last_action_at,
            }
            for teacher, state in sorted(states.items())
        },
    }
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")


def record_action(log_root: str, cluster: str, payload: dict) -> None:
    """Write one immutable action record, so every change has a receipt."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    teacher = payload.get("teacher", "unknown")
    path = StoragePath(f"{log_root}/{ACTION_PREFIX}/{cluster}/{stamp}-{teacher}-{payload['decision']}.json")
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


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
    model_config = Path(serve.MODELS) / teacher.model_config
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
    job = serve.submit_service(
        client,
        service,
        submission,
        secret_refs=(HF_SECRET_REF,),
        job_name=root_name,
        description=f"autobalance: {teacher.teacher} automatic replica ({teacher.cluster})",
    )
    return str(job)


def retire_replica(client: IrisClient, root: str) -> None:
    client.cancel_job(JobName.from_string(root))


def root_alive(client: IrisClient, root: str) -> bool:
    try:
        return client.job_state(JobName.from_string(root)) in {
            JobState.PENDING,
            JobState.BUILDING,
            JobState.RUNNING,
        }
    except Exception:
        return False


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
    reconcile: bool = True,
) -> list[dict]:
    """Run one autoscaler pass and return the action records it produced."""
    if reconcile:
        for teacher in config.teachers:
            state = states.setdefault(teacher.teacher, TeacherState())
            alive = [root for root in state.auto_roots if root_alive(client, root)]
            if alive != state.auto_roots:
                logger.info(
                    "%s: dropped %d auto roots that are gone", teacher.teacher, len(state.auto_roots) - len(alive)
                )
                state.auto_roots = alive
    model_names = tuple(teacher.model_name for teacher in config.teachers)
    now_ms = _now_ms()
    gauges = read_gauges(log_client, cluster, model_names, now_ms)
    loads = read_counters(log_client, cluster, model_names, now_ms, gauges)
    actions: list[dict] = []
    for teacher in config.teachers:
        load = loads.get(teacher.model_name)
        if load is None:
            logger.info("%s: no telemetry in this region", teacher.teacher)
            continue
        report = read_queue(config.queue_root, teacher)
        roots = alias_roots(client, teacher.endpoint)
        registrations = len(roots)
        starting = sum(1 for root in states[teacher.teacher].auto_roots if root not in roots)
        replicas = registrations + starting
        signal = ReplicaSignal(
            teacher=teacher.teacher,
            alias=teacher.endpoint,
            replicas=replicas,
            running=load.running,
            waiting=load.waiting,
            kv_cache_usage=load.kv_cache_usage,
            queue_time_share=load.queue_time_share,
            generated_tokens=load.generated_tokens,
        )
        state = states.setdefault(teacher.teacher, TeacherState())
        if not dry_run:
            state.queueing_passes = state.queueing_passes + 1 if queued(signal, policy(teacher)) else 0
            state.idle_passes = (
                state.idle_passes + 1 if report is not None and report.unclaimed == 0 and idle(signal) else 0
            )
        since = now - state.last_action_at if state.last_action_at else float("inf")
        decision, reason = decide_scale(
            signal,
            unclaimed=report.unclaimed if report is not None else None,
            streak=state.streak(),
            policy=policy(teacher),
            since_last_action_seconds=since,
        )
        logger.info(
            "%s: replicas=%d running=%.0f waiting=%.0f kv=%.2f queue_share=%.0f%% unclaimed=%s decision=%s (%s)",
            teacher.teacher,
            replicas,
            load.running,
            load.waiting,
            load.kv_cache_usage,
            load.queue_time_share * 100,
            report.unclaimed if report is not None else "?",
            decision,
            reason,
        )
        record = {
            "cluster": cluster,
            "teacher": teacher.teacher,
            "alias": teacher.endpoint,
            "decision": str(decision),
            "reason": reason,
            "replicas": replicas,
            "running": load.running,
            "waiting": load.waiting,
            "kv_cache_usage": load.kv_cache_usage,
            "queue_time_share": load.queue_time_share,
            "generated_tokens": load.generated_tokens,
            "unclaimed_shards": report.unclaimed if report is not None else None,
            "auto_roots": list(state.auto_roots),
            "dry_run": dry_run,
            "observed_at": datetime.now(UTC).isoformat(),
        }
        if decision is ScaleDecision.SCALE_UP:
            root = f"{teacher.endpoint.rsplit('/', 1)[-1]}-auto-{datetime.now(UTC).strftime('%Y%m%d-%H%M')}"
            if dry_run:
                record["would_submit"] = root
            else:
                record["submitted"] = submit_replica(client, teacher, root, serve)
                state.auto_roots.append(f"/benfeuer/{root}")
                state.last_action_at = now
                state.queueing_passes = 0
            actions.append(record)
            record_action(config.log_root, cluster, record)
        elif decision is ScaleDecision.SCALE_DOWN and state.auto_roots:
            root = state.auto_roots[0]
            if dry_run:
                record["would_cancel"] = root
            else:
                retire_replica(client, root)
                record["cancelled"] = root
                state.auto_roots.remove(root)
                state.last_action_at = now
                state.idle_passes = 0
            actions.append(record)
            record_action(config.log_root, cluster, record)
        elif decision is ScaleDecision.HOLD:
            logger.debug("%s: hold", teacher.teacher)
    return actions


def policy(teacher: Teacher) -> ScalePolicy:
    return ScalePolicy(min_replicas=teacher.min_replicas, max_replicas=teacher.max_replicas)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", required=True, help="this region's cluster, e.g. cw-rno2a")
    parser.add_argument("--config", type=Path, default=HERE / "fleet.json", help="teacher fleet configuration")
    parser.add_argument(
        "--serve-teacher",
        type=Path,
        required=True,
        help="the fleet's serve_teacher.py, so an automatic replica is lowered by the same launcher",
    )
    parser.add_argument("--interval", type=float, default=180.0, help="seconds between passes")
    parser.add_argument("--once", action="store_true", help="run one pass and exit")
    parser.add_argument("--dry-run", action="store_true", help="report decisions without submitting or cancelling")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cluster not in ("cw-rno2a", "cw-us-east-02a"):
        parser.error("autoscaling is limited to cw-rno2a and cw-us-east-02a")

    configure_coreweave_s3()
    config = load_config(args.config, args.cluster)
    if not config.teachers:
        parser.error(f"no teacher for {args.cluster} in {args.config}")
    state_path = region_state_path(config.log_root, args.cluster)
    client = iris_ctx().client
    log_client = LogClient.connect(_log_server_url())
    serve = load_serve_module(args.serve_teacher)
    logger.info("autobalance %s: %d teachers, state at %s", args.cluster, len(config.teachers), state_path)
    try:
        while True:
            states = load_state(state_path)
            try:
                actions = autoscale_pass(
                    client,
                    log_client,
                    config,
                    states,
                    cluster=args.cluster,
                    now=time.time(),
                    dry_run=args.dry_run,
                    serve=serve,
                )
                if not args.dry_run:
                    save_state(state_path, states)
                for action in actions:
                    print(json.dumps(action), flush=True)
            except Exception:
                logger.exception("autobalance pass failed; keeping the loop alive")
                if args.once:
                    raise
            if args.once:
                return 0
            time.sleep(args.interval)
    finally:
        log_client.close()


def _log_server_url() -> str:
    """The regional Finelog endpoint, so the job reads telemetry without leaving the cluster."""
    configured = os.environ.get("IRIS_LOG_SERVER_URL")
    if configured:
        return configured
    for instance in iris_ctx().client.list_endpoint_instances("/system/log-server"):
        return instance.address
    raise RuntimeError("No /system/log-server endpoint registered")


if __name__ == "__main__":
    raise SystemExit(main())
