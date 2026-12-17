# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The math_tir teacher-rollout campaign: source release, sampling settings, endpoint, and attempt specs."""

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import RolloutLimits, TaskRolloutSpec, TraceMode
from shellbox.machine import NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import TaskSpec

SOURCE_REPO = "open-athena/nemotron-ultra-rlvr1-math-tir-qc-20261215-v4"
SOURCE_REVISION = "285b929a0b84c38bb227d3b0707fde1798cf7fe6"
SOURCE_SHA256 = "47dd548582d50907868f3228fcf6177d09185c600fed42f84980eb4412e8e31e"
SOURCE_ROWS = 1401
ATTEMPTS_PER_TASK = 8

MODEL_REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
MODEL_LOCATION = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
CONTEXT_WINDOW = 262_144
TEMPERATURE = 1.0
TOP_P = 1.0
# The recorder stops before a request whose known tokens would refill the served window, so a long
# conversation ends as a kept length stop instead of a server-side context rejection.
MAX_TOTAL_TOKENS = 240_000

OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/mathtir-teacher-rollouts-20261217"
SOURCE_TASKS = f"{OUTPUT}/source/tasks.parquet"
"""The release's ``tasks.parquet``, copied once from the manifest URI in us-east-02a into this region."""
TRIES = f"{OUTPUT}/tries"

HARNESS = "shell"

TASK_CPUS = 2
TASK_MEMORY_MB = 4096
TASK_STORAGE_MB = 8192
TASK_STARTUP_TIMEOUT = 1800.0
VERIFIER_TIMEOUT = 600.0
CLEANUP_TIMEOUT = 300.0


@dataclass(frozen=True)
class SourceTask:
    """One published task, with the release fields that identify it in the records."""

    task: TaskSpec
    sha256: str
    index: int


@dataclass(frozen=True)
class Endpoint:
    """The served teacher model, addressed from inside the cluster when possible."""

    base_url: str
    model: str
    endpoint_name: str | None
    record_url: str


SHARED_SERVING_PREFIX = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/serving"
"""The trace-repair lane's serving records for the shared server this campaign runs on."""
SHARED_SERVE_JOB = "/benfeuer/bigmochi-trace-repair-block1-serve"

logger = logging.getLogger(__name__)


def _serving_records(prefix: str) -> list[tuple[str, dict[str, Any]]]:
    urls = sorted((str(path) for path in StoragePath(f"{prefix}/*.json").glob()), reverse=True)
    if not urls:
        raise FileNotFoundError(f"no serving endpoint records under {prefix}")
    return [(url, json.loads(StoragePath(url).read_text())) for url in urls]


def read_endpoint(prefix: str = SHARED_SERVING_PREFIX) -> Endpoint:
    """Pick the shared server's live endpoint.

    A record can outlive the job that wrote it, so each recorded endpoint name is resolved against the
    controller registry and the first live one wins. When every recorded name is stale, the current
    registration of the shared serve job answers instead: the traced worker pods' egress cannot
    authenticate the public proxy, so only an in-cluster address is usable.
    """
    records = _serving_records(prefix)
    client = iris_ctx().client
    for url, record in records:
        name = record.get("endpoint_name")
        if not name:
            continue
        try:
            base_url = client.resolve_endpoint(name).rstrip("/") + "/v1"
        except Exception:
            logger.warning("endpoint record %s names a stale endpoint %s", url, name)
            continue
        return Endpoint(base_url=base_url, model=record["model"], endpoint_name=name, record_url=url)
    registered = [
        endpoint
        for endpoint in client.list_endpoints("/serve/")
        if endpoint.task_id.startswith(SHARED_SERVE_JOB) and not endpoint.name.endswith(("-auxiliary", "-broker"))
    ]
    if not registered:
        raise RuntimeError(f"no live endpoint for {SHARED_SERVE_JOB}")
    endpoint = registered[0]
    record_url, record = records[0]
    return Endpoint(
        base_url=f"{endpoint.address.rstrip('/')}/v1",
        model=record["model"],
        endpoint_name=endpoint.name,
        record_url=record_url,
    )


def presigned_read(url: str, seconds: int = 12 * 60 * 60) -> str:
    """A time-limited HTTPS GET for one object, so a laptop needs no cluster credentials."""
    filesystem, path = url_to_fs(url)
    return filesystem.sign(path, expiration=seconds)


def load_source_tasks(url: str = SOURCE_TASKS) -> list[SourceTask]:
    """Read the pinned release's tasks, verify its bytes, and order them by task ID for stable sharding."""
    data = StoragePath(url).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{url} does not have the release's sha256")
    table = pq.read_table(io.BytesIO(data), columns=["id", "task_spec", "task_sha256"])
    if table.num_rows != SOURCE_ROWS:
        raise ValueError(f"{SOURCE_REPO}@{SOURCE_REVISION} has {table.num_rows} rows, not {SOURCE_ROWS}")
    parsed = [
        (TaskSpec.model_validate_json(spec), sha256)
        for spec, sha256 in zip(
            table.column("task_spec").to_pylist(), table.column("task_sha256").to_pylist(), strict=True
        )
    ]
    parsed.sort(key=lambda item: item[0].id)
    return [SourceTask(task, sha256, index) for index, (task, sha256) in enumerate(parsed)]


def shard(tasks: list[SourceTask], index: int, count: int) -> list[SourceTask]:
    """The tasks of one shard, assigned by a hash of the task ID so every shard count balances."""
    return [task for task in tasks if int(hashlib.sha256(task.task.id.encode()).hexdigest()[:8], 16) % count == index]


def attempt_seed(task_id: str, attempt: int, try_index: int = 1) -> int:
    """A reproducible sampling seed: every attempt samples differently, and a retry gets a new draw."""
    digest = hashlib.sha256(f"{task_id}:{attempt}:{try_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def task_machine() -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=TASK_CPUS,
        memory_mb=TASK_MEMORY_MB,
        storage_mb=TASK_STORAGE_MB,
        gpus=0,
        startup_timeout=TASK_STARTUP_TIMEOUT,
        cleanup_timeout=CLEANUP_TIMEOUT,
    )


def rollout_limits() -> RolloutLimits:
    """No wall-clock or turn deadline; only the served context bounds an attempt."""
    return RolloutLimits(
        max_turns=None,
        max_total_tokens=MAX_TOTAL_TOKENS,
        model_turn_timeout=None,
        tool_turn_timeout=None,
        total_turn_timeout=None,
        attempt_timeout=None,
        verifier_timeout=VERIFIER_TIMEOUT,
        cleanup_timeout=CLEANUP_TIMEOUT,
        repeat_stall_copies=None,
    )


def attempt_spec(task: TaskSpec) -> TaskRolloutSpec:
    """The rollout spec for one attempt: one Deny-network Daytona machine, graded in process."""
    return TaskRolloutSpec(
        task=task,
        harness=HARNESS,
        task_machine=task_machine(),
        verifier_machine=None,
        limits=rollout_limits(),
        trace=TraceMode.MESSAGES,
    )


def sampling_settings(seed: int) -> dict[str, Any]:
    """The request settings of one attempt, recorded beside its rollout."""
    return {
        "model": MODEL_LOCATION,
        "served_model_revision": MODEL_REVISION,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": None,
        "context_window": CONTEXT_WINDOW,
        "seed": seed,
        "enable_thinking": True,
        "reasoning_effort": "max",
        "trace": TraceMode.MESSAGES.value,
    }


def chat_extra_body(seed: int) -> dict[str, Any]:
    """The OpenAI ``extra_body`` that turns thinking on and pins this attempt's seed."""
    return {
        "seed": seed,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "max",
            "drop_thinking": False,
        },
    }
