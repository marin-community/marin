# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The math_tir teacher-rollout campaign: source release, sampling settings, endpoint, and attempt specs."""

import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from iris.client.client import iris_ctx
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
ENDPOINT_RECORD = f"{OUTPUT}/serving/endpoint.json"
# The trace-repair lane wrote the shared server's record here; this lane only reads it.
SHARED_ENDPOINT_RECORD = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair/serving/endpoint.json"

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


def read_endpoint(record_url: str = SHARED_ENDPOINT_RECORD) -> Endpoint:
    """Read one serving endpoint record, preferring the in-cluster address of its running job."""
    record = json.loads(StoragePath(record_url).read_text())
    base_url = record["base_url"]
    name = record.get("endpoint_name")
    client = iris_ctx().client
    if name and client is not None:
        base_url = client.resolve_endpoint(name).rstrip("/") + "/v1"
    return Endpoint(base_url=base_url, model=record["model"], endpoint_name=name, record_url=record_url)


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
