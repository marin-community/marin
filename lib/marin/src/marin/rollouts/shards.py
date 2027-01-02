# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Drive one seed-task shard through the TaskSpec rollout path and write its rollout parquet.

A shard row names one source, one teacher and the task ids assigned to that pair (see the seed-task
rollout plan). The driver materializes the shard as an immutable evaluation corpus, runs it through
``run_evaluation`` with the pool's own environment and agent harness, and writes one parquet whose
rows carry the plan's rollout columns. Pool task keys already written to that parquet are left out
of the next corpus, so a preemption only loses the shard in flight; the pass runs into a FineStore
archive that resumes every attempt already finished, and the driver packs those attempts into one
evidence parquet per shard once the pass is over.
"""

import argparse
import asyncio
import base64
import dataclasses
import hashlib
import json
import logging
import math
import re
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
from evalrecords.rollout_attempts import ATTEMPTS_TABLE
from finestore.reader import ReadView
from iris.client.client import IrisClient, Job
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from levanter.compat.hf_checkpoints import load_tokenizer
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from rigging.filesystem.conditional_object import ConditionalObject, conditional_object
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret
from rigging.timing import Duration
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.models import Model, RolloutLimits
from shellbox.context import ShellboxContext
from shellbox.image import DOCKERFILE, DockerBuildContext, InlineFile, TaskResource
from shellbox.machine import DAYTONA_MAX_SANDBOX_DISK_MB, Backend, CommandSemantics, NetworkPolicy
from shellbox.requirements import DOCKER_IMAGE_PATTERN
from taskcompendium.evaluation.corpus import (
    MANIFEST_FILENAME,
    PROTOCOL_FILENAME,
    CorpusFile,
    EvaluationCase,
    EvaluationCorpus,
    EvaluationManifest,
    EvaluationShard,
    file_sha256,
    parquet_rows,
)
from taskcompendium.evaluation.selection import EvaluationTokenizer
from taskcompendium.evaluation.spec import (
    AgentEpisode,
    ChatGeneration,
    ConversationalToolUseAgent,
    EpisodeInputs,
    EpisodeLimits,
    EvaluationItem,
    EvaluationProtocol,
    Metric,
    MetricKind,
    MiniSweAgent,
    OpencodeAgent,
    PiAgent,
    Sampling,
    ShellAgent,
    SummaryKind,
    TerminusAgent,
    TextGeneration,
    TrialPolicy,
)
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    Grader,
    JsonValueAnswer,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.audit_schema import NORMALIZED_SCHEMA
from taskcompendium.pipeline.conversion import normalization_columns
from taskcompendium.pipeline.evaluation import ITEM_SCHEMA
from verifyit.modes.grade_judge import JudgeConnection

from marin.evaluation.task_worker import (
    EPISODE_HARNESS_REVISIONS,
    JUDGE_API_KEY,
    JUDGE_ENDPOINT,
    SOLVER_API_KEY,
    SOLVER_ENDPOINT,
    episode_harnesses,
    execution_config,
    model_client,
    worker_container_profile,
    worker_setup_script,
)
from marin.rollouts.evaluation import (
    NO_HARNESSES,
    EvaluationInfrastructureError,
    EvaluationRunConfig,
    HarnessFactory,
    TrialScope,
    run_evaluation,
)
from marin.rollouts.task_modes import TaskMode, require_task_mode

logger = logging.getLogger(__name__)

CORPUS_DIRECTORY = "normalize"
SIDECAR_DIRECTORY = "evaluation"
CONVERSION_FILENAME = "manifest.json"
TASK_FILENAME = "tasks.parquet"
ITEM_FILENAME = "items.parquet"
# Bump when a seed row's TaskSpec or item changes meaning, so every shard's corpus and archive get new identities.
SEED_CONVERSION_REVISION = "2026.12.23.1"
SEED_AGENTIC_CONVERSION_REVISION = "2026.12.30.1"
SWE_REBENCH_CONVERSION_REVISION = "2027.01.02.1"
SWE_REBENCH_SOURCE = "SWE-Rebench v2.1"
UNSIZED_DAYTONA_EPISODE = EpisodeInputs(cpus=1, memory_mb=2048, storage_mb=2048)
SWE_REBENCH_UNSIZED_DAYTONA_EPISODE = UNSIZED_DAYTONA_EPISODE.model_copy(update={"memory_mb": 4096})
SEED_TASK_TAG = "eval"
NO_GRADER_REASON = "Seed-task grading runs as a separate pass after generation"
HARNESS_PI = "pi"
POOL_TASK_KEY = "POOL_TASK_KEY"
TASK_SPEC_COLUMN = "task_spec"
HARNESS_OPENCODE = "opencode"
HARNESS_SHELL = "shell"
HARNESS_CONVERSATIONAL = "conversational-tool-use"
HARNESS_TERMINUS = "terminus-2"
HARNESS_MINI_SWE = "mini-swe-agent"
HARNESS_CHAT = "chat"
HARNESS_CHAT_GENERATION = "chat-generation"
HARNESS_VISION_CHAT = "vision-chat"
CHAT_GENERATION_HARNESSES = frozenset({HARNESS_CHAT_GENERATION, HARNESS_VISION_CHAT})
AGENTIC_HARNESSES = frozenset(EPISODE_HARNESS_REVISIONS)
# Outcomes that retry in a later shard instead of counting as a written task.
RETRYABLE_OUTCOMES = frozenset({Outcome.INFRA_ERROR.value, Outcome.UNAVAILABLE.value})
TRANSPORT_ERROR_CLASSES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectionError",
        "ConnectTimeout",
        "InternalServerError",
        "NetworkError",
        "PoolTimeout",
        "ReadTimeout",
        "RemoteProtocolError",
        "TimeoutError",
        "TransportError",
        "WriteTimeout",
    }
)
PROVIDER_REJECTION_CLASSES = frozenset(
    {
        "APIError",
        "APIConnectionError",
        "APIResponseValidationError",
        "APIStatusError",
        "APITimeoutError",
        "AuthenticationError",
        "BadRequestError",
        "ConflictError",
        "InternalServerError",
        "ModelResponseError",
        "NotFoundError",
        "PermissionDeniedError",
        "RateLimitError",
        "UnprocessableEntityError",
    }
)


def provider_transport_failure(failure: Mapping[str, Any] | None) -> bool:
    """Whether a stored failure identity names a provider/transport rejection or timeout."""
    if not failure:
        return False
    exception_type = failure.get("exception_type") or failure.get("error_type")
    if exception_type in TRANSPORT_ERROR_CLASSES or exception_type in PROVIDER_REJECTION_CLASSES:
        return True
    status = failure.get("provider_status_code")
    if status is None:
        status = failure.get("status_code")
    operation = failure.get("operation")
    return (
        isinstance(status, int)
        and 400 <= status <= 599
        and (operation in (None, "model") or exception_type in PROVIDER_REJECTION_CLASSES)
    )


# Metric the shard protocol declares; the separate grading pass fills the parquet's grade column.
SHARD_METRIC = "score"
# The rollout table's columns, in the plan's order.
ROLLOUT_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("task_id", pa.string()),
    ("pool_task_key", pa.string()),
    ("source", pa.string()),
    ("atlas_source_id", pa.string()),
    ("task_license", pa.string()),
    ("license_lineage", pa.string()),
    ("teacher_repo", pa.string()),
    ("teacher_revision", pa.string()),
    ("teacher_license", pa.string()),
    ("harness", pa.string()),
    ("environment_spec", pa.string()),
    ("sandbox_org", pa.string()),
    (
        "sandbox_network",
        pa.list_(
            pa.struct([(field, pa.string()) for field in ("requested", "observed", "runner_id", "sandbox_id", "phase")])
        ),
    ),
    ("transcript", pa.string()),
    ("stop_reason", pa.string()),
    ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()),
    ("turns", pa.int64()),
    ("wall_seconds", pa.float64()),
    ("error_class", pa.string()),
    ("grade", pa.float64()),
    ("grader_version", pa.string()),
    ("shard_id", pa.string()),
    ("run_id", pa.string()),
    ("outcome", pa.string()),
    ("declared_disk_gb", pa.int64()),
    ("applied_disk_gb", pa.int64()),
    ("training_exclusion_reason", pa.string()),
)
ROLLOUT_SCHEMA = pa.schema(ROLLOUT_COLUMNS)
ROLLOUT_COLUMN_NAMES = tuple(name for name, _ in ROLLOUT_COLUMNS)


class ShardRow(BaseModel):
    """One manifest row: a source, a teacher and the tasks assigned to that pair.

    ``task_ids`` keep the pool's ``TASK_ID`` values for provenance, and ``task_keys`` hold that row's
    unique pool key in the same order, which is the shard's resume and coverage identity because a
    pool's task id repeats across rows of one source. Every other task field comes from the pool row,
    so a shard cannot drift from the pool it selects from.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    shard_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    teacher: str = Field(min_length=1)
    teacher_repo: str = Field(min_length=1)
    teacher_revision: str = Field(min_length=1)
    teacher_license: str = Field(min_length=1)
    region: str = Field(min_length=1)
    agentic: bool
    harness: str = Field(min_length=1)
    task_ids: tuple[str, ...] = Field(min_length=1)
    task_keys: tuple[str, ...] = Field(min_length=1)
    atlas_source_id: str | None = None
    license_lineage: str | None = None
    sandbox_org: str | None = None
    pool: str = Field(min_length=1)
    pool_revision: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_shard(self) -> "ShardRow":
        if ":" in self.shard_id:
            raise ValueError("A shard id must not contain ':', which separates a corpus source row")
        if len(self.task_keys) != len(self.task_ids):
            raise ValueError(f"Shard {self.shard_id} needs one task key per task id")
        if len(set(self.task_keys)) != len(self.task_keys):
            raise ValueError(f"Shard {self.shard_id} repeats a task key")
        harnesses = AGENTIC_HARNESSES if self.agentic else {HARNESS_CHAT} | CHAT_GENERATION_HARNESSES
        if self.harness not in harnesses:
            raise ValueError(f"Shard {self.shard_id} has harness {self.harness!r}, not one of {sorted(harnesses)}")
        return self


def _read_parquet(path: StoragePath, columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    with path.open("rb") as stream:
        return pq.read_table(stream, columns=columns).to_pylist()


def read_shard_manifest(path: str) -> tuple[ShardRow, ...]:
    """Read every shard row of a manifest parquet, refusing duplicate shard ids."""
    table = _read_parquet(StoragePath(path))
    rows = tuple(ShardRow.model_validate(row) for row in table)
    shard_ids = [row.shard_id for row in rows]
    if len(set(shard_ids)) != len(shard_ids):
        raise ValueError(f"Shard manifest {path} repeats a shard id")
    return rows


def read_seed_rows(pool: str, task_keys: Collection[str]) -> dict[str, dict[str, Any]]:
    """Read the pool rows of ``task_keys``, keyed by ``POOL_TASK_KEY``, refusing keys the pool lacks.

    The pool is the only source of a task's text, environment, harness and license.
    """
    path = StoragePath(pool)
    wanted = frozenset(task_keys)
    positions: dict[str, int] = {}
    for position, row in enumerate(parquet_rows(path, columns=(POOL_TASK_KEY,))):
        if row[POOL_TASK_KEY] in wanted and row[POOL_TASK_KEY] not in positions:
            positions[row[POOL_TASK_KEY]] = position
    if missing := wanted - positions.keys():
        raise KeyError(f"The pool has no row for {len(missing)} task keys, such as {sorted(missing)[:5]}")
    found = {row[POOL_TASK_KEY]: row for row in parquet_rows(path, positions=sorted(positions.values()))}
    if missing := wanted - found.keys():
        raise KeyError(f"The pool's row positions did not yield {len(missing)} task keys")
    return found


def written_task_keys(parquet: str) -> frozenset[str]:
    """Pool task keys the parquet records as written; infrastructure failures stay pending for a later shard."""
    path = StoragePath(parquet)
    if not path.exists():
        return frozenset()

    rows = _read_parquet(path, columns=["pool_task_key", "outcome"])
    return frozenset(row["pool_task_key"] for row in rows if row["outcome"] not in RETRYABLE_OUTCOMES)


def _environment_document(environment: str) -> dict[str, Any]:
    """The pool stores a JSON environment spec, and some sources store only their Dockerfile text."""
    text = environment.strip()
    if not text:
        raise ValueError("An agentic task requires an environment")
    if text.startswith("{"):
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("The environment spec must be a JSON object")
        return document
    return {"type": "dockerfile", "dockerfile": text}


def _inline_file(path: str, payload: str) -> TaskResource:
    """One setup file: `base64:` marks encoded bytes, and any other value is UTF-8 text."""
    if payload.startswith("base64:"):
        content = "".join(payload[len("base64:") :].split())
        base64.b64decode(content, validate=True)
    else:
        content = base64.b64encode(payload.encode()).decode()
    return TaskResource(path=path, source=InlineFile(content_base64=content))


def setup_files(environment_files: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Split setup files into the build context's relative paths and absolute destinations to upload.

    A relative path is a Dockerfile input, as a build context carries. An absolute path names where
    the file belongs in the running machine, which a task whose recipe does not COPY its files needs.
    """
    if not environment_files or not environment_files.strip():
        return {}, {}
    parsed = json.loads(environment_files)
    if not isinstance(parsed, dict) or not all(isinstance(value, str) for value in parsed.values()):
        raise ValueError("ENVIRONMENT_FILES must be a JSON object of path to file content")
    build = {path: content for path, content in parsed.items() if not path.startswith("/")}
    runtime = {path.lstrip("/"): content for path, content in parsed.items() if path.startswith("/")}
    return build, runtime


def environment_requirements(
    environment: str, environment_files: str | None, workdir: str | None
) -> EnvironmentRequirements:
    """Translate the pool's environment spec into Shellbox requirements."""
    document = _environment_document(environment)
    kind = document.get("type")
    files, _ = setup_files(environment_files)
    common: dict[str, Any] = {
        "command_semantics": CommandSemantics.LINUX_PROCESS,
        "network": NetworkPolicy(document.get("network", NetworkPolicy.ALLOW)),
        "working_directory": document.get("working_directory") or workdir or None,
    }
    for name in ("cpus", "memory_mb"):
        if document.get(name) is not None:
            common[name] = document[name]
    if document.get("setup_commands"):
        # A task whose toolchain needs a prepared workspace (a shim on PATH, a file written before the
        # first turn) states the commands here; Shellbox runs them as the machine starts.
        common["setup_commands"] = tuple(document["setup_commands"])
    if document.get("environment_variables"):
        common["environment_variables"] = dict(document["environment_variables"])
    if document.get("storage_mb") is not None:
        common["storage_mb"] = document["storage_mb"]
    if kind == "image":
        image = document.get("image")
        if not image:
            raise ValueError("An image environment requires an image reference")
        if re.fullmatch(DOCKER_IMAGE_PATTERN, image):
            return EnvironmentRequirements(docker_image=image, **common)
        # A tag reference names a mutable image, so build the same base under a digest-free recipe.
        return EnvironmentRequirements(docker_build=_build_context(f"FROM {image}\n", files), **common)
    if kind == "dockerfile":
        dockerfile = document.get("dockerfile")
        if not dockerfile:
            raise ValueError("A Dockerfile environment requires its Dockerfile text")
        return EnvironmentRequirements(docker_build=_build_context(dockerfile, files), **common)
    raise ValueError(f"An agentic task needs a runnable environment, not {kind!r}: {document.get('notes')}")


def _build_context(dockerfile: str, files: dict[str, str]) -> DockerBuildContext:
    """A Docker build context of the recipe and its setup files, with each file at its own path."""
    staged = [_inline_file(name, payload) for name, payload in sorted(files.items())]
    if any(resource.path == DOCKERFILE for resource in staged):
        raise ValueError("ENVIRONMENT_FILES must not replace the environment's Dockerfile")
    return DockerBuildContext(
        files=(
            TaskResource(
                path=DOCKERFILE,
                source=InlineFile(content_base64=base64.b64encode(dockerfile.encode()).decode()),
            ),
            *staged,
        )
    )


def disk_gb(environment: str | None) -> tuple[int | None, int]:
    """The disk a row declares and the disk the program applies, both in whole GB."""
    declared_mb = None if not environment else _environment_document(environment).get("storage_mb")
    applied_mb = declared_mb or DAYTONA_MAX_SANDBOX_DISK_MB
    declared = None if declared_mb is None else math.ceil(declared_mb / 1024)
    return declared, math.ceil(applied_mb / 1024)


_GRADER_ADAPTER: TypeAdapter[Grader] = TypeAdapter(Grader)
_VERIFIER_RESOURCES_ADAPTER: TypeAdapter[tuple[TaskResource, ...]] = TypeAdapter(tuple[TaskResource, ...])


def _row_grader(raw_grader: str | None) -> Grader:
    """Deserialize a serialized ``TaskSpec`` grader from ``GRADER``; fall back to ``NoGrader`` for legacy prose."""
    text = (raw_grader or "").strip()
    if text.startswith("{"):
        try:
            return _GRADER_ADAPTER.validate_json(text)
        except ValidationError:
            pass
    return NoGrader(reason=NO_GRADER_REASON, contract={"grader": raw_grader or ""})


def _verifier_resources(value: str | None) -> tuple[TaskResource, ...]:
    if value and value.startswith("s3://"):
        path = StoragePath(value)
        payload = path.read_bytes()
        if path.name != f"{hashlib.sha256(payload).hexdigest()}.json":
            raise ValueError(f"Verifier resource bundle digest does not match {path}")
        return _VERIFIER_RESOURCES_ADAPTER.validate_json(payload)
    return _VERIFIER_RESOURCES_ADAPTER.validate_json(value or "[]")


def seed_conversion_revision(shard: ShardRow) -> str:
    """Version the seed corpus so older sidecars do not reuse a different resource recipe."""
    if not shard.agentic:
        return SEED_CONVERSION_REVISION
    if shard.source == SWE_REBENCH_SOURCE:
        return SWE_REBENCH_CONVERSION_REVISION
    return SEED_AGENTIC_CONVERSION_REVISION


def seed_task_spec(row: Mapping[str, Any], *, shard: ShardRow, source_row: str) -> TaskSpec:
    """Build the TaskSpec of one pool row, keeping the pool's task text, environment and grading terms.

    Rows carrying a canonical Atlas ``task_spec`` JSON document are validated and preserved verbatim
    (keeping their native context, tools, environment, verifier resources, and inline grader), with
    the shard's provenance labels and mode gate applied.
    """
    mode = require_task_mode(
        row,
        mode=TaskMode.AGENTIC if shard.agentic else TaskMode.CHAT,
        pool_revision=shard.pool_revision,
    )
    revision = seed_conversion_revision(shard)
    canonical_json = row.get(TASK_SPEC_COLUMN)
    if isinstance(canonical_json, str) and canonical_json.strip():
        canonical = TaskSpec.model_validate_json(canonical_json)
        env = canonical.environment_requirements
        declared_mb = env.storage_mb
        applied_mb = declared_mb or DAYTONA_MAX_SANDBOX_DISK_MB
        tags = canonical.tags if SEED_TASK_TAG in canonical.tags else (*canonical.tags, SEED_TASK_TAG)
        return canonical.model_copy(
            update={
                "id": row[POOL_TASK_KEY],
                "source": Source(
                    dataset=shard.pool,
                    revision=shard.pool_revision,
                    row=source_row,
                    importer_revision=revision,
                ),
                "environment_requirements": env,
                "tags": tags,
                "labels": {
                    **canonical.labels,
                    "source": row["SOURCE"],
                    "atlas_source_id": shard.atlas_source_id or "",
                    "task_license": row["LICENSE"],
                    "license_lineage": shard.license_lineage or "",
                    "harness": shard.harness,
                    "backend": row["BACKEND"] or "",
                    "grader": row["GRADER"] or "",
                    "pool_task_id": row["TASK_ID"],
                    "mode": mode.value if mode else "legacy",
                    "declared_disk_gb": "" if declared_mb is None else str(math.ceil(declared_mb / 1024)),
                    "applied_disk_gb": str(math.ceil(applied_mb / 1024)),
                },
            }
        )

    environment = row["ENVIRONMENT"] if shard.agentic else ""
    declared_disk, applied_disk = disk_gb(environment)
    labels = {
        "source": row["SOURCE"],
        "atlas_source_id": shard.atlas_source_id or "",
        "task_license": row["LICENSE"],
        "license_lineage": shard.license_lineage or "",
        "harness": shard.harness,
        "backend": row["BACKEND"] or "",
        "grader": row["GRADER"] or "",
        "pool_task_id": row["TASK_ID"],
        "mode": mode.value if mode else "legacy",
        "declared_disk_gb": "" if declared_disk is None else str(declared_disk),
        "applied_disk_gb": str(applied_disk),
    }
    _, uploaded = setup_files(row["ENVIRONMENT_FILES"]) if shard.agentic else ({}, {})
    answer_type = AnswerType(row.get("ANSWER_TYPE") or AnswerType.TEXT.value)
    return TaskSpec(
        id=row[POOL_TASK_KEY],
        source=Source(
            dataset=shard.pool,
            revision=shard.pool_revision,
            row=source_row,
            importer_revision=revision,
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=row["TASK"]),)),
        environment_requirements=(
            environment_requirements(environment, row["ENVIRONMENT_FILES"], row["WORKDIR"])
            if shard.agentic
            else EnvironmentRequirements()
        ),
        resources=ResourceGroups(
            worker=tuple(_inline_file(path, payload) for path, payload in sorted(uploaded.items())),
            verifier=_verifier_resources(row.get("VERIFIER_RESOURCES")),
        ),
        answer_type=answer_type,
        answer_format=JsonValueAnswer() if answer_type is AnswerType.JSON else PlainText(),
        output_paths=tuple(json.loads(row.get("OUTPUT_PATHS") or "[]")),
        grader=_row_grader(row["GRADER"]),
        tags=(SEED_TASK_TAG,),
        labels=labels,
    )


def shard_protocol(shard: ShardRow) -> EvaluationProtocol:
    """The shard's benchmark settings: one trial per task and the metric the grading pass fills in."""
    operation = "agent_episode" if shard.agentic else "text_generation"
    if shard.harness in CHAT_GENERATION_HARNESSES:
        operation = "chat_generation"
    return EvaluationProtocol(
        benchmark=f"seed-rollout-{shard.shard_id}",
        version=seed_conversion_revision(shard),
        operation=operation,
        # Both operations are generation operations; a harness that sends its own requests ignores these settings.
        sampling=Sampling(temperature=None, top_p=None, top_k=None, max_tokens=None, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name=SHARD_METRIC, kind=MetricKind.CONTINUOUS, higher_is_better=True),),
        primary_metric=SHARD_METRIC,
        summary=SummaryKind.MEAN,
    )


def agent_limits(limits: RolloutLimits) -> EpisodeLimits:
    """Episode limits from the run's rollout limits, without a verifier budget for the grading pass."""
    return EpisodeLimits(
        max_turns=limits.max_turns,
        max_total_tokens=limits.max_total_tokens,
        model_turn_timeout=limits.model_turn_timeout,
        total_turn_timeout=limits.total_turn_timeout,
        verifier_timeout=None,
        attempt_timeout=limits.attempt_timeout,
    )


def seed_case(task: TaskSpec, *, shard: ShardRow, config: EvaluationRunConfig) -> EvaluationCase:
    """One corpus case: the task and how this shard runs it."""
    if not shard.agentic:
        operation = TextGeneration()
        if shard.harness == HARNESS_VISION_CHAT and not any(
            isinstance(event, TextMessage) and event.image_inputs for event in task.context.events
        ):
            raise ValueError(f"Vision chat requires an image input: {task.id}")
        if shard.harness in CHAT_GENERATION_HARNESSES:
            operation = ChatGeneration(response_selection="final_only")
        return EvaluationCase(
            task=task, item=EvaluationItem(task_id=task.id, source_row=task.source.row, operation=operation)
        )
    environment = task.environment_requirements
    if environment.network is None and environment.required_backend is None:
        if environment.setup_commands:
            # Match RL's online_setup_families: allow network for setup_commands, then cut network before turn 0.
            updated_env = environment.model_copy(update={"network": NetworkPolicy.ALLOW, "offline_after_setup": True})
        else:
            updated_env = environment.model_copy(update={"network": NetworkPolicy.DENY})
        task = task.model_copy(update={"environment_requirements": updated_env})
    if shard.harness == HARNESS_PI:
        if config.pi_thinking_format is None:
            raise ValueError("Pi episodes require the model's pi_thinking_format")
        agent = PiAgent(kind=HARNESS_PI, thinking=None, compaction_reserve_tokens=None, setup_timeout=None)
    elif shard.harness == HARNESS_OPENCODE:
        agent = OpencodeAgent()
    elif shard.harness == HARNESS_SHELL:
        agent = ShellAgent()
    elif shard.harness == HARNESS_CONVERSATIONAL:
        agent = ConversationalToolUseAgent()
    elif shard.harness == HARNESS_TERMINUS:
        agent = TerminusAgent()
    elif shard.harness == HARNESS_MINI_SWE:
        agent = MiniSweAgent()
    else:
        raise ValueError(f"Shard {shard.shard_id} needs the {shard.harness} harness, which this path cannot run")
    operation = AgentEpisode(harness=agent, limits=agent_limits(config.limits))
    episode = (
        daytona_episode_defaults(task, shard.source) if Backend.DAYTONA in config.deployment.order else EpisodeInputs()
    )
    if episode.cpus is not None:
        task = task.model_copy(update={"labels": {**task.labels, "applied_disk_gb": "2"}})
    return EvaluationCase(
        task=task,
        item=EvaluationItem(task_id=task.id, source_row=task.source.row, operation=operation, episode=episode),
    )


def daytona_episode_defaults(task: TaskSpec, source: str) -> EpisodeInputs:
    """Apply the seed protocol's fallback to a completely unsized Daytona task."""
    environment = task.environment_requirements
    if any(size is not None for size in (environment.cpus, environment.memory_mb, environment.storage_mb)):
        return EpisodeInputs()
    return SWE_REBENCH_UNSIZED_DAYTONA_EPISODE if source == SWE_REBENCH_SOURCE else UNSIZED_DAYTONA_EPISODE


def _parquet_bytes(rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(list(rows), schema=schema), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def publish_shard_corpus(
    root: str,
    cases: Sequence[EvaluationCase],
    protocol: EvaluationProtocol,
    *,
    shard: ShardRow,
) -> None:
    """Write the shard's immutable evaluation corpus in the published corpus layout.

    The corpus is the driver's input contract with ``run_evaluation``: verified task and sidecar
    parquets, the protocol bound to them, and the conversion provenance that names the pool.
    """
    destination = StoragePath(root)
    if (destination / MANIFEST_FILENAME).exists():
        raise FileExistsError(f"Shard corpus already published: {root}")
    if not cases:
        raise ValueError("A shard corpus requires at least one task")
    source_rows = [case.task.source.row for case in cases]
    if len(set(source_rows)) != len(source_rows):
        raise ValueError("A shard corpus repeats a source row")
    tasks = [
        {
            **normalization_columns(case.task.id, case.task.source, case.task, None, (), None),
            "source_locator": case.task.id,
            # The corpus carries the normalized task's audit identity, not the pool row's bytes.
            "raw_input_sha256": None,
            "raw_sha256": None,
        }
        for case in cases
    ]
    items = [
        {
            "task_id": case.item.task_id,
            "source_row": case.item.source_row,
            "evaluation_json": case.item.model_dump_json(),
        }
        for case in cases
    ]
    task_file = f"{CORPUS_DIRECTORY}/{shard.shard_id}.parquet"
    item_file = f"{SIDECAR_DIRECTORY}/{shard.shard_id}.parquet"
    destination.mkdirs()
    (destination / CORPUS_DIRECTORY).mkdirs()
    (destination / SIDECAR_DIRECTORY).mkdirs()
    (destination / task_file).write_bytes(_parquet_bytes(tasks, NORMALIZED_SCHEMA))
    (destination / item_file).write_bytes(_parquet_bytes(items, ITEM_SCHEMA))
    conversion = {
        "source": shard.source,
        "source_dataset": shard.pool,
        "source_revision": shard.pool_revision,
        "recipe_revision": protocol.version,
        "intended_use": "eval",
        "status": "completed",
        "mode": "quick",
        "input_rows": len(cases),
        "converted_rows": len(cases),
        "rejections": [],
        "full_expansion": True,
        "unprocessed_rows": 0,
    }
    (destination / CONVERSION_FILENAME).write_text(json.dumps(conversion, indent=2, sort_keys=True))
    (destination / PROTOCOL_FILENAME).write_text(protocol.model_dump_json(indent=2))
    manifest = EvaluationManifest(
        source_dataset=shard.pool,
        source_revision=shard.pool_revision,
        importer_revision=protocol.version,
        protocol_hash=protocol.fingerprint,
        conversion_manifest_sha256=file_sha256(destination / CONVERSION_FILENAME),
        rows=len(cases),
        shards=(
            EvaluationShard(
                tasks=CorpusFile(path=task_file, sha256=file_sha256(destination / task_file)),
                items=CorpusFile(path=item_file, sha256=file_sha256(destination / item_file)),
                rows=len(cases),
                first_source_row=source_rows[0],
                last_source_row=source_rows[-1],
            ),
        ),
    )
    (destination / MANIFEST_FILENAME).write_text(manifest.model_dump_json(indent=2))


def shard_corpus(
    root: str,
    cases: Sequence[EvaluationCase],
    protocol: EvaluationProtocol,
    *,
    shard: ShardRow,
) -> str:
    """Return the shard's corpus root, publishing it on first use and verifying it afterwards."""
    destination = StoragePath(root)
    if not (destination / MANIFEST_FILENAME).exists():
        publish_shard_corpus(root, cases, protocol, shard=shard)
        return root
    corpus = EvaluationCorpus(root)
    if corpus.protocol.fingerprint != protocol.fingerprint:
        raise ValueError(f"Shard corpus {root} was published under a different protocol")
    if {row.task_id for row in corpus.rows()} != {case.task.id for case in cases}:
        raise ValueError(f"Shard corpus {root} covers a different task set")
    return root


def _row_int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None


def _transcript(raw: Mapping[str, Any]) -> str:
    conversations = raw.get("conversations") or ()
    if not conversations:
        return "[]"
    return json.dumps(list(conversations[-1].get("messages") or ()), ensure_ascii=False)


def rollout_row(
    attempt: Mapping[str, Any],
    raw: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    shard: ShardRow,
    run_id: str,
) -> dict[str, Any]:
    """One rollout table row from a finished attempt, its evidence blob and the pool row it ran."""
    labels = (raw.get("task") or {}).get("labels") or {}
    grade = raw.get("grade") or {}
    failure = raw.get("failure") or {}
    metrics = raw.get("rollout_metrics") or {}
    outcome = attempt.get("outcome")
    exception_type = failure.get("exception_type") or failure.get("error_type")
    if provider_transport_failure(failure):
        outcome = Outcome.INFRA_ERROR.value
    # Retryable and invalid attempts record why they failed; a finished rollout has no error class.
    unfinished = outcome in RETRYABLE_OUTCOMES or outcome == Outcome.INVALID_TASK.value
    error_class = (exception_type or outcome) if unfinished else None
    return {
        "task_id": row["TASK_ID"],
        "pool_task_key": row[POOL_TASK_KEY],
        "source": row["SOURCE"],
        "atlas_source_id": shard.atlas_source_id,
        "task_license": row["LICENSE"],
        "license_lineage": shard.license_lineage,
        "teacher_repo": shard.teacher_repo,
        "teacher_revision": shard.teacher_revision,
        "teacher_license": shard.teacher_license,
        "harness": shard.harness,
        "environment_spec": row["ENVIRONMENT"] or None,
        "sandbox_org": shard.sandbox_org,
        "sandbox_network": raw.get("sandbox_network"),
        "transcript": _transcript(raw),
        "stop_reason": raw.get("stop_reason") or attempt.get("stop_reason"),
        "prompt_tokens": attempt.get("prompt_tokens"),
        "completion_tokens": attempt.get("completion_tokens"),
        "turns": sum(len(conversation.get("steps") or ()) for conversation in raw.get("conversations") or ()),
        "wall_seconds": metrics.get("timing/attempt"),
        "error_class": error_class,
        "grade": None if unfinished else grade.get("reward"),
        "grader_version": row.get("GRADER_VERSION"),
        "shard_id": shard.shard_id,
        "run_id": run_id,
        "outcome": outcome,
        "declared_disk_gb": _row_int(labels.get("declared_disk_gb")),
        "applied_disk_gb": _row_int(labels.get("applied_disk_gb")),
    }


def finished_attempts(
    reader: ReadView, *, shard: ShardRow, seed_rows: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The archive's finished attempts for this shard's pool rows, in archive order."""
    return [
        attempt
        for attempt in reader.iter_rows(ATTEMPTS_TABLE)
        if attempt["phase"] == "finished" and attempt["task_id"] in seed_rows
    ]


def attempt_blob(reader: ReadView, attempt: Mapping[str, Any], shard: ShardRow) -> bytes | None:
    """The attempt's raw evidence bytes, or None when its blob is gone, which an archive fault causes."""
    blob = reader.read_blob(attempt["result_blob"]) if attempt["result_blob"] else None
    if blob is None:
        logger.warning("Shard %s: attempt for %s names a missing evidence blob", shard.shard_id, attempt["task_id"])
    return blob


def collect_rollout_rows(
    archive: str,
    *,
    shard: ShardRow,
    seed_rows: Mapping[str, Mapping[str, Any]],
    run_id: str,
    training_exclusion: Callable[[Mapping[str, Any], Mapping[str, Any]], str | None] | None = None,
) -> list[dict[str, Any]]:
    """One row per pool task key from the archive's latest finished attempt, in shard order."""
    reader = ReadView(archive)
    latest: dict[str, Mapping[str, Any]] = {}
    for attempt in finished_attempts(reader, shard=shard, seed_rows=seed_rows):
        previous = latest.get(attempt["task_id"])
        if previous is None or (attempt["trial"], attempt["retry"]) > (previous["trial"], previous["retry"]):
            latest[attempt["task_id"]] = attempt
    rows = []
    for task_key in shard.task_keys:
        attempt = latest.get(task_key)
        if attempt is None:
            continue
        blob = attempt_blob(reader, attempt, shard)
        if blob is None:
            continue
        raw = json.loads(blob)
        row = rollout_row(attempt, raw, seed_rows[task_key], shard=shard, run_id=run_id)
        if training_exclusion is not None:
            row["training_exclusion_reason"] = training_exclusion(row, raw)
        rows.append(row)
    return rows


def merge_rollout_rows(path: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join freshly collected rows over the parquet's existing ones, keeping one row per pool task key."""
    existing = _read_parquet(StoragePath(path)) if StoragePath(path).exists() else []
    merged = {row["pool_task_key"]: row for row in existing}
    merged.update({row["pool_task_key"]: row for row in rows})
    return list(merged.values())


def _write_parquet_staged(path: str, rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> None:
    """Replace a parquet from a staged object, so a reader never pages a partial file."""
    destination = StoragePath(path)
    destination.parent.mkdirs()
    staged = StoragePath(f"{path}.staging-{uuid.uuid4().hex}")
    staged.write_bytes(_parquet_bytes(rows, schema))
    if destination.exists():
        destination.rm()
    staged.rename(destination)


def write_rollout_parquet(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    """Replace the shard's parquet from a staged object, so a reader never pages a partial shard."""
    _write_parquet_staged(path, rows, ROLLOUT_SCHEMA)


EVIDENCE_FILENAME = "evidence.parquet"
# Each finished attempt's raw evidence, in the columns a progress report reads; one packed file per shard.
EVIDENCE_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("pool_task_key", pa.string()),
    ("task_id", pa.string()),
    ("trial", pa.int64()),
    ("retry", pa.int64()),
    ("seed", pa.int64()),
    ("outcome", pa.string()),
    ("error", pa.string()),
    ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()),
    ("stop_reason", pa.string()),
    ("evidence", pa.string()),
)
EVIDENCE_SCHEMA = pa.schema(EVIDENCE_COLUMNS)


def evidence_path(archive_root: str, shard: ShardRow) -> str:
    """The shard's one packed evidence object, which replaces a per-attempt archive on shared storage."""
    return str(StoragePath(archive_root) / shard.shard_id / EVIDENCE_FILENAME)


def collect_evidence_rows(
    archive: str, *, shard: ShardRow, seed_rows: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One row per finished attempt, carrying the attempt's own fields and its evidence blob."""
    reader = ReadView(archive)
    rows = []
    for attempt in finished_attempts(reader, shard=shard, seed_rows=seed_rows):
        blob = attempt_blob(reader, attempt, shard)
        rows.append(
            {
                "pool_task_key": attempt["task_id"],
                "task_id": seed_rows[attempt["task_id"]]["TASK_ID"],
                "trial": attempt["trial"],
                "retry": attempt["retry"],
                "seed": attempt["seed"],
                "outcome": attempt["outcome"],
                "error": attempt["error"],
                "prompt_tokens": attempt["prompt_tokens"],
                "completion_tokens": attempt["completion_tokens"],
                "stop_reason": attempt["stop_reason"],
                "evidence": None if blob is None else blob.decode(),
            }
        )
    return rows


def pack_shard_evidence(
    archive: str, *, archive_root: str, shard: ShardRow, seed_rows: Mapping[str, Mapping[str, Any]]
) -> int:
    """Merge this pass's evidence into the shard's packed object and return how many attempts it holds."""
    path = evidence_path(archive_root, shard)
    packed = (
        {(row["pool_task_key"], row["trial"], row["retry"]): row for row in _read_parquet(StoragePath(path))}
        if StoragePath(path).exists()
        else {}
    )
    fresh = collect_evidence_rows(archive, shard=shard, seed_rows=seed_rows)
    packed.update({(row["pool_task_key"], row["trial"], row["retry"]): row for row in fresh})
    if packed:
        _write_parquet_staged(path, list(packed.values()), EVIDENCE_SCHEMA)
    return len(packed)


@dataclasses.dataclass(frozen=True)
class RolloutSummary:
    """What one shard's written rows measure: rollout length, failure rate and tokens per second of work."""

    rollouts: int
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None
    mean_turns: float | None
    mean_wall_seconds: float | None
    failure_rate: float | None
    completion_tokens_per_second: float | None


def rollout_summary(rows: Sequence[Mapping[str, Any]]) -> RolloutSummary:
    """Measure the shard's rows for its log line and for the calibration that plans replicas."""
    if not rows:
        return RolloutSummary(0, None, None, None, None, None, None)
    completions = [row["completion_tokens"] or 0 for row in rows]
    walls = [row["wall_seconds"] for row in rows if row["wall_seconds"] is not None]
    seconds = sum(walls)
    return RolloutSummary(
        rollouts=len(rows),
        mean_prompt_tokens=sum(row["prompt_tokens"] or 0 for row in rows) / len(rows),
        mean_completion_tokens=sum(completions) / len(rows),
        mean_turns=sum(row["turns"] or 0 for row in rows) / len(rows),
        mean_wall_seconds=(sum(walls) / len(walls)) if walls else None,
        failure_rate=sum(1 for row in rows if row["outcome"] in RETRYABLE_OUTCOMES) / len(rows),
        completion_tokens_per_second=(sum(completions) / seconds) if seconds else None,
    )


def shard_identity(
    shard: ShardRow, task_keys: Collection[str], protocol: EvaluationProtocol, config: EvaluationRunConfig
) -> str:
    """The digest that names a shard run: its task keys, protocol, model and rollout settings."""
    return canonical_sha256(
        {
            "shard": shard.model_dump(mode="json"),
            "task_keys": sorted(task_keys),
            "protocol": protocol.fingerprint,
            "conversion": SEED_CONVERSION_REVISION,
            "config": config.model_dump(mode="json"),
        }
    )


def build_cases(
    shard: ShardRow,
    seed_rows: Mapping[str, Mapping[str, Any]],
    *,
    config: EvaluationRunConfig,
    task_keys: Sequence[str],
) -> list[EvaluationCase]:
    """The shard's cases in manifest order, with corpus source rows ``<shard_id>:<position>``."""
    cases = []
    for position, task_key in enumerate(task_keys):
        task = seed_task_spec(seed_rows[task_key], shard=shard, source_row=f"{shard.shard_id}:{position}")
        cases.append(seed_case(task, shard=shard, config=config))
    return cases


def recover_unpacked_shard(
    pointer: ConditionalObject,
    *,
    archive_root: str,
    shard: ShardRow,
    seed_rows: Mapping[str, Mapping[str, Any]],
    rollout_parquet: str,
    training_exclusion: Callable[[Mapping[str, Any], Mapping[str, Any]], str | None] | None,
) -> str | None:
    """Carry committed keys forward when a restarted claimant uses a different run configuration."""
    previous = pointer.read()
    if previous is None:
        return None
    identity = previous.data.decode()
    if re.fullmatch(r"[a-f0-9]{64}", identity) is None:
        raise ValueError(f"Invalid archive identity for shard {shard.shard_id}")
    archive = StoragePath(archive_root) / identity
    if not archive.exists():
        return previous.version
    done = written_task_keys(rollout_parquet)
    rows = [
        row
        for row in collect_rollout_rows(
            str(archive), shard=shard, seed_rows=seed_rows, run_id=identity, training_exclusion=training_exclusion
        )
        if row["pool_task_key"] not in done and row["outcome"] not in RETRYABLE_OUTCOMES
    ]
    if rows:
        write_rollout_parquet(rollout_parquet, merge_rollout_rows(rollout_parquet, rows))
        pack_shard_evidence(str(archive), archive_root=archive_root, shard=shard, seed_rows=seed_rows)
        logger.info("Shard %s resumed %d committed keys", shard.shard_id, len(rows))
    return previous.version


async def run_shard(
    shard: ShardRow,
    *,
    corpus_root: str,
    archive_root: str,
    rollout_parquet: str,
    config: EvaluationRunConfig,
    model: Model,
    machines: ShellboxContext,
    harnesses: Mapping[str, HarnessFactory] = NO_HARNESSES,
    completion_model: Model | None = None,
    tokenizer: EvaluationTokenizer | None = None,
    judge_connection: JudgeConnection | None = None,
    report_pending_trials: Callable[[int], Awaitable[None]] | None = None,
    training_exclusion: Callable[[Mapping[str, Any], Mapping[str, Any]], str | None] | None = None,
    trial_scope: TrialScope | None = None,
    verify_claim: Callable[[], None] | None = None,
) -> None:
    """Run the shard's unwritten tasks and rewrite its parquet from the archive.

    A preemption loses only the tasks in flight: the corpus and archive are named by the shard's
    content, so the next run reuses both and ``run_evaluation`` keeps every finished attempt.
    """
    if shard.teacher_revision != config.model.revision:
        raise ValueError(
            f"Shard {shard.shard_id} assigns teacher {shard.teacher} at {shard.teacher_revision}, "
            f"but the run config serves {config.model.name} at {config.model.revision}"
        )
    seed_rows = await asyncio.to_thread(read_seed_rows, shard.pool, shard.task_keys)
    pointer = conditional_object(str(StoragePath(archive_root) / shard.shard_id / "unpacked-run.json"))
    if verify_claim is not None:
        await asyncio.to_thread(verify_claim)
    pointer_version = await asyncio.to_thread(
        recover_unpacked_shard,
        pointer,
        archive_root=archive_root,
        shard=shard,
        seed_rows=seed_rows,
        rollout_parquet=rollout_parquet,
        training_exclusion=training_exclusion,
    )
    done = await asyncio.to_thread(written_task_keys, rollout_parquet)
    pending = [task_key for task_key in shard.task_keys if task_key not in done]
    if not pending:
        logger.info("Shard %s is complete: %d tasks written", shard.shard_id, len(shard.task_keys))
        return
    protocol = shard_protocol(shard)
    cases = await asyncio.to_thread(build_cases, shard, seed_rows, config=config, task_keys=pending)
    identity = shard_identity(shard, pending, protocol, config)
    corpus = await asyncio.to_thread(
        shard_corpus, str(StoragePath(corpus_root) / identity), cases, protocol, shard=shard
    )
    archive = str(StoragePath(archive_root) / identity)
    if trial_scope is not None or pointer_version is not None:
        if verify_claim is not None:
            await asyncio.to_thread(verify_claim)
        await asyncio.to_thread(pointer.write, identity.encode(), expected_version=pointer_version)
    failure: EvaluationInfrastructureError | None = None
    try:
        await run_evaluation(
            (corpus,),
            archive,
            config,
            model,
            machines=machines,
            harnesses=harnesses,
            tokenizer=tokenizer,
            judge_connection=judge_connection,
            completion_model=completion_model,
            final_pass=True,
            max_infra_failure_fraction=1.0,
            report_pending_trials=report_pending_trials,
            trial_scope=trial_scope,
        )
    except EvaluationInfrastructureError as error:
        # A pass with failures still records what finished; the failed tasks stay pending for a later shard.
        failure = error

    def pack() -> None:
        if verify_claim is not None:
            verify_claim()
        rows = collect_rollout_rows(
            archive, shard=shard, seed_rows=seed_rows, run_id=identity, training_exclusion=training_exclusion
        )
        write_rollout_parquet(rollout_parquet, merge_rollout_rows(rollout_parquet, rows))
        attempts = 0
        if StoragePath(archive).exists():
            # The shard's packed object keeps every finished attempt, so the per-attempt archive is dropped
            # once its rows are written and a shard's object count no longer grows with its rollouts.
            attempts = pack_shard_evidence(archive, archive_root=archive_root, shard=shard, seed_rows=seed_rows)
            StoragePath(archive).rmtree()
        logger.info(
            "Shard %s wrote %d of %d tasks and %d packed attempts: %s",
            shard.shard_id,
            len(rows),
            len(pending),
            attempts,
            rollout_summary(rows),
        )

    await asyncio.to_thread(pack)
    if failure is not None:
        raise failure


def load_shard_tokenizer(shard: ShardRow, config: EvaluationRunConfig) -> EvaluationTokenizer | None:
    """Load the pinned tokenizer for shard preflight when it can render the prompt."""
    tokenizer = load_tokenizer(
        config.model.tokenizer,
        revision=config.model.tokenizer_revision,
        trust_remote_code=config.model.trust_remote_code,
    )
    if shard.harness in CHAT_GENERATION_HARNESSES and not (config.model.chat_template or tokenizer.chat_template):
        # The serving processor renders the chat prompt and enforces its context window.
        return None
    return cast(EvaluationTokenizer, tokenizer)


def execute_shard(
    shard: ShardRow,
    *,
    corpus_root: str,
    archive_root: str,
    rollout_parquet: str,
    config: EvaluationRunConfig,
    endpoint: str,
    api_key: str,
    judge_connection: JudgeConnection | None = None,
) -> None:
    """Run the shard once against a served model; unfinished attempts retry in a later shard."""
    config = execution_config(config)
    tokenizer = load_shard_tokenizer(shard, config)

    async def run() -> None:
        deployment = config.deployment.context(cleanup_timeout=config.limits.cleanup_timeout)
        async with model_client(endpoint, api_key, config.limits.model_turn_timeout) as client, deployment as machines:
            await run_shard(
                shard,
                corpus_root=corpus_root,
                archive_root=archive_root,
                rollout_parquet=rollout_parquet,
                config=config,
                model=ChatModel(client, config.model.name, max_tokens=None),
                machines=machines,
                harnesses=episode_harnesses(config, client),
                completion_model=CompletionModel(client, config.model.name),
                tokenizer=tokenizer,
                judge_connection=judge_connection,
            )

    asyncio.run(run())


def submit_shard(
    client: IrisClient,
    shard_id: str,
    manifest: str,
    *,
    corpus_root: str,
    archive_root: str,
    rollout_parquet: str,
    config_path: str,
    name: str,
    resources: ResourceSpec,
    timeout: int,
    secrets: Mapping[str, str],
) -> Job:
    """Submit one shard as an Iris CPU worker whose job may reach its provider and model endpoints.

    The job's egress is the cluster network, which Daytona sandbox creation and any served model
    need; the worker installs the Shellbox extras its deployment declares.
    """
    roots = (manifest, corpus_root, archive_root, rollout_parquet, config_path)
    if any(not StoragePath(root).is_remote for root in roots if not root.startswith("http")):
        raise ValueError("A submitted shard requires shared object-storage roots; run the driver locally otherwise")
    config = EvaluationRunConfig.model_validate_json(StoragePath(config_path).read_text())
    config = execution_config(config)
    return client.submit(
        entrypoint=Entrypoint.from_callable(
            run_shard_worker,
            shard_id,
            manifest,
            corpus_root=corpus_root,
            archive_root=archive_root,
            rollout_parquet=rollout_parquet,
            config_path=config_path,
        ),
        name=name,
        resources=resources,
        environment=EnvironmentSpec(setup_scripts=(worker_setup_script(config),), secrets=secrets),
        egress_policy=job_pb2.EGRESS_POLICY_CLUSTER,
        container_profile=worker_container_profile(config.deployment),
        timeout=Duration.from_seconds(timeout),
        max_retries_failure=0,
        tags=job_pb2.JobTags(category=JobCategory.EVALUATION),
    )


def run_shard_worker(
    shard_id: str,
    manifest: str,
    *,
    corpus_root: str,
    archive_root: str,
    rollout_parquet: str,
    config_path: str,
) -> None:
    """Execute one manifest row using the connection secrets an Iris job supplies."""
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    shards = {row.shard_id: row for row in read_shard_manifest(manifest)}
    if shard_id not in shards:
        raise KeyError(f"No shard {shard_id!r} in {manifest}")
    judge_endpoint = get_secret(JUDGE_ENDPOINT)
    judge_connection = (
        JudgeConnection(base_url=judge_endpoint, api_key=require_secret(JUDGE_API_KEY)) if judge_endpoint else None
    )
    config = EvaluationRunConfig.model_validate_json(StoragePath(config_path).read_text())
    execute_shard(
        shards[shard_id],
        corpus_root=corpus_root,
        archive_root=archive_root,
        rollout_parquet=rollout_parquet,
        config=config,
        endpoint=require_secret(SOLVER_ENDPOINT),
        api_key=require_secret(SOLVER_API_KEY),
        judge_connection=judge_connection,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, help="Shard id to run; it must be in the manifest.")
    parser.add_argument("--manifest", required=True, help="Shard manifest parquet.")
    parser.add_argument("--corpus-root", required=True, help="Root for the shard's immutable corpora.")
    parser.add_argument("--archive-root", required=True, help="Root for the shard's FineStore archives.")
    parser.add_argument("--rollout-parquet", required=True, help="The shard's rollout table, replaced after the run.")
    parser.add_argument("--config", required=True, help="EvaluationRunConfig JSON with the teacher's identity.")
    parser.add_argument("--dry-run", action="store_true", help="Print the shard's task, written and pending counts.")
    arguments = parser.parse_args()
    if arguments.dry_run:
        shard = {row.shard_id: row for row in read_shard_manifest(arguments.manifest)}[arguments.shard]
        done = written_task_keys(arguments.rollout_parquet)
        written = len([task_key for task_key in shard.task_keys if task_key in done])
        counts = {"shard": shard.shard_id, "tasks": len(shard.task_ids), "written": written}
        print(json.dumps({**counts, "pending": counts["tasks"] - counts["written"]}, indent=2))
        return
    run_shard_worker(
        arguments.shard,
        arguments.manifest,
        corpus_root=arguments.corpus_root,
        archive_root=arguments.archive_root,
        rollout_parquet=arguments.rollout_parquet,
        config_path=arguments.config,
    )


if __name__ == "__main__":
    main()
