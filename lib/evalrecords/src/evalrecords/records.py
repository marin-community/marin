# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The canonical eval-run record and its object-store layout.

One eval launch writes one ``record.json`` under ``{prefix}/{run_id}/record.json``: the durable,
self-describing account of what model was evaluated on what hardware, whether it succeeded, and the
per-task metrics it produced. The record is the source of truth; evaldash builds its query index from
these object-store records. Runs use an ``evals`` prefix in the platform-local object store.

This module is import-light on purpose -- the filesystem layer plus Pydantic, with no
marin/levanter/iris imports -- so it can be vendored into the dashboard image that reads records back.
"""

import hashlib
import json
import logging
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.storage_path import prefix_join
from verifyit.spec import validate_judge_extra_body

logger = logging.getLogger(__name__)

DEFAULT_RECORDS_PREFIX = "gs://marin-eval-metadata/evals"
# CoreWeave runs write records to the CW-local object store: their workers hold CW S3
# credentials but no GCP ones. The dashboard's ingest scans both prefixes. Access from outside
# the cluster needs `rigging.filesystem.s3_compat.configure_coreweave_s3()` first.
CW_RECORDS_PREFIX = "s3://marin-us-east-02a/marin/evals"
LEGACY_GCP_RECORDS_PREFIX = "gs://marin-eval-metadata/runs"
LEGACY_CW_RECORDS_PREFIX = "s3://marin-us-east-02a/marin/eval-metadata/runs"
DEFAULT_SCAN_PREFIXES = (
    DEFAULT_RECORDS_PREFIX,
    CW_RECORDS_PREFIX,
    LEGACY_GCP_RECORDS_PREFIX,
    LEGACY_CW_RECORDS_PREFIX,
)
RECORD_FILE = "record.json"
_MAX_RECORD_READERS = 16
DEFAULT_EVALUATION_CONCURRENCY = 64
EVALCHEMY_INFRASTRUCTURE_ERROR = "EVALCHEMY_INFRASTRUCTURE_ERROR"


class RunStatus(StrEnum):
    """Terminal outcome of an eval run.

    ``FAILED`` means the evaluator failed, ``ARTIFACT_FAILED`` means it completed but its durable
    output could not be read or exported, and ``INFRA_FAILED`` means serving or orchestration failed.
    """

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ARTIFACT_FAILED = "artifact_failed"
    INFRA_FAILED = "infra_failed"


class MetricKind(StrEnum):
    """How a metric's uncertainty is computed."""

    BINARY = "binary"
    CONTINUOUS = "continuous"


class BenchmarkMetricRef(BaseModel):
    """One evaluator metric in its canonical and source vocabularies."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    source_name: str
    kind: MetricKind
    higher_is_better: bool


class BenchmarkSourceRef(TypedDict):
    """The dataset, split, and revision used by a benchmark."""

    dataset: str
    split: str
    revision: str | None


class BenchmarkReducerRef(TypedDict):
    """The reduction and metric names used to aggregate benchmark grades."""

    name: str
    accuracy: str
    stderr: str
    repeat_ddof: int
    groups: dict[str, str]
    group_suffix: str
    group_weights: dict[str, float]
    trial_metric: str | None
    selected_trial: int | None


class BenchmarkPromptLengthRef(TypedDict):
    """The size and digest of a benchmark's measured prompt corpus."""

    distinct_prompt_count: int
    longest_prompt_chars: int
    longest_prompt_tokens: int
    sha256: str


class BenchmarkMetadataRef(BaseModel):
    """The benchmark protocol and evaluator provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1]
    task: str
    primary_metric: str
    metric_kind: MetricKind
    metrics: tuple[BenchmarkMetricRef, ...]
    n_benchmark: int | None = Field(ge=0)
    n_attempted: int | None = Field(ge=0)
    source: BenchmarkSourceRef | None = None
    reducers: tuple[BenchmarkReducerRef, ...] = ()
    prompt_length: BenchmarkPromptLengthRef | None = None
    requires_judge: bool = False
    identity: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_protocol(self) -> "BenchmarkMetadataRef":
        metrics = {metric.name: metric for metric in self.metrics}
        if len(metrics) != len(self.metrics):
            raise ValueError("metric names must be unique")
        primary = metrics.get(self.primary_metric)
        if primary is None:
            raise ValueError("primary_metric must name one of metrics")
        if primary.kind is not self.metric_kind:
            raise ValueError("metric_kind must match the primary metric")
        if self.n_benchmark is not None and self.n_attempted is not None and self.n_attempted > self.n_benchmark:
            raise ValueError("n_attempted cannot exceed n_benchmark")
        return self


class ModelResourceConfig(BaseModel):
    """Normalized placement and inference-worker resources for an evaluated model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hbm_gb: int | None
    gpu: dict[str, int]
    cpu: float | None
    memory: str | None
    disk: str | None


class ModelLocatorRef(BaseModel):
    """The immutable URI and producer identity of a resolved model artifact."""

    model_config = ConfigDict(frozen=True, extra="allow")

    uri: str
    identity: str


class SpeculativeServingRef(BaseModel):
    """The draft model and speculative-decoding policy used by vLLM."""

    model_config = ConfigDict(frozen=True, extra="allow")

    method: str
    model: ModelLocatorRef
    num_speculative_tokens: int


class VllmNightlyRef(BaseModel):
    """Upstream vLLM nightly commit build a model was served with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    torch_backend: str
    cuda_toolchain_version: str


class ModelServeConfig(BaseModel):
    """Normalized model-server configuration preserved in an evaluation record."""

    model_config = ConfigDict(frozen=True, extra="allow")

    backend: str
    tensor_parallel_size: int | None
    data_parallel_size: int | None
    pipeline_parallel_size: int = 1
    pipeline_layer_partition: tuple[int, ...] = Field(default=(), exclude_if=lambda value: not value)
    instances: int = 1
    gpu_memory_utilization: float | None = None
    max_model_len: int | None
    max_num_batched_tokens: int | None
    max_num_seqs: int | None
    hf_overrides: str | None
    limit_mm_per_prompt: str | None
    tool_call_parser: str | None
    reasoning_parser: str | None
    # The launcher validates engine options. Retain newer options when reading records.
    levanter_config: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)
    vllm_batch_invariant: bool | None = None
    vllm_use_flashinfer_sampler: bool | None = None
    # Omitted when unset so that adding this setting leaves earlier records' config digests unchanged.
    vllm_use_nccl_symm_mem: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    runai_streamer_concurrency: int | None = None
    runai_streamer_s3_request_timeout_ms: int | None = None
    hf_hub_disable_xet: bool = False
    vllm_source: str | None = None
    vllm_version: str | None = None
    vllm_nightly: VllmNightlyRef | None = Field(default=None, exclude_if=lambda value: value is None)
    vllm_plugin_requirements: tuple[str, ...] = ()
    object_store_load_mode: str = "stream"
    vllm_extra_args: tuple[str, ...]
    speculative: SpeculativeServingRef | None = None
    chat_template: str | None
    auto_overrides: bool


class ModelGenerationConfig(BaseModel):
    """Normalized generation overrides preserved in an evaluation record."""

    model_config = ConfigDict(frozen=True, extra="allow")

    max_gen_toks: int | None
    extra_gen_kwargs: dict[str, str]
    chat_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    thinking_off_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)


class ModelAgentConfig(BaseModel):
    """Normalized agent request arguments preserved in an evaluation record."""

    model_config = ConfigDict(frozen=True, extra="allow")

    agent_kwargs: dict[str, str]


class ModelConfigRef(BaseModel):
    """The complete normalized model catalog schema used by one launch.

    These blocks mirror the launcher's ``ModelConfig`` dataclasses. Most blocks retain unknown
    keys, while resource hints use the launcher's strict schema.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    location: str
    identity: str | None = None
    revision: str | None
    tokenizer: str | None
    tokenizer_revision: str | None = None
    apply_chat_template: bool
    resource_hint: ModelResourceConfig
    serve: ModelServeConfig
    generation: ModelGenerationConfig
    agent: ModelAgentConfig
    evaluation_num_concurrent: int | None = None
    evaluation_request_timeout: float | None = Field(default=None, exclude_if=lambda value: value is None)


class ModelRef(BaseModel):
    """The evaluated model's identity and normalized launch-time model configuration.

    ``config`` is optional in the wire schema. The shared launcher populates it with the complete
    catalog-schema configuration for both registry and file-backed models.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    location: str
    backend: str
    config: ModelConfigRef | None = None
    source_config: ModelConfigRef | None = Field(default=None, exclude_if=lambda value: value is None)
    config_digest: str | None = None


def eval_task_directory(name: str, num_fewshot: int | None, task_alias: str | None) -> str:
    """Return the durable results-directory identity for an eval task."""
    shots = "default" if num_fewshot is None else str(num_fewshot)
    return task_alias or f"{name}_{shots}shot"


class EvalTaskRef(BaseModel):
    """One evaluator task and the routing options that affect its result."""

    model_config = ConfigDict(frozen=True)

    name: str
    num_fewshot: int | None
    task_alias: str | None = None
    generation: bool = False
    unsafe_code: bool = False
    completion_only: bool = False
    benchmark: BenchmarkMetadataRef | None = None
    """The evaluator-owned benchmark protocol, when the harness emitted one."""


class EvalchemyJudgeRef(BaseModel):
    """Non-secret identity of the external judge used by Evalchemy."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    model: str


class EvalchemyRef(BaseModel):
    """The normalized Evalchemy launch configuration recorded for a run.

    The client clamps ``max_length`` against the served context window. The record's serving section
    captures that window, so the runtime value is reproducible from both fields.
    """

    model_config = ConfigDict(frozen=True)

    apply_chat_template: bool
    chat_tokenizer_backend: str = "none"
    debug: bool = False
    prompt_budget_preflight: bool = Field(default=False, exclude_if=lambda value: not value)
    max_gen_toks: int | None
    max_eval_instances: int | None
    num_concurrent: int
    batch_size: str | None
    seed: int | None
    extra_gen_kwargs: dict[str, str] = Field(default_factory=dict)
    extra_model_args: dict[str, str | int | float | bool] = Field(default_factory=dict)
    chat_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    max_length: int | None = None
    judge: EvalchemyJudgeRef | None = Field(default=None, exclude_if=lambda value: value is None)


class HarborRef(BaseModel):
    """The Harbor dataset, policy identity, agent, and sandbox environment used by a run."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    version: str
    agent: str
    env: str
    task_limit: int | None = Field(
        default=None,
        description="Marin runtime task cap; source-policy n_tasks remains part of config_digest",
        exclude_if=lambda value: value is None,
    )
    config_digest: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )
    max_input_tokens: int | None = Field(
        default=None,
        description="Agent context budget resolved from the served model, the policy, and Harbor's defaults",
        exclude_if=lambda value: value is None,
    )
    max_output_tokens: int | None = Field(
        default=None,
        description="Agent generation budget resolved from the served model, the policy, and Harbor's defaults",
        exclude_if=lambda value: value is None,
    )


class JudgeLimits(BaseModel):
    """Effective judge request settings selected by an evaluation policy."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    temperature: float | None = Field(ge=0, le=2)
    """Null uses the provider's sampling defaults."""
    max_completion_tokens: int = Field(gt=0)
    incomplete_retry_tokens: int = Field(ge=0)
    strip_reasoning_blocks: bool
    request_timeout: float = Field(gt=0)
    transport_attempts: int = Field(ge=1)
    transport_budget: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_retry_budget(self) -> "JudgeLimits":
        if self.incomplete_retry_tokens and self.incomplete_retry_tokens <= self.max_completion_tokens:
            raise ValueError("The incomplete retry budget must exceed the initial completion budget")
        return self


class JudgeIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    deployment: str = Field(min_length=1)
    models: dict[str, str]
    default_model: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Allowlisted judge request-body overrides (OpenRouter ``provider`` routing and ``reasoning_effort``)."""
    limits: JudgeLimits | None = Field(default=None, exclude_if=lambda value: value is None)
    """Policy-owned request settings applied to every judged task."""

    @field_validator("extra_body")
    @classmethod
    def _validate_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        return validate_judge_extra_body(value)


class TaskMachineSettings(BaseModel):
    """Where agent task machines run, and their resources when a task declares none.

    Unset resources take the backend's defaults. ``startup_timeout`` bounds machine creation,
    including an online image build. ``image_build`` applies to Daytona machines only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    backend: str = "daytona"
    cpus: int | None = Field(default=None, gt=0)
    memory_mb: int | None = Field(default=None, gt=0)
    storage_mb: int | None = Field(default=None, gt=0)
    startup_timeout: float = Field(default=600, gt=0)
    image_build: str | None = Field(default=None, exclude_if=lambda value: value is None)


class EvaluationOverrides(BaseModel):
    """Run policy supplied by a suite or campaign."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    limit: int | None = Field(default=None, gt=0)
    source_rows: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """A fixed item subset: the corpus source rows the run selects, in place of every row."""
    max_tokens: int | None = Field(default=None, gt=0)
    agent_timeout: float | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    max_attempts: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    concurrency: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    """The most attempts that run at once; a model's ``evaluation_num_concurrent`` also bounds them.

    Agent benchmarks set it because their attempts each hold a task machine and share the agent's
    wall-clock budget with the model's latency, which grows with load."""
    seed: int | None = None
    judge: JudgeIdentity | None = None
    judge_endpoint: str | None = None
    judge_api_key: tuple[str, ...] = ()
    task_machine: TaskMachineSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    """Task machines for agent episodes; agent benchmarks default to :class:`TaskMachineSettings`."""
    task_secrets: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Ordered secret references for each host variable that task machines read through ``${NAME}``."""


class PromptFormat(StrEnum):
    COMPLETION = "completion"
    CHAT = "chat"


class ResolvedEvaluationSelection(BaseModel):
    """The explicit protocol choice bound to published corpora."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    protocol: str
    num_fewshot: int | None = Field(default=None, ge=0)
    trials: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    """The selected trial count; None runs the benchmark's default, which the corpus protocol records."""
    prompt_format: PromptFormat | None = None
    partitions: tuple[str, ...] = ()


class EvaluationSelection(BaseModel):
    """Select a benchmark protocol without exposing its compiled artifact names."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    label: str | None = None
    protocol: str | None = None
    num_fewshot: int | None = Field(default=None, ge=0)
    trials: int | None = Field(default=None, gt=0)
    prompt_format: PromptFormat | None = None
    partitions: tuple[str, ...] = ()
    run: EvaluationOverrides = Field(default_factory=EvaluationOverrides)

    @property
    def name(self) -> str:
        if self.label is not None:
            return self.label
        parts = [self.benchmark]
        if self.protocol is not None:
            parts.append(self.protocol)
        if self.num_fewshot is not None:
            parts.append(f"{self.num_fewshot}shot")
        if self.trials is not None:
            parts.append(f"{self.trials}trial")
        if self.prompt_format is not None:
            parts.append(self.prompt_format)
        return "-".join(parts)


class TaskEvidence(StrEnum):
    """What each curated attempt's saved evidence keeps of its task."""

    REFERENCE = "reference"
    """The item's task id and source row; the run record's corpus manifest pins the task."""
    EMBEDDED = "embedded"
    """A full copy of the TaskSpec, including hidden test resources."""


# Omitted when embedded, which matches records and runs written before this setting existed.
TaskEvidenceSetting = Annotated[TaskEvidence, Field(exclude_if=lambda value: value is TaskEvidence.EMBEDDED)]


class CuratedSettings(BaseModel):
    """Recorded selection and execution settings shared by launch and dashboard readers."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_tokens: int | None = Field(default=None, gt=0)
    agent_timeout: float | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    max_attempts: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    source_limit: int | None = Field(default=None, gt=0)
    source_rows: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    seed: int | None = None
    judge: JudgeIdentity | None = None
    concurrency: int = Field(default=DEFAULT_EVALUATION_CONCURRENCY, gt=0)
    task_machine: TaskMachineSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    """Required by agent episodes; part of the scoring identity."""
    task_evidence: TaskEvidenceSetting = TaskEvidence.EMBEDDED


# Request scheduling and how much of each task an attempt saves; neither changes a score.
NON_SCORING_SETTINGS = frozenset({"concurrency", "task_evidence"})
# The launcher's request deadline bounds retryable infrastructure failures, not scored token or turn budgets.
NON_SCORING_DEADLINES = frozenset({"model_turn_timeout", "total_turn_timeout", "attempt_timeout"})


def scoring_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Keep settings that affect scores and define a run's identity."""
    scoring = {key: value for key, value in settings.items() if key not in NON_SCORING_SETTINGS}
    if "limits" in scoring:
        scoring["limits"] = {key: value for key, value in scoring["limits"].items() if key not in NON_SCORING_DEADLINES}
    return scoring


class CuratedAgentRef(BaseModel):
    """The harness that ran a curated agent-episode benchmark and its per-attempt token budgets.

    ``revision`` is the worker's declared revision of that harness's behavior
    (``marin.evaluation.task_worker.EPISODE_HARNESS_REVISIONS``), so records separate runs whose
    prompts, parsing or tools differ. ``max_input_tokens`` is the agent's context limit and
    ``max_output_tokens`` the limit of each model reply.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    harness: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


class CuratedRef(BaseModel):
    """Pinned corpus selection and typed TaskSpec driver settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    datasets: tuple[str, ...]
    settings: CuratedSettings
    selection: ResolvedEvaluationSelection | None = Field(default=None, exclude_if=lambda value: value is None)
    agent: CuratedAgentRef | None = Field(default=None, exclude_if=lambda value: value is None)
    archive_context_window: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def read_initial_native_records(cls, value: Any) -> Any:
        # Initial native smoke records encoded the settings as JSON inside record.json.
        if isinstance(value, dict) and "settings_json" in value:
            value = dict(value)
            value["settings"] = json.loads(value.pop("settings_json"))
        return value


class EvalRef(BaseModel):
    """The eval that was run: its name, mechanism, and mechanism-specific detail.

    ``tasks`` and ``evalchemy`` carry the evaluator task list and normalized launch configuration;
    ``harbor`` carries the dataset descriptor for the ``harbor`` mechanism.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    mechanism: str
    source_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )
    family: str | None = Field(
        default=None,
        description="Benchmark this eval is a setting of, for the leaderboard column it shares",
        exclude_if=lambda value: value is None,
    )
    tasks: tuple[EvalTaskRef, ...] = ()
    evalchemy: EvalchemyRef | None = None
    curated: CuratedRef | None = Field(default=None, exclude_if=lambda value: value is None)
    harbor: HarborRef | None = None
    postprocessing: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """Named final-score protocols and their frozen JSON configurations."""


class HardwareRef(BaseModel):
    """Serving allocation: ``task_count`` slices per instance, placed in a GCP region or CW cluster."""

    model_config = ConfigDict(frozen=True)

    platform: str
    accelerator: str
    region_or_cluster: str | None
    task_count: int = 1
    instances: int = 1


class HostedJudgeRef(BaseModel):
    """The model and hardware used for verifier-only hosted inference."""

    model_config = ConfigDict(frozen=True)

    model: ModelRef
    hardware: HardwareRef


class Provenance(BaseModel):
    """Launch-time Marin revision, host, and an optional external evaluator runtime."""

    model_config = ConfigDict(frozen=True)

    git_sha: str
    git_dirty: bool = Field(default=False, exclude_if=lambda value: not value)
    eval_runtime: str | None = Field(
        default=None,
        validation_alias=AliasChoices("eval_runtime", "eval_image", "evalchemy_image"),
        exclude_if=lambda value: value is None,
    )
    launch_host: str


class ServingParams(BaseModel):
    """The model-serving and generation settings a run evaluated under, when the launcher captured them.

    The typed fields are the settings that change results or throughput (parallelism, context length,
    generation budget); ``extra`` carries the long tail -- backend-specific engine flags and extra
    generation kwargs -- as strings so the record stays backend-agnostic. The whole field is optional:
    older runs whose launcher did not record it omit it. ``effective`` distinguishes resolved
    endpoint settings from requested settings recorded when startup failed.
    """

    model_config = ConfigDict(frozen=True)

    tensor_parallel_size: int | None = None
    data_parallel_size: int | None = None
    expert_parallel_size: int | None = Field(default=None, exclude_if=lambda value: value is None)
    pipeline_parallel_size: int = 1
    task_count: int = 1
    effective: bool = False
    max_model_len: int | None = None
    max_gen_tokens: int | None = None
    extra: dict[str, str] = Field(default_factory=dict)


class SpeculativeDecodingMetrics(BaseModel):
    """Per-evaluation deltas of vLLM speculative counters and their ratios."""

    model_config = ConfigDict(frozen=True)

    drafts: int
    draft_tokens: int
    accepted_tokens: int
    mean_acceptance_length: float | None
    draft_acceptance_rate: float | None


class InferenceMetrics(BaseModel):
    """Inference work observed during one evaluation from counter deltas."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    generation_tokens: int
    wall_time_seconds: float
    generation_tokens_per_second: float
    speculative_decoding: SpeculativeDecodingMetrics | None = None


class RunTiming(BaseModel):
    """The eval's wall-clock window, when the orchestrator captured it.

    ``started_at`` is when the eval began executing (after the served model was healthy);
    ``finished_at`` is when the run reached its terminal state. Both are ISO 8601 strings. The whole
    field is optional on a record: runs whose orchestrator did not record timing, and every record
    written before timing existed, simply omit it, and the dashboard shows no duration for them.
    """

    model_config = ConfigDict(frozen=True)

    started_at: str
    finished_at: str | None = None


class TaskCoverage(BaseModel):
    """How much of one task's intended item set a run actually graded, and how those grades came out.

    ``n_attempted`` is the number of items the run set out to grade after any declared cap, and
    ``n_scored`` how many have a usable score. ``errors`` counts errors by type, including errors
    on scored outcomes when the harness permits them. Completion uses the item counts.
    A repeated aggregate counts distinct benchmark problems as items and records scored trials
    separately in ``repeat_aggregates``. Extraction filters for one trial are not new items.

    ``n_attempted`` is ``None`` when the run graded items but could not establish how many it set out
    to grade. That is unknown coverage, and readers widen for it; it is never read as complete. A
    mechanism with no notion of an attempted count at all records nothing here.

    ``n_correct`` is the count of graded items the harness scored as passing, recorded directly so a
    reader gets the Bernoulli numerator without inverting a rounded rate out of ``metrics``. It is
    ``None`` for a task whose grade is not pass/fail.

    ``n_unanswered`` counts graded items whose output held no extractable answer. Those score zero
    like a wrong answer does, so the count is the evidence that separates a model that answers badly
    from a run whose extraction produced nothing at all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_benchmark: int | None = None
    """Items in the full benchmark before any run cap."""

    n_attempted: int | None = None
    n_scored: int
    n_correct: int | None = None
    n_unanswered: int = 0
    n_undecided: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    errors: dict[str, int] = Field(default_factory=dict)


class RepeatCoverageBasis(StrEnum):
    """Whether projected coverage counts items, bounds them, or retains source units."""

    ITEMS = "items"
    ITEM_LOWER_BOUND = "item_lower_bound"
    SOURCE = "source"


class RepeatAggregate(BaseModel):
    """A repeated score's item and trial counts, publication uncertainty, and source coverage."""

    model_config = ConfigDict(frozen=True)

    n_items: int
    n_repeats: int
    n_trials: int
    n_scored_trials: int | None = None
    coverage_basis: RepeatCoverageBasis
    stderr: float
    stderr_basis: str
    source_coverage: TaskCoverage | None = None


class CheckpointSamplingDefaults(BaseModel):
    """Sampling defaults recorded in the evaluated checkpoint's generation configuration."""

    model_config = ConfigDict(frozen=True)

    temperature: float | None = None
    top_p: float | None = None


class RLAttemptRef(BaseModel):
    """The RL attempt that produced the evaluated model."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    attempt_id: str
    step: int | None = Field(default=None, exclude_if=lambda v: v is None)
    sampling_defaults: CheckpointSamplingDefaults | None = Field(default=None, exclude_if=lambda v: v is None)


class EvalRunRecord(BaseModel):
    """The full account of one eval run, serialized to ``record.json``.

    ``metrics`` is ``{task: {metric: value}}`` as produced by the evaluator's typed result reader; it
    is empty when the run did not reach the metric-reading stage. The ``evaluation`` field serializes as
    ``eval`` (a reserved-looking but unambiguous JSON key); use ``model_dump(mode="json",
    by_alias=True)`` or ``model_dump_json(by_alias=True)`` to produce it.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    run_id: str
    group_id: str
    """The serve group this run belongs to: one orchestrator serves a model once and evaluates N
    evals against it, writing N records that share a ``group_id``. Standalone runs use their own
    ``run_id`` as the group."""
    created_at: str
    user: str
    version: str | None = None
    """A submitter-controlled cohort label for the launch (``--version``).

    Every record in a group shares it. The dashboard may use the label to group runs, but it is
    provenance metadata rather than evidence of evaluation-policy conformance. A trusted verifier
    must assign conformance independently. ``None`` denotes an unlabelled launch.
    """
    description: str | None = None
    """A free-text note on why the launch was run (``--description``), e.g. ``Trying out a new sweep
    after fixing RL``. Shared by every record in a group and surfaced on the launch in the dashboard."""
    model: ModelRef
    rl_attempt: RLAttemptRef | None = Field(default=None, exclude_if=lambda value: value is None)
    judge: HostedJudgeRef | None = None
    evaluation: EvalRef = Field(alias="eval")
    hardware: HardwareRef
    status: RunStatus
    step_status: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """StepSpec state observed by a dashboard reader. Absent on records from older launchers."""
    error: str | None
    results_path: str
    metrics: dict[str, dict[str, float]]
    canonical_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    """Per-task evaluator metrics projected into the benchmark metadata's canonical vocabulary."""
    coverage: dict[str, TaskCoverage] = Field(default_factory=dict)
    """Per-task item coverage, keyed like ``metrics``, for mechanisms that report an attempted-item
    count. Empty when the mechanism reports none and on every record written before coverage existed;
    a reader treats an empty entry as unknown coverage, never as complete coverage."""
    repeat_aggregates: dict[str, RepeatAggregate] = Field(default_factory=dict)
    """Serving projections for repeated scores. Raw evaluator metrics and coverage remain available."""
    jobs: dict[str, str]
    """Pipeline role (``orchestrator``/``inference``/``eval``) to Iris job path, for every job the run
    submitted before finishing; a failure before a role's submission simply omits that role."""
    log_tails: dict[str, tuple[str, ...]]
    """For failed runs, the last log lines of the child job(s) behind the failure, keyed like
    ``jobs`` -- enough to diagnose most failures without cluster access. Empty on success."""
    provenance: Provenance
    timing: RunTiming | None = None
    """The eval's wall-clock window when captured; ``None`` on records without recorded timing."""
    serving: ServingParams | None = None
    """The model-serving and generation settings the run evaluated under; ``None`` when not captured."""
    inference_metrics: InferenceMetrics | None = None
    """Inference work and rates from vLLM counter deltas over this evaluation's window."""


def record_path(prefix: str, run_id: str) -> str:
    """The ``record.json`` object path for ``run_id`` under ``prefix``."""
    return prefix_join(prefix_join(prefix, run_id), RECORD_FILE)


def write_record(record: EvalRunRecord, prefix: str) -> str:
    """Write ``record.json`` under ``{prefix}/{run_id}/`` and return its full path."""
    path = record_path(prefix, record.run_id)
    with open_url(path, "w") as handle:
        handle.write(record.model_dump_json(indent=2, by_alias=True))
    return path


def read_record(path: str) -> EvalRunRecord:
    """Read one ``record.json`` back into an :class:`EvalRunRecord`."""
    with open_url(path, "r") as handle:
        return EvalRunRecord.model_validate_json(handle.read())


@dataclass(frozen=True)
class RecordParseFailure:
    """One ``record.json`` that failed to parse during a listing: its path and the error message.

    Surfaced so the dashboard's Debug view can show records dropped from the snapshot, rather than the
    failure being only logged. A schema drift (a new required field on an old record) shows up here.
    """

    path: str
    error: str


@dataclass(frozen=True)
class _RecordRead:
    record: EvalRunRecord | None = None
    sha256: str | None = None
    failure: RecordParseFailure | None = None


@dataclass(frozen=True)
class RecordScan:
    """One prefix scan, including its path-keyed cache for the next pass."""

    records: tuple[EvalRunRecord, ...]
    failures: tuple[RecordParseFailure, ...]
    records_by_path: dict[str, EvalRunRecord]
    sha256_by_path: dict[str, str] = field(default_factory=dict)


def _directory_children(fs, path: str) -> list[str]:
    """Immediate child directories of ``path``; an absent object-store prefix is empty."""
    fs.invalidate_cache(path)
    try:
        children = fs.ls(path, detail=True)
    except FileNotFoundError:
        return []
    return sorted(child["name"] for child in children if child.get("type") == "directory")


_SERVE_THROUGHPUT_FIELDS = frozenset({"max_num_batched_tokens", "max_num_seqs", "gpu_memory_utilization"})
_EVALCHEMY_THROUGHPUT_FIELDS = frozenset({"num_concurrent"})


def model_identity(model: ModelRef) -> dict[str, Any]:
    """Return the model fields that define a run, excluding throughput-only serving knobs."""
    return model.model_copy(update={"source_config": model.source_config or model.config}).model_dump(
        mode="json",
        exclude={
            "config_digest": True,
            "config": {
                "serve": _SERVE_THROUGHPUT_FIELDS,
                "evaluation_num_concurrent": True,
                "evaluation_request_timeout": True,
            },
            "source_config": {
                "serve": _SERVE_THROUGHPUT_FIELDS,
                "evaluation_num_concurrent": True,
                "evaluation_request_timeout": True,
            },
        },
    )


def evaluation_identity(evaluation: EvalRef) -> dict[str, Any]:
    """Return the evaluation fields that define a run, excluding throughput-only and archive-derived fields."""
    excluded: dict[str, Any] = {"tasks": {"__all__": {"benchmark"}}}
    if evaluation.evalchemy is not None:
        excluded.update({"source_digest": True, "evalchemy": _EVALCHEMY_THROUGHPUT_FIELDS})
    identity = evaluation.model_dump(mode="json", exclude=excluded)
    if evaluation.curated is not None:
        identity["tasks"] = []
        identity["curated"].pop("archive_context_window", None)
        identity["curated"]["settings"] = scoring_settings(evaluation.curated.settings.model_dump(mode="json"))
    return identity


def list_run_dirs(prefix: str) -> list[str]:
    """Return the immediate run directory names under ``prefix`` without recursing into results."""
    fs, root = url_to_fs(prefix)
    return [directory.rstrip("/").rsplit("/", 1)[-1] for directory in _directory_children(fs, root)]


def list_record_paths(prefix: str) -> list[str]:
    """List the current ``{prefix}/*/record.json`` candidates without reading their bodies."""
    fs, root = url_to_fs(prefix)
    return [prefix_join(fs.unstrip_protocol(directory), RECORD_FILE) for directory in _directory_children(fs, root)]


def _read_candidates(
    urls: list[str],
    cached: Mapping[str, EvalRunRecord],
    cached_sha256: Mapping[str, str] | None = None,
) -> list[_RecordRead]:
    def parse(url: str) -> _RecordRead:
        if url in cached and (cached_sha256 is None or url in cached_sha256):
            return _RecordRead(record=cached[url], sha256=cached_sha256[url] if cached_sha256 is not None else None)
        try:
            with open_url(url, "rb") as handle:
                raw = handle.read()
            return _RecordRead(
                record=EvalRunRecord.model_validate_json(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        except FileNotFoundError:
            return _RecordRead()
        except Exception as exc:
            logger.warning("skipping unparseable eval record at %s", url, exc_info=True)
            return _RecordRead(failure=RecordParseFailure(path=url, error=f"{type(exc).__name__}: {exc}"))

    with ThreadPoolExecutor(max_workers=min(_MAX_RECORD_READERS, max(1, len(urls)))) as executor:
        return list(executor.map(parse, urls))


def scan_records(
    prefix: str,
    cached: Mapping[str, EvalRunRecord] | None = None,
    cached_sha256: Mapping[str, str] | None = None,
) -> RecordScan:
    """Return current records under ``prefix`` and a cache for the next scan.

    Records use the flat ``{prefix}/{run_id}/record.json`` layout.

    Valid paths in ``cached`` are reused. New records and prior parse failures are read, and deleted
    paths are absent from the returned cache.
    """
    cached = cached or {}
    records: list[EvalRunRecord] = []
    failures: list[RecordParseFailure] = []
    records_by_path: dict[str, EvalRunRecord] = {}
    sha256_by_path: dict[str, str] = {}

    # Object-store globs recurse into result payloads. List only immediate run directories.
    flat_urls = list_record_paths(prefix)
    for url, result in zip(flat_urls, _read_candidates(flat_urls, cached, cached_sha256), strict=True):
        if result.record is not None:
            records.append(result.record)
            records_by_path[url] = result.record
            if result.sha256 is not None:
                sha256_by_path[url] = result.sha256
        if result.failure is not None:
            failures.append(result.failure)
    return RecordScan(
        records=tuple(records),
        failures=tuple(failures),
        records_by_path=records_by_path,
        sha256_by_path=sha256_by_path,
    )


def read_records(prefix: str) -> tuple[list[EvalRunRecord], list[RecordParseFailure]]:
    """Read every eval record under ``prefix`` and return records plus parse failures."""
    scan = scan_records(prefix)
    return list(scan.records), list(scan.failures)


def list_records(prefix: str) -> list[EvalRunRecord]:
    """Read every ``{prefix}/*/record.json``, skipping (with a warning) any that fail to parse."""
    return read_records(prefix)[0]
