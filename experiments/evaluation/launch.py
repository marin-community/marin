# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve evaluation launches and bind their executable StepSpecs."""

from __future__ import annotations

import getpass
import json
import logging
import os
import re
import socket
import subprocess
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from urllib.parse import urlsplit

from evalrecords.eval_policy import RUNTIME_COMMITS, policy_violations, runtime_violations
from evalrecords.records import (
    CW_RECORDS_PREFIX,
    DEFAULT_RECORDS_PREFIX,
    EvalRef,
    EvaluationSelection,
    ModelConfigRef,
    ModelRef,
    RLAttemptRef,
    RunStatus,
    TaskEvidence,
    TaskMachineBackend,
    list_records,
    scoring_settings,
)
from fray.current_client import current_client
from fray.types import JobTags, ResourceConfig
from iris.cli.connect import IRIS_CLUSTER_CONFIG_DIRS
from iris.client.client import IrisClient
from iris.cluster.config import load_config
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, region_constraint
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from marin.evaluation.dataset_evaluator import DatasetEvaluator
from marin.evaluation.eval_env import EVAL_ENV_KEYS, env_vars_from_keys
from marin.evaluation.harbor.dataset import validate_harbor_dataset_source
from marin.evaluation.harbor.driver_config import (
    ValidatedHarborConfig,
    harbor_runtime_descriptor,
    preflight_harbor_configs,
)
from marin.evaluation.harbor.runner import HarborExecutor, canonical_served_name, validate_harbor_resume_root
from marin.evaluation.hardware import AcceleratorChoice, Platform, default_platform, supports_request_seed
from marin.evaluation.model_config import ModelConfig, prompt_format
from marin.evaluation.runner import (
    EndpointRoute,
    EvalExecutor,
    Evaluation,
    EvaluationBatch,
    EvaluationIdentity,
    EvaluationOutcome,
    EvaluationStep,
    HostedJudge,
    LaunchProvenance,
    SubmittedEvaluation,
    SubmittedEvaluationBatch,
    run_evaluation_steps,
)
from marin.evaluation.serving_config import resolved_serve_config
from marin.evaluation.task_worker import DAYTONA_API_KEY, DAYTONA_EGRESS, JUDGE_API_KEY
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.inference.config import uses_native_vllm_group
from marin.inference.iris import RemoteInferenceSession
from marin.inference.types import InferenceBackendState
from marin.rollouts.evaluation import EVALUATION_EXECUTION_REVISION
from rigging.config_discovery import resolve_cluster_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import SecretSpec, resolve_secret_spec
from zephyr.context import ZephyrContext

from experiments.evaluation.curated import (
    DEFAULT_RUN_SEED,
    agent_ref_for,
    corpus_key,
    corpus_steps,
    pinned_model,
    record_ref_for,
    resolve_selection,
    runs_agent,
    selected_sources,
    settings_for,
)
from experiments.evaluation.evals import (
    DAYTONA_SECRET_ENV,
    EvaluationDefinition,
    HarborDefinition,
    harbor_model_agent_kwargs,
)
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.policy_finalization import (
    PolicyFinalization,
    policy_executor,
    policy_reference,
    requires_policy_judge,
)
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.pipeline import download_hosts

EVALUATION_CONTROLLER_CLUSTER = "marin"
DEFAULT_EVAL_CONCURRENCY = 1
_ORCHESTRATOR_CPU = 4.0
_ORCHESTRATOR_MEMORY = "8g"
_ORCHESTRATOR_DISK = "16g"
_SERVE_THROUGHPUT_FIELDS = frozenset({"max_num_batched_tokens", "max_num_seqs", "gpu_memory_utilization"})
_EVALCHEMY_THROUGHPUT_FIELDS = frozenset({"num_concurrent"})

logger = logging.getLogger(__name__)


def model_identity(model: ModelRef) -> dict:
    """The model fields that define a run: everything recorded except throughput-only serving settings."""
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


def _judge_identity(config: ModelConfigRef | None) -> dict | None:
    return None if config is None else config.model_dump(mode="json", exclude={"evaluation_request_timeout"})


def evaluation_identity(evaluation: EvalRef) -> dict:
    """The evaluation fields that define a run: everything recorded except throughput-only settings."""
    excluded = {"tasks": {"__all__": {"benchmark"}}}
    if evaluation.evalchemy is not None:
        excluded.update({"source_digest": True, "evalchemy": _EVALCHEMY_THROUGHPUT_FIELDS})
    identity = evaluation.model_dump(mode="json", exclude=excluded)
    if evaluation.curated is not None:
        identity["curated"]["settings"] = scoring_settings(evaluation.curated.settings.model_dump(mode="json"))
    return identity


def _same_evaluation(prior: EvalRef, current: EvalRef) -> bool:
    before, after = evaluation_identity(prior), evaluation_identity(current)
    if (
        current.evalchemy is not None
        and current.source_digest is not None
        and current.source_digest == prior.source_digest
    ):
        # Completed group tasks expand into benchmark leaves in the record. An unchanged launch
        # configuration establishes the original task selection; compare the remaining controls.
        before.pop("tasks")
        after.pop("tasks")
    return before == after


@dataclass(frozen=True)
class LaunchSpec:
    """One model, evaluation selection, execution target, and record destination."""

    model: ModelConfig
    evals: tuple[EvaluationDefinition, ...]
    platform: Platform
    accelerator: str | None
    limit: int | None
    records_prefix: str | None
    submission_cluster: str
    federated_cluster: str | None
    priority_band: int
    max_concurrent: int = DEFAULT_EVAL_CONCURRENCY
    instances: int = 1
    judge_model: ModelConfig | None = None
    judge_accelerator: str | None = None
    seed: int | None = None
    default_seed: int | None = DEFAULT_RUN_SEED
    """The seed of curated runs that set none where the server accepts seeds; None leaves it to each protocol."""
    task_evidence: TaskEvidence | None = None
    retry_unscored_harbor_trials: bool = False
    version: str | None = None
    description: str | None = None
    tags: JobTags | None = None
    """The launch's ``--tracking-*`` tags for the orchestrator job, whose description is ``description``."""
    resume_results_path: str | None = None
    cache_key: str | None = None
    """Reuse evaluation records for this key and the same resolved configuration."""
    run_suffixes: Mapping[str, str] = field(default_factory=dict)
    """Appended to the run IDs of the named evaluations, as ``<run ID>-<suffix>``; with ``cache_key`` only."""
    run_id: str | None = None
    policy_finalization: PolicyFinalization | None = None
    rl_attempt: RLAttemptRef | None = None
    task_machine_backend: TaskMachineBackend | None = None
    """Replaces the task-machine backend of every curated selection that runs on task machines."""


# EvalDash scans these record roots (`DEFAULT_SCAN_PREFIXES` adds read-only legacy roots).
POLICY_RECORDS_PREFIXES = (DEFAULT_RECORDS_PREFIX, CW_RECORDS_PREFIX)
POLICY_RECORD_ROOTS = tuple(StoragePath(prefix) for prefix in POLICY_RECORDS_PREFIXES)


def _git_sha() -> str:
    for key in ("MARIN_GIT_SHA", "GIT_COMMIT"):
        value = os.environ.get(key)
        if value:
            return value
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _launch_user() -> str:
    return os.environ.get("MARIN_EVAL_USER") or getpass.getuser()


def _run_id(model_name: str, eval_key: str, cache_key: str, group_id: str | None) -> str:
    prefix = group_id if group_id is not None else f"pipeline-{model_name}"
    return f"{prefix}-{eval_key}-{uuid.uuid5(uuid.NAMESPACE_URL, cache_key).hex}"


def _group_id(model_name: str, cache_key: str | None) -> str:
    if cache_key is not None:
        return f"pipeline-{model_name}-{uuid.uuid5(uuid.NAMESPACE_URL, cache_key).hex}"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{model_name}-{uuid.uuid4().hex}"


def _capability_origin(cluster: str) -> str:
    config = load_config(resolve_cluster_config(cluster, dirs=IRIS_CLUSTER_CONFIG_DIRS))
    if not config.dashboard_url:
        raise ValueError(f"cluster {cluster!r} has no public dashboard URL for inference endpoint routing")
    return config.dashboard_url


def _is_catalogued_results_path(path: str) -> bool:
    """Whether `path` is `<root>/<run_id>/results` under a prefix EvalDash scans for `record.json`."""
    results = StoragePath(path)
    return results.name == "results" and results.parent.parent in POLICY_RECORD_ROOTS


def records_prefix_for(accel: AcceleratorChoice, spec: LaunchSpec) -> str:
    """Resolve the configured TPU or CoreWeave records store.

    Policy launches may write remote records only to a prefix EvalDash catalogs; a local path stays
    available for dry runs and tests.
    """
    if spec.records_prefix:
        prefix = spec.records_prefix if "://" in spec.records_prefix else os.path.abspath(spec.records_prefix)
    elif accel.target_cluster:
        prefix = CW_RECORDS_PREFIX
    else:
        prefix = DEFAULT_RECORDS_PREFIX
    if spec.policy_finalization is not None and "://" in prefix and StoragePath(prefix) not in POLICY_RECORD_ROOTS:
        raise ValueError(
            f"policy records prefix {prefix!r} is not catalogued by EvalDash; use one of {POLICY_RECORDS_PREFIXES}"
        )
    return prefix


def _evaluation_definitions(spec: LaunchSpec) -> tuple[tuple[str, EvaluationDefinition], ...]:
    definitions = tuple((definition.name, definition) for definition in spec.evals)
    if not definitions:
        raise ValueError("at least one evaluation is required")
    names = [name for name, _ in definitions]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate eval names in one launch: {names}")
    return definitions


@dataclass(frozen=True)
class _ResolvedDefinition:
    record_ref: EvalRef
    runtime_descriptor: str | None
    cache_runtime_descriptor: str | None
    executor: EvalExecutor | None
    endpoint_route: EndpointRoute
    secret_env: dict[str, SecretSpec]
    egress_allow: tuple[str, ...]


def _resolve_definitions(
    definitions: tuple[tuple[str, EvaluationDefinition], ...],
    model: ModelConfig,
    limit: int | None,
    seed: int | None,
    default_seed: int | None,
    task_evidence: TaskEvidence | None,
    retry_unscored_harbor_trials: bool,
    judge_model: ModelConfig | None,
    task_machine_backend: TaskMachineBackend | None,
) -> tuple[tuple[str, _ResolvedDefinition], ...]:
    harbor_definitions = [definition for _, definition in definitions if isinstance(definition, HarborDefinition)]
    harbor_runtime = harbor_runtime_descriptor() if harbor_definitions else None
    model_agent_kwargs = harbor_model_agent_kwargs(model)
    requests = [(definition.config_path, model_agent_kwargs) for definition in harbor_definitions]
    validated_configs = iter(
        preflight_harbor_configs(
            requests,
            judge_model=canonical_served_name(judge_model.name) if judge_model is not None else None,
        )
    )

    resolved: list[tuple[str, _ResolvedDefinition]] = []
    for name, definition in definitions:
        if isinstance(definition, EvaluationSelection):
            protocol = resolve_selection(definition, prompt_format(model))
            settings = settings_for(
                definition, protocol, model, limit, seed, default_seed, task_machine_backend, task_evidence
            )
            secret_env: dict[str, SecretSpec] = {
                **definition.run.task_secrets,
                **({JUDGE_API_KEY: definition.run.judge_api_key} if definition.run.judge is not None else {}),
            }
            egress_allow = (
                (urlsplit(definition.run.judge_endpoint).hostname,) if definition.run.judge_endpoint is not None else ()
            )
            egress_allow += tuple(
                host
                for source in selected_sources(protocol)
                if source.config is not None
                for host in download_hosts(source.config.recipe)
            )
            if settings.task_machine is not None and settings.task_machine.backend is TaskMachineBackend.DAYTONA:
                secret_env[DAYTONA_API_KEY] = DAYTONA_SECRET_ENV[DAYTONA_API_KEY]
                egress_allow = (*egress_allow, *DAYTONA_EGRESS)
            resolved.append(
                (
                    name,
                    _ResolvedDefinition(
                        record_ref=record_ref_for(
                            definition, protocol, settings, agent_ref_for(protocol, model, settings)
                        ),
                        runtime_descriptor="taskspec:" + EVALUATION_EXECUTION_REVISION,
                        cache_runtime_descriptor="taskspec:" + EVALUATION_EXECUTION_REVISION,
                        executor=None,
                        endpoint_route=EndpointRoute.DIRECT,
                        secret_env=secret_env,
                        egress_allow=egress_allow,
                    ),
                )
            )
            continue

        config: ValidatedHarborConfig = next(validated_configs)
        validate_harbor_dataset_source(config)
        resolved.append(
            (
                name,
                _ResolvedDefinition(
                    record_ref=definition.record_ref_for(config, limit),
                    runtime_descriptor=harbor_runtime,
                    cache_runtime_descriptor=harbor_runtime,
                    executor=definition.executor_for(
                        config,
                        model,
                        limit,
                        retry_unscored_harbor_trials,
                        judge_model,
                    ),
                    endpoint_route=EndpointRoute.CAPABILITY,
                    secret_env=dict(definition.secret_env_for(config)),
                    egress_allow=definition.egress_allow_for(config),
                ),
            )
        )
    return tuple(resolved)


def _resolve_hosted_judge(spec: LaunchSpec, candidate_accelerator: AcceleratorChoice) -> HostedJudge | None:
    if spec.judge_model is None and spec.judge_accelerator is not None:
        raise ValueError("--judge-accelerator requires --judge-model or --judge-model-config")
    if spec.judge_model is None:
        return None

    judge_accelerator = MARIN_EVAL_HARDWARE.select(
        spec.judge_model,
        default_platform(spec.judge_model),
        spec.judge_accelerator,
    )
    if spec.federated_cluster is not None:
        if judge_accelerator.platform is not Platform.GPU:
            raise ValueError("a federated hosted judge requires a GPU accelerator")
        judge_accelerator = replace(judge_accelerator, target_cluster=spec.federated_cluster)
    candidate_location = candidate_accelerator.target_cluster or candidate_accelerator.region
    judge_location = judge_accelerator.target_cluster or judge_accelerator.region
    if candidate_location != judge_location:
        raise ValueError(
            "the evaluated model and hosted judge must run in the same cluster or region; "
            f"got {candidate_location!r} and {judge_location!r}"
        )
    return HostedJudge(
        model=spec.judge_model,
        accelerator=judge_accelerator,
        api_model=canonical_served_name(spec.judge_model.name),
    )


def build_evaluation_batch(
    spec: LaunchSpec,
    provenance: LaunchProvenance,
    user: str,
) -> EvaluationBatch:
    """Resolve experiment names into one configurable evaluation batch."""
    if spec.run_id is not None:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec.run_id) is None:
            raise ValueError("--run-id must contain only letters, digits, dots, underscores, and hyphens")
        if spec.cache_key is not None:
            raise ValueError("--run-id and pipeline cache_key cannot be combined")
    if spec.run_suffixes and spec.cache_key is None:
        raise ValueError("run suffixes extend pipeline run IDs, which need a cache_key")
    if spec.max_concurrent < 1:
        raise ValueError("max_concurrent must be at least 1")
    if spec.instances < 1:
        raise ValueError("instances must be at least 1")
    model = spec.model
    requested_definitions = _evaluation_definitions(spec)
    has_curated_definitions = any(isinstance(definition, EvaluationSelection) for _, definition in requested_definitions)
    if spec.task_evidence is not None and not has_curated_definitions:
        raise ValueError("--task-evidence applies only to curated evaluations")
    if spec.version in RUNTIME_COMMITS and has_curated_definitions:
        raise ValueError(
            f"{spec.version} requires its historical Evalchemy checkout; curated runs need a new cohort label"
        )
    if has_curated_definitions:
        model = pinned_model(model)
    source_model_config = ModelConfigRef.model_validate(asdict(model))
    accelerator = MARIN_EVAL_HARDWARE.select(model, spec.platform, spec.accelerator)
    if spec.instances > 1 and uses_native_vllm_group(accelerator.geometry):
        raise ValueError("a server spanning several Iris tasks requires one serving instance")
    if spec.federated_cluster is not None:
        if accelerator.platform is not Platform.GPU:
            raise ValueError("--federated_cluster requires a GPU accelerator")
        accelerator = replace(accelerator, target_cluster=spec.federated_cluster)
    judge = _resolve_hosted_judge(spec, accelerator)
    model_format = prompt_format(model)
    # An agent's token budgets and run identity come from the window the server runs, which the checkpoint can clamp.
    if model.serve.max_model_len is not None and any(
        isinstance(definition, HarborDefinition)
        or (isinstance(definition, EvaluationSelection) and runs_agent(resolve_selection(definition, model_format)))
        for _, definition in requested_definitions
    ):
        model = replace(model, serve=resolved_serve_config(model))
    seeded = supports_request_seed(accelerator.platform, model.serve.backend)
    if not seeded and has_curated_definitions and spec.seed is None:
        logger.info("TPU vLLM rejects seeded sampling; runs without an explicit seed are unseeded")
    definitions = _resolve_definitions(
        requested_definitions,
        model,
        spec.limit,
        spec.seed,
        spec.default_seed if seeded else None,
        spec.task_evidence,
        spec.retry_unscored_harbor_trials,
        judge.model if judge is not None else None,
        spec.task_machine_backend,
    )
    if spec.task_machine_backend is not None and not any(
        definition.record_ref.curated is not None and definition.record_ref.curated.settings.task_machine is not None
        for _, definition in definitions
    ):
        raise ValueError("--task-machine-backend requires a curated evaluation that runs on task machines")
    if spec.retry_unscored_harbor_trials and spec.resume_results_path is None:
        raise ValueError("--retry-unscored-harbor-trials requires --resume-results-path")
    if spec.resume_results_path is not None:
        if len(definitions) != 1 or not isinstance(definitions[0][1].executor, HarborExecutor):
            raise ValueError("--resume-results-path requires exactly one Harbor evaluation")
        if "://" not in spec.resume_results_path:
            raise ValueError("--resume-results-path must be an object-store path")
        if spec.policy_finalization is not None and not _is_catalogued_results_path(spec.resume_results_path):
            raise ValueError(
                f"policy --resume-results-path {spec.resume_results_path!r} is not a run's results directory "
                f"that EvalDash catalogs; use <root>/<run_id>/results under one of {POLICY_RECORDS_PREFIXES}"
            )
        validate_harbor_resume_root(spec.resume_results_path, definitions[0][1].executor.resume_identity)
    model_ref = ModelRef(
        name=model.name,
        location=model.location,
        backend=model.serve.backend.value,
        config=ModelConfigRef.model_validate(asdict(model)),
        source_config=source_model_config,
    )
    for name, definition in definitions:
        violations = (
            *policy_violations(spec.version, model_ref, definition.record_ref),
            *runtime_violations(spec.version, definition.record_ref, definition.runtime_descriptor),
        )
        if violations:
            raise ValueError(f"{spec.version} pre-submit check failed for {name}: {'; '.join(violations)}")
    if judge is not None and any(definition.record_ref.curated is not None for _, definition in definitions):
        raise ValueError("--judge-model serves Harbor verifiers only; configure judges in the evaluation run settings")
    records_prefix = records_prefix_for(accelerator, spec)
    group_id = spec.run_id or _group_id(model.name, spec.cache_key)
    created_at = datetime.now(UTC).isoformat()
    if spec.policy_finalization is not None:
        definitions = tuple(
            (
                (
                    name,
                    replace(
                        definition,
                        secret_env={key: value for key, value in definition.secret_env.items() if key != JUDGE_API_KEY},
                    ),
                )
                if requires_policy_judge(definition.record_ref)
                else (name, definition)
            )
            for name, definition in definitions
        )
    secret_env: dict[str, SecretSpec] = {}
    for _, definition in definitions:
        for name, spec_value in definition.secret_env.items():
            if name in secret_env and secret_env[name] != spec_value:
                raise ValueError(f"evaluations declare conflicting secret specifications for {name}")
            secret_env[name] = spec_value
    policy_judge = None
    if spec.policy_finalization is not None and any(
        requires_policy_judge(definition.record_ref) for _, definition in definitions
    ):
        policy_judge = _resolve_hosted_judge(
            replace(spec, judge_model=spec.policy_finalization.judge, judge_accelerator="H100x8"), accelerator
        )
    evaluations: list[Evaluation] = []
    for eval_key, definition in definitions:
        reference = definition.record_ref
        if spec.policy_finalization is not None:
            reference = policy_reference(reference, spec.policy_finalization)
        executor = definition.executor
        if reference.curated is not None:
            selection = next(item for name, item in requested_definitions if name == eval_key)
            assert isinstance(selection, EvaluationSelection)
            executor = partial(
                _execute_curated,
                model,
                reference,
                selection.run.judge_endpoint,
                tuple(selection.run.task_secrets),
                spec.policy_finalization,
                policy_judge.accelerator if policy_judge is not None else None,
                spec.priority_band,
            )
        assert executor is not None
        definition = replace(definition, record_ref=reference)
        cache_key = json.dumps(
            {
                "pipeline": spec.cache_key or group_id,
                "model": model_identity(model_ref),
                "evaluation": evaluation_identity(definition.record_ref),
                **(
                    {"runtime": definition.cache_runtime_descriptor}
                    if definition.cache_runtime_descriptor is not None
                    else {}
                ),
                "judge": (
                    _judge_identity(ModelConfigRef.model_validate(asdict(judge.model))) if judge is not None else None
                ),
                # An agent's attempts share its wall-clock budget with the model's load-dependent latency, so how
                # many run at once, the smaller of the evaluation's and the model's bounds, can change its results.
                **(
                    {"agent_concurrency": reference.curated.settings.concurrency}
                    if reference.curated is not None and reference.curated.agent is not None
                    else {}
                ),
                "policy": spec.version,
            },
            sort_keys=True,
        )
        run_id = _run_id(model.name, eval_key, cache_key, group_id if spec.cache_key is None else None)
        if (suffix := spec.run_suffixes.get(eval_key)) is not None:
            run_id = f"{run_id}-{suffix}"
        output_dir = spec.resume_results_path or prefix_join(records_prefix, f"{run_id}/results")
        evaluations.append(
            Evaluation(
                identity=EvaluationIdentity(
                    run_id=run_id,
                    created_at=created_at,
                    output_dir=output_dir,
                    eval_ref=definition.record_ref,
                    eval_runtime=definition.runtime_descriptor,
                ),
                executor=executor,
                endpoint_route=definition.endpoint_route,
                secret_env_keys=tuple(definition.secret_env),
            )
        )

    endpoint_cluster = accelerator.target_cluster or spec.submission_cluster
    return EvaluationBatch(
        group_id=group_id,
        user=user,
        version=spec.version,
        description=spec.description,
        tags=spec.tags,
        rl_attempt=spec.rl_attempt,
        records_prefix=records_prefix,
        model=model,
        accelerator=accelerator,
        priority_band=spec.priority_band,
        capability_origin=_capability_origin(endpoint_cluster),
        api_model=canonical_served_name(model.name),
        evaluations=tuple(evaluations),
        provenance=provenance,
        submission_cluster=spec.submission_cluster,
        max_concurrent=spec.max_concurrent,
        instances=spec.instances,
        judge=judge,
        prepared_judges=(policy_judge,) if policy_judge is not None else (),
        secret_env=secret_env,
        egress_allow=tuple(dict.fromkeys(rule for _, definition in definitions for rule in definition.egress_allow)),
        source_model_config=source_model_config,
    )


def build_evaluation_steps(batch: EvaluationBatch, execute: EvaluationStep) -> tuple[StepSpec, ...]:
    """Build per-evaluation steps with the supplied execution function."""
    return tuple(
        StepSpec(
            name=f"eval/{batch.model.name}/{evaluation.identity.eval_ref.name}",
            override_output_path=prefix_join(batch.records_prefix, evaluation.identity.run_id),
            fn=lambda output_path, evaluation=evaluation: execute(evaluation, output_path),
            hash_attrs={"run_id": evaluation.identity.run_id},
        )
        for evaluation in batch.evaluations
    )


def batch_model_ref(batch: EvaluationBatch) -> ModelRef:
    """The model reference a batch's records carry."""
    return ModelRef(
        name=batch.model.name,
        location=batch.model.location,
        backend=batch.model.serve.backend.value,
        config=ModelConfigRef.model_validate(asdict(batch.model)),
        source_config=batch.source_model_config,
    )


def prepare_evaluation_batch(spec: LaunchSpec) -> EvaluationBatch:
    """Resolve one launch before an Iris client is opened."""
    provenance = LaunchProvenance(
        git_sha=_git_sha(),
        launch_host=socket.gethostname(),
    )
    batch = build_evaluation_batch(spec, provenance, _launch_user())
    if spec.run_id is None:
        return batch
    if batch.records_prefix.startswith("s3://"):
        configure_coreweave_s3()
    model = model_identity(batch_model_ref(batch))
    judge = _judge_identity(None if batch.judge is None else ModelConfigRef.model_validate(asdict(batch.judge.model)))
    records = sorted(
        (
            record
            for record in list_records(batch.records_prefix)
            if record.group_id == batch.group_id
            and record.version == batch.version
            and model_identity(record.model) == model
            and _judge_identity(
                record.judge.model.source_config or record.judge.model.config if record.judge is not None else None
            )
            == judge
        ),
        key=lambda record: (record.status is RunStatus.SUCCEEDED, record.created_at),
        reverse=True,
    )
    evaluations = []
    for evaluation in batch.evaluations:
        prior = next(
            (
                record
                for record in records
                if record.run_id == evaluation.identity.run_id
                and _same_evaluation(record.evaluation, evaluation.identity.eval_ref)
                and record.provenance.eval_runtime == evaluation.identity.eval_runtime
            ),
            None,
        )
        if prior is not None:
            evaluation = replace(
                evaluation,
                identity=replace(evaluation.identity, run_id=prior.run_id, output_dir=prior.results_path),
            )
        evaluations.append(evaluation)
    return replace(batch, evaluations=tuple(evaluations))


def _execute_curated(
    model: ModelConfig,
    reference: EvalRef,
    judge_endpoint: str | None,
    task_secrets: tuple[str, ...],
    policy: PolicyFinalization | None,
    judge_accelerator: AcceleratorChoice | None,
    priority: int,
    session: RemoteInferenceSession,
    output_dir: str,
    env_vars: Mapping[str, str],
    *,
    backend_state: Callable[[], InferenceBackendState],
    judge: RemoteInferenceSession | None = None,
) -> EvaluationOutcome:
    """Construct the evaluator after its regional corpus dependencies have finished."""
    assert reference.curated is not None and reference.curated.selection is not None
    datasets = tuple(step.lower().output_path for step in corpus_steps(reference.curated.selection, CampaignRuntime()))
    source = DatasetEvaluator(
        datasets,
        model,
        reference.curated.settings,
        judge_endpoint,
        agent=reference.curated.agent,
        task_secrets=task_secrets,
    )
    executor = source if policy is None else policy_executor(source, reference, policy, judge_accelerator, priority)
    return executor(session, output_dir, env_vars, backend_state=backend_state, judge=judge)


def evaluation_group_step(batch: EvaluationBatch, runtime: CampaignRuntime) -> StepSpec:
    """Bind complete corpus dependencies before the evaluation receives resolved roots."""
    dependencies_by_name = {}
    for evaluation in batch.evaluations:
        reference = evaluation.identity.eval_ref.curated
        if reference is None:
            continue
        if reference.selection is None:
            raise ValueError("New evaluation launches require an explicit benchmark selection")
        for step in corpus_steps(reference.selection, runtime):
            dependencies_by_name[corpus_key(step)] = step.lower()
    dependencies = list(dependencies_by_name.values())
    return StepSpec(
        name=f"eval-group/{batch.model.name}",
        output_path_prefix=prefix_join(batch.records_prefix, f"groups/{batch.group_id}"),
        fn=partial(run_evaluation_steps, batch, partial(build_evaluation_steps, batch)),
        deps=dependencies,
        hash_attrs={"run_ids": tuple(evaluation.identity.run_id for evaluation in batch.evaluations)},
    )


def run_evaluation_group(batch: EvaluationBatch) -> None:
    """Materialize artifact dependencies, then execute against their pinned corpus roots."""
    configure_coreweave_s3()
    runtime = CampaignRuntime()
    step = evaluation_group_step(batch, runtime)
    with ExitStack() as stack:
        if step.deps:
            context = stack.enter_context(
                ZephyrContext(
                    client=current_client(),
                    max_workers=4,
                    resources=ResourceConfig(cpu=2, ram="8g"),
                    coordinator_resources=ResourceConfig(cpu=2, ram="8g"),
                    chunk_storage_prefix=prefix_join(batch.records_prefix, f"groups/{batch.group_id}/chunks"),
                    max_concurrent_pipelines=2,
                    name="evaluation-corpora",
                )
            )
            stack.enter_context(runtime.activate(context))
        StepRunner().run((step,), max_concurrent=1)


def _job_description(note: str | None) -> str | None:
    """The launch note as an Iris job description: its first ``MAX_JOB_DESCRIPTION_CHARS`` characters.

    The evaluation records keep the whole note; Iris refuses a longer description.
    """
    if note is None or len(note) <= MAX_JOB_DESCRIPTION_CHARS:
        return note
    logger.warning(
        "The launch description has %d characters; the orchestrator job's description keeps the first %d. "
        "The evaluation records keep all of it.",
        len(note),
        MAX_JOB_DESCRIPTION_CHARS,
    )
    return note[:MAX_JOB_DESCRIPTION_CHARS]


def launch_group(batch: EvaluationBatch, client: IrisClient) -> SubmittedEvaluationBatch:
    """Bind final evaluation steps and submit one CPU orchestrator."""
    constraints = None
    if batch.accelerator.target_cluster and batch.accelerator.target_cluster != batch.submission_cluster:
        constraints = [
            Constraint.create(
                key=CLUSTER_CONSTRAINT_KEY,
                op=ConstraintOp.EQ,
                value=batch.accelerator.target_cluster,
            )
        ]
    elif batch.accelerator.region:
        constraints = [region_constraint([batch.accelerator.region])]
    launch_env = env_vars_from_keys(EVAL_ENV_KEYS)
    launch_env.pop("MARIN_PREFIX", None)
    for name, spec in sorted(batch.secret_env.items()):
        launch_env[name] = resolve_secret_spec(spec).value
    job = client.submit(
        entrypoint=Entrypoint.from_callable(run_evaluation_group, batch),
        name=f"eval-{batch.group_id}-{uuid.uuid4().hex[:8]}",
        resources=ResourceSpec(cpu=_ORCHESTRATOR_CPU, memory=_ORCHESTRATOR_MEMORY, disk=_ORCHESTRATOR_DISK),
        environment=EnvironmentSpec(env_vars=launch_env),
        # Child grader workers can inherit this profile, but cannot elevate a default parent.
        container_profile=(
            job_pb2.CONTAINER_PROFILE_PRIVILEGED
            if any(evaluation.identity.eval_ref.curated is not None for evaluation in batch.evaluations)
            else job_pb2.CONTAINER_PROFILE_UNSPECIFIED
        ),
        constraints=constraints,
        egress_allow=batch.egress_allow,
        max_retries_failure=0,
        priority_band=batch.priority_band,
        tags=job_pb2.JobTags(
            category=(batch.tags.category if batch.tags else None) or JobCategory.EVALUATION,
            gh_issue=batch.tags.gh_issue if batch.tags else None,
        ),
        description=_job_description(batch.description),
    )
    logger.info("submitted eval batch %s (%d evals) as job %s", batch.group_id, len(batch.evaluations), job)
    return SubmittedEvaluationBatch(
        group_id=batch.group_id,
        job=job,
        records_prefix=batch.records_prefix,
        model_name=batch.model.name,
        evaluations=tuple(
            SubmittedEvaluation(run_id=evaluation.identity.run_id, eval_name=evaluation.identity.eval_ref.name)
            for evaluation in batch.evaluations
        ),
    )
