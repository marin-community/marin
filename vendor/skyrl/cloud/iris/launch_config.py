"""Structured Hydra configuration for one SkyRL Iris launch."""

from __future__ import annotations

import json
import os
import posixpath
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

from finestore.rl.rl_progress import GRADER_REPORTS_DIR
from omegaconf import MISSING, DictConfig, OmegaConf, open_dict
from pyarrow import parquet

from skyrl_train.evaluation_profiles import (
    record_evaluation_profiles,
    resolve_evaluation_profiles,
    validate_evaluation_data,
    validate_evaluation_schedule,
)

from skyrl_train.config.validation import (
    validate_training_settings,
    validate_megatron_config,
    validate_batch_invariant_config,
)
from skyrl_train.config.utils import normalize_logging_backends
from skyrl_train.config.mismatch_probe import validate_mismatch_probe_config
from skyrl_train.config.callbacks import validate_hf_export_config
from skyrl_train.config.objective_spec import validate_objective
from skyrl_train.config.rollout_validation import (
    FAMILY_COLUMN,
    GROUPS_PER_FAMILY_KEY,
    TASK_SPEC_COLUMN,
    EntrypointOperation,
    validate_family_pools,
    validate_groups_per_family,
)
from skyrlrecipe import RLEntrypoint

from cloud.iris.ray_storage import RaySpillBackend, resolve_ray_spill_target
from cloud.iris.role_plan import (
    derive_generation_role_plan,
    derive_num_nodes,
    derive_policy_export_role_plan,
    derive_role_plan,
)
from cloud.iris.rl_config_translation import (
    compose_skyrl_config,
    parse_rl_config,
    registered_rl_entrypoint_module,
    training_type_for_entrypoint,
)
from cloud.iris.role_topology import RoleTopology, derive_role_topology
from cloud.iris.runtime_environment import RuntimeMode, runtime_profile_for_strategy
from marinskyrl.distillation import (
    TeacherModelSpec,
    TeacherSource,
    compile_distillation_plan_from_config,
    validate_generation_logprobs,
)
from cloud.iris.rl_config_translation import RL_ENTRYPOINTS
from skyrlrecipe.model_staging import HuggingFaceModelCache
from marinskyrl.remote_io import filesystem_and_path
from marinskyrl.resource_locator import is_cloud_uri, is_hugging_face_repo_id, join_resource_path
from marinskyrl.runtime_options import WeightSyncTransport
from marinskyrl.task_sources import DirectoryDataSource, data_source
from marinskyrl.agent_harnesses import AgentHarnessSettings

DEFAULT_DRAFT_MODEL_CACHE_TTL_DAYS = 14


class RunMode(StrEnum):
    TRAIN = "train"
    CHECKPOINT_EXPORT = "checkpoint_export"


class SubmissionMode(StrEnum):
    PREPARE = "prepare"
    DETACH = "detach"
    WAIT = "wait"


@dataclass
class RunConfig:
    """Experiment identity and reproducibility inputs."""

    id: str = MISSING
    attempt_id: str = MISSING
    coordinator_iris_job_id: str | None = None
    index: dict[str, Any] | None = None
    seed: int = 42
    mode: str = RunMode.TRAIN.value
    submission: str = SubmissionMode.WAIT.value
    export_hf: bool = False
    model: str | None = None


@dataclass
class RuntimeConfig:
    """SkyRL execution settings."""

    profile: str = MISSING
    entrypoint: str = ""
    training_type: str | None = None
    experiments_dir: str = "/app/experiments"
    task_env: dict[str, str] = field(default_factory=dict)


@dataclass
class LaunchModelLocator:
    """Immutable policy and tokenizer locators carried by the launch config."""

    uri: str = MISSING
    identity: str = MISSING
    local_path: str = MISSING
    tokenizer_uri: str | None = None
    tokenizer_revision: str | None = None
    chat_template: str | None = None


@dataclass
class NativeCheckpointLocator:
    """Completed native state read by the trainer without staging a model export."""

    uri: str = MISSING
    identity: str = MISSING


@dataclass
class IrisAllocationConfig:
    """Explicit whole-node resources checked against SkyRL placement."""

    num_nodes: int = MISSING
    gpus_per_node: int = MISSING
    gpu_variant: str = MISSING
    cpu: float = MISSING
    memory: str = MISSING
    disk: str = MISSING


@dataclass(frozen=True)
class LaunchTopology:
    """Validated physical topology derived from the SkyRL role plan."""

    num_nodes: int
    gpus_per_node: int
    gpu_variant: str
    role_topology: RoleTopology | None = None


@dataclass
class IrisConfig:
    """Iris routing, allocation, and retry settings."""

    cluster: str = MISSING
    cluster_config: str = MISSING
    job_name: str = MISSING
    wandb_entity: str | None = None
    allocation: IrisAllocationConfig = field(default_factory=IrisAllocationConfig)
    priority: str = "interactive"
    max_retries: int = 3
    timeout: int = 0
    target_cluster: str | None = None
    parent_cluster_config: str | None = None
    container_profile: str | None = None
    # OmegaConf serializes enum names; launch documents use enum values.
    role_topology: str | None = None


@dataclass
class RayConfig:
    """Ray bootstrap settings shared by every task replica."""

    spill_backend: str = RaySpillBackend.LOCAL.value
    spill_dir: str = MISSING
    rendezvous_dir: str = MISSING
    rendezvous_timeout: int = 1800
    cluster_join_timeout: int = 1800


@dataclass
class ArtifactsConfig:
    """Durable output roots and manifests for the launch."""

    checkpoint_root: str = MISSING
    export_root: str = MISSING
    attempts_root: str = MISSING
    resolved_config_uri: str = MISSING
    terminal_manifest_uri: str = MISSING
    resume_checkpoint_count: int = 2
    draft_model_cache_ttl_days: int = DEFAULT_DRAFT_MODEL_CACHE_TTL_DAYS


@dataclass
class InputsConfig:
    """Immutable model, data and starting-checkpoint locators resolved by Marin."""

    model: LaunchModelLocator = field(default_factory=LaunchModelLocator)
    hugging_face_models: list[HuggingFaceModelCache] = field(default_factory=list)
    data_kind: str = MISSING
    train_data: list[dict[str, Any]] = field(default_factory=list)
    validation_data: list[dict[str, Any]] = field(default_factory=list)
    evaluation_data: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    starting_checkpoint: NativeCheckpointLocator | None = None


@dataclass
class SkyRLLaunchConfig:
    """Source or resolved launch document handed from Marin to MarinSkyRL."""

    schema_version: int = MISSING
    run: RunConfig = field(default_factory=RunConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    iris: IrisConfig = field(default_factory=IrisConfig)
    ray: RayConfig = field(default_factory=RayConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    inputs: InputsConfig = field(default_factory=InputsConfig)
    skyrl: dict[str, Any] = field(default_factory=dict)


def compose_launch_config(raw: Mapping[str, Any] | DictConfig) -> DictConfig:
    """Compose a raw mapping into the strict structured launch schema."""
    composed = OmegaConf.merge(OmegaConf.structured(SkyRLLaunchConfig), raw)
    OmegaConf.to_container(composed, resolve=True, throw_on_missing=True)
    if not composed.inputs.evaluation_data:
        with open_dict(composed.inputs):
            del composed.inputs.evaluation_data
    model = composed.run.get("model")
    if model is None:
        with open_dict(composed.run):
            del composed.run.model
    elif not model or model != model.strip():
        raise ValueError("run.model must be a non-empty name without surrounding whitespace")
    return composed


def _is_source_recipe(config: DictConfig) -> bool:
    return (
        config.run.mode == RunMode.TRAIN
        and not config.runtime.entrypoint
        or "context_budget" in config.skyrl
        or "config_groups" in config.skyrl
    )


def _compose_source_recipe(config: DictConfig) -> DictConfig:
    raw_skyrl = OmegaConf.to_container(config.skyrl, resolve=False)
    if not isinstance(raw_skyrl, dict):
        raise TypeError("skyrl must be a mapping")
    if config.inputs.starting_checkpoint is not None:
        trainer = raw_skyrl.setdefault("trainer", {})
        if trainer.get("resume_path"):
            raise ValueError("inputs.starting_checkpoint replaces trainer.resume_path; omit trainer.resume_path")
        trainer["resume_path"] = str(config.inputs.starting_checkpoint.uri)
    model_uri = str(config.inputs.model.uri)
    model_identity = str(config.inputs.model.identity)
    model_is_cloud = is_cloud_uri(model_uri)
    parsed = parse_rl_config(raw_skyrl)
    compiled = compose_skyrl_config(
        parsed,
        {
            "job_name": str(config.iris.job_name),
            "experiments_dir": str(config.runtime.experiments_dir),
            "num_nodes": int(config.iris.allocation.num_nodes),
            "gpus_per_node": int(config.iris.allocation.gpus_per_node),
            "model_path": str(config.inputs.model.local_path),
            "model_source_uri": model_uri if model_is_cloud else None,
            "model_source_identity": model_identity if model_is_cloud else None,
            "model_revision": model_identity,
            "train_data": list(config.inputs.train_data),
            "val_data": list(config.inputs.validation_data),
            "checkpoint_root": str(config.artifacts.checkpoint_root),
            "export_root": str(config.artifacts.export_root),
            "grader_report_dir": join_resource_path(
                str(config.artifacts.export_root), GRADER_REPORTS_DIR, str(config.run.attempt_id)
            ),
            "resume_checkpoint_count": int(config.artifacts.resume_checkpoint_count),
            "trajectory_root": join_resource_path(str(config.artifacts.attempts_root), "trajectories"),
            "judge_trace_root": join_resource_path(str(config.artifacts.attempts_root), "loop-judge-traces"),
            "export_hf_artifact": bool(config.run.export_hf),
            "seed": int(config.run.seed),
        },
        config.iris.allocation,
    )
    OmegaConf.resolve(compiled.config)
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    OmegaConf.set_struct(resolved, False)
    resolved.runtime.entrypoint = compiled.entrypoint
    training_type = training_type_for_entrypoint(
        compiled.entrypoint, max_staleness_steps=compiled.config.trainer.rollout_buffer.max_staleness_steps
    )
    resolved.runtime.training_type = None if training_type is None else training_type.value
    resolved.skyrl = compiled.config
    data_kind = parsed.recipe.data.kind
    if resolved.inputs.data_kind != data_kind:
        raise ValueError(
            f"inputs.data_kind={resolved.inputs.data_kind!r} does not match the composed SkyRL value {data_kind!r}"
        )
    return compose_launch_config(resolved)


def load_launch_config(path: Path) -> DictConfig:
    """Load and validate one complete SkyRL launch document."""
    config = compose_launch_config(OmegaConf.load(path))
    is_source_recipe = _is_source_recipe(config)
    if is_source_recipe:
        validate_evaluation_data(config, source_recipe=True)
        if config.run.mode != RunMode.TRAIN:
            raise ValueError("checkpoint_export launch configs must already contain a composed SkyRL subtree")
        config = _compose_source_recipe(config)
    probe = config.skyrl.get("trainer", {}).get("mismatch_probe", {})
    if probe.get("enabled") and not probe.get("archive_uri"):
        artifact_root = posixpath.dirname(str(config.artifacts.resolved_config_uri))
        probe.archive_uri = join_resource_path(artifact_root, "mismatch_probe")
    normalize_logging_backends(config.skyrl)
    validate_launch_config(config)
    if is_source_recipe:
        buffer = config.skyrl.trainer.rollout_buffer
        if groups_per_family := buffer.get("groups_per_family"):
            inputs = OmegaConf.to_container(config.inputs, resolve=True)
            _validate_launch_family_pools(inputs, dict(groups_per_family), buffer.max_staleness_steps)
        if config.runtime.entrypoint == RL_ENTRYPOINTS[RLEntrypoint.TASKCOMPENDIUM]:
            _validate_launch_task_providers(OmegaConf.to_container(config.inputs, resolve=True))
            _validate_launch_task_machines(config)
            _validate_launch_loop_judge(config)
            record_local_backend_registry_images(config)
    profiles = resolve_evaluation_profiles(config.skyrl)
    record_evaluation_profiles(config.skyrl, profiles)
    if config.run.mode == RunMode.TRAIN:
        if config.runtime.entrypoint != RL_ENTRYPOINTS[RLEntrypoint.GENERATE]:
            validate_training_settings(config.skyrl)
            validate_batch_invariant_config(config.skyrl)
        validate_megatron_config(config.skyrl)
        validate_evaluation_schedule(
            config.skyrl, profiles, generation=config.runtime.entrypoint == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]
        )
        if config.run.export_hf:
            from cloud.iris.export_hf_checkpoint import validate_checkpoint_export  # noqa: PLC0415 - shared loader

            validate_checkpoint_export(config)
    return config


def validate_launch_driver_config(config: DictConfig) -> None:
    """Check a composed launch as its selected Ray driver would before startup."""
    if config.run.mode == RunMode.CHECKPOINT_EXPORT:
        return

    from skyrl_train.config.driver_validation import (  # noqa: PLC0415
        validate_driver_config,
        validate_generation_driver_config,
    )

    entrypoint = config.runtime.entrypoint
    if entrypoint == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]:
        validate_generation_driver_config(config.skyrl, check_runtime_resources=False)
    else:
        validate_driver_config(config.skyrl, EntrypointOperation.TRAIN, check_runtime_resources=False)


def hugging_face_models(config: DictConfig) -> tuple[TeacherModelSpec, ...]:
    """Select Hub policy and local-inference teachers before GPU allocation."""
    policy = config.skyrl.get("trainer", {}).get("policy", {}).get("model", {})
    models = [TeacherModelSpec(str(config.inputs.model.uri), str(policy.get("revision") or "main"))]
    if config.run.mode != RunMode.CHECKPOINT_EXPORT:
        plan = compile_distillation_plan_from_config(config.skyrl)
        if plan is not None:
            models.extend(teacher.model for teacher in plan.teachers if teacher.source is TeacherSource.LOCAL_INFERENCE)
    return tuple(
        dict.fromkeys(
            model for model in models if is_hugging_face_repo_id(model.path) and not Path(model.path).is_dir()
        )
    )


def _resolved_config(config: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(value, dict):
        raise TypeError("SkyRL launch config must be a mapping")
    return value


def _validate_inputs(inputs: dict[str, Any]) -> None:
    model = inputs.get("model")
    if not isinstance(model, dict):
        raise TypeError("inputs.model must be a mapping")
    try:
        LaunchModelLocator(**model)
    except TypeError as error:
        raise ValueError(f"inputs.model is invalid: {error}") from error
    groups = {name: inputs.get(name) for name in ("train_data", "validation_data")}
    groups.update({f"evaluation_data.{name}": values for name, values in inputs.get("evaluation_data", {}).items()})
    for name, values in groups.items():
        if not isinstance(values, list):
            raise TypeError(f"inputs.{name} must be a list")
        for index, value in enumerate(values):
            if not isinstance(value, dict):
                raise TypeError(f"inputs.{name}[{index}] must be a mapping")
            data_source(value)


def _validate_launch_family_pools(
    inputs: dict[str, Any], groups_per_family: dict[str, int], max_staleness_steps: int
) -> None:
    sources = [data_source(entry) for entry in inputs["train_data"]]
    if inputs["data_kind"] != "parquet" or any(not isinstance(source, DirectoryDataSource) for source in sources):
        raise ValueError(f"{GROUPS_PER_FAMILY_KEY} requires parquet training rows with a {FAMILY_COLUMN} column")
    counts: Counter[str | None] = Counter()
    for source in sources:
        uri = join_resource_path(source.uri, source.relative_path)
        filesystem, path = filesystem_and_path(uri)
        with filesystem.open(path, "rb") as stream:
            rows = parquet.ParquetFile(stream)
            if FAMILY_COLUMN not in rows.schema_arrow.names:
                raise ValueError(f"{GROUPS_PER_FAMILY_KEY} requires a {FAMILY_COLUMN} column in {uri}")
            for batch in rows.iter_batches(columns=[FAMILY_COLUMN]):
                counts.update(batch.column(0).to_pylist())
    validate_family_pools(groups_per_family, counts, max_staleness_steps)


def _validate_launch_task_machines(config: DictConfig) -> None:
    """Check that every machine route the selection's rows resolve to has a configured factory.

    The rollout worker lowers each row at generate time and dies on a template whose backend no
    factory serves (``Unknown Shellbox factory``), which cost pair 8 twenty-five minutes into a
    48-node run. This runs the lowering's own machine selection — ``canonical_machine_selections``
    — at plan time, so a missing factory fails the plan instead. Judge rows are checked for a
    configured remote-judge session. Rows are deduplicated by routing key first: the key carries
    every input the selection reads, so one selection per distinct shape suffices.
    """
    from taskcompendium.models import TaskSpec, grades_with_judge  # noqa: PLC0415
    from skyrl_train.dataset.tasks import canonical_machine_selections  # noqa: PLC0415

    inputs = OmegaConf.to_container(config.inputs, resolve=True)
    sources = [data_source(entry) for entry in inputs["train_data"]]
    if inputs["data_kind"] != "parquet" or any(not isinstance(source, DirectoryDataSource) for source in sources):
        return
    sessions = OmegaConf.to_container(config.skyrl.environment.task_sessions, resolve=True)
    task_spec = sessions.get("task_spec") or {}
    # The factory registry mirrors task_machine_factories: shellsim always, one session key per
    # backend, and docker auto-detected on the fleet (never routed by row templates here).
    configured = {
        "shellsim",
        "docker",
        *(name for name in ("local", "daytona", "daytona_eval") if sessions.get(name) is not None),
    }
    missing: Counter[str] = Counter()
    judge_rows = 0
    routes: dict[tuple, tuple[str, int]] = {}
    for source in sources:
        uri = join_resource_path(source.uri, source.relative_path)
        filesystem, path = filesystem_and_path(uri)
        with filesystem.open(path, "rb") as stream:
            rows = parquet.ParquetFile(stream)
            if TASK_SPEC_COLUMN not in rows.schema_arrow.names:
                continue
            for batch in rows.iter_batches(columns=[TASK_SPEC_COLUMN]):
                for document in batch.column(0).to_pylist():
                    task = json.loads(document)
                    grader = task.get("grader") or {}
                    placement = grader.get("placement") if isinstance(grader, dict) else None
                    placement = placement or {}
                    environment = placement.get("environment") or {}
                    # The routing key carries every input the machine selection reads: the
                    # required backend, the dataset binding, the grader's discriminator and
                    # placement, and the task's machine-relevant requirements. The kind keeps
                    # judge and non-judge rows of one dataset from collapsing into one route.
                    key = (
                        (task.get("environment_requirements") or {}).get("required_backend"),
                        (task.get("source") or {}).get("dataset") or "",
                        grader.get("kind") if isinstance(grader, dict) else None,
                        json.dumps(task.get("environment_requirements") or {}, sort_keys=True),
                        json.dumps(placement, sort_keys=True),
                    )
                    document, count = routes.get(key, (document, 0))
                    routes[key] = (document, count + 1)
    for (_required, _dataset, _kind, _requirements, _placement), (document, count) in routes.items():
        task = TaskSpec.model_validate_json(document)
        task_machine, verifier = canonical_machine_selections(task, task_spec)
        for machine in (task_machine, verifier):
            if machine is not None and machine.backend not in configured:
                missing[machine.backend] += count
        if grades_with_judge(task.grader):
            judge_rows += count
    if judge_rows and sessions.get("remote_judge") is None:
        raise ValueError(
            f"{judge_rows} training rows grade with a judge but no remote_judge session is configured; "
            "set the session's base_url and api_key_env or curate the judge rows out of the selection"
        )
    if missing:
        detail = ", ".join(f"{backend} ({rows} rows)" for backend, rows in sorted(missing.items()))
        raise ValueError(
            "training rows resolve to machine templates with no configured factory: "
            f"{detail}. Configure the backend's task session (a bare entry enables the factory) "
            "or curate the rows."
        )


def _validate_launch_loop_judge(config: DictConfig) -> None:
    """Check that an enabled trainer-side loop judge resolves an endpoint before rollout engines start.

    The loop judge runs in the task worker, outside the grading child where the environment
    contract injects ``VERIFYIT_JUDGE_*``. Without an explicit ``loop_judge.judge_endpoint`` or
    the environment fallback, every judge call fails closed with no endpoint — pair 9's treatment
    ran this way for hours before the metrics exposed it. The plan fails instead, and one live
    probe call verifies the endpoint answers, mirroring the provider preflight.
    """
    generator = OmegaConf.to_container(config.skyrl.generator, resolve=True)
    loop_judge = (generator or {}).get("loop_judge") or {}
    if not loop_judge.get("enabled"):
        return
    endpoint = loop_judge.get("judge_endpoint") or {}
    base_url = (endpoint.get("base_url") or "").strip()
    api_key_env = (endpoint.get("api_key_env") or "").strip()
    if (base_url or api_key_env or (endpoint.get("model") or "").strip()) and not (base_url and api_key_env):
        raise ValueError("loop_judge.judge_endpoint needs both base_url and api_key_env when set")
    if not base_url:
        base_url = os.environ.get("VERIFYIT_JUDGE_BASE_URL", "").strip()
    if not base_url:
        raise ValueError(
            "loop_judge is enabled but no judge endpoint resolves: set loop_judge.judge_endpoint "
            "(base_url, api_key_env) or export VERIFYIT_JUDGE_BASE_URL on the launch host"
        )
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not api_key:
        raise ValueError(
            f"loop_judge.judge_endpoint.api_key_env {api_key_env!r} is not set on the launch host; "
            "the plan-time probe cannot authenticate"
        )
    from verifyit.modes.grade_judge import JudgeConnection, judge_reply  # noqa: PLC0415
    from verifyit.spec import JudgeSamplingParams, JudgeSpec  # noqa: PLC0415

    connection = JudgeConnection(
        base_url=base_url,
        api_key=api_key or os.environ.get("VERIFYIT_JUDGE_API_KEY") or "unused",
        default_model=(endpoint.get("model") or "").strip() or None,
    )
    probe = JudgeSpec(
        rubric="checklist",
        criteria=("probe",),
        model=connection.default_model or "zai-org/GLM-5.3-Flash",
        sampling=JudgeSamplingParams(temperature=0.0),
        reasoning_effort="low",
        # Reasoning models emit reasoning tokens before content; a 32-token budget
        # length-stopped GLM-5.3-Flash on some draws and false-failed the plan.
        max_completion_tokens=1024,
        request_timeout=60.0,
        transport_attempts=2,
        transport_budget=120.0,
    )
    try:
        reply = judge_reply(probe, [{"role": "user", "content": "Reply with the single word: ready"}], connection)
    except Exception as error:
        from rigging.redaction import redact_string  # noqa: PLC0415

        raise ValueError(
            f"loop_judge is enabled but its endpoint did not answer the plan-time probe ({base_url}): "
            f"{type(error).__name__}: {redact_string(str(error))}"
        ) from error
    if not (reply.text or "").strip():
        raise ValueError(f"loop_judge endpoint probe returned an empty reply from {base_url}")


def _validate_launch_task_providers(inputs: dict[str, Any]) -> None:
    """Check that providers can serve Parquet training rows before rollout engines start."""
    from skyrl_gym.rollout_specs import TOOL_PROVIDERS  # noqa: PLC0415
    from taskcompendium.models import FunctionDefinition, ProviderRequirement  # noqa: PLC0415

    sources = [data_source(entry) for entry in inputs["train_data"]]
    if inputs["data_kind"] != "parquet" or any(not isinstance(source, DirectoryDataSource) for source in sources):
        return
    interfaces: Counter[str] = Counter()
    requirements: dict[tuple[str, str], set[str]] = {}
    for source in sources:
        uri = join_resource_path(source.uri, source.relative_path)
        filesystem, path = filesystem_and_path(uri)
        with filesystem.open(path, "rb") as stream:
            rows = parquet.ParquetFile(stream)
            if TASK_SPEC_COLUMN not in rows.schema_arrow.names:
                continue
            for batch in rows.iter_batches(columns=[TASK_SPEC_COLUMN]):
                for document in batch.column(0).to_pylist():
                    task = json.loads(document)
                    environment = task.get("environment_requirements") or {}
                    interaction = json.dumps(task.get("interaction_tools") or [], sort_keys=True)
                    for requirement in (environment.get("tool_providers") or {}).values():
                        if not isinstance(requirement, dict) or "action_interface" not in requirement:
                            continue
                        interface = requirement["action_interface"]
                        interfaces[interface] += 1
                        shape = (interface, json.dumps(requirement.get("initial_state"), sort_keys=True))
                        requirements.setdefault(shape, set()).add(interaction)
    missing = sorted(set(interfaces) - set(TOOL_PROVIDERS))
    if missing:
        raise ValueError(
            "training rows declare tool-provider action interfaces with no registered provider: "
            f"{', '.join(missing)}. Register a provider for each interface in "
            "skyrl_gym.rollout_specs.TOOL_PROVIDERS or curate the interface out of the selection."
        )
    for (interface, state), declared in sorted(requirements.items()):
        provider = TOOL_PROVIDERS[interface]
        try:
            served = {tool.name: tool for tool in provider.tools(
                ProviderRequirement(action_interface=interface, initial_state=json.loads(state))
            )}
        except ValueError as error:
            raise ValueError(
                f"training rows declare a {interface!r} tool-provider requirement its registered "
                f"provider cannot serve: {error}. Curate the requirement or fix the provider."
            ) from error
        for tools in declared:
            for tool in json.loads(tools):
                bound = served.get(tool.get("name"))
                if bound is None or bound != FunctionDefinition.model_validate(tool):
                    raise ValueError(
                        f"training rows declare the task-level tool {tool.get('name')!r} with a definition "
                        f"the registered {interface!r} provider does not serve exactly. Curate the rows or "
                        "fix the provider: the rollout harness rejects a mismatched definition."
                    )


def local_backend_registry_images(inputs: dict[str, Any]) -> list[str]:
    """The distinct registry images the selection's local-backend task requirements pin.

    The same single-target selection read the family-pool and provider checks perform, before
    any GPU allocation. Each distinct ``required_backend == "local"`` row's digest-pinned
    ``docker_image`` reference becomes one preflight pull target per rollout node. Rows without
    a local backend, without an image, or not digest-pinned contribute nothing (the preflight
    only pulls what it can verify).
    """
    from marinskyrl.image_preflight import pinned_digest  # noqa: PLC0415 - optional rollout dependency

    sources = [data_source(entry) for entry in inputs["train_data"]]
    if inputs["data_kind"] != "parquet" or any(not isinstance(source, DirectoryDataSource) for source in sources):
        return []
    images: dict[str, None] = {}
    for source in sources:
        uri = join_resource_path(source.uri, source.relative_path)
        filesystem, path = filesystem_and_path(uri)
        with filesystem.open(path, "rb") as stream:
            rows = parquet.ParquetFile(stream)
            if TASK_SPEC_COLUMN not in rows.schema_arrow.names:
                continue
            for batch in rows.iter_batches(columns=[TASK_SPEC_COLUMN]):
                for document in batch.column(0).to_pylist():
                    task = json.loads(document)
                    environment = task.get("environment_requirements") or {}
                    if environment.get("required_backend") != "local":
                        continue
                    image = environment.get("docker_image")
                    if image:
                        try:
                            pinned_digest(image)
                        except ValueError:
                            continue
                        images.setdefault(image)
    return list(images)


def record_local_backend_registry_images(config: DictConfig) -> None:
    """Record the selection's local-backend image set on the launch document for the preflight.

    No images means no preflight: the recorded list is empty and worker startup skips straight
    to its normal path. The admission cap must fit at least one machine of the local template's
    declared size inside the allocated node memory; a cap that cannot fit even one machine is a
    launch error, not a runtime stall.
    """
    import humanfriendly  # noqa: PLC0415
    from loguru import logger  # noqa: PLC0415

    if config.runtime.entrypoint != RL_ENTRYPOINTS[RLEntrypoint.TASKCOMPENDIUM]:
        return
    images = local_backend_registry_images(OmegaConf.to_container(config.inputs, resolve=True))
    local = OmegaConf.select(config, "skyrl.environment.task_sessions.local")
    if local is None:
        if images:
            raise ValueError(
                "training rows require the local task-machine backend but no local task session "
                "is configured; the image preflight cannot warm images without it"
            )
        return
    with open_dict(config):
        local.registry_images = list(images)
    if not images:
        return
    logger.info(
        "launch preflight derived {} local-backend registry image(s) for warm-up: {}",
        len(images),
        ", ".join(image.split("@", 1)[0] for image in images),
    )
    reservation = OmegaConf.select(
        config, "skyrl.environment.task_sessions.local.task_spec.task_machine_by_backend.local.memory_mb"
    )
    memory = str(config.iris.allocation.memory)
    node_mb = humanfriendly.parse_size(memory, binary=True) // (1024 * 1024)
    if reservation is not None and node_mb > 0 and node_mb < int(reservation):
        raise ValueError(
            f"the local task machine reserves {int(reservation)} MiB but the launch allocates only "
            f"{node_mb} MiB of node memory ({memory}); even one concurrent machine cannot fit"
        )
    # Secondary observation from the #105 OOM post-mortem, logged but not blocking: Ray's GCS
    # task-event table saturates (100000 events) under local-backend retry storms and erodes
    # dashboard and state-API responsiveness. Raising RAY_task_events_max_num_task_in_gcs on
    # the head node is a tuning lever, not a correctness requirement.
    logger.info(
        "local task machines in play: {} MiB node / {} MiB per machine; consider raising "
        "RAY_task_events_max_num_task_in_gcs on the head node for retry-storm observability",
        node_mb,
        reservation,
    )


def derive_launch_topology(config: dict[str, Any]) -> LaunchTopology:
    """Derive placement from one role plan and check the requested allocation."""
    skyrl = config["skyrl"]
    if not isinstance(skyrl, dict):
        raise TypeError("skyrl must be a mapping")
    checkpoint_export = config["run"]["mode"] == RunMode.CHECKPOINT_EXPORT
    if checkpoint_export:
        plan = derive_policy_export_role_plan(skyrl)
    elif config["runtime"]["entrypoint"] == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]:
        plan = derive_generation_role_plan(skyrl)
    else:
        plan = derive_role_plan(skyrl)
    allocation = config["iris"]["allocation"]
    role_topology = derive_role_topology(config, plan)
    expected_nodes = role_topology.num_nodes if role_topology is not None else derive_num_nodes(plan)
    if allocation["num_nodes"] != expected_nodes:
        raise ValueError(
            f"iris.allocation.num_nodes={allocation['num_nodes']} does not match SkyRL role plan's "
            f"{expected_nodes} physical nodes"
        )
    role_gpus_per_node = plan.gpus_per_node
    gpu_mismatch = (
        allocation["gpus_per_node"] < role_gpus_per_node
        if checkpoint_export
        else allocation["gpus_per_node"] != role_gpus_per_node
    )
    if gpu_mismatch:
        raise ValueError(
            f"iris.allocation.gpus_per_node={allocation['gpus_per_node']} does not match SkyRL role "
            f"placement ({role_gpus_per_node})"
        )
    validated = IrisAllocationConfig(**allocation)
    return LaunchTopology(
        num_nodes=validated.num_nodes,
        gpus_per_node=validated.gpus_per_node,
        gpu_variant=validated.gpu_variant,
        role_topology=role_topology,
    )


def validate_launch_config(config: DictConfig) -> LaunchTopology:
    """Validate launch semantics before an Iris job can be submitted."""
    raw = _resolved_config(config)
    if raw["schema_version"] != 1:
        raise ValueError(f"unsupported SkyRL launch schema_version: {raw['schema_version']!r}")
    if raw["run"]["mode"] not in set(RunMode):
        raise ValueError(f"unsupported run.mode: {raw['run']['mode']!r}")
    if raw["run"]["submission"] not in set(SubmissionMode):
        raise ValueError(f"unsupported run.submission: {raw['run']['submission']!r}")
    if raw["inputs"]["data_kind"] not in {"tasks", "parquet"}:
        raise ValueError(f"unsupported inputs.data_kind: {raw['inputs']['data_kind']!r}")
    if raw["iris"]["timeout"] < 0:
        raise ValueError("iris.timeout cannot be negative")
    _validate_inputs(raw["inputs"])
    backends = raw["skyrl"].get("trainer", {}).get("logger", ())
    if "records" in backends and raw["iris"]["max_retries"] != 0:
        raise ValueError("The records backend requires iris.max_retries=0 and a fresh attempt_id per execution")
    validate_evaluation_data(config, source_recipe=_is_source_recipe(config))
    ray = raw["ray"]
    if ray["rendezvous_timeout"] <= 0 or ray["cluster_join_timeout"] <= 0:
        raise ValueError("ray rendezvous timeout and cluster join timeout must be positive")
    resolve_ray_spill_target(
        ray["rendezvous_dir"],
        RaySpillBackend(ray["spill_backend"]),
        ray["spill_dir"],
    )
    topology = derive_launch_topology(raw)
    skyrl = raw["skyrl"]
    run = raw["run"]
    if run["mode"] == RunMode.TRAIN:
        validate_objective(config.skyrl)
        validate_hf_export_config(config.skyrl)
        validate_groups_per_family(config.skyrl)
        task_sessions = skyrl.get("environment", {}).get("task_sessions", {})
        AgentHarnessSettings.model_validate(task_sessions.get("agent_harnesses", {}))
    runtime = raw["runtime"]
    entrypoint = runtime["entrypoint"]
    registered_rl_entrypoint_module(entrypoint)
    checkpoint = raw["inputs"]["starting_checkpoint"]
    if checkpoint is not None:
        if entrypoint == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]:
            raise ValueError(
                "Generation cannot restore inputs.starting_checkpoint; inputs.model requires a Hugging Face model."
            )
        trainer = skyrl["trainer"]
        if trainer["resume_mode"] != "latest":
            raise ValueError("inputs.starting_checkpoint requires trainer.resume_mode=latest for automatic recovery")
        if trainer["resume_path"] != checkpoint["uri"]:
            raise ValueError("trainer.resume_path must match inputs.starting_checkpoint.uri")
    if (
        run["mode"] == RunMode.TRAIN
        and skyrl.get("generator", {}).get("weight_sync_transport") == WeightSyncTransport.EXPERT_BLOCK
        and skyrl.get("trainer", {}).get("placement", {}).get("colocate_all")
        and entrypoint != RL_ENTRYPOINTS[RLEntrypoint.STANDARD]
    ):
        raise ValueError("colocated expert_block requires the standard training entrypoint")
    validate_generation_logprobs(config.skyrl)
    validate_mismatch_probe_config(
        skyrl,
        synchronous=entrypoint == RL_ENTRYPOINTS[RLEntrypoint.STANDARD] and run["mode"] == RunMode.TRAIN,
    )
    expected_profile = runtime_profile_for_strategy(
        skyrl.get("trainer", {}).get("strategy"),
        mode=RuntimeMode.CHECKPOINT_EXPORT if run["mode"] == RunMode.CHECKPOINT_EXPORT else RuntimeMode.TRAINING,
    )
    if runtime["profile"] != expected_profile.value:
        raise ValueError(
            f"runtime.profile={runtime['profile']!r} does not match SkyRL trainer strategy ({expected_profile.value!r})"
        )
    trainer_seed = skyrl.get("trainer", {}).get("seed")
    if trainer_seed != run["seed"]:
        raise ValueError(f"run.seed={run['seed']} does not match skyrl.trainer.seed={trainer_seed!r}")
    return topology
