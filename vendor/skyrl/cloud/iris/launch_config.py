"""Structured Hydra configuration for one SkyRL Iris launch."""

from __future__ import annotations

import posixpath
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

from finestore.rl.rl_progress import GRADER_REPORTS_DIR
from finestore.rl.strata import read_selection_grader_kind_counts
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
    EntrypointOperation,
    dispatch_window,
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
from marinskyrl.task_requirements import TaskRequirements, apply_task_requirements, read_task_requirements

DEFAULT_DRAFT_MODEL_CACHE_TTL_DAYS = 14
REMOTE_JUDGE_SESSION = "remote_judge"
REMOTE_JUDGE_GRADER_KIND = "remote_judge"
JUDGE_SESSION_FIELDS = "{base_url, api_key_env}"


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
    model: str | None = None  # Preset family used in run reporting.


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
    # Optional so launch documents written before judge traces existed still load;
    # only judging requires it (the translation layer raises when it is absent).
    trace_jobs_root: str | None = None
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
            **(
                {"trace_jobs_root": str(config.artifacts.trace_jobs_root)}
                if config.artifacts.trace_jobs_root is not None
                else {}
            ),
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
        derive_task_sessions(config)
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
            window = dispatch_window(buffer.max_staleness_steps, buffer.get("dispatch_batches"))
            _validate_launch_family_pools(inputs, dict(groups_per_family), window)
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
    inputs: dict[str, Any], groups_per_family: dict[str, int], batches: int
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
    validate_family_pools(groups_per_family, counts, batches)


def _judged_task_source(inputs: dict[str, Any]) -> str | None:
    """Name the first declared task file whose graders need a judge endpoint."""
    if inputs["data_kind"] != "tasks":
        return None
    groups = [
        ("inputs.train_data", inputs["train_data"]),
        ("inputs.validation_data", inputs["validation_data"]),
    ]
    groups.extend(
        (f"inputs.evaluation_data.{name}", sources) for name, sources in inputs.get("evaluation_data", {}).items()
    )
    for label, entries in groups:
        for index, entry in enumerate(entries):
            source = data_source(entry)
            if not isinstance(source, DirectoryDataSource):
                continue
            counts = read_selection_grader_kind_counts(source.uri, source.relative_path)
            if counts is not None and counts.get(REMOTE_JUDGE_GRADER_KIND):
                return f"{label}[{index}] ({join_resource_path(source.uri, source.relative_path)})"
    return None


def _validate_judge_graded_tasks(raw: dict[str, Any]) -> None:
    """Reject a judge-graded task mix without a judge endpoint before Iris allocates GPUs.

    A judged task otherwise surfaces as a grading failure inside the first
    rollout step, after the fleet is up. The mix's declared grader kinds come
    from the selection metadata, so this reads no task rows.
    """
    if raw["run"]["mode"] == RunMode.CHECKPOINT_EXPORT:
        return
    task_sessions = raw["skyrl"].get("environment", {}).get("task_sessions") or {}
    if task_sessions.get(REMOTE_JUDGE_SESSION) is not None:
        return
    judged = _judged_task_source(raw["inputs"])
    if judged is None:
        return
    raise ValueError(
        f"{judged} contains judge-graded tasks but environment.task_sessions.remote_judge is unset; "
        f"set environment.task_sessions.remote_judge {JUDGE_SESSION_FIELDS} so rollout workers can grade it"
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


def derive_task_sessions(config: DictConfig) -> None:
    """Derive each task session's judge endpoint and machine credentials from the selected sources.

    The selected task specs decide which judge endpoint and which Daytona
    accounts the run needs, so the launch declares none of them by hand. An
    explicit setting must match what the sources need, or this fails.
    """
    if config.run.mode == RunMode.CHECKPOINT_EXPORT:
        return
    if config.inputs.data_kind != "tasks":
        # Only task-kind inputs carry TaskSpecs; a raw parquet mix declares no grader or machine.
        return
    requirements = read_task_requirements(OmegaConf.to_container(config.inputs, resolve=True))
    if requirements == TaskRequirements():
        return
    sessions = OmegaConf.to_container(config.skyrl.environment.get("task_sessions", {})) or {}
    apply_task_requirements(sessions, requirements)
    with open_dict(config.skyrl.environment):
        config.skyrl.environment.task_sessions = sessions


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
    _validate_judge_graded_tasks(raw)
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
        buffer = config.skyrl.trainer.rollout_buffer
        dispatch_window(buffer.max_staleness_steps, buffer.get("dispatch_batches"))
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
