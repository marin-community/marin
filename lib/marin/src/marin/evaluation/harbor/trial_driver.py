# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate and execute Harbor policies inside its isolated runtime environment."""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

import fsspec.config
import yaml
from harbor.agents.base import BaseAgent  # pyrefly: ignore[missing-import]  # installed by external driver
from harbor.agents.factory import AgentFactory  # pyrefly: ignore[missing-import]
from harbor.agents.installed.base import BaseInstalledAgent  # pyrefly: ignore[missing-import]
from harbor.environments.daytona import DaytonaEnvironment  # pyrefly: ignore[missing-import]
from harbor.environments.docker_translate import (  # pyrefly: ignore[missing-import]
    COMPOSE_FILENAMES,
    PINNED_IMAGE,
    import_prepared_task,
    prepared_images,
)
from harbor.environments.factory import EnvironmentFactory, _load_environment_class  # pyrefly: ignore[missing-import]
from harbor.environments.model_relay import (  # pyrefly: ignore[missing-import]
    JudgeAccess,
    task_model_relays,
)
from harbor.environments.resource_policies import validate_local_resources  # pyrefly: ignore[missing-import]
from harbor.host_capabilities import (  # pyrefly: ignore[missing-import]
    CANDIDATE_MODEL_RELAY_PORT,
    HostCapabilities,
    endpoint_authentication,
    host_capabilities_from_environment,
    judge_model,
    model_api_url,
    model_guest_credentials,
    model_guest_environment,
    task_model_environment,
)
from harbor.job import Job  # pyrefly: ignore[missing-import]  # installed by external driver
from harbor.models.task.config import TaskOS  # pyrefly: ignore[missing-import]
from harbor.models.task.task import Task  # pyrefly: ignore[missing-import]
from harbor.models.trial.paths import TrialPaths  # pyrefly: ignore[missing-import]
from harbor.trial.trial import load_task  # pyrefly: ignore[missing-import]
from harbor.utils.env import (  # pyrefly: ignore[missing-import]
    resolve_env_vars,
    validate_task_environment,
)
from harbor_config import JobConfig  # pyrefly: ignore[missing-import]  # installed by external driver
from harbor_config.env import get_required_host_vars  # pyrefly: ignore[missing-import]
from harbor_config.errors import ERROR_CATEGORIES  # pyrefly: ignore[missing-import]  # installed by external driver
from harbor_config.models.agent.name import AgentName  # pyrefly: ignore[missing-import]
from harbor_config.models.environment_type import EnvironmentType  # pyrefly: ignore[missing-import]
from harbor_config.models.job.config import ArchiveConfig, DatasetConfig  # pyrefly: ignore[missing-import]
from harbor_config.models.trial.config import AgentConfig  # pyrefly: ignore[missing-import]
from pydantic import BaseModel, ConfigDict, ValidationError
from rigging.filesystem.s3_compat import s3_credential_options
from rigging.task_errors import ErrorCategory, errors_by_category, known_error_types
from shellbox.backends.local.machine import check_local_environment
from shellbox.machine import CommandSemantics

from marin.evaluation.harbor.agent_context import (
    CANDIDATE_API_KEY_ENV,
    MAX_INPUT_TOKENS_KEY,
    MAX_OUTPUT_TOKENS_KEY,
    MODEL_INFO_KEY,
    reconciled_model_info,
)

_HOSTED_VLLM_PROVIDER = "hosted_vllm"
_HOSTED_VLLM_DISPLAY_NAME = "Hosted vLLM"
_OPENAI_COMPATIBLE_PACKAGE = "@ai-sdk/openai-compatible"
_LLM_CALL_KWARGS_KEY = "llm_call_kwargs"
_MAX_TOKENS_KEY = "max_tokens"
_STABLE_JOB_NAME = "__marin_job__"
_STABLE_JOBS_DIR = "/__marin_jobs__"
_STABLE_MODEL = "__marin_model__"
_STABLE_ENDPOINT = "http://marin.invalid/v1"
_HF_DATASET_PREFIX = "hf://"


@dataclass(frozen=True)
class _StoragePreflightRequirements:
    """The requirements slice the preflight storage decision checks.

    The cgroup-dependent capabilities stay with the per-trial factory check, which
    resolves them against the worker's delegated cgroups.
    """

    command_semantics: CommandSemantics = CommandSemantics.LINUX_PROCESS
    capabilities: tuple[str, ...] = ()
    docker_image: str | None = None


_MODEL_RELAY_ENVIRONMENT_KWARGS = frozenset(
    {
        "model_endpoint",
        "model_name",
        "candidate_model_endpoint",
        "candidate_model_name",
        "judge_access",
    }
)
_LOCAL_ENVIRONMENT_KWARGS = _MODEL_RELAY_ENVIRONMENT_KWARGS | {
    "bwrap",
    "umoci",
    "image_cache",
    "registry_authfile",
    "signature_policy",
    "cgroup_parent",
    "disk_root",
    "ttl",
}
_MODEL_RELAY_ENVIRONMENTS = frozenset({EnvironmentType.LOCAL, EnvironmentType.DAYTONA})


class RuntimeOverlay(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_name: str
    jobs_dir: str
    dataset_path: str | None
    endpoint_url: str
    served_model: str
    model_identity: str
    task_limit: int | None
    model_agent_kwargs: dict[str, Any]
    verifier_env: dict[str, str]
    archive_root: str
    archive_dataset: str
    judge_model_identity: str | None = None


class _DatasetKind(StrEnum):
    HARBOR_REGISTRY = "harbor_registry"
    HUGGING_FACE = "hugging_face"
    LOCAL = "local"


@dataclass(frozen=True)
class _DatasetMetadata:
    kind: _DatasetKind
    selector: str
    revision: str | None


def _document(path: Path) -> Mapping[str, object]:
    if path.suffix in {".yaml", ".yml"}:
        document = yaml.safe_load(path.read_text())
    elif path.suffix == ".json":
        document = json.loads(path.read_text())
    else:
        raise ValueError(f"unsupported Harbor config file format: {path.suffix}")
    if not isinstance(document, Mapping):
        raise ValueError("Harbor config must contain a mapping")
    return document


def _single_entry(config: JobConfig, field_name: str) -> object:
    values = getattr(config, field_name)
    if len(values) != 1:
        raise ValueError(f"Harbor config must declare exactly one {field_name.removesuffix('s')}")
    return values[0]


def _agent_class(agent: AgentConfig) -> type[BaseAgent]:
    return AgentFactory.get_agent_class_from_config(agent)


def _validate_environment(config: JobConfig) -> str:
    environment = config.environment
    _load_environment_class(environment.type)
    if environment.type == EnvironmentType.LOCAL:
        _validate_prepared_policy(config)
    elif environment.type in {EnvironmentType.QEMU, EnvironmentType.SHELLSIM}:
        resolve_env_vars(config.verifier.env, source=_model_environment(config))
    return environment.type.value


def _validate_prepared_policy(config: JobConfig) -> None:
    """Keep model transport and credentials in the trusted harness for offline tasks."""
    environment = config.environment
    label = f"Shellbox {environment.type.value}"
    if environment.force_build or environment.mounts or environment.env:
        raise ValueError(f"{label} does not accept builds, mounts, or forwarded environment variables")
    unknown_kwargs = environment.kwargs.keys() - _LOCAL_ENVIRONMENT_KWARGS
    if unknown_kwargs:
        raise ValueError(f"Unsupported {label} environment kwargs: {sorted(unknown_kwargs)}")
    for agent in config.agents:
        if agent.env or agent.mcp_servers or agent.skills:
            raise ValueError(f"{label} does not accept agent environment forwarding, MCP servers, or skills")
        if {"extra_env", "mcp_servers", "skills_dir", "turn_callback"} & agent.kwargs.keys():
            raise ValueError(f"{label} does not accept alternate agent environment, MCP, skill, or callback inputs")
    if config.verifier.import_path is not None:
        raise ValueError(f"{label} requires a sandboxed verifier without a custom import")
    validate_task_environment(config.verifier.env)


def _validate_job_tasks(job: Job) -> None:
    # Harbor has no public iterator over its resolved task selection. Inspect the
    # already-downloaded tasks so preflight and execution enforce the same policy.
    for task_config in job._task_configs:
        task_path = (
            job._task_download_results[task_config.get_task_id()].path
            if task_config.is_git_task() or task_config.is_package_task()
            else task_config.path
        )
        task = Task(task_path, disable_verification=job.config.verifier.disable)
        if job.config.agents[0].name == AgentName.PI:
            main_image = prepared_images(task.paths.environment_dir).get("main")
            if main_image is None or PINNED_IMAGE.fullmatch(main_image.image) is None:
                raise ValueError(
                    "Standalone Pi requires a prepared main image declared by digest in "
                    "environment/shellbox-images.json; build the task image with Pi before launching"
                )
            if (
                job.config.environment.type == EnvironmentType.DAYTONA
                and task.config.environment.docker_image != main_image.image
            ):
                raise ValueError("Daytona Pi task docker_image must match its prepared main image declaration")
        task_environment, verifier_environment, solution_environment = (
            resolve_env_vars(
                values,
                source=job.guest_environment,
                protected_values=job.host_capabilities.protected_values,
            )
            for values in (
                task.config.environment.env,
                {**task.config.verifier.env, **job.config.verifier.env},
                task.config.solution.env,
            )
        )
        if not job.config.environment.kwargs.get("model_endpoint") and any(
            model_api_url(values) is not None or {"OPENAI_API_KEY", "TOGETHER_API_KEY", "CUSTOM_API_KEY"} & values.keys()
            for values in (task_environment, verifier_environment, solution_environment)
        ):
            raise ValueError("Task model inputs require an explicit host judge capability before allocation")
        if task.config.environment.os != TaskOS.LINUX:
            raise ValueError("Shellbox Harbor adapters currently require Linux tasks")
        runtime_environments = (task_environment,)
        if job.config.environment.type == EnvironmentType.LOCAL:
            environment = job.config.environment
            task_environment_config = task.config.environment.model_copy(
                update={
                    name: value
                    for name in ("cpus", "memory_mb", "storage_mb", "gpus", "tpu")
                    if (value := getattr(environment, f"override_{name}")) is not None
                }
            )
            prepared = import_prepared_task(
                task_environment_config,
                task.paths.environment_dir,
                guest_environment=job.guest_environment,
                protected_values=job.host_capabilities.protected_values,
            )
            runtime_environments = tuple(container.machine.env for container in prepared.task.containers)
            validate_local_resources(
                task_environment_config,
                cpu_enforcement_policy=environment.cpu_enforcement_policy,
                memory_enforcement_policy=environment.memory_enforcement_policy,
            )
            # The storage decision runs once here, through the same check the per-trial
            # factory performs: a task that declares storage_mb without a supplied
            # disk_root fails at preflight instead of once per trial at start. The
            # requirements stay empty so the host-dependent cgroup capability check
            # remains with the per-trial factory.
            check_local_environment(
                _StoragePreflightRequirements(),
                prepared.task.primary_container.machine,
                cgroup_parent=None,
                disk_root=None if environment.kwargs.get("disk_root") is None else Path(environment.kwargs["disk_root"]),
            )
            if task.config.steps:
                raise ValueError("Prepared Shellbox environments do not yet support multi-step tasks")
        elif any((task.paths.environment_dir / name).exists() for name in COMPOSE_FILENAMES):
            raise ValueError("Compose service groups require the Shellbox local backend")
        kwargs = job.config.environment.kwargs
        task_model_relays(
            model_endpoint=kwargs.get("model_endpoint"),
            model_name=kwargs.get("model_name"),
            candidate_model_endpoint=kwargs.get("candidate_model_endpoint"),
            candidate_model_name=kwargs.get("candidate_model_name"),
            authentication=job.host_capabilities.model_authentication,
            judge_access=JudgeAccess(kwargs.get("judge_access", JudgeAccess.VERIFIER)),
            environments=runtime_environments,
        )
        if task.config.verifier.environment is not None or task.config.verifier.environment_mode == "separate":
            raise ValueError("Shellbox model capabilities currently require a shared verifier environment")


def _raw_dataset_path(document: Mapping[str, object]) -> object:
    datasets = document.get("datasets")
    if not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], Mapping):
        return None
    return datasets[0].get("path")


def _dataset_metadata(
    dataset: DatasetConfig,
    raw_path: object,
) -> _DatasetMetadata:
    if isinstance(raw_path, str) and raw_path.startswith(_HF_DATASET_PREFIX):
        raise ValueError("Harbor hf:// sources must use datasets[].name, not datasets[].path")
    if dataset.path is not None:
        if dataset.path.is_absolute():
            raise ValueError("Harbor local dataset paths must be relative to the config file")
        return _DatasetMetadata(_DatasetKind.LOCAL, str(dataset.path), None)

    assert dataset.name is not None
    revision = dataset.ref or dataset.version
    if dataset.name.startswith(_HF_DATASET_PREFIX):
        selector = dataset.name.removeprefix(_HF_DATASET_PREFIX)
        repository_parts = selector.split("/")
        if len(repository_parts) != 2 or any(not part for part in repository_parts):
            raise ValueError("Harbor hf:// dataset names must identify an org/repository")
        if dataset.version is not None:
            raise ValueError("Harbor hf:// datasets must use ref for their revision")
        return _DatasetMetadata(_DatasetKind.HUGGING_FACE, selector, revision)
    return _DatasetMetadata(_DatasetKind.HARBOR_REGISTRY, dataset.name, revision)


def _opencode_config(config: object, endpoint_url: str) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("Harbor agent opencode_config must be a mapping")
    providers = config.get("provider", {})
    if not isinstance(providers, Mapping):
        raise ValueError("Harbor OpenCode provider config must be a mapping")
    hosted_vllm = providers.get(_HOSTED_VLLM_PROVIDER, {})
    if not isinstance(hosted_vllm, Mapping):
        raise ValueError("Harbor OpenCode hosted_vllm provider config must be a mapping")
    options = hosted_vllm.get("options", {})
    if not isinstance(options, Mapping):
        raise ValueError("Harbor OpenCode hosted_vllm provider options must be a mapping")
    return {
        **config,
        "provider": {
            **providers,
            _HOSTED_VLLM_PROVIDER: {
                **hosted_vllm,
                "npm": _OPENAI_COMPATIBLE_PACKAGE,
                "name": _HOSTED_VLLM_DISPLAY_NAME,
                "options": {**options, "baseURL": endpoint_url, "apiKey": "EMPTY"},
            },
        },
    }


def _terminus_llm_call_kwargs(
    config: Mapping[str, Any] | None,
    max_output_tokens: int,
) -> dict[str, Any]:
    if config is None:
        call_kwargs: Mapping[str, Any] = {}
    elif isinstance(config, Mapping):
        call_kwargs = config
    else:
        raise ValueError("Harbor agent llm_call_kwargs must be a mapping")

    if not isinstance(max_output_tokens, int) or max_output_tokens < 1:
        raise ValueError(f"Harbor agent model_info.max_output_tokens must be positive, got {max_output_tokens!r}")
    max_tokens = call_kwargs.get(_MAX_TOKENS_KEY, max_output_tokens)
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"Harbor agent llm_call_kwargs.max_tokens must be positive, got {max_tokens!r}")
    if max_tokens > max_output_tokens:
        raise ValueError(
            f"Harbor agent llm_call_kwargs.max_tokens is {max_tokens} but model_info.max_output_tokens is only "
            f"{max_output_tokens}; lower the request limit or raise generation.max_gen_toks"
        )
    return {**call_kwargs, _MAX_TOKENS_KEY: max_tokens}


def _agent_config(
    agent: AgentConfig,
    agent_class: type[BaseAgent],
    *,
    endpoint_url: str,
    served_model: str,
    model_identity: str,
    kwargs: Mapping[str, object],
) -> AgentConfig:
    runtime_kwargs = {**kwargs, "api_base": endpoint_url}
    if agent_class.name() == AgentName.OPENCODE:
        runtime_kwargs["opencode_config"] = _opencode_config(kwargs.get("opencode_config", {}), endpoint_url)
    configured = AgentConfig.model_validate(
        {
            **agent.model_dump(mode="python"),
            "model_name": f"{_HOSTED_VLLM_PROVIDER}/{model_identity}",
            "model_alias": f"{_HOSTED_VLLM_PROVIDER}/{served_model}",
            "kwargs": runtime_kwargs,
            "env": agent.env,
        },
        extra="forbid",
    )

    return configured


def _effective_agent(agent: AgentConfig, agent_class: type[BaseAgent], overlay: RuntimeOverlay) -> AgentConfig:
    kwargs = {**overlay.model_agent_kwargs, **agent.kwargs}
    model_info = reconciled_model_info(
        overlay.model_agent_kwargs.get(MODEL_INFO_KEY),
        agent.kwargs.get(MODEL_INFO_KEY),
    )
    kwargs[MODEL_INFO_KEY] = model_info
    if agent_class.name() == AgentName.TERMINUS_2:
        kwargs[_LLM_CALL_KWARGS_KEY] = _terminus_llm_call_kwargs(
            kwargs.get(_LLM_CALL_KWARGS_KEY),
            model_info[MAX_OUTPUT_TOKENS_KEY],
        )
    installed = issubclass(agent_class, BaseInstalledAgent)
    if installed:
        kwargs["api_key"] = "EMPTY"
    configured = _agent_config(
        agent,
        agent_class,
        endpoint_url=(f"http://127.0.0.1:{CANDIDATE_MODEL_RELAY_PORT}/v1" if installed else overlay.endpoint_url),
        served_model=overlay.served_model,
        model_identity=overlay.model_identity,
        kwargs=kwargs,
    )
    if installed:
        configured = configured.model_copy(
            update={
                "env": {
                    **model_guest_credentials(configured.env),
                    "OPENAI_BASE_URL": configured.kwargs["api_base"],
                    "OPENAI_API_BASE": configured.kwargs["api_base"],
                    "OPENAI_API_KEY": "EMPTY",
                }
            }
        )
    return configured


def _stable_agent(agent: AgentConfig) -> AgentConfig:
    reconciled_model_info(None, agent.kwargs.get(MODEL_INFO_KEY))
    configured = _agent_config(
        agent,
        _agent_class(agent),
        endpoint_url=_STABLE_ENDPOINT,
        served_model=_STABLE_MODEL,
        model_identity=_STABLE_MODEL,
        kwargs=agent.kwargs,
    )
    return configured.model_copy(update={"env": agent.env})


def _dataset_with_runtime(
    dataset: DatasetConfig,
    *,
    dataset_path: str | None,
    task_limit: int | None,
) -> DatasetConfig:
    document = dataset.model_dump(mode="python")
    if dataset_path is not None:
        document.pop("name", None)
        document.pop("ref", None)
        document.pop("version", None)
        document["path"] = dataset_path
    if task_limit is not None:
        document["n_tasks"] = task_limit
    return DatasetConfig.model_validate(document, extra="forbid")


def _effective_config(config: JobConfig, overlay: RuntimeOverlay) -> JobConfig:
    if config.environment.type == EnvironmentType.LOCAL:
        _validate_prepared_policy(config)
    validate_task_environment(
        {
            name: "EMPTY"
            for declaration in _environment_declarations(config)
            for name, _ in get_required_host_vars(declaration)
        }
    )
    agent_class = _agent_class(config.agents[0])
    agent = _effective_agent(config.agents[0], agent_class, overlay)
    dataset = _dataset_with_runtime(
        config.datasets[0],
        dataset_path=overlay.dataset_path,
        task_limit=overlay.task_limit,
    )
    environment = config.environment
    if issubclass(agent_class, BaseInstalledAgent):
        if environment.type not in _MODEL_RELAY_ENVIRONMENTS:
            raise ValueError("Installed candidate model relays require the local or Daytona Shellbox backend")
        environment = environment.model_copy(
            update={
                "kwargs": {
                    **environment.kwargs,
                    "candidate_model_endpoint": overlay.endpoint_url,
                    "candidate_model_name": overlay.served_model,
                }
            }
        )
    judge = _judge_settings(config, overlay)
    verifier_env = {**config.verifier.env, **overlay.verifier_env}
    if judge is not None:
        endpoint, model_name = judge
        if environment.type not in _MODEL_RELAY_ENVIRONMENTS:
            raise ValueError("Host model relays require the local or Daytona Shellbox backend")
        environment = environment.model_copy(
            update={
                "kwargs": {
                    **environment.kwargs,
                    "model_endpoint": endpoint,
                    "model_name": model_name,
                    "judge_access": _judge_access(config),
                }
            }
        )
        guest_model_name = overlay.judge_model_identity or config.verifier.model_name or model_name
        verifier_env = model_guest_environment(verifier_env, guest_model_name)
    agent = agent.model_copy(update={"env": model_guest_credentials(agent.env)})
    effective = JobConfig.model_validate(
        {
            **dict(config),
            "job_name": overlay.job_name,
            "jobs_dir": overlay.jobs_dir,
            "agents": [agent],
            "datasets": [dataset],
            "environment": environment,
            "verifier": config.verifier.model_copy(
                update={"env": verifier_env, "model_name": overlay.judge_model_identity or config.verifier.model_name}
            ),
            "archive": ArchiveConfig(
                root=overlay.archive_root,
                dataset=overlay.archive_dataset,
            ),
        }
    )
    return effective


def _judge_access(config: JobConfig) -> JudgeAccess:
    explicit = config.environment.kwargs.get("judge_access")
    if explicit is not None:
        return JudgeAccess(explicit)
    return JudgeAccess.VERIFIER


def _environment_declarations(config: JobConfig) -> tuple[dict[str, str], ...]:
    return (*(agent.env for agent in config.agents), config.verifier.env)


def _judge_settings(config: JobConfig, overlay: RuntimeOverlay) -> tuple[str, str] | None:
    values = overlay.verifier_env or config.verifier.env
    endpoint = model_api_url(values)
    if endpoint:
        model = judge_model(values)
        if not model:
            raise ValueError("A judge endpoint requires an explicit verifier model role")
        return endpoint, model
    return None


def _judge_authentication(config: JobConfig, overlay: RuntimeOverlay, *, source: Mapping[str, str]) -> dict[str, str]:
    judge = _judge_settings(config, overlay)
    if judge is None:
        return {}
    return endpoint_authentication(judge[0], overlay.verifier_env or config.verifier.env, source=source)


def _model_authentication(
    config: JobConfig, overlay: RuntimeOverlay, *, host_environment: Mapping[str, str]
) -> dict[str, str]:
    authentication = _judge_authentication(config, overlay, source=host_environment)
    candidate_api_key = host_environment.get(CANDIDATE_API_KEY_ENV, "EMPTY")
    if overlay.endpoint_url in authentication and authentication[overlay.endpoint_url] != candidate_api_key:
        raise ValueError("Candidate and judge credentials conflict for the same host endpoint")
    authentication[overlay.endpoint_url] = candidate_api_key
    return authentication


def _model_environment(config: JobConfig) -> dict[str, str]:
    if config.environment.type not in _MODEL_RELAY_ENVIRONMENTS or not config.environment.kwargs.get("model_endpoint"):
        return {}
    model_name = config.verifier.model_name or str(config.environment.kwargs.get("model_name", _STABLE_MODEL))
    return task_model_environment(model_name)


def _stable_config(config: JobConfig) -> JobConfig:
    agent = _stable_agent(config.agents[0])
    stable = config.model_copy(
        update={
            "job_name": _STABLE_JOB_NAME,
            "jobs_dir": _STABLE_JOBS_DIR,
            "agents": [agent],
        }
    )
    return JobConfig.model_validate(stable.model_dump(mode="python"), extra="forbid")


def _normalized(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _normalized(value[key]) for key in sorted(value)}
    if isinstance(value, set | frozenset):
        members = [_normalized(member) for member in value]
        return sorted(members, key=_stable_json)
    if isinstance(value, list | tuple):
        return [_normalized(member) for member in value]
    if isinstance(value, Enum):
        return _normalized(value.value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def _stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _stable_policy_json(config: JobConfig) -> str:
    return _stable_json(_normalized(config.model_dump(mode="python")))


def _preflight_one(
    path: Path, model_agent_kwargs: Mapping[str, object], judge_model: str | None, *, host_environment: Mapping[str, str]
) -> dict[str, object]:
    document = _document(path)
    config = JobConfig.model_validate(document, extra="forbid")
    if config.tasks:
        raise ValueError("Harbor config tasks are incompatible with the shared launcher; declare one dataset")
    agent = _single_entry(config, "agents")
    dataset = _single_entry(config, "datasets")
    assert isinstance(agent, AgentConfig)
    assert isinstance(dataset, DatasetConfig)
    agent_name = _agent_class(agent).name()
    environment_name = _validate_environment(config)
    dataset_metadata = _dataset_metadata(dataset, _raw_dataset_path(document))

    stable_config = _stable_config(config)
    stable_policy_json = _stable_policy_json(stable_config)
    with tempfile.TemporaryDirectory(prefix="marin-harbor-preflight-job-") as jobs_dir:
        dataset_path = (
            str((path.parent / dataset_metadata.selector).resolve())
            if dataset_metadata.kind == _DatasetKind.LOCAL
            else None
        )
        effective = _effective_config(
            stable_config,
            RuntimeOverlay(
                job_name=_STABLE_JOB_NAME,
                jobs_dir=jobs_dir,
                dataset_path=dataset_path,
                endpoint_url=_STABLE_ENDPOINT,
                served_model=_STABLE_MODEL,
                model_identity=_STABLE_MODEL,
                task_limit=None,
                model_agent_kwargs=dict(model_agent_kwargs),
                # Validate hosted judge capabilities before serving allocates an endpoint.
                verifier_env=(
                    {"OPENAI_API_KEY": "EMPTY", "OPENAI_BASE_URL": _STABLE_ENDPOINT, "MODEL_NAME": judge_model}
                    if judge_model is not None
                    else {}
                ),
                archive_root=jobs_dir,
                archive_dataset=dataset_metadata.selector,
            ),
        )
        effective_agent = effective.agents[0]
        if agent_name == AgentName.PI:
            try:
                AgentFactory.create_agent_from_name(
                    AgentName.PI,
                    logs_dir=Path(jobs_dir) / "agent",
                    model_name=effective_agent.model_name,
                    model_alias=effective_agent.model_alias,
                    **effective_agent.kwargs,
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid hosted Pi configuration: {exc}. "
                    "Check the model YAML's agent.agent_kwargs or the Harbor policy's agents[0].kwargs; "
                    "hosted Pi requires an explicit thinking_format."
                ) from exc
        job = asyncio.run(
            Job.create(
                effective,
                host_capabilities=host_capabilities_from_environment(host_environment, model_authentication={}),
                guest_environment=_model_environment(effective),
            )
        )
        _validate_job_tasks(job)
    if len(job.benchmark_metadata) != 1:
        raise ValueError("Harbor shared launcher requires exactly one benchmark descriptor")
    infrastructure_errors = errors_by_category(ErrorCategory.INFRASTRUCTURE, categories=ERROR_CATEGORIES)
    agent_errors = errors_by_category(ErrorCategory.AGENT, categories=ERROR_CATEGORIES)
    passthrough_errors = errors_by_category(ErrorCategory.PASSTHROUGH, categories=ERROR_CATEGORIES)
    undecided_errors = (
        known_error_types(categories=ERROR_CATEGORIES) - infrastructure_errors - agent_errors - passthrough_errors
    )
    model_info = effective.agents[0].kwargs[MODEL_INFO_KEY]
    return {
        "stable_policy_json": stable_policy_json,
        "digest": f"sha256:{hashlib.sha256(stable_policy_json.encode()).hexdigest()}",
        "dataset_kind": dataset_metadata.kind,
        "dataset_selector": dataset_metadata.selector,
        "dataset_revision": dataset_metadata.revision,
        "agent": agent_name,
        "environment": environment_name,
        "verifier_env_keys": sorted(
            {
                name
                for declaration in _environment_declarations(config)
                for name, default in get_required_host_vars(declaration)
                if default is None
            }
        ),
        "error_taxonomy": {
            "infrastructure": sorted(infrastructure_errors),
            "agent": sorted(agent_errors),
            "passthrough": sorted(passthrough_errors),
            "undecided": sorted(undecided_errors),
        },
        "max_input_tokens": model_info[MAX_INPUT_TOKENS_KEY],
        "max_output_tokens": model_info[MAX_OUTPUT_TOKENS_KEY],
        "benchmark_metadata": job.benchmark_metadata[0].model_dump(mode="json"),
        "trials_per_task": config.n_attempts * len(config.agents),
    }


def _preflight(request_path: Path, *, host_environment: Mapping[str, str]) -> None:
    requests = json.loads(request_path.read_text())
    if not isinstance(requests, list):
        raise ValueError("Harbor preflight request must be a list")
    results: list[dict[str, object]] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise ValueError("Harbor preflight request entries must be objects")
        path = request.get("path")
        model_agent_kwargs = request.get("model_agent_kwargs", {})
        judge_model = request["judge_model"]
        if not isinstance(path, str):
            raise ValueError("Harbor preflight request path must be a string")
        if not isinstance(model_agent_kwargs, Mapping):
            raise ValueError("Harbor preflight model agent kwargs must be a mapping")
        if judge_model is not None and not isinstance(judge_model, str):
            raise ValueError("Harbor preflight judge model must be a string or null")
        results.append(_preflight_one(Path(path), model_agent_kwargs, judge_model, host_environment=host_environment))
    sys.stdout.write(json.dumps(results, ensure_ascii=False, separators=(",", ":")))


async def _snapshot_specs(config: JobConfig, overlay: RuntimeOverlay | None) -> list[dict[str, Any]]:
    """Resolve a job's effective Daytona snapshot requests without allocating sandboxes.

    The config passes through the same launcher-contract validation and runtime
    overlay that ``run`` applies, so the preflight resolves the task set the run
    actually launches.
    """
    if config.environment.type is not EnvironmentType.DAYTONA:
        raise ValueError("Snapshot specs require the daytona environment")
    config = effective_job_config(config, overlay)
    requests: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="marin-harbor-snapshot-specs-") as jobs_dir:
        trial_paths = TrialPaths(Path(jobs_dir) / "trial")
        for task_config in await Job.resolve_task_configs(config):
            task = await load_task(
                task_config,
                disable_verification=config.verifier.disable or config.verifier.import_path is not None,
            )
            environment = EnvironmentFactory.create_environment_from_config(
                config=config.environment,
                environment_dir=task.paths.environment_dir,
                environment_name=task.short_name,
                session_id="snapshot-specs",
                trial_paths=trial_paths,
                task_env_config=task.config.environment,
                # Preflight never allocates a sandbox, so it needs no provider
                # credentials; the adapter builds its client lazily.
                host_capabilities=HostCapabilities(),
                guest_environment={},
            )
            assert isinstance(environment, DaytonaEnvironment)
            request = environment.snapshot_request()
            requests[request.name] = request.as_dict()
    return list(requests.values())


async def _run(config: JobConfig, *, host_capabilities: HostCapabilities) -> None:
    job = await Job.create(config, host_capabilities=host_capabilities, guest_environment=_model_environment(config))
    _validate_job_tasks(job)
    await job.run()


def effective_job_config(policy: JobConfig, overlay: RuntimeOverlay | None = None) -> JobConfig:
    """Apply a parsed Marin overlay to the stable policy and validate the job."""
    if policy.tasks or len(policy.agents) != 1 or len(policy.datasets) != 1:
        raise ValueError("Harbor stable policy violates the shared launcher contract")
    if overlay is None:
        return policy
    return _effective_config(policy, overlay)


def _diagnostic(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return exc.json(include_url=False, include_input=False)
    return str(exc)


def main() -> None:
    host_environment = dict(os.environ)
    try:
        # Harbor uses UPath directly, so configure its filesystem credentials
        # before parsing remote job paths or starting artifact writers.
        fsspec.config.conf.setdefault("s3", {}).update(s3_credential_options())
        command = sys.argv[1]
        if command == "preflight":
            _preflight(Path(sys.argv[2]), host_environment=host_environment)
            return
        if command not in {"run", "snapshot-specs"}:
            raise ValueError(f"unknown command {command!r}")
        if command == "snapshot-specs":
            config = JobConfig.model_validate(_document(Path(sys.argv[2])), extra="forbid")
            overlay = RuntimeOverlay.model_validate_json(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
            specs = asyncio.run(_snapshot_specs(config, overlay))
            sys.stdout.write(json.dumps(specs, ensure_ascii=False, separators=(",", ":")))
            return
        policy = JobConfig.model_validate_json(Path(sys.argv[2]).read_text(), extra="forbid")
        overlay = RuntimeOverlay.model_validate_json(Path(sys.argv[3]).read_text())
        config = effective_job_config(policy, overlay)
        capabilities = host_capabilities_from_environment(
            host_environment,
            model_authentication=_model_authentication(policy, overlay, host_environment=host_environment),
        )
    except (IndexError, json.JSONDecodeError, OSError, TypeError, ValueError, ValidationError) as exc:
        print(_diagnostic(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    asyncio.run(_run(config, host_capabilities=capabilities))


if __name__ == "__main__":
    main()
