# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Experiment entry point that submits validated RL artifact graphs to Iris."""

from __future__ import annotations

import dataclasses
import functools
import os
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, overload

import click
from fray.iris_backend import FrayIrisClient
from fray.types import Entrypoint, JobRequest, JobTags, ResourceConfig, create_environment
from iris.cli.connect import open_iris_client
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import JobCategory, JobName
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from rigging.config_discovery import find_project_root
from rigging.redaction import is_credential_env_var
from rigging.secrets import SecretBehavior, list_secret_names, require_secret
from rigging.timing import Duration

from marin.execution.lazy import ArtifactStep, run
from marin.execution.remote import sanitize_job_name
from marin.experiment.cli import BuildResult, build_options_with_runner, graph_handles
from marin.rl.skyrl import IrisSkyRLExecution, skyrl_execution

_COORDINATOR_CPU = 4
_COORDINATOR_MEMORY = "16GB"
_COORDINATOR_DISK = "64GB"
_COORDINATOR_GRAPH_ENV = "MARIN_RL_COORDINATOR_GRAPH"
# Iris tracking category of the RL coordinator and, by inheritance, its SkyRL job.
TRACKING_CATEGORY = JobCategory.RL
RUN_INDEX_ENV = "MARIN_RL_RUN_INDEX"
CONTROL_COHORT_ENV = "MARIN_RL_CONTROL_COHORT"
CACHED_ATTEMPTS_ENV = "MARIN_RL_CACHED_ATTEMPTS"
_COORDINATOR_ENV_VARS = (
    RUN_INDEX_ENV,
    CONTROL_COHORT_ENV,
    CACHED_ATTEMPTS_ENV,
    "GIT_COMMIT",
    "DAYTONA_API_KEY",
    "DAYTONA_RL_API_KEY",
    "DAYTONA_EVAL_API_KEY",
    "TOGETHER_API_KEY",
)


@dataclass(frozen=True)
class _IrisSubmissionRoute:
    cluster_config: str
    target_cluster: str | None
    priority: str
    timeout_hours: int | None
    container_profile: job_pb2.ContainerProfile | None


class _CoordinatorRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    required_env_vars: tuple[str, ...]
    forward_env: tuple[str, ...]


_COORDINATOR_GRAPH = TypeAdapter(tuple[_CoordinatorRun, ...])


def _coordinator_graph(handles: list[ArtifactStep]) -> tuple[_CoordinatorRun, ...]:
    return tuple(
        _CoordinatorRun(
            name=step.name,
            version=step.version,
            forward_env=(
                tuple(sorted(set(step.run.keywords.get("forward_env", ())))) if isinstance(step.run, partial) else ()
            ),
            required_env_vars=tuple(sorted(set(execution.required_env_vars))),
        )
        for step in graph_handles(handles)
        if (execution := skyrl_execution(step)) is not None
    )


def validate_coordinator_graph(handles: list[ArtifactStep]) -> None:
    """Refuse a re-entered graph whose run identities or forwarded environment names differ."""
    payload = os.environ.get(_COORDINATOR_GRAPH_ENV)
    if payload is None:
        raise click.UsageError("submitted RL graph identity is missing from the coordinator")
    try:
        submitted = _COORDINATOR_GRAPH.validate_json(payload, strict=True)
    except ValidationError as error:
        raise click.UsageError("submitted RL graph identity is malformed") from error
    rebuilt = _coordinator_graph(handles)
    if rebuilt != submitted:
        raise click.UsageError(
            "coordinator rebuilt a different RL graph: "
            f"submitted={payload}, rebuilt={_COORDINATOR_GRAPH.dump_json(rebuilt).decode()}"
        )


def _module_name(module: ModuleType) -> str:
    spec = module.__spec__
    if spec is not None and spec.name is not None:
        return spec.name
    if module.__name__ != "__main__":
        return module.__name__
    raise ValueError("RL experiment main must be defined in an importable Python module")


def _skyrl_executions(handles: list[ArtifactStep]) -> tuple[IrisSkyRLExecution, ...]:
    executions = {execution for handle in graph_handles(handles) if (execution := skyrl_execution(handle)) is not None}
    if not executions:
        raise ValueError("RL experiment did not construct a SkyRL artifact step")
    return tuple(executions)


def submission_route(executions: tuple[IrisSkyRLExecution, ...]) -> _IrisSubmissionRoute:
    """Return the one Iris route and priority that every execution shares; raise ValueError otherwise."""
    routes = {
        (
            execution.parent_cluster_config or execution.cluster_config,
            execution.target_cluster,
            execution.container_profile,
        )
        for execution in executions
    }
    if len(routes) != 1:
        raise ValueError(f"one RL main cannot submit through multiple Iris routes: {sorted(routes, key=repr)!r}")
    priorities = {execution.priority for execution in executions}
    if len(priorities) != 1:
        raise ValueError(f"one RL main cannot use multiple coordinator priorities: {sorted(priorities)!r}")
    cluster_config, target_cluster, container_profile = routes.pop()
    timeouts = [execution.coordinator_timeout_hours for execution in executions]
    timeout_hours = max(hours for hours in timeouts if hours is not None) if None not in timeouts else None
    return _IrisSubmissionRoute(
        cluster_config=cluster_config,
        target_cluster=target_cluster,
        priority=priorities.pop(),
        timeout_hours=timeout_hours,
        container_profile=container_profile,
    )


def _coordinator_request(
    handles: list[ArtifactStep],
    module_name: str,
    argv: tuple[str, ...],
    workspace: Path,
    env_vars: Mapping[str, str],
    tags: JobTags,
    description: str | None,
    *,
    required_secrets: tuple[str, ...] = (),
    secret_refs: Sequence[str] = (),
) -> tuple[str, JobRequest]:
    executions = _skyrl_executions(handles)
    names = set(_COORDINATOR_ENV_VARS).intersection(env_vars)
    for execution in executions:
        names.update(execution.required_env_vars)
    if secret_refs:
        secrets: dict[str, str] = {}
        selected_env = {
            name: env_vars[name]
            for name in sorted(names)
            if name in env_vars and not is_credential_env_var(name, env_vars[name])
        }
        secret_behavior = SecretBehavior.ISOLATE
    else:
        mounted = names.intersection(list_secret_names()) | set(required_secrets)
        secrets = {name: require_secret(name) for name in mounted}
        selected_env = {}
        for name in sorted(names - mounted):
            value = env_vars[name]
            if is_credential_env_var(name, value):
                secrets[name] = value
            else:
                selected_env[name] = value
        secret_behavior = SecretBehavior.INHERIT
    selected_env[_COORDINATOR_GRAPH_ENV] = _COORDINATOR_GRAPH.dump_json(_coordinator_graph(handles)).decode()
    route = submission_route(executions)
    terminal = graph_handles(handles)[-1]
    job_name = sanitize_job_name(f"{terminal.name}-{terminal.version}-coordinator-{uuid.uuid4().hex[:8]}")
    request = JobRequest(
        name=job_name,
        entrypoint=Entrypoint.from_binary(
            "python",
            ["-m", module_name, *argv],
        ),
        resources=ResourceConfig.with_cpu(
            cpu=_COORDINATOR_CPU,
            ram=_COORDINATOR_MEMORY,
            disk=_COORDINATOR_DISK,
            target_cluster=route.target_cluster,
            container_profile=(
                job_pb2.ContainerProfile.Name(route.container_profile) if route.container_profile is not None else None
            ),
        ),
        environment=create_environment(
            workspace=str(workspace),
            env_vars=selected_env,
            secrets=secrets,
            secret_refs=list(secret_refs),
            secret_behavior=secret_behavior,
            extras=["cpu"],
        ),
        priority=priority_band_value(route.priority),
        timeout=Duration.from_hours(route.timeout_hours) if route.timeout_hours is not None else None,
        tags=tags,
        description=description,
    )
    return route.cluster_config, request


def submit_or_run(
    module_name: str,
    handles: list[ArtifactStep],
    max_concurrent: int,
    coordinator_env: Mapping[str, str],
    *,
    argv: tuple[str, ...],
    tags: JobTags,
    description: str | None,
    default_category: str = TRACKING_CATEGORY,
    required_secrets: tuple[str, ...] = (),
    secret_refs: Sequence[str] = (),
) -> JobName | None:
    """Run the graph in-job, or submit it and return the coordinator's ID.

    ``tags`` and ``description`` are the launcher's flags. The coordinator is submitted with them,
    with ``default_category`` where no category was given; the SkyRL job it starts inherits the tags.

    Run inside an Iris job, the graph runs in place and no job is submitted, so its jobs take the
    enclosing job's tags. The coordinator re-enters this way with the launcher's own arguments, and
    its flags are then already on the job. Any other job that passes a tag or a description is
    refused, because nothing would carry it.
    """
    if get_job_info() is not None:
        if _COORDINATOR_GRAPH_ENV in os.environ:
            validate_coordinator_graph(handles)
        elif tags != JobTags() or description is not None:
            raise click.UsageError(
                "--tracking-category, --tracking-gh-issue and --description set the coordinator job this "
                "launcher submits. Inside an Iris job it runs the graph in place and they would be ignored: "
                "remove them, or launch from outside the job."
            )
        run(*handles, max_concurrent=max_concurrent)
        return None

    workspace = find_project_root()
    cluster_config, request = _coordinator_request(
        handles,
        module_name,
        argv,
        workspace,
        coordinator_env,
        dataclasses.replace(tags, category=tags.category or default_category),
        description,
        required_secrets=required_secrets,
        secret_refs=secret_refs,
    )
    with open_iris_client(config_file=Path(cluster_config), workspace=workspace) as iris_client:
        handle = FrayIrisClient.from_iris_client(iris_client).submit(request, adopt_existing=False)
    click.echo(f"submitted RL coordinator {handle.job_id} ({request.name}) via {cluster_config}")
    return JobName.from_wire(handle.job_id)


@overload
def rl_build_options(fn: Callable[..., BuildResult]) -> Callable[..., None]: ...


@overload
def rl_build_options(*, tracking_category: str) -> Callable[[Callable[..., BuildResult]], Callable[..., None]]: ...


def rl_build_options(
    fn: Callable[..., BuildResult] | None = None, *, tracking_category: str = TRACKING_CATEGORY
) -> Callable[..., None] | Callable[[Callable[..., BuildResult]], Callable[..., None]]:
    """Build and validate an RL graph, then run it in or submit it to Iris.

    ``tracking_category`` is the coordinator's Iris tracking category: ``rl`` by default,
    or the launcher's own kind of work, such as ``evaluation``, when that is not RL. A
    ``--tracking-category`` on the command line takes its place.
    """

    def decorate(f: Callable[..., BuildResult]) -> Callable[..., None]:
        def runner(handles: list[ArtifactStep], max_concurrent: int, tags: JobTags, description: str | None) -> None:
            secret_refs = tuple(click.get_current_context().params.get("secret_refs") or ())
            # Spawn workers import the main module before registering its module spec.
            module_name = _module_name(sys.modules[f.__module__])
            submit_or_run(
                module_name,
                handles,
                max_concurrent,
                os.environ,
                argv=tuple(sys.argv[1:]),
                tags=tags,
                description=description,
                default_category=tracking_category,
                secret_refs=secret_refs,
            )

        @functools.wraps(f)
        def wrapped(*args: Any, secret_refs: tuple[str, ...] = (), **kwargs: Any) -> BuildResult:
            del secret_refs
            return f(*args, **kwargs)

        return click.option(
            "--secret-ref",
            "secret_refs",
            multiple=True,
            help="OpenBao KV v2 secret ref to fetch at coordinator startup with SecretBehavior.ISOLATE "
            "(for example --secret-ref secret/tasks/users/me/wandb). Repeatable.",
        )(build_options_with_runner(wrapped, runner))

    if fn is not None:
        return decorate(fn)
    return decorate
