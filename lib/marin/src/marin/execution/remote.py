# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decorator for marking step functions for remote execution via Fray.

Without ``@remote``, steps run locally in-thread. With ``@remote``, they are
submitted as Fray jobs with the specified resources.

Usage::

    @remote
    def tokenize(...): ...          # CPU defaults

    @remote(resources=ResourceConfig.with_tpu("v4-128"))
    def train(...): ...             # explicit resources
"""

import dataclasses
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, ParamSpec, TypeVar, overload

from fray.current_client import current_client
from fray.types import Entrypoint, JobRequest, JobTags, ResourceConfig, create_environment
from rigging.timing import Duration

from marin.training.run_environment import dependency_groups_for_resources

P = ParamSpec("P")
R = TypeVar("R")

DEFAULT_JOB_NAME = "remote_job"


def sanitize_job_name(name: str) -> str:
    """Ensure job names are compatible with Iris and Docker image tags."""
    sanitized = re.sub(r"[^a-z0-9_.-]+", "-", name.lower())
    sanitized = sanitized.strip("-.")
    return sanitized or DEFAULT_JOB_NAME


@dataclass(frozen=True)
class RemoteCallable(Generic[P, R]):
    """A callable wrapper that submits its function to Fray when called.

    Carries Fray-specific execution config: resources, environment variables,
    and pip dependency groups. When called, submits the wrapped function to
    Fray and blocks until completion.
    """

    fn: Callable[P, R]
    resources: ResourceConfig
    env_vars: dict[str, str] = field(default_factory=dict)
    pip_dependency_groups: list[str] | None = None
    pip_packages: list[str] | None = None
    name: str | None = None
    # Fray retry policy for the submitted job. The defaults fail the job on its first task failure, which also
    # ends a multi-host training whose sibling was preempted; raise both to resume such runs from checkpoint.
    max_retries_failure: int = 0
    max_task_failures: int = 0
    timeout: Duration | None = None
    # Iris job tags for the submitted job; None leaves them to the parent's.
    tags: JobTags | None = None

    def named(self, name: str) -> "RemoteCallable":
        """Noop if already has a name. Otherwise use provided name."""
        if self.name:
            return self
        return dataclasses.replace(self, name=name)

    # TODO: JobHandle doesn't have this option now, but we could make this return the R
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        """Submit fn to Fray and block until completion."""

        if self.name:
            name = self.name
        else:
            fn_name = getattr(self.fn, "__name__", None) or DEFAULT_JOB_NAME
            name = f"{fn_name}-{uuid.uuid4().hex[:8]}"
        c = current_client()
        dependency_groups = dependency_groups_for_resources(self.resources, self.pip_dependency_groups)
        handle = c.submit(
            JobRequest(
                name=sanitize_job_name(name),
                entrypoint=Entrypoint.from_callable(lambda: self.fn(*args, **kwargs)),
                resources=self.resources,
                timeout=self.timeout,
                tags=self.tags,
                environment=create_environment(
                    extras=dependency_groups,
                    pip_packages=self.pip_packages,
                    env_vars=self.env_vars,
                ),
                max_retries_failure=self.max_retries_failure,
                max_task_failures=self.max_task_failures,
            )
        )
        handle.wait(raise_on_failure=True)


@overload
def remote(
    fn: Callable[P, R],
    *,
    name: str | None = None,
    resources: ResourceConfig | None = None,
    env_vars: dict[str, str] | None = None,
    pip_dependency_groups: list[str] | None = None,
    pip_packages: list[str] | None = None,
    max_retries_failure: int = 0,
    max_task_failures: int = 0,
    timeout: Duration | None = None,
    tags: JobTags | None = None,
) -> RemoteCallable[P, R]: ...


@overload
def remote(
    *,
    name: str | None = None,
    resources: ResourceConfig | None = None,
    env_vars: dict[str, str] | None = None,
    pip_dependency_groups: list[str] | None = None,
    pip_packages: list[str] | None = None,
    max_retries_failure: int = 0,
    max_task_failures: int = 0,
    timeout: Duration | None = None,
    tags: JobTags | None = None,
) -> Callable[[Callable[P, R]], RemoteCallable[P, R]]: ...


def remote(
    fn: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    resources: ResourceConfig | None = None,
    env_vars: dict[str, str] | None = None,
    pip_dependency_groups: list[str] | None = None,
    pip_packages: list[str] | None = None,
    max_retries_failure: int = 0,
    max_task_failures: int = 0,
    timeout: Duration | None = None,
    tags: JobTags | None = None,
) -> RemoteCallable[P, R] | Callable[[Callable[P, R]], RemoteCallable[P, R]]:
    """Mark a step function for remote execution via Fray.

    When applied without arguments (``@remote``), the function will run with
    default CPU resources. When called with ``resources=``, the supplied
    ``ResourceConfig`` is used instead.
    """
    if resources is None:
        resources = ResourceConfig.with_cpu()

    def decorator(f: Callable[P, R]) -> RemoteCallable[P, R]:
        return RemoteCallable(
            fn=f,
            resources=resources,
            env_vars=env_vars or {},
            pip_dependency_groups=pip_dependency_groups,
            pip_packages=pip_packages,
            name=name,
            max_retries_failure=max_retries_failure,
            max_task_failures=max_task_failures,
            timeout=timeout,
            tags=tags,
        )

    if fn is not None:
        return decorator(fn)
    return decorator
