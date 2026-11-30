# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve inherited job inputs before building a submission request."""

from rigging.secrets import SecretBehavior, forwarded_secrets

from iris.cluster.client.job_info import JobInfo
from iris.cluster.constraints import (
    Constraint,
    WellKnownAttribute,
    is_any_region_marker,
    merge_constraints,
    region_constraint,
)
from iris.cluster.types import EnvironmentSpec
from iris.rpc import job_pb2


def prepared_environment(
    environment: EnvironmentSpec | None, parent: JobInfo | None, profile: job_pb2.ContainerProfile
) -> job_pb2.EnvironmentConfig:
    """Resolve parent setup and explicit secret inheritance for one request."""
    sandboxed = profile == job_pb2.CONTAINER_PROFILE_SANDBOX
    if parent is not None:
        inherited = dict(parent.env) if not sandboxed else {}
        child_env = {**inherited, **(environment.env_vars or {})} if environment else inherited
        parent_setup = parent.setup_scripts if not sandboxed else None
        if environment:
            child_owns_setup = (
                environment.setup_scripts is not None
                or environment.extras
                or environment.pip_packages
                or environment.sync_packages
            )
            environment = EnvironmentSpec(
                pip_packages=environment.pip_packages,
                env_vars=child_env,
                extras=environment.extras,
                setup_scripts=environment.setup_scripts if child_owns_setup else parent_setup,
                sync_packages=environment.sync_packages,
                secrets=environment.secrets,
                secret_behavior=environment.secret_behavior,
            )
        else:
            environment = EnvironmentSpec(env_vars=child_env, setup_scripts=parent_setup)
    environment = environment or EnvironmentSpec()
    if sandboxed:
        return environment.to_sandbox_proto()
    result = environment.to_proto()
    if environment.secret_behavior == SecretBehavior.INHERIT:
        supplied = set(result.secrets) | set(result.env_vars)
        result.secrets.update(forwarded_secrets(exclude=supplied))
    return result


def prepared_constraints(constraints: list[Constraint] | None, parent: JobInfo | None) -> list[job_pb2.Constraint]:
    """Resolve parent placement, respecting explicit region overrides."""
    if parent is not None:
        inherited = list(parent.constraints)
        if constraints is None:
            constraints = inherited
        elif constraints:
            constraints = merge_constraints(inherited, constraints)
        if parent.worker_region and not any(c.key == WellKnownAttribute.REGION for c in constraints):
            constraints = [*constraints, region_constraint([parent.worker_region])]
    return [c.to_proto() for c in constraints or [] if not is_any_region_marker(c)]
