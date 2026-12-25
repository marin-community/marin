# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical Iris launch contract for Atlas v2 stage waves."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from iris.cli.connect import connect_controller
from iris.cli.job import add_standard_env_vars, build_job_constraints, build_resources
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec
from iris.rpc import job_pb2
from rigging.secrets import SecretBehavior
from shellbox.deployment import DAYTONA_EGRESS

DEFAULT_IRIS_CLUSTER = "marin"
DEFAULT_TARGET_CLUSTER = "cw-us-east-02a"
ATLAS_WAVE_CONTAINER_PROFILE = "container_profile_userns"
ATLAS_WAVE_EGRESS_POLICY = "egress_policy_allowlist"
ATLAS_WAVE_SECRET_BEHAVIOR = "isolate"
ATLAS_WAVE_SECRET_REFS: tuple[str, ...] = (
    "secret/tasks/users/me/daytona",
    "secret/tasks/users/me/hf",
    "secret/tasks/users/me/evals",
)
ATLAS_WAVE_EGRESS_ALLOWLIST: tuple[str, ...] = (
    *DAYTONA_EGRESS,
    "api.daytona.io:443",
    "*.daytona.io:443",
    "app.daytona.io:443",
    "proxy.app.daytona.io:443",
    "*.app.daytona.io:443",
    "huggingface.co:443",
    "*.huggingface.co:443",
    "hf.co:443",
    "*.hf.co:443",
    "*.xethub.hf.co:443",
    "github.com:443",
    "codeload.github.com:443",
    "pypi.org:443",
    "files.pythonhosted.org:443",
    "auth.docker.io:443",
    "registry-1.docker.io:443",
    "api.together.xyz:443",
)
DEFAULT_ATLAS_WAVE_CPU = 16
DEFAULT_ATLAS_WAVE_MEMORY = "64GB"
DEFAULT_ATLAS_WAVE_DISK = "200GB"
ATLAS_WAVE_EXTRAS: tuple[str, ...] = ("daytona",)


@dataclass(frozen=True)
class WaveLaunchSpec:
    """Iris job contract shared by every Atlas v2 stage wave."""

    job_name: str
    command: tuple[str, ...]
    target_cluster: str = DEFAULT_TARGET_CLUSTER
    container_profile: str = ATLAS_WAVE_CONTAINER_PROFILE
    egress_policy: str = ATLAS_WAVE_EGRESS_POLICY
    egress_allow: tuple[str, ...] = ATLAS_WAVE_EGRESS_ALLOWLIST
    secret_behavior: str = ATLAS_WAVE_SECRET_BEHAVIOR
    secret_refs: tuple[str, ...] = ATLAS_WAVE_SECRET_REFS
    no_wait: bool = True
    cpu: float = DEFAULT_ATLAS_WAVE_CPU
    memory: str = DEFAULT_ATLAS_WAVE_MEMORY
    disk: str = DEFAULT_ATLAS_WAVE_DISK
    extras: tuple[str, ...] = ATLAS_WAVE_EXTRAS
    env_vars: Mapping[str, str] | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        if any("hf-write" in ref for ref in self.secret_refs):
            raise ValueError("Atlas stage waves never receive the HF write secret")


@dataclass(frozen=True)
class WaveSubmission:
    """Submitted Iris job identity returned to the launcher."""

    job_id: str
    dashboard_url: str | None


def build_wave_launch_spec(
    *,
    job_name: str,
    command: Sequence[str],
    target_cluster: str = DEFAULT_TARGET_CLUSTER,
    cpu: float = DEFAULT_ATLAS_WAVE_CPU,
    memory: str = DEFAULT_ATLAS_WAVE_MEMORY,
    disk: str = DEFAULT_ATLAS_WAVE_DISK,
    extras: Sequence[str] = ATLAS_WAVE_EXTRAS,
    env_vars: Mapping[str, str] | None = None,
    description: str | None = None,
) -> WaveLaunchSpec:
    """Build the canonical Atlas stage-wave launch spec with fixed safety contract."""
    if not job_name.strip():
        raise ValueError("job_name must not be empty")
    if not command:
        raise ValueError("command must not be empty")
    if not target_cluster.strip():
        raise ValueError("target_cluster must not be empty")
    return WaveLaunchSpec(
        job_name=job_name,
        command=tuple(command),
        target_cluster=target_cluster,
        cpu=cpu,
        memory=memory,
        disk=disk,
        extras=tuple(extras),
        env_vars=dict(env_vars) if env_vars else None,
        description=description,
    )


def submit_wave_launch(
    spec: WaveLaunchSpec,
    *,
    iris_cluster: str = DEFAULT_IRIS_CLUSTER,
    workspace: Path | None = None,
) -> WaveSubmission:
    """Submit `spec` through the federation hub without waiting for completion."""
    if not spec.no_wait:
        raise ValueError("Atlas stage waves are always submitted non-blocking")
    resources = build_resources(tpu=None, gpu=None, cpu=spec.cpu, memory=spec.memory, disk=spec.disk)
    constraints = build_job_constraints(
        resources_proto=resources.to_proto(),
        tpu_variants=[],
        replicas=1,
        target_cluster=spec.target_cluster,
    )
    environment = EnvironmentSpec(
        env_vars=add_standard_env_vars(dict(spec.env_vars or {})),
        secret_behavior=SecretBehavior[spec.secret_behavior.upper()],
        secret_refs=spec.secret_refs,
        extras=list(spec.extras),
    )
    with connect_controller(cluster_name=iris_cluster) as endpoint:
        dashboard_origin = endpoint.config.dashboard_url if endpoint.config is not None else ""
        with IrisClient.remote(
            endpoint.url,
            workspace=workspace or Path.cwd(),
            credentials=endpoint.credentials,
        ) as client:
            job = client.submit(
                entrypoint=Entrypoint.from_command(*spec.command),
                name=spec.job_name,
                resources=resources,
                environment=environment,
                constraints=constraints,
                container_profile=job_pb2.ContainerProfile.Value(spec.container_profile.upper()),
                egress_policy=job_pb2.EgressPolicy.Value(spec.egress_policy.upper()),
                egress_allow=spec.egress_allow,
                priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
                description=spec.description,
            )
    job_id = str(job.job_id)
    dashboard_url = job.job_id.dashboard_url(dashboard_origin) if dashboard_origin else None
    return WaveSubmission(job_id=job_id, dashboard_url=dashboard_url)
