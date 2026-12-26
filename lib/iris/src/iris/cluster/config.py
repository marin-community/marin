# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris cluster configuration schema, loading, and serialization.

This module is *pure configuration*: it parses YAML into validated pydantic
models, applies defaults, and serializes models back to YAML/JSON-friendly
dicts. It deliberately imports nothing from the backends, controller, or
autoscaler — turning a parsed config into live objects (providers, backends,
controllers) is the job of :mod:`iris.cluster.composer`.

The model field names are the canonical wire names. Human-authored YAML may use
a few friendly spellings (``cpu``/``ram``/``disk`` under ``resources``,
``on-demand`` for capacity type, ``platform: {local:}`` for oneof selection);
these are normalized at the parse boundary.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import logging
import os
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, field_validator, model_validator
from rigging.cw_oidc import (
    DEFAULT_CW_OBJECT_ENDPOINT,
    DEFAULT_CW_ORG_ID,
    DEFAULT_CW_TTL_SECONDS,
    DEFAULT_K8S_SA_TOKEN_PATH,
)
from rigging.openbao import validate_openbao_addr
from rigging.openbao_secrets import validate_secret_group
from rigging.port_lease import DYNAMIC_TCP_PORTS
from rigging.secrets import (
    as_secret_spec,
    is_secret_reference,
    resolve_secret_spec,
)
from rigging.timing import Duration

from iris.cluster.egress import parse_egress_rules
from iris.cluster.platforms.k8s.constants import DEFAULT_SANDBOX_RUNTIME_CLASS
from iris.cluster.platforms.k8s.coreweave_topology import TopologyMode
from iris.cluster.secrets import validate_task_credentials
from iris.cluster.tpu_topology import TPU_FAMILY_VARIANT_PREFIX, get_tpu_topology, tpu_variant_name
from iris.cluster.types import (
    AUTO_DEVICE_VARIANT,
    DEFAULT_USER_BUDGET_LIMIT,
    DEFAULT_USER_BUDGET_MAX_BAND,
    LOCAL_CLUSTER,
    AcceleratorType,
    CapacityType,
    GcpSliceMode,
    WellKnownAttribute,
    availability_key,
    parse_memory_string,
)
from iris.rpc import job_pb2

logger = logging.getLogger(__name__)

DEFAULT_PRIORITY = 100
DOCKER_WORKER_RUNTIME = "docker"
KUBERNETES_WORKER_RUNTIME = "kubernetes"

_COREWEAVE_TOPOLOGY_LABEL_PREFIXES = (
    "backend.coreweave.cloud/",
    "ib.coreweave.cloud/",
    "node.coreweave.cloud/",
)


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------


def _coerce_duration(value: Any) -> Duration:
    if isinstance(value, Duration):
        return value
    if isinstance(value, Mapping):
        if "milliseconds" in value:
            return Duration(int(value["milliseconds"]))
        if "seconds" in value:
            return Duration.from_seconds(float(value["seconds"]))
        raise ValueError(f"duration mapping must set 'milliseconds' or 'seconds', got {dict(value)!r}")
    if isinstance(value, bool):
        raise ValueError("duration cannot be a bool")
    if isinstance(value, (int, float)):
        return Duration(int(value))
    raise ValueError(f"cannot parse duration from {value!r}")


def _dump_duration(value: Duration) -> dict[str, int]:
    return {"milliseconds": value.to_ms()}


DurationField = Annotated[
    Duration,
    BeforeValidator(_coerce_duration),
    PlainSerializer(_dump_duration, return_type=dict, when_used="always"),
]


def _coerce_capacity_type(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower().replace("-", "_")
    return value


def _coerce_priority_band(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("max_band cannot be a bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        name = value if value.startswith("PRIORITY_BAND_") else f"PRIORITY_BAND_{value.upper()}"
        return job_pb2.PriorityBand.Value(name)
    raise ValueError(f"cannot parse priority band from {value!r}")


CapacityTypeField = Annotated[CapacityType, BeforeValidator(_coerce_capacity_type)]
PriorityBandField = Annotated[int, BeforeValidator(_coerce_priority_band)]


class SecretRef:
    """Marker carried in a field's ``Annotated`` metadata tagging it a secret reference.

    An explicit marker, deliberately not the ``is_sensitive_key_name`` name
    heuristic (which misses ``signing_key`` and matches the whole non-secret
    ``auth`` block). Only fields typed :data:`SecretRefSpec` are resolved at the
    controller runtime (:func:`resolve_config_secrets`) and guarded against being
    inlined into a rendered deploy artifact (:func:`assert_no_inlined_secrets`).
    """


# A secret-bearing config field: a Rigging source reference or an ordered list
# of references (first-present-wins). Empty means
# unset. Marked with :class:`SecretRef` so the resolver / render guard find it.
SecretRefSpec = Annotated[str | tuple[str, ...], SecretRef()]


def _normalize_oneof(data: Any, keys: tuple[str, ...]) -> Any:
    """Normalize a former-protobuf ``oneof`` group on raw input.

    Two responsibilities that together reproduce protobuf ``oneof`` semantics:

    - PyYAML parses ``platform:\n  local:`` as ``{"platform": {"local": None}}``;
      a selected empty arm's ``None`` becomes ``{}`` so the sub-model is built.
    - At most one arm may be present. Setting two (e.g. ``gcp:`` and ``manual:``)
      is rejected rather than silently resolving to the first present arm.

    Selection is by key *presence*: an unselected arm is absent, not ``None``.
    Config serialization uses ``exclude_none`` (see :func:`config_to_dict`), so a
    ``model_dump`` round-trip never reintroduces the unselected arms. Zero arms
    is permitted; downstream validators require a selection where one is needed.
    """
    if not isinstance(data, Mapping):
        return data
    out = dict(data)
    selected = [key for key in keys if key in out]
    if len(selected) > 1:
        raise ValueError(f"at most one of {{{', '.join(keys)}}} may be set, got {', '.join(selected)}")
    for key in selected:
        if out[key] is None:
            out[key] = {}
    return out


class _Config(BaseModel):
    """Base for all config models: reject unknown keys, allow Duration."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class _OneofConfig(_Config):
    """Base for configs translating a protobuf ``oneof``: at most one arm field is set.

    Subclasses list their mutually-exclusive arm fields in ``_ONEOF_ARMS``. A shared
    before-validator enforces at-most-one selection (and expands a selected null arm to
    ``{}``); ``_selected_arm`` reports which arm is set. Subclasses expose it under a
    domain name (``platform_kind``/``controller_kind``/``provider_kind``).
    """

    _ONEOF_ARMS: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="before")
    @classmethod
    def _normalize_arms(cls, data: Any) -> Any:
        return _normalize_oneof(data, cls._ONEOF_ARMS)

    def _selected_arm(self) -> str | None:
        for arm in self._ONEOF_ARMS:
            if getattr(self, arm) is not None:
                return arm
        return None


# ---------------------------------------------------------------------------
# Platform
# ---------------------------------------------------------------------------


class GcpPlatformConfig(_Config):
    project_id: str = ""
    zones: list[str] = Field(default_factory=list)  # all zones, for list_all_slices
    # Pull-through cache routing: upstream registry → zone prefix (the zone's
    # leading dash-separated segment) → mirror repo prefix the image path is
    # appended to. Docker Hub references (bare names like ``ubuntu:24.04`` and
    # ``docker.io/...``) match the ``docker.io`` key. Example:
    #   registry_mirrors:
    #     ghcr.io:
    #       us: us-docker.pkg.dev/hai-gcp-models/ghcr-mirror
    #       europe: europe-docker.pkg.dev/hai-gcp-models/ghcr-mirror
    # Workers rewrite matching images so pulls stay on-continent and dodge
    # upstream rate limits; unlisted registries and zone prefixes pull straight
    # from upstream. Every named repo must exist and be enabled or pulls fail
    # (provisioned by infra/pulumi from provisioning.gcp.registries).
    registry_mirrors: dict[str, dict[str, str]] = Field(default_factory=dict)


class ManualPlatformConfig(_Config):
    pass


class LocalPlatformConfig(_Config):
    pass


class CoreweavePlatformConfig(_Config):
    region: str = ""
    namespace: str = ""  # default: "iris"
    kubeconfig_path: str = ""  # optional; in-cluster auth if empty
    kube_context: str = ""  # kubeconfig context to bind to; empty = the file's current-context
    object_storage_endpoint: str = ""  # S3 base endpoint, not bucket-specific
    # The same buckets as addressed from outside CoreWeave, for an operator running
    # `iris` on their own machine. CoreWeave's in-cluster endpoint is a private-address
    # cache that only a pod can resolve, so a config that names one needs the other too.
    # Empty falls back to object_storage_endpoint.
    external_object_storage_endpoint: str = ""


class PlatformConfig(_OneofConfig):
    _ONEOF_ARMS = ("gcp", "manual", "local", "coreweave")
    label_prefix: str = "iris"
    gcp: GcpPlatformConfig | None = None
    manual: ManualPlatformConfig | None = None
    local: LocalPlatformConfig | None = None
    coreweave: CoreweavePlatformConfig | None = None

    def platform_kind(self) -> str | None:
        return self._selected_arm()


# ---------------------------------------------------------------------------
# VM (controller VM provisioning)
# ---------------------------------------------------------------------------


class GcpVmConfig(_Config):
    zone: str = ""
    machine_type: str = ""  # default: "n2-standard-4"
    boot_disk_size_gb: int = 0  # default: 50
    service_account: str = ""
    network_tags: tuple[str, ...] = ()


class ManualVmConfig(_Config):
    host: str = ""
    ssh_user: str = "root"
    ssh_key_file: str = ""


class VmConfig(_OneofConfig):
    _ONEOF_ARMS = ("gcp", "manual")
    name: str = ""
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, str] = Field(default_factory=dict)
    gcp: GcpVmConfig | None = None
    manual: ManualVmConfig | None = None


# ---------------------------------------------------------------------------
# Slice (per-scale-group provisioning template)
# ---------------------------------------------------------------------------


class GcpSliceConfig(_Config):
    mode: GcpSliceMode = GcpSliceMode.TPU
    zone: str = ""
    runtime_version: str = ""
    topology: str = ""
    machine_type: str = ""  # required for mode=vm
    service_account: str = ""
    # None means "default" (True): provision with an external IP. Set False to
    # provision without one (honored only for TPU-mode slices).
    enable_external_ip: bool | None = None


class CoreweaveSliceConfig(_Config):
    region: str = ""
    instance_type: str = ""  # e.g. "gd-8xh100ib-i128"


class ManualSliceConfig(_Config):
    hosts: list[str] = Field(default_factory=list)
    ssh_user: str = "root"
    ssh_key_file: str = ""


class LocalSliceConfig(_Config):
    pass


class SliceConfig(_OneofConfig):
    _ONEOF_ARMS = ("gcp", "coreweave", "manual", "local")
    name_prefix: str = ""
    num_vms: int = 0
    # Derived from ScaleGroupResources by ScaleGroupConfig; None until derived.
    accelerator_type: AcceleratorType | None = None
    accelerator_variant: str = ""
    labels: dict[str, str] = Field(default_factory=dict)
    gpu_count: int = 0
    disk_size_gb: int = 0
    capacity_type: CapacityTypeField | None = None
    gcp: GcpSliceConfig | None = None
    coreweave: CoreweaveSliceConfig | None = None
    manual: ManualSliceConfig | None = None
    local: LocalSliceConfig | None = None

    def platform_kind(self) -> str | None:
        return self._selected_arm()


# ---------------------------------------------------------------------------
# Scale group
# ---------------------------------------------------------------------------


class ScaleGroupResources(_Config):
    """Resources available per VM in a scale group (the canonical declaration).

    Accepts friendly YAML keys: ``cpu`` (cores), ``ram`` and ``disk`` (size
    strings like ``64GB``). These normalize to ``cpu_millicores`` /
    ``memory_bytes`` / ``disk_bytes``.
    """

    cpu_millicores: int = 0
    memory_bytes: int = 0
    disk_bytes: int = 0
    device_type: AcceleratorType | None = None
    device_variant: str = ""
    device_count: int = 0
    capacity_type: CapacityTypeField | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        cpu = out.pop("cpu", None)
        if cpu is not None:
            out["cpu_millicores"] = int(float(cpu) * 1000)
        ram = out.pop("ram", None)
        if ram is not None:
            out["memory_bytes"] = _parse_memory_value(ram, "resources.ram")
        disk = out.pop("disk", None)
        if disk is not None:
            out["disk_bytes"] = _parse_memory_value(disk, "resources.disk")
        return out


class WorkerSettings(_Config):
    attributes: dict[str, str] = Field(default_factory=dict)
    # Overrides DefaultsConfig.worker.cache_dir for this group (e.g. a real disk
    # for CPU workers instead of the default /dev/shm tmpfs).
    cache_dir: str = ""


class TaskOutputPolicy(_Config):
    """Cluster-owned policy for per-attempt temporary output archives.

    ``destination`` is an fsspec URL prefix. When omitted, the execution
    cluster resolves its region-local lifecycle-managed temporary prefix.
    """

    destination: str | None = None
    ttl_days: int = 7
    max_bytes: int = 2 * 1024**3
    max_entries: int = 10_000
    finalization_timeout: DurationField = Field(default_factory=lambda: Duration.from_seconds(300))

    @model_validator(mode="after")
    def _validate_limits(self) -> TaskOutputPolicy:
        if self.destination != "file://" and self.ttl_days <= 0:
            raise ValueError("task_outputs.ttl_days must be positive for object storage")
        if self.max_bytes <= 0:
            raise ValueError("task_outputs.max_bytes must be positive")
        if self.max_entries <= 0:
            raise ValueError("task_outputs.max_entries must be positive")
        if self.finalization_timeout.to_ms() <= 0:
            raise ValueError("task_outputs.finalization_timeout must be positive")
        return self


class ScaleGroupConfig(_Config):
    name: str = ""
    # Extra slices to keep warm beyond demand: target = min(demand + buffer, max).
    buffer_slices: int = 0
    max_slices: int = 0
    resources: ScaleGroupResources | None = None
    num_vms: int | None = None
    # Priority for waterfall routing (lower = higher priority).
    priority: int = DEFAULT_PRIORITY
    # Max scale-up requests / scale-down terminations per minute (0 = default 5/min).
    scale_up_rate_limit: int = 0
    scale_down_rate_limit: int = 0
    slice_template: SliceConfig | None = None
    # Always present (empty unless overridden) so consumers read it without a None check.
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    # Allocation pool grouping; groups sharing a quota_pool propagate quota state.
    quota_pool: str = ""
    # Tier within the quota pool (1-based, lower preferred; 0 = unset).
    allocation_tier: int = 0

    @model_validator(mode="after")
    def _derive_slice_template(self) -> ScaleGroupConfig:
        """Populate slice_template scalars from resources (used by providers)."""
        if self.resources is None or self.slice_template is None:
            return self
        res = self.resources
        tmpl = self.slice_template
        tmpl.accelerator_type = res.device_type
        if res.device_variant:
            tmpl.accelerator_variant = res.device_variant
        tmpl.capacity_type = res.capacity_type
        if res.device_type == AcceleratorType.GPU and res.device_count > 0:
            tmpl.gpu_count = res.device_count
        if res.disk_bytes:
            tmpl.disk_size_gb = res.disk_bytes // (1024**3)
        return self


# ---------------------------------------------------------------------------
# Worker (bootstrap wire config)
# ---------------------------------------------------------------------------


class WorkerConfig(_Config):
    """Everything the worker process needs.

    Built by the controller from ``defaults.worker`` + per-scale-group
    overrides, serialized to JSON, and shipped to the worker via the bootstrap.
    """

    docker_image: str = ""
    host: str = "0.0.0.0"
    port: int = 10001
    # Task port range, end exclusive.
    port_range: str = f"{DYNAMIC_TCP_PORTS.start}-{DYNAMIC_TCP_PORTS.stop}"
    worker_id: str = ""  # auto-generated if empty
    controller_address: str = ""
    cache_dir: str = "/dev/shm/iris"
    slice_id: str = ""
    default_task_image: str = ""
    task_env: dict[str, str] = Field(default_factory=dict)
    runtime: str = ""  # "docker" or "kubernetes"
    accelerator_type: AcceleratorType | None = None
    accelerator_variant: str = ""
    gpu_count: int = 0
    capacity_type: CapacityTypeField | None = None
    cpu_millicores: int = 0  # advertised scheduling CPU capacity (0 = probe host)
    worker_attributes: dict[str, str] = Field(default_factory=dict)
    poll_interval: DurationField | None = None
    heartbeat_timeout: DurationField | None = None
    platform: PlatformConfig | None = None
    storage_prefix: str = ""  # task-artifact prefix; empty disables profile upload
    task_outputs: TaskOutputPolicy | None = None
    auth_token: str = ""  # worker→controller bearer token; empty when auth disabled
    # The cluster's additions to the base egress allowlist (defaults.egress_allowlist.allow).
    egress_allow: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# SSH / storage / controller
# ---------------------------------------------------------------------------


class SshConfig(_Config):
    user: str = "root"
    key_file: str = ""
    port: int | None = None  # default: 22
    connect_timeout: DurationField | None = None  # default: 30s
    impersonate_service_account: str = ""


class StorageConfig(_Config):
    local_state_dir: str = ""  # controller DB/logs/bundle cache; survives restarts
    remote_state_dir: str = ""  # remote URI for checkpoints + worker profiles


class GcpControllerConfig(_Config):
    zone: str = ""
    machine_type: str = ""  # default: "n2-standard-4"
    boot_disk_size_gb: int = 0  # default: 50
    port: int = 0  # default: 10000
    service_account: str = ""


class ManualControllerConfig(_Config):
    host: str = ""
    port: int = 0  # default: 10000


class LocalControllerConfig(_Config):
    port: int = 0  # 0 = auto-assign


class CoreweaveSyncedSecrets(_Config):
    """Secrets that an external sync, such as OpenBao through VSO, keeps in the controller namespace.

    The deploy mounts these Secrets and never writes or deletes them. Each field names
    a Secret: ``signing_key`` holds ``IRIS_SIGNING_KEY``, ``principal_directory``
    holds ``IRIS_PRINCIPAL_DIRECTORY``, and ``storage_credentials`` holds the
    ``CW_KEY_ID`` and ``CW_KEY_SECRET`` pair.
    """

    signing_key: str
    principal_directory: str
    storage_credentials: str


class CoreweaveControllerConfig(_Config):
    port: int = 0  # default: 10000
    service_name: str = ""  # K8s Service name for discovery
    scale_group: str = ""  # scale group whose NodePool runs the controller
    hostname: str = ""  # pins node-local controller state across restarts
    storage_credentials_ref: SecretRefSpec = ""  # deploy-only reference(s) to the S3 key pair
    # Deploy-only: mount these cluster Secrets instead of resolving secrets in the
    # operator's shell. Replaces auth.signing_key, auth.principal_directory, and
    # storage_credentials_ref.
    synced_secrets: CoreweaveSyncedSecrets | None = None
    # IngressClass the operator-managed federation ingress binds to; see
    # scripts/install_cw_network.py and docs/coreweave.md.
    ingress_class: str = "traefik"
    # Optional pod scheduling constraints (e.g. targeting a tainted control-plane NodePool).
    node_selector: dict[str, str] = Field(default_factory=dict)
    tolerations: list[dict[str, str]] = Field(default_factory=list)


class ControllerVmConfig(_OneofConfig):
    _ONEOF_ARMS = ("gcp", "manual", "local", "coreweave")
    image: str = ""  # controller docker image (shared by all controller types)
    # Periodic checkpoint interval (seconds); 0 = controller default (hourly).
    checkpoint_interval_seconds: float = 0
    gcp: GcpControllerConfig | None = None
    manual: ManualControllerConfig | None = None
    local: LocalControllerConfig | None = None
    coreweave: CoreweaveControllerConfig | None = None

    def controller_kind(self) -> str | None:
        return self._selected_arm()


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class ReservationReclaimConfig(_Config):
    """Free reserved chips held by lower-priority slices for a waiting higher-priority slice.

    Off unless ``quota_pools`` names a pool, for example ``v4-reserved/us-central2-b``. Reclaim deletes
    other jobs' running slices, so each reserved pool opts in explicitly.
    """

    # Reserved pools (``ScaleGroupConfig.quota_pool``) where reclaim may run. Empty = off.
    quota_pools: list[str] = Field(default_factory=list)
    # How long the waiting slice must have waited on the cloud before reclaim starts.
    min_wait: DurationField = Field(default_factory=lambda: Duration.from_minutes(10))
    # Minimum time between two reclaims in one pool.
    cooldown: DurationField = Field(default_factory=lambda: Duration.from_minutes(30))
    # Highest band a victim slice may run. Victims must also be strictly below the waiting demand's band.
    highest_victim_band: Literal["interactive", "batch"] = "interactive"


class AutoscalerConfig(_Config):
    evaluation_interval: DurationField = Field(default_factory=lambda: Duration.from_seconds(10))
    scale_up_delay: DurationField = Field(default_factory=lambda: Duration.from_seconds(60))
    scale_down_delay: DurationField = Field(default_factory=lambda: Duration.from_seconds(600))
    reservation_reclaim: ReservationReclaimConfig = Field(default_factory=ReservationReclaimConfig)


class EgressAllowlistConfig(_Config):
    """The cluster's ``EGRESS_POLICY_ALLOWLIST`` settings.

    An ALLOWLIST task reaches Iris's base allowlist
    (``iris.cluster.egress.BASE_EGRESS_ALLOWLIST``), ``allow``, its job's own
    rules, and the cluster's internal services. Kubernetes enforces this with
    Cilium policies (see ``KubernetesProviderConfig.cilium``). Docker workers
    filter only DNS: names outside the allowlist do not resolve, but
    connections to literal addresses are not blocked.
    """

    # Resolve an UNSPECIFIED egress policy to ALLOWLIST for every job except
    # SANDBOX jobs. On Kubernetes, GPU jobs with more than one task keep host
    # networking for InfiniBand, so the allowlist does not restrict them.
    default: bool = False
    # Cluster additions to the base allowlist, in egress rule syntax.
    allow: list[str] = Field(default_factory=list)

    @field_validator("allow")
    @classmethod
    def _valid_rules(cls, value: list[str]) -> list[str]:
        parse_egress_rules(value)  # ValueError on a malformed rule — fail at load
        return value


class DefaultsConfig(_Config):
    ssh: SshConfig = Field(default_factory=SshConfig)
    autoscaler: AutoscalerConfig = Field(default_factory=AutoscalerConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    task_env: dict[str, str] = Field(default_factory=dict)  # injected into every task
    egress_allowlist: EgressAllowlistConfig = Field(default_factory=EgressAllowlistConfig)

    @model_validator(mode="after")
    def _propagate_task_env(self) -> DefaultsConfig:
        # Workers receive the cluster task_env via the wire WorkerConfig.
        for key, value in self.task_env.items():
            self.worker.task_env.setdefault(key, value)
        return self


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


PRINCIPAL_REFERENCE_PREFIX = "principal:"
UserRole = Literal["admin", "user", "dashboard"]


class IapAuthConfig(_Config):
    url: str = ""
    # Desktop OAuth client the CLI drives for the browser edge-login flow.
    oauth_client_id: str = ""
    # A secret reference (secret: / env: / file: / gcp-secret://), never an inlined value.
    oauth_client_secret: SecretRefSpec = ""
    # Audiences a service-account (CI / in-cluster) caller mints its IAP *edge*
    # token for. Empty falls back to the desktop client id, which IAP registers as
    # a programmatic client (sufficient for the common single-client setup); set
    # this only to give machine callers an `aud` distinct from the desktop client.
    programmatic_audiences: list[str] = Field(default_factory=list)
    signed_header_audience: str = ""
    # Role for an IAP identity absent from user_roles and admin_users.
    # "admin" here makes IAP's own allowlist the sole gate.
    unprovisioned_role: UserRole = "dashboard"


class CfAccessServiceTokenConfig(_Config):
    """Friendly principal name and role granted to a Cloudflare Access service token."""

    user_id: str
    role: UserRole = "user"

    @field_validator("user_id")
    @classmethod
    def _non_empty_user_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("service_tokens[].user_id must not be empty")
        return stripped


class CfAccessAuthConfig(_Config):
    url: str = ""
    team_domain: str = ""
    audience: str = ""
    allowed_domains: list[str] = Field(default_factory=list)
    domain_role: UserRole = "user"
    service_tokens: dict[str, CfAccessServiceTokenConfig] = Field(default_factory=dict)
    # Role for an authenticated email outside user_roles/admin_users/allowed_domains.
    # None (default) fails closed and rejects unprovisioned callers.
    unprovisioned_role: UserRole | None = None


# The controller pod mounts its OpenBao login token here when
# ``storage_credentials_broker.k8s_auth_audience`` is set.
OPENBAO_SA_TOKEN_PATH = Path("/var/run/secrets/openbao/token")


class StorageCredentialsBrokerConfig(_Config):
    """OpenBao OIDC -> CoreWeave WIF storage credential broker settings."""

    openbao_addr: str = ""
    k8s_auth_mount: str = "kubernetes"
    k8s_auth_role: str = ""
    # Audience of a projected service account token for OpenBao ``jwt`` auth,
    # which remote CoreWeave spokes use. Empty logs in with the default pod
    # token through OpenBao Kubernetes auth.
    k8s_auth_audience: str = ""
    cw_object_endpoint: str = DEFAULT_CW_OBJECT_ENDPOINT
    cw_org_id: str = DEFAULT_CW_ORG_ID
    default_oidc_role: str = "cw-task-user"
    user_oidc_roles: dict[str, str] = Field(default_factory=dict)
    ttl_seconds: int = DEFAULT_CW_TTL_SECONDS

    @property
    def configured(self) -> bool:
        return bool(self.openbao_addr and self.k8s_auth_role)

    @property
    def sa_token_path(self) -> Path:
        """Service account token that the broker logs in to OpenBao with."""
        return OPENBAO_SA_TOKEN_PATH if self.k8s_auth_audience else DEFAULT_K8S_SA_TOKEN_PATH

    @field_validator("ttl_seconds")
    @classmethod
    def _positive_ttl(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("storage_credentials_broker.ttl_seconds must be positive")
        return value


class AuthConfig(_OneofConfig):
    _ONEOF_ARMS = ("iap", "cf_access")
    iap: IapAuthConfig | None = None
    cf_access: CfAccessAuthConfig | None = None
    # Network-location trust, orthogonal to the login-provider arm: a tokenless
    # request whose *direct transport peer* is inside one of these CIDRs
    # authenticates as the anonymous admin identity (like loopback). Requests
    # forwarded through a proxy hop (X-Forwarded-For present) never match, so
    # an in-network ingress cannot lend its address to external traffic. With
    # no arm selected, a non-empty list alone enables auth (provider "cidr").
    trusted_cidrs: list[str] = Field(default_factory=list)
    admin_users: list[str] = Field(default_factory=list)
    # Exact IAP identities; overrides admin_users and the provider default.
    user_roles: dict[str, UserRole] = Field(default_factory=dict)
    # JSON {principal ID: email}, loaded only by controllers and deploy operators.
    principal_directory: SecretRefSpec = ""
    # Authenticate-but-not-require: valid tokens get their identity; tokenless
    # requests fall through as anonymous admin; invalid tokens still rejected.
    optional: bool = False
    # The controller's per-cluster EdDSA private signing key, as a secret
    # reference (secret: / env: / file: / gcp-secret://). Empty = unset → the controller
    # mints an ephemeral in-process keypair (dev / null-auth; tokens do not
    # survive a restart). Never inlined; never stored in the DB.
    signing_key: SecretRefSpec = ""
    # Retained previous public signing keys (SubjectPublicKeyInfo PEMs), inline
    # and NOT secret. Served on JWKS alongside the current key during a rotation
    # overlap so verifiers accept tokens minted by the prior key.
    previous_public_keys: tuple[str, ...] = ()
    # Inbound federation trust — this cluster acting as a peer that receives whole
    # jobs. Maps a parent cluster id to its published EdDSA public key (a
    # SubjectPublicKeyInfo PEM, inline, non-secret). The dedicated federation JWT
    # verifier trusts exactly these issuers under aud="federation", kept off the
    # control-plane audience set so a federation bearer never becomes a full RPC
    # identity. Empty leaves inbound federation closed (no token verifies).
    federation_peers: dict[str, str] = Field(default_factory=dict)
    # Which submitters this cluster admits via an inbound federation handoff, keyed
    # on the asserted submitting_user — allow-policy syntax ("*", "*@domain", or an
    # exact identity). Empty admits none (fail closed); a receiving cluster narrows
    # it explicitly, e.g. ["*@openathena.ai"]. A local_admin (CIDR/loopback) identity
    # is never a valid federation submitter regardless of this list.
    allowed_submitters: list[str] = Field(default_factory=list)
    storage_credentials_broker: StorageCredentialsBrokerConfig | None = None
    # Non-secret OpenBao API base URL for this cluster's task secret fetch
    # (e.g. "https://openbao.oa.dev"). Empty disables OpenBao task secret refs.
    openbao_api_addr: str = ""
    # Team secret group membership policy: maps a team group name (e.g. "research")
    # to allow-policy submitter patterns (e.g. ["*@openathena.ai"]). Fail closed:
    # groups absent or empty admit no submitters.
    secret_group_members: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("openbao_api_addr")
    @classmethod
    def _validate_openbao_api_addr(cls, value: str) -> str:
        if not value:
            return ""
        return validate_openbao_addr(value)

    @field_validator("secret_group_members")
    @classmethod
    def _validate_secret_group_members(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for group in value:
            validate_secret_group(group)
        return value

    @field_validator("trusted_cidrs")
    @classmethod
    def _parse_cidrs(cls, cidrs: list[str]) -> list[str]:
        for cidr in cidrs:
            ipaddress.ip_network(cidr)  # ValueError on a malformed CIDR — fail at load
        return cidrs

    def provider_kind(self) -> str | None:
        return self._selected_arm()

    def require_resolved_identities(self) -> None:
        group_members = (member for members in self.secret_group_members.values() for member in members)
        identities = (*self.user_roles, *self.admin_users, *self.allowed_submitters, *group_members)
        if any(user.startswith(PRINCIPAL_REFERENCE_PREFIX) for user in identities):
            raise ValueError("Auth config contains unresolved principal references")


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class WorkerProviderConfig(_Config):
    pass


class KueueTopology(_Config):
    node_label: str = ""
    mode: TopologyMode = TopologyMode.PREFERRED  # preferred (soft) / required (hard) / slice
    coarse_preferred_label: str = ""  # optional soft coarse pairing for a sliced binding


class KueueConfig(_Config):
    cluster_queue: str = ""  # setting this ENABLES Kueue gang admission
    topologies: dict[str, KueueTopology] = Field(default_factory=dict)  # group_by -> topo


class NodeStorageHealthConfig(_Config):
    """S3 viability probe settings for the task storage path."""

    scratch: str
    environment_revision: str = ""  # populated by deployment from Secret revision and task literals
    interval: float = Field(default=60, gt=0)
    timeout: float = Field(default=15, gt=0)
    failure_threshold: int = Field(default=3, ge=2)
    minimum_healthy_nodes: int = Field(default=2, ge=1)

    @field_validator("scratch")
    @classmethod
    def _s3_prefix(cls, value: str) -> str:
        if not value.startswith("s3://") or not value.removeprefix("s3://").partition("/")[2].strip("/"):
            raise ValueError("scratch must be an s3://bucket/prefix dedicated to health probes")
        return value


class NodeHealthConfig(_Config):
    """Node-local checks and the shared automatic cordon budget."""

    storage: NodeStorageHealthConfig | None = None
    max_cordoned_nodes: int = Field(default=1, ge=0)


class EgressEndpointsConfig(_Config):
    """Pods outside the Iris namespace that ALLOWLIST tasks may reach, such as a node-local cache."""

    namespace: str
    labels: dict[str, str] = Field(default_factory=dict)  # empty selects every pod in the namespace
    tcp_ports: list[Annotated[int, Field(ge=1, le=65535)]] = Field(default_factory=list)  # empty permits all ports


class CiliumConfig(_Config):
    """The cluster runs Cilium; Iris enforces ``EGRESS_POLICY_ALLOWLIST`` with CiliumNetworkPolicies."""

    # In-cluster pods outside the Iris namespace that ALLOWLIST tasks may reach.
    # Domain rules cannot admit them, even when a task addresses them by name.
    egress_endpoints: list[EgressEndpointsConfig] = Field(default_factory=list)


class KubernetesProviderConfig(_Config):
    namespace: str = ""  # default: "iris"
    kubeconfig: str = ""  # empty = in-cluster auth
    kube_context: str = ""  # kubeconfig context to bind to; empty = the file's current-context
    service_account: str = ""
    sandbox_runtime_class: str = Field(default=DEFAULT_SANDBOX_RUNTIME_CLASS, min_length=1)
    host_network: bool = False
    cache_dir: str = ""  # hostPath base for cache mounts (default: "/cache")
    cache_max_age: DurationField | None = None  # enables cache reclamation
    node_health: NodeHealthConfig | None = None
    controller_address: str = ""  # injected into task pods
    # Service ClusterIP range. Only needed when it lies outside the private,
    # carrier-grade NAT and link-local ranges, which sandbox internet egress
    # already excludes.
    service_cidr: str = ""
    kueue: KueueConfig = Field(default_factory=KueueConfig)
    priority_classes: dict[str, str] = Field(default_factory=dict)  # band -> PriorityClass
    # Absent on a cluster without Cilium, which then runs EGRESS_POLICY_ALLOWLIST jobs on the cluster network.
    cilium: CiliumConfig | None = None

    @field_validator("service_cidr")
    @classmethod
    def _valid_service_cidr(cls, value: str) -> str:
        if value:
            ipaddress.ip_network(value)  # ValueError on a malformed CIDR — fail at load
        return value

    @field_validator("cache_max_age")
    @classmethod
    def _positive_cache_max_age(cls, value: Duration | None) -> Duration | None:
        if value is not None and value.to_ms() <= 0:
            raise ValueError("cache_max_age must be positive")
        return value


# ---------------------------------------------------------------------------
# Budgets / endpoints
# ---------------------------------------------------------------------------


class UserBudgetTier(_Config):
    user_ids: list[str] = Field(default_factory=list)
    budget_limit: int = 0  # resource-value spend before downgrade to BATCH (0 = unlimited)
    max_band: PriorityBandField = 0  # highest band these users may submit to


class UserBudgetDefaultsConfig(_Config):
    budget_limit: int = DEFAULT_USER_BUDGET_LIMIT
    max_band: PriorityBandField = DEFAULT_USER_BUDGET_MAX_BAND


class EndpointSpec(_Config):
    uri: str = ""  # http(s)://host:port, gcp://<service>, k8s://<service>[.<ns>]
    metadata: dict[str, str] = Field(default_factory=dict)  # resolver hints


# ---------------------------------------------------------------------------
# Submitter allowlist
# ---------------------------------------------------------------------------


def user_admitted(allowed_users: Collection[str], user: str) -> bool:
    """Whether an allowlist admits ``user``.

    ``"*"`` admits anyone; ``"*@example.com"`` admits any email in that domain
    (case-insensitive on the domain part); every other entry is an exact match on
    the full identity. An empty allowlist admits nobody.
    """
    if "*" in allowed_users or user in allowed_users:
        return True
    if "@" not in user:
        return False
    domain = user.rsplit("@", 1)[1].lower()
    return f"*@{domain}" in {entry.lower() for entry in allowed_users}


# ---------------------------------------------------------------------------
# Federation peers
# ---------------------------------------------------------------------------


class PeerConfig(_Config):
    """One federation peer: a remote Iris controller this cluster may delegate to.

    A peer is not a backend. A backend is a local execution substrate this
    controller drives and folds into its own job DAG; a peer owns its own DAG and
    is handed whole jobs. A peer declares identity, reachability, and trust — never
    capabilities, which the peer advertises live at runtime (the capability
    heartbeat), so a peer that loses a pool stops advertising it without a config
    edit here.

    Which submitters a peer admits is the peer's own ``auth.allowed_submitters``,
    enforced where the job lands and surfaced from the handoff.

    ``cluster`` names the peer's cluster manifest, from which the client
    credentials this controller presents to the peer are resolved (the same
    ``credentials_for`` path every cross-cluster client uses); no shared symmetric
    secret is held here. Empty ``cluster`` means loopback / no-auth — a local or
    same-VPC peer that trusts the connection.
    """

    controller_address: str  # peer controller RPC address (reachability)
    cluster: str = ""  # peer cluster manifest name; resolves the presented credentials


class ClusterFinelogConfig(_Config):
    """This cluster's finelog: the log store that serves it.

    ``config`` names the finelog deployment (iris derives ``/system/log-server`` from
    it). Shipping this cluster's logs on to a shared hub finelog is the log server's
    own job, configured in its deploy config's ``forwarding:`` block — iris neither
    forwards nor holds a credential for it.
    """

    config: str = ""  # finelog deploy-config name; iris derives /system/log-server from it
    # Copy the controller DB's jobs, job_config, tasks and task_attempts rows to
    # iris.controller_db__*. Set false to stop the copy if it slows the controller;
    # it takes effect when the controller restarts, and the controller still emits
    # iris_controller_write_lock_held_seconds to compare against. See
    # docs/observability-rows.md.
    controller_rows: bool = True


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


class IrisClusterConfig(_OneofConfig):
    """Full cluster configuration: platform, defaults, storage, controller, scale groups, auth."""

    _ONEOF_ARMS = ("worker_provider", "kubernetes_provider")
    name: str = ""
    # Always present (empty unless configured); the selected sub-platform is an
    # at-most-one arm. validate_config requires exactly one arm for a real cluster.
    platform: PlatformConfig = Field(default_factory=PlatformConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    task_outputs: TaskOutputPolicy | None = Field(default_factory=TaskOutputPolicy)
    controller: ControllerVmConfig = Field(default_factory=ControllerVmConfig)
    scale_groups: dict[str, ScaleGroupConfig] = Field(default_factory=dict)
    auth: AuthConfig | None = None
    kubernetes_provider: KubernetesProviderConfig | None = None
    worker_provider: WorkerProviderConfig | None = None
    user_budget_defaults: UserBudgetDefaultsConfig = Field(default_factory=UserBudgetDefaultsConfig)
    user_budgets: list[UserBudgetTier] = Field(default_factory=list)
    endpoints: dict[str, EndpointSpec] = Field(default_factory=dict)
    # Federation peers (peer id -> declaration): remote Iris controllers this
    # cluster may delegate whole jobs to. Absent/empty leaves federation inert —
    # a single-cluster deployment is unchanged.
    peers: dict[str, PeerConfig] = Field(default_factory=dict)
    # This cluster's finelog: `finelog.config` names the deploy config iris derives
    # /system/log-server from.
    finelog: ClusterFinelogConfig = Field(default_factory=ClusterFinelogConfig)
    # Public dashboard origin (e.g. "https://iris.oa.dev"); enables clickable job URLs.
    dashboard_url: str = ""
    # Public origin of the federation parent that fronts this cluster (e.g.
    # "https://iris.oa.dev"). Set on a child whose own origin is not world-visible:
    # a minted capability URL is then tagged with this cluster's name and routed
    # through the parent, which relays it here. Empty keeps minted URLs on the local
    # origin. The parent recognizes the tag from its own ``peers`` map.
    federation_public_parent: str = ""
    # Trusted parent whose policy governs direct and handed-off work.
    budget_parent: str = ""
    # Routing peers whose local usage counts against this cluster's budgets.
    budget_peers: list[str] = Field(default_factory=list)
    # Infrastructure-as-code provisioning section (see infra/pulumi). Carried as an
    # opaque dict so `provisioning:` can live in the cluster config file without
    # Iris depending on the IaC schema; iac.config owns the typed validation.
    provisioning: dict[str, Any] | None = None

    def provider_kind(self) -> str | None:
        return self._selected_arm()

    def controller_address(self) -> str:
        """Controller address from defaults.worker, or empty if unset."""
        return self.defaults.worker.controller_address


# ===========================================================================
# Validation
# ===========================================================================


def _validate_provider_platform_compat(config: IrisClusterConfig) -> None:
    is_coreweave = config.platform.platform_kind() == "coreweave"
    is_pure_federation_hub = not config.scale_groups and bool(config.peers)
    if is_coreweave and config.provider_kind() == "worker_provider" and not is_pure_federation_hub:
        raise ValueError(
            "CoreWeave platform does not support worker_provider (CoreweavePlatform no longer "
            "manages slices). Use kubernetes_provider instead."
        )
    if config.provider_kind() == "kubernetes_provider" and not config.kubernetes_provider.controller_address:
        raise ValueError(
            "kubernetes_provider.controller_address is required. Task pods need it to fetch "
            "bundles from the controller. Set it to the in-cluster service URL, e.g. "
            "http://iris-controller-svc.<namespace>.svc.cluster.local:<port>"
        )


def _validate_synced_secrets(config: IrisClusterConfig) -> None:
    coreweave = config.controller.coreweave
    if coreweave is None or coreweave.synced_secrets is None:
        return
    if coreweave.storage_credentials_ref:
        raise ValueError("controller.coreweave.synced_secrets replaces storage_credentials_ref; remove it")
    if config.auth and (config.auth.signing_key or config.auth.principal_directory):
        raise ValueError(
            "controller.coreweave.synced_secrets supplies the signing key and principal directory; "
            "remove auth.signing_key and auth.principal_directory"
        )


def _validate_egress_allowlist(config: IrisClusterConfig) -> None:
    kubernetes = config.kubernetes_provider
    if config.defaults.egress_allowlist.default and kubernetes is not None and kubernetes.cilium is None:
        raise ValueError(
            "defaults.egress_allowlist.default requires kubernetes_provider.cilium: Kubernetes clusters "
            "enforce the allowlist with CiliumNetworkPolicies"
        )


def _validate_accelerator_types(config: IrisClusterConfig) -> None:
    for name, sg in config.scale_groups.items():
        if sg.resources is None:
            continue
        if sg.resources.device_type is None:
            raise ValueError(f"Scale group '{name}' must set resources.device_type to cpu, gpu, or tpu.")


def validate_scale_group_resources(scale_groups: dict[str, ScaleGroupConfig]) -> None:
    """Validate that scale groups define per-VM resources and num_vms."""
    for name, sg in scale_groups.items():
        if sg.resources is None:
            raise ValueError(f"Scale group '{name}' must set resources.")
        if sg.num_vms is None:
            raise ValueError(f"Scale group '{name}' must set num_vms.")
        if sg.num_vms <= 0:
            raise ValueError(f"Scale group '{name}' has invalid num_vms={sg.num_vms}.")

        res = sg.resources
        if res.cpu_millicores < 0:
            raise ValueError(f"Scale group '{name}' has invalid cpu_millicores={res.cpu_millicores}.")
        if res.memory_bytes < 0:
            raise ValueError(f"Scale group '{name}' has invalid memory_bytes={res.memory_bytes}.")
        if res.disk_bytes < 0:
            raise ValueError(f"Scale group '{name}' has invalid disk_bytes={res.disk_bytes}.")
        if res.device_count < 0:
            raise ValueError(f"Scale group '{name}' has invalid device_count={res.device_count}.")
        if res.capacity_type is None:
            raise ValueError(
                f"Scale group '{name}': resources.capacity_type is required (one of: preemptible, on-demand, reserved)."
            )


def _validate_slice_templates(config: IrisClusterConfig) -> None:
    for name, sg in config.scale_groups.items():
        if sg.slice_template is None:
            raise ValueError(f"Scale group '{name}': slice_template is required.")

        tmpl = sg.slice_template
        platform = tmpl.platform_kind()
        if platform is None:
            raise ValueError(
                f"Scale group '{name}': slice_template must have a platform (gcp, manual, coreweave, local)."
            )

        if platform == "gcp":
            if not tmpl.gcp.zone:
                raise ValueError(f"Scale group '{name}': slice_template.gcp.zone must be non-empty.")
            res = sg.resources
            if tmpl.gcp.mode == GcpSliceMode.VM:
                if res.capacity_type != CapacityType.ON_DEMAND:
                    raise ValueError(f"Scale group '{name}': VM-backed GCP slices only support capacity_type on-demand.")
                if sg.num_vms != 1:
                    raise ValueError(f"Scale group '{name}': VM-backed GCP slices require num_vms=1.")
                if res.device_type != AcceleratorType.CPU:
                    raise ValueError(f"Scale group '{name}': VM-backed GCP slices currently require device_type=cpu.")
                if res.device_variant:
                    raise ValueError(f"Scale group '{name}': VM-backed GCP slices do not support device_variant.")
                if not tmpl.gcp.machine_type:
                    raise ValueError(
                        f"Scale group '{name}': slice_template.gcp.machine_type must be non-empty for VM mode."
                    )
                if res.device_count > 0:
                    raise ValueError(f"Scale group '{name}': VM-backed GCP slices currently support CPU-only resources.")
            elif not tmpl.gcp.runtime_version:
                raise ValueError(f"Scale group '{name}': slice_template.gcp.runtime_version must be non-empty.")
        elif platform == "manual":
            if not tmpl.manual.hosts:
                raise ValueError(f"Scale group '{name}': slice_template.manual.hosts must be non-empty.")
        elif platform == "coreweave":
            if not tmpl.coreweave.region:
                raise ValueError(f"Scale group '{name}': slice_template.coreweave.region must be non-empty.")

    if config.platform.gcp is not None and config.platform.gcp.zones:
        platform_zones = set(config.platform.gcp.zones)
        for name, sg in config.scale_groups.items():
            tmpl = sg.slice_template
            if tmpl is not None and tmpl.platform_kind() == "gcp" and tmpl.gcp.zone:
                if tmpl.gcp.zone not in platform_zones:
                    raise ValueError(
                        f"Scale group '{name}': zone '{tmpl.gcp.zone}' is not in "
                        f"platform.gcp.zones {sorted(platform_zones)}. Add it to platform.gcp.zones."
                    )


_WELL_KNOWN_RESOURCE_ATTRS = frozenset(
    {
        WellKnownAttribute.PREEMPTIBLE,
        WellKnownAttribute.DEVICE_TYPE,
        WellKnownAttribute.DEVICE_VARIANT,
        WellKnownAttribute.REGION,
        WellKnownAttribute.ZONE,
    }
)


def _validate_worker_settings(config: IrisClusterConfig) -> None:
    """Reject worker.attributes that are auto-derived from resources/slice_template."""
    for name, sg in config.scale_groups.items():
        attributes = sg.worker.attributes

        for attr_key in _WELL_KNOWN_RESOURCE_ATTRS:
            if attr_key in attributes:
                raise ValueError(
                    f"Scale group '{name}': worker.attributes.{attr_key} is derived automatically "
                    f"(from resources or slice_template) and must not be set explicitly. "
                    f"Remove it from worker.attributes."
                )

        tmpl = sg.slice_template
        if (
            tmpl is not None
            and tmpl.coreweave is not None
            and sg.resources is not None
            and sg.resources.device_type == AcceleratorType.GPU
            and (sg.num_vms or 0) > 1
        ):
            topology_attrs = {
                key: value
                for key, value in attributes.items()
                if any(key.startswith(prefix) for prefix in _COREWEAVE_TOPOLOGY_LABEL_PREFIXES)
            }
            if not topology_attrs:
                raise ValueError(
                    f"Scale group '{name}': CoreWeave GPU groups with num_vms>1 must set at least one "
                    "topology label in worker.attributes (for example "
                    "'backend.coreweave.cloud/superpod: same-slice')."
                )


def _validate_worker_defaults(config: IrisClusterConfig) -> None:
    """Require a worker image for worker-based (non-local) platforms."""
    platform_kind = config.platform.platform_kind()
    if platform_kind in (None, "local"):
        return

    docker_image = config.defaults.worker.docker_image.strip()
    if not docker_image:
        raise ValueError("defaults.worker.docker_image is required for non-local platforms (gcp/manual/coreweave).")

    runtime = config.defaults.worker.runtime.strip()
    if runtime and runtime not in (DOCKER_WORKER_RUNTIME, KUBERNETES_WORKER_RUNTIME):
        raise ValueError(
            f"defaults.worker.runtime must be {DOCKER_WORKER_RUNTIME!r} or {KUBERNETES_WORKER_RUNTIME!r}, "
            f"got {runtime!r}."
        )


def _validate_gcp_service_accounts(config: IrisClusterConfig) -> None:
    """Require explicit service accounts on every GCP VM (OS Login needs them)."""
    if config.controller.controller_kind() == "gcp" and not config.controller.gcp.service_account:
        raise ValueError("controller.gcp.service_account is required for GCP controllers.")

    for name, sg in config.scale_groups.items():
        tmpl = sg.slice_template
        if tmpl is None or tmpl.platform_kind() != "gcp":
            continue
        if not tmpl.gcp.service_account:
            raise ValueError(f"Scale group '{name}': slice_template.gcp.service_account is required.")


def validate_autoscaler_config(config: AutoscalerConfig, context: str = "autoscaler") -> None:
    """Validate autoscaler timing values (defaults already resolved)."""
    interval_ms = config.evaluation_interval.to_ms()
    if interval_ms <= 0:
        raise ValueError(
            f"{context}: evaluation_interval must be positive, got {interval_ms}ms. "
            f"This controls how often the autoscaler evaluates scaling decisions."
        )
    if config.scale_up_delay.to_ms() < 0:
        raise ValueError(
            f"{context}: scale_up_delay must be non-negative, got {config.scale_up_delay.to_ms()}ms. "
            f"Use 0 for no cooldown after scaling up."
        )
    if config.scale_down_delay.to_ms() < 0:
        raise ValueError(
            f"{context}: scale_down_delay must be non-negative, got {config.scale_down_delay.to_ms()}ms. "
            f"Use 0 for no cooldown after scaling down."
        )
    reclaim = config.reservation_reclaim
    if reclaim.min_wait.to_ms() < 0 or reclaim.cooldown.to_ms() < 0:
        raise ValueError(f"{context}: reservation_reclaim min_wait and cooldown must be non-negative")


def _validate_cluster_name(config: IrisClusterConfig) -> None:
    """Require a cluster ``name``, distinct from the federation sentinel.

    ``name`` is the cluster's identity on the wire: it issues every token this
    controller mints and it is the id a federation peer keys its trust on. An unnamed
    cluster mints under a fallback issuer and sends an empty requester id, which fails
    at the peer as an opaque untrusted-issuer error rather than here.

    ``'local'`` is reserved as the federation sentinel for "this controller", so a real
    cluster's name must stay disjoint from it.
    """
    if not config.name.strip():
        raise ValueError(
            "cluster name is required: it issues this controller's tokens and identifies "
            "it to federation peers. Set a top-level `name:` in the cluster config."
        )
    if config.name == LOCAL_CLUSTER:
        raise ValueError(
            f"cluster name may not be {LOCAL_CLUSTER!r}: it is reserved as the federation "
            "sentinel for this controller. Choose a distinct cluster name."
        )


def _validate_peers(config: IrisClusterConfig) -> None:
    """Validate the ``peers:`` federation registry.

    ``'local'`` is reserved as the federation sentinel for "this controller", so every
    peer id must stay disjoint from it and the sentinel never collides with a real
    cluster id.
    """
    if not set(config.budget_peers) <= config.peers.keys():
        raise ValueError("budget_peers must name configured federation peers")
    if config.budget_parent:
        trusted_parents = config.auth.federation_peers if config.auth is not None else {}
        if trusted_parents and config.budget_parent not in trusted_parents:
            raise ValueError("budget_parent must name a trusted auth.federation_peers entry")
        if config.user_budgets:
            raise ValueError("Configure user_budgets on the budget parent")
        if config.peers:
            raise ValueError("A budget child cannot also delegate to federation peers")
    for peer_id, peer in config.peers.items():
        if not peer_id.strip():
            raise ValueError("peers: peer id must be a non-empty string.")
        if peer_id == LOCAL_CLUSTER:
            raise ValueError(
                f"peer id may not be {LOCAL_CLUSTER!r}: it is reserved as the federation "
                "sentinel. A peer must have a distinct cluster id."
            )
        if not peer.controller_address.strip():
            raise ValueError(f"peer '{peer_id}': controller_address is required.")


def validate_config(config: IrisClusterConfig) -> None:
    """Validate cluster config; raises ValueError on the first violation."""
    _validate_cluster_name(config)
    _validate_peers(config)
    _validate_provider_platform_compat(config)
    _validate_synced_secrets(config)
    _validate_egress_allowlist(config)
    _validate_accelerator_types(config)
    validate_scale_group_resources(config.scale_groups)
    _validate_slice_templates(config)
    _validate_worker_settings(config)
    _validate_worker_defaults(config)
    validate_task_credentials(config.defaults.task_env, {})
    validate_task_credentials(config.defaults.worker.task_env, {})
    _validate_gcp_service_accounts(config)
    validate_autoscaler_config(config.defaults.autoscaler, context="config.defaults.autoscaler")


# ===========================================================================
# Secret references (SecretRefSpec fields)
# ===========================================================================


def resolve_principal_references(config: IrisClusterConfig) -> IrisClusterConfig:
    """Resolve principal references in auth and budgets without mutating config.

    Errors identify opaque references or fields without exposing directory contents.
    """
    directory = {}
    if config.auth and config.auth.principal_directory:
        payload = config.auth.principal_directory
        if not isinstance(payload, str):
            raise ValueError("auth.principal_directory must be resolved before resolving identities")
        try:
            directory = json.loads(payload)
        except json.JSONDecodeError:
            raise ValueError("auth.principal_directory must contain a JSON object of principal IDs to emails") from None
        if not isinstance(directory, dict) or any(
            not isinstance(email, str)
            or email.count("@") != 1
            or "*" in email
            or any(char.isspace() for char in email)
            or not all(email.split("@"))
            for email in directory.values()
        ):
            raise ValueError("auth.principal_directory must contain a JSON object of principal IDs to emails")

    def resolve_identity(user: str) -> str:
        if not user.startswith(PRINCIPAL_REFERENCE_PREFIX):
            return user
        principal_id = user.removeprefix(PRINCIPAL_REFERENCE_PREFIX)
        if principal_id not in directory:
            raise ValueError(f"{user} is missing from auth.principal_directory")
        return directory[principal_id]

    resolved = config.model_copy(deep=True)
    if resolved.auth is not None:
        roles: dict[str, UserRole] = {}
        for user, role in resolved.auth.user_roles.items():
            email = resolve_identity(user)
            if email in roles and roles[email] != role:
                raise ValueError("auth.user_roles contains conflicting roles after principal resolution")
            roles[email] = role
        resolved.auth.user_roles = roles
        resolved.auth.admin_users = [resolve_identity(user) for user in resolved.auth.admin_users]
        resolved.auth.allowed_submitters = [resolve_identity(user) for user in resolved.auth.allowed_submitters]
        resolved.auth.secret_group_members = {
            group: [resolve_identity(member) for member in members]
            for group, members in resolved.auth.secret_group_members.items()
        }
    for tier in resolved.user_budgets:
        tier.user_ids = [resolve_identity(user) for user in tier.user_ids]
    return resolved


def iter_secret_ref_fields(config: BaseModel) -> Iterator[tuple[BaseModel, str]]:
    """Yield ``(model, field_name)`` for every :class:`SecretRef`-marked field.

    Walks the config tree (nested models, and models inside dict/list values),
    finding fields by their ``Annotated`` metadata marker — not a name heuristic.
    """
    seen: set[int] = set()

    def walk_value(value: Any) -> Iterator[tuple[BaseModel, str]]:
        if isinstance(value, BaseModel):
            yield from walk(value)
        elif isinstance(value, Mapping):
            for item in value.values():
                yield from walk_value(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from walk_value(item)

    def walk(model: BaseModel) -> Iterator[tuple[BaseModel, str]]:
        if id(model) in seen:
            return
        seen.add(id(model))
        for name, field in type(model).model_fields.items():
            if any(isinstance(marker, SecretRef) for marker in field.metadata):
                yield model, name
            yield from walk_value(getattr(model, name))

    yield from walk(config)


def resolve_config_secrets(config: IrisClusterConfig) -> IrisClusterConfig:
    """Return a copy with each set-to-a-reference ``SecretRefSpec`` field resolved.

    Called once on the controller serve path (never on the deploy/render path,
    which renders references verbatim). Per marked field: an empty value is left
    empty (unset → dev/ephemeral); a value that is a secret reference (or an
    ordered list of them) is replaced by ``resolve_secret_spec(...).value``; a
    non-reference literal is left untouched (the render guard rejects inlining at
    deploy). A configured-but-erroring source raises immediately (fail-fast).
    """
    resolved = config.model_copy(deep=True)
    for model, field in iter_secret_ref_fields(resolved):
        value = getattr(model, field)
        if not value:
            continue
        refs = as_secret_spec(value)
        if all(is_secret_reference(ref) for ref in refs):
            setattr(model, field, resolve_secret_spec(refs).value)
    return resolved


def assert_no_inlined_secrets(config: IrisClusterConfig) -> None:
    """Raise if any ``SecretRefSpec`` field holds an inlined (non-reference) literal.

    Render guard (#6873): called at each deploy/render site before serializing
    config into a broadly-readable ConfigMap / GCE metadata. Empty ⇒ pass (unset;
    resolves via a reference at the controller runtime). A reference ⇒ pass.
    """
    for model, field in iter_secret_ref_fields(config):
        value = getattr(model, field)
        if not value:
            continue
        for ref in as_secret_spec(value):
            if ref and not is_secret_reference(ref):
                raise ValueError(
                    f"{type(model).__name__}.{field} holds an inlined secret literal; a SecretRefSpec "
                    "field must be a reference (secret: / env: / file: / gcp-secret://) so plaintext is never "
                    "serialized into a ConfigMap or GCE metadata (#6873). Provision the secret and set "
                    "the field to its reference."
                )

    # A literal worker auth_token is a raw bearer with no reference form (it is
    # minted at controller runtime), so guard it explicitly — a plaintext bearer
    # must never render into a broadly-readable ConfigMap / GCE metadata.
    if config.defaults.worker.auth_token:
        raise ValueError(
            "defaults.worker.auth_token is a raw bearer secret minted at controller runtime; it must "
            "not be set to a literal in a deployed config (#6873)."
        )


# ===========================================================================
# Backend resolution
# ===========================================================================


def slice_template_region(template: SliceConfig) -> str | None:
    """Region a slice template occupies: a GCP zone's region prefix or the CoreWeave region.

    Returns None when the platform carries no location (manual/local), or when the
    location field is unset.
    """
    if template.gcp is not None and template.gcp.zone:
        return template.gcp.zone.rsplit("-", 1)[0]
    if template.coreweave is not None and template.coreweave.region:
        return template.coreweave.region
    return None


def slice_template_zone(template: SliceConfig) -> str | None:
    """Zone a slice template occupies: the GCP zone, or the CoreWeave region.

    CoreWeave exposes no sub-region placement, so its region doubles as the zone.
    Returns None when the platform carries no location (manual/local), or when the
    location field is unset.
    """
    if template.gcp is not None and template.gcp.zone:
        return template.gcp.zone
    if template.coreweave is not None and template.coreweave.region:
        return template.coreweave.region
    return None


def _scale_group_region_attributes(scale_groups: Mapping[str, ScaleGroupConfig]) -> dict[str, set[str]]:
    """Collect the ``region`` a backend's scale groups occupy, from their slice templates.

    Shares :func:`slice_template_region` with ``ScalingGroup.region`` so a backend
    advertises the same region a worker self-reports, letting ``--region`` route
    across a federation instead of only within one cluster (#7286). Scale groups in
    different regions union into one set.
    """
    derived: dict[str, set[str]] = {}
    for sg in scale_groups.values():
        template = sg.slice_template
        if template is None:
            continue
        region = slice_template_region(template)
        if region:
            derived.setdefault(WellKnownAttribute.REGION.value, set()).add(region)
    return derived


def _scale_group_resource_attributes(scale_groups: Mapping[str, ScaleGroupConfig]) -> dict[str, set[str]]:
    """Collect configured routing attributes, independent of free capacity."""
    derived: dict[str, set[str]] = {}
    for sg in scale_groups.values():
        resources = sg.resources
        if resources is None:
            continue
        preemptible = str(resources.capacity_type == CapacityType.PREEMPTIBLE).lower()
        derived.setdefault(WellKnownAttribute.PREEMPTIBLE.value, set()).add(preemptible)
        device_type = resources.device_type
        if device_type is None or device_type == AcceleratorType.CPU:
            continue
        derived.setdefault(WellKnownAttribute.DEVICE_TYPE.value, set()).add(device_type.value)
        variant = resources.device_variant.strip().lower()
        if variant and variant != AUTO_DEVICE_VARIANT:
            derived.setdefault(WellKnownAttribute.DEVICE_VARIANT.value, set()).add(variant)
            derived.setdefault(availability_key(variant), set()).add("true")
    return derived


def backend_attribute_sets(config: IrisClusterConfig) -> dict[str, set[str]]:
    """Derive the configured resource and region attributes for federation peers."""
    attributes: dict[str, set[str]] = {}
    for derived in (
        _scale_group_resource_attributes(config.scale_groups),
        _scale_group_region_attributes(config.scale_groups),
    ):
        for key, values in derived.items():
            attributes.setdefault(key, set()).update(values)
    return attributes


# ===========================================================================
# Loading / preprocessing
# ===========================================================================


def _parse_memory_value(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an int or size string (got bool)")
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        return int(parse_memory_string(value))
    raise ValueError(f"{field_name} must be an int or size string (got {type(value).__name__})")


def _validate_zone_list(zones: object, context: str) -> list[str]:
    if not isinstance(zones, list) or not zones:
        raise ValueError(f"{context}: zones must be a non-empty list")
    for zone in zones:
        if not isinstance(zone, str) or not zone.strip():
            raise ValueError(f"{context}: each zone must be a non-empty string, got {zone!r}")
    if len(zones) != len(set(zones)):
        raise ValueError(f"{context}: zones list contains duplicates: {zones}")
    return zones


def _merge_zones_into_platform_gcp(data: dict, zones: set[str]) -> None:
    if not zones:
        return
    platform = data.setdefault("platform", {})
    platform_gcp = platform.get("gcp")
    if isinstance(platform_gcp, dict):
        existing = set(platform_gcp.get("zones", []))
        existing.update(zones)
        platform_gcp["zones"] = sorted(existing)


def _expand_tpu_pools(data: dict) -> None:
    """Expand ``tpu_pools`` into per-(size, zone) scale groups.

    Each pool defines shared properties for a TPU family. The ``sizes`` map
    lists per-size overrides; for each pool x size x zone this emits a fully
    specified scale group with topology-derived fields and allocation metadata.
    """
    tpu_pools = data.pop("tpu_pools", None)
    if not tpu_pools:
        return
    if not isinstance(tpu_pools, dict):
        raise ValueError("tpu_pools must be a mapping")

    scale_groups = data.setdefault("scale_groups", {})
    all_zones: set[str] = set()

    for pool_name, pool in tpu_pools.items():
        if not isinstance(pool, dict):
            raise ValueError(f"tpu_pools.{pool_name} must be a mapping")

        family = pool.get("family")
        if not family or family not in TPU_FAMILY_VARIANT_PREFIX:
            raise ValueError(
                f"tpu_pools.{pool_name}: 'family' must be one of {sorted(TPU_FAMILY_VARIANT_PREFIX)}, got {family!r}"
            )

        zones = _validate_zone_list(pool.get("zones"), f"tpu_pools.{pool_name}")
        all_zones.update(zones)

        sizes = pool.get("sizes")
        if not isinstance(sizes, dict) or not sizes:
            raise ValueError(f"tpu_pools.{pool_name}: 'sizes' must be a non-empty mapping")

        base_priority = pool.get("base_priority", 10)
        base_resources = pool.get("resources", {})
        base_slice_template = pool.get("slice_template", {})

        sorted_sizes = sorted(sizes.keys(), key=lambda s: int(s))
        for size in sorted_sizes:
            variant = tpu_variant_name(family, int(size))
            try:
                get_tpu_topology(variant)
            except ValueError:
                raise ValueError(f"tpu_pools.{pool_name}.sizes.{size}: unknown TPU topology '{variant}'") from None

        for tier_index, size in enumerate(sorted_sizes):
            size_int = int(size)
            size_overrides = sizes[size] or {}
            variant = tpu_variant_name(family, size_int)
            topo = get_tpu_topology(variant)

            for zone in zones:
                sg_name = f"tpu_{pool_name}_{size_int}-{zone}"
                if sg_name in scale_groups:
                    raise ValueError(
                        f"tpu_pools.{pool_name}: expanded name '{sg_name}' collides with an existing scale group"
                    )

                resources = copy.deepcopy(base_resources)
                resources["device_type"] = "tpu"
                resources["device_variant"] = variant
                resources["device_count"] = topo.chips_per_vm

                st = copy.deepcopy(base_slice_template)
                gcp = st.setdefault("gcp", {})
                gcp["zone"] = zone

                scale_groups[sg_name] = {
                    "name": sg_name,
                    "num_vms": topo.vm_count,
                    "priority": size_overrides.get("priority", base_priority + tier_index * 10),
                    "quota_pool": f"{pool_name}/{zone}",
                    "allocation_tier": tier_index + 1,
                    "resources": resources,
                    "buffer_slices": size_overrides.get("buffer_slices", 0),
                    "max_slices": size_overrides["max_slices"],
                    "slice_template": st,
                }

    _merge_zones_into_platform_gcp(data, all_zones)


def _expand_multi_zone_groups(data: dict) -> None:
    """Expand scale groups with a YAML-only ``zones`` key into one group per zone."""
    scale_groups = data.get("scale_groups")
    if not isinstance(scale_groups, dict):
        return

    all_expanded_zones: set[str] = set()
    expanded: dict[str, dict] = {}
    to_remove: list[str] = []

    for name, sg in list(scale_groups.items()):
        if not isinstance(sg, dict) or "zones" not in sg:
            continue

        zones = _validate_zone_list(sg.pop("zones"), f"Scale group '{name}'")
        to_remove.append(name)

        st = sg.get("slice_template") or {}
        non_gcp_platforms = {"manual", "local", "coreweave"}
        specified_platforms = non_gcp_platforms & st.keys()
        if specified_platforms:
            raise ValueError(
                f"Scale group '{name}': 'zones' expansion is only supported for GCP slice templates, "
                f"but slice_template specifies {', '.join(sorted(specified_platforms))}."
            )

        existing_gcp_zone = (sg.get("slice_template") or {}).get("gcp", {}).get("zone")
        if existing_gcp_zone:
            raise ValueError(
                f"Scale group '{name}': cannot set both 'zones' and 'slice_template.gcp.zone'. "
                f"Remove slice_template.gcp.zone — it is set automatically by zone expansion."
            )

        for zone in zones:
            expanded_name = f"{name}-{zone}"
            if expanded_name in scale_groups:
                raise ValueError(
                    f"Scale group '{name}': expanded name '{expanded_name}' collides with an existing scale group."
                )
            if expanded_name in expanded:
                raise ValueError(
                    f"Scale group '{name}': expanded name '{expanded_name}' collides with another expanded group."
                )

            expanded_sg = copy.deepcopy(sg)
            expanded_sg["name"] = expanded_name
            st = expanded_sg.setdefault("slice_template", {})
            gcp = st.setdefault("gcp", {})
            gcp["zone"] = zone
            if "buffer_slices" not in expanded_sg:
                expanded_sg["buffer_slices"] = 0

            expanded[expanded_name] = expanded_sg
            all_expanded_zones.add(zone)

    for name in to_remove:
        del scale_groups[name]
    scale_groups.update(expanded)

    _merge_zones_into_platform_gcp(data, all_expanded_zones)


def _inject_scale_group_names_into(scale_groups: object) -> None:
    if not isinstance(scale_groups, dict):
        return
    for name, sg in scale_groups.items():
        if sg is None:
            scale_groups[name] = {"name": name}
        elif isinstance(sg, dict) and "name" not in sg:
            sg["name"] = name


def parse_config(data: dict) -> IrisClusterConfig:
    """Parse and validate a raw config dict (post-expansion) into the model."""
    config = IrisClusterConfig.model_validate(data)
    validate_config(config)
    return config


def load_config(config_path: Path | str) -> IrisClusterConfig:
    """Load, expand, and validate a cluster config from a YAML file."""
    config_path = Path(config_path)
    logger.info("Loading config from %s", config_path)
    with open(config_path) as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError(f"Config file is empty or invalid: {config_path}")

    # Expand $VARS in controller_address only — it often needs
    # $IRIS_CONTROLLER_ADDRESS for dynamic discovery. Other fields are literal.
    worker_defaults = data.get("defaults", {}).get("worker") if isinstance(data.get("defaults"), dict) else None
    if isinstance(worker_defaults, dict) and "controller_address" in worker_defaults:
        worker_defaults["controller_address"] = os.path.expandvars(worker_defaults["controller_address"])

    _expand_tpu_pools(data)
    _expand_multi_zone_groups(data)
    _inject_scale_group_names_into(data.get("scale_groups"))

    config = parse_config(data)

    platform_kind = config.platform.platform_kind() or "unspecified"
    logger.debug(
        "Config loaded: platform=%s, scale_groups=%s",
        platform_kind,
        list(config.scale_groups.keys()) or "(none)",
    )
    return config


# ===========================================================================
# Serialization / transformation
# ===========================================================================


def config_to_dict(config: IrisClusterConfig) -> dict:
    """Serialize config to a JSON-friendly dict (for ConfigMap / VM bootstrap).

    The output round-trips through :func:`load_config` / :func:`parse_config`.
    """
    return config.model_dump(mode="json", exclude_none=True)


def make_local_config(base_config: IrisClusterConfig) -> IrisClusterConfig:
    """Transform any config to run locally (in-process controller + workers)."""
    config = base_config.model_copy(deep=True)
    config.platform = PlatformConfig(label_prefix=config.platform.label_prefix)
    config.platform.local = LocalPlatformConfig()
    config.controller = ControllerVmConfig(image=config.controller.image, local=LocalControllerConfig(port=0))
    config.storage.remote_state_dir = ""  # LocalCluster sets a temp path
    if config.task_outputs is not None:
        config.task_outputs = config.task_outputs.model_copy(update={"destination": "file://", "ttl_days": 0})
        config.defaults.worker.task_outputs = config.task_outputs.model_copy(deep=True)
    # Fast timings for local dev (override any production timings).
    config.defaults.autoscaler = AutoscalerConfig(
        evaluation_interval=Duration.from_seconds(0.5),
        scale_up_delay=Duration.from_seconds(1),
        scale_down_delay=Duration.from_seconds(1),
    )
    return config
