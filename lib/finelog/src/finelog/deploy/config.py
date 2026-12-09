# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Finelog deployment config schema, loader, and endpoint derivation.

A finelog config is a yaml file describing a single logical log server: its
name, port, image, optional remote-archive directory, and a deployment
backend (exactly one of `gcp` or `k8s`).  The schema is intentionally small
and explicit; finelog owns its deployment knobs so iris's cluster yaml only
has to reference the config by name.

Two blocks describe the two ends of cross-cluster log shipping. `auth:` names
the senders a hub server admits, by public key. `forwarding:` names the hub a
per-cluster server ships its rows to, and the private key it signs its bearer
with. A server's own key pair is its identity: the hub records rows under the
`cluster` the sender's key authenticates, never a value the sender asserts.
"""

import ipaddress
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

import yaml
from rigging.secrets import SecretSpec, as_secret_spec
from rigging.tunnel import GcpSshForwardTarget, K8sPortForwardTarget, TunnelTarget

USER_CONFIG_DIR = Path.home() / ".config" / "marin" / "finelog"
K8S_APP_LABEL = "app"
K8S_CONTAINER_NAME = "finelog"
K8S_ENV_SECRET_SUFFIX = "-env"
SOURCE_REVISION_ANNOTATION = "finelog.marin/source-revision"
# A cluster name lands on the GCE bootstrap's shell line and in SQL string literals.
CLUSTER_NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,62}")


class TelemetryMigrationMode(StrEnum):
    NORMAL = "normal"
    DUAL_WRITE = "dual-write"


class K8sCacheStorage(StrEnum):
    """Kubernetes cache storage backends."""

    PERSISTENT_VOLUME = "persistent-volume"
    NODE_LOCAL = "node-local"


def _bundled_config_dir() -> Path:
    """Locate the `config/` directory adjacent to the `finelog` package source.

    Works for both editable repo checkouts (`lib/finelog/config/`) and wheel
    installs (`<site-packages>/config/` if shipped at the wheel root).
    """
    pkg_root = Path(str(files("finelog")))
    # `src/finelog/` in the repo → walk up to `lib/finelog/` and find `config/`.
    for candidate in (pkg_root.parent.parent / "config", pkg_root.parent / "config"):
        if candidate.is_dir():
            return candidate
    # Fall back to the repo layout even if missing — callers will see a clear
    # FileNotFoundError listing the searched paths.
    return pkg_root.parent.parent / "config"


@dataclass(frozen=True)
class GcpDeployment:
    """GCE VM deployment knobs."""

    project: str
    zone: str
    machine_type: str = "n2-standard-4"
    boot_disk_size_gb: int = 200
    service_account: str | None = None
    network_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class K8sToleration:
    """Kubernetes pod toleration."""

    key: str
    operator: str = "Equal"
    value: str = ""
    effect: str = "NoSchedule"


@dataclass(frozen=True)
class K8sIngress:
    """Traefik HTTPS ingress and optional source-IP allowlist for a Finelog server."""

    host: str
    ingress_class: str = "traefik"
    cluster_issuer: str = "letsencrypt-http01-prod"
    tls_secret: str = "finelog-tls"
    allow_source_ranges: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("deployment.k8s.ingress.host must be non-empty")
        for source in self.allow_source_ranges:
            ipaddress.ip_network(source, strict=False)


@dataclass(frozen=True)
class K8sDeployment:
    """Kubernetes deployment knobs."""

    namespace: str
    # Kubeconfig file and context every kubectl operation binds to. Unset falls
    # back to kubectl's own resolution (KUBECONFIG env var or ~/.kube/config);
    # setting both makes deploys independent of the operator's environment and
    # of the file's current-context.
    kubeconfig: str | None = None
    kube_context: str | None = None
    cache_storage: K8sCacheStorage = K8sCacheStorage.PERSISTENT_VOLUME
    storage_class: str | None = None
    storage_gb: int = 200
    # Existing claim to adopt and mount instead of `<name>-cache` when using
    # persistent-volume storage.
    cache_pvc_name: str | None = None
    cpu_request: str = "2"
    cpu_limit: str = "8"
    memory_request: str = "16Gi"
    memory_limit: str = "32Gi"
    # S3-compatible endpoint (e.g. Cloudflare R2) for an `s3://` remote_log_dir.
    # Required there: `finelog deploy sync-secret` mints a Secret holding this endpoint
    # plus the operator's R2 creds, projected into the pod via envFrom so the
    # server can authenticate. Unused for `gs://` (GCS uses workload identity).
    object_storage_endpoint: str | None = None
    # PriorityClass stamped on the Finelog pod. When Finelog is the log backend
    # for an Iris control plane, set this to `iris-system` so a user job cannot
    # preempt it off the shared control node. The cluster substrate owns that
    # PriorityClass; the Finelog stack only references it.
    priority_class_name: str | None = None
    # Additional pod nodeSelector entries merged alongside kubernetes.io/arch.
    node_selector: tuple[tuple[str, str], ...] = ()
    tolerations: tuple[K8sToleration, ...] = ()
    ingress: K8sIngress | None = None
    # Optional Kubernetes/VSO Secret mounted read-only at `/run/rigging/secrets`
    # so Finelog can read `file:/run/rigging/secrets/...` credentials directly.
    secrets_volume_secret_name: str | None = None

    def __post_init__(self) -> None:
        if self.storage_gb <= 0:
            raise ValueError("deployment.k8s.storage_gb must be > 0")
        if self.cache_storage is K8sCacheStorage.NODE_LOCAL and self.storage_class is not None:
            raise ValueError("deployment.k8s.storage_class cannot be set with node-local cache storage")
        if self.cache_storage is K8sCacheStorage.NODE_LOCAL and self.cache_pvc_name is not None:
            raise ValueError("deployment.k8s.cache_pvc_name cannot be set with node-local cache storage")


@dataclass(frozen=True)
class CidrAuthLayer:
    """Admit a request whose transport peer is in one of ``cidrs``.

    Matches the transport peer only, never a spoofable forwarded header. See
    ``INTRA_CLUSTER_CIDRS`` for the ranges an in-cluster finelog trusts.
    """

    cidrs: tuple[str, ...]

    def to_policy_dict(self) -> dict:
        return {"type": "cidr", "cidrs": list(self.cidrs)}


# The private-network + loopback ranges an in-cluster finelog trusts by cidr: its
# own cluster's pods (CoreWeave is 10.x; the rest of RFC 1918 covers other
# platforms) plus loopback (a port-forward), never the public internet. The
# bundled deploy configs (`lib/finelog/config/*.yaml`) spell the same set into
# their `cidr` layer; the controller's embedded fallback server uses it directly
# (see iris `build_log_stack`).
INTRA_CLUSTER_CIDRS: tuple[str, ...] = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "127.0.0.0/8",
    "::1/128",
)


@dataclass(frozen=True)
class JwtKeyEntry:
    """A trusted cluster and its Ed25519 delegation public keys (PEM).

    ``public_keys`` is a list so a key rotation can carry the old and new keys
    together during the overlap window; a token signed by either verifies.
    """

    cluster: str
    public_keys: tuple[str, ...]


@dataclass(frozen=True)
class JwtAuthLayer:
    """Admit a bearer JWT whose EdDSA signature verifies against one of ``keys`` and
    whose audience is ``finelog``.

    Each key is a trusted cluster's Ed25519 public key(s); every configured key
    admits equally. Public keys are not secret material, so a jwt layer inlines
    safely into a plaintext deploy artifact.
    """

    keys: tuple[JwtKeyEntry, ...]

    def to_policy_dict(self) -> dict:
        return {
            "type": "jwt",
            "keys": [{"cluster": k.cluster, "public_keys": list(k.public_keys)} for k in self.keys],
        }


# One entry in the ordered auth stack. Evaluation order == list order (first
# Allow admits, first Reject denies, none → deny; see the Rust `AuthPolicy`).
AuthLayer = CidrAuthLayer | JwtAuthLayer


def auth_policy_json(layers: tuple[AuthLayer, ...]) -> str:
    """Serialize an ordered auth-layer stack to the `FINELOG_AUTH_POLICY` JSON the
    finelog server parses."""
    return json.dumps([layer.to_policy_dict() for layer in layers], separators=(",", ":"))


@dataclass(frozen=True)
class ForwardingConfig:
    """Ship this server's rows to a hub finelog, best-effort.

    The server tails its own durable rows and pushes them to ``target``, signing an
    ``aud="finelog"`` bearer with the Ed25519 private key at ``signing_key``. The hub
    admits it through a `JwtAuthLayer` entry naming ``cluster`` and the matching public
    key, and stamps every forwarded row with that cluster.

    ``signing_key`` is a `rigging.secrets` reference (``gcp-secret://…``, ``env:…``,
    ``file:…``), never the key itself: a deploy backend that can only reach the server
    through world-readable plaintext (GCE instance metadata) cannot carry it at all.
    """

    target: str
    cluster: str
    signing_key: SecretSpec

    def __post_init__(self) -> None:
        if not self.target.startswith("https://"):
            raise ValueError(f"forwarding.target must be an https:// url; got {self.target!r}")
        if not self.cluster:
            raise ValueError("forwarding.cluster must name the origin cluster")
        if not self.signing_key:
            raise ValueError("forwarding.signing_key must name at least one secret source")

    def to_env_json(self) -> str:
        """Serialize to the `FINELOG_FORWARDING` JSON the server parses.

        Carries no key material: the private key travels separately as
        `FINELOG_SIGNING_KEY`, so this value inlines safely into a plaintext manifest.
        """
        return json.dumps({"target": self.target, "cluster": self.cluster}, separators=(",", ":"))


@dataclass(frozen=True)
class Deployment:
    """Backend selector. Exactly one of `gcp` or `k8s` must be set."""

    gcp: GcpDeployment | None = None
    k8s: K8sDeployment | None = None

    def __post_init__(self) -> None:
        configured = [name for name, val in (("gcp", self.gcp), ("k8s", self.k8s)) if val is not None]
        if len(configured) == 0:
            raise ValueError("deployment must set exactly one of {gcp, k8s}; got none")
        if len(configured) > 1:
            raise ValueError(f"deployment must set exactly one of {{gcp, k8s}}; got {configured}")


@dataclass(frozen=True)
class FinelogConfig:
    """Parsed finelog deployment config."""

    name: str
    port: int
    image: str
    remote_log_dir: str
    deployment: Deployment
    # Rigging transport URL clients use to reach this server through the controller proxy
    # (e.g. `iap+https://iris.oa.dev/proxy/system.log-server`); unset = fall back to SSH/k8s tunnel.
    client_url: str | None = None
    # Ordered authenticated-ingress layer stack. Empty leaves the server on its
    # allow-localhost default (loopback only, never open).
    auth: tuple[AuthLayer, ...] = ()
    # Cross-cluster log shipping to a hub finelog. Unset forwards nothing.
    forwarding: ForwardingConfig | None = None
    # DataFusion's process-wide Parquet metadata cache limit. Unset preserves
    # DataFusion's default.
    query_metadata_cache_mb: int | None = None
    # Decoded `.fidx` section cache limit. Unset keeps the server default.
    query_index_cache_mb: int | None = None
    # Local object-cache capacity. Unset retains every cached object, which
    # fills the disk on a busy hub; set it on any server with a bounded disk.
    object_cache_gb: int | None = None
    telemetry_migration_mode: TelemetryMigrationMode = TelemetryMigrationMode.NORMAL
    # This server's own cluster name. When set, the server stores every row whose
    # writer leaves `cluster` empty under this name. Unset leaves those rows empty.
    cluster: str | None = None

    def __post_init__(self) -> None:
        # YAML reads an unquoted number as an int, which fullmatch would reject with a TypeError.
        if self.cluster is not None and not (isinstance(self.cluster, str) and CLUSTER_NAME_RE.fullmatch(self.cluster)):
            raise ValueError(f"cluster must match {CLUSTER_NAME_RE.pattern}; got {self.cluster!r}")
        if self.cluster is not None and self.forwarding is not None and self.cluster != self.forwarding.cluster:
            raise ValueError(
                f"cluster {self.cluster!r} differs from forwarding.cluster {self.forwarding.cluster!r}; "
                "the forwarder would treat this server's own rows as foreign"
            )
        if self.query_metadata_cache_mb is not None and self.query_metadata_cache_mb <= 0:
            raise ValueError("query_metadata_cache_mb must be > 0")
        if self.query_index_cache_mb is not None and self.query_index_cache_mb <= 0:
            raise ValueError("query_index_cache_mb must be > 0")
        if self.object_cache_gb is not None and self.object_cache_gb <= 0:
            raise ValueError("object_cache_gb must be > 0")


def k8s_env_secret_name(config: FinelogConfig) -> str | None:
    """Return the required Kubernetes Secret name, or ``None`` when no secrets are needed."""
    if not config.remote_log_dir.startswith("s3://") and config.forwarding is None:
        return None
    return f"{config.name}{K8S_ENV_SECRET_SUFFIX}"


def k8s_cache_pvc_name(config: FinelogConfig) -> str:
    """Return the PersistentVolumeClaim name for a Kubernetes deployment."""
    assert config.deployment.k8s is not None
    return config.deployment.k8s.cache_pvc_name or f"{config.name}-cache"


def _config_search_paths(name_or_path: str) -> list[Path]:
    """Return the list of paths searched for `name_or_path`, in order."""
    direct = Path(name_or_path)
    if direct.suffix in (".yaml", ".yml") or direct.exists():
        return [direct]
    return [
        USER_CONFIG_DIR / f"{name_or_path}.yaml",
        _bundled_config_dir() / f"{name_or_path}.yaml",
    ]


def find_finelog_config(name_or_path: str) -> Path | None:
    """Return the path `name_or_path` resolves to, or None when no such config exists."""
    return next((path for path in _config_search_paths(name_or_path) if path.is_file()), None)


def _build_gcp(raw: dict) -> GcpDeployment:
    tags = raw.get("network_tags") or ()
    return GcpDeployment(
        project=raw["project"],
        zone=raw["zone"],
        machine_type=raw.get("machine_type", "n2-standard-4"),
        boot_disk_size_gb=int(raw.get("boot_disk_size_gb", 200)),
        service_account=raw.get("service_account"),
        network_tags=tuple(tags),
    )


def _build_auth_layers(raw: list, path: Path) -> tuple[AuthLayer, ...]:
    """Parse the `auth:` YAML list into an ordered layer stack. List order is
    evaluation order (see the Rust `AuthPolicy`)."""
    layers: list[AuthLayer] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or "type" not in item:
            raise ValueError(f"{path}: auth[{i}] must be a mapping with a `type` key")
        layer_type = item["type"]
        if layer_type == "cidr":
            layers.append(CidrAuthLayer(cidrs=tuple(item.get("cidrs") or ())))
        elif layer_type == "jwt":
            keys = tuple(
                JwtKeyEntry(cluster=k["cluster"], public_keys=tuple(k["public_keys"])) for k in item.get("keys") or ()
            )
            layers.append(JwtAuthLayer(keys=keys))
        else:
            raise ValueError(f"{path}: auth[{i}] has unknown type {layer_type!r} (expected cidr|jwt)")
    return tuple(layers)


def _build_forwarding(raw: dict, path: Path) -> ForwardingConfig:
    missing = [k for k in ("target", "cluster", "signing_key") if k not in raw]
    if missing:
        raise ValueError(f"{path}: forwarding is missing {', '.join(missing)}")
    return ForwardingConfig(
        target=raw["target"],
        cluster=raw["cluster"],
        signing_key=as_secret_spec(raw["signing_key"]),
    )


def _build_k8s_toleration(raw: object) -> K8sToleration:
    if not isinstance(raw, dict) or "key" not in raw:
        raise ValueError("deployment.k8s.tolerations entries must be mappings with a `key`")
    defaults = K8sToleration(key=str(raw["key"]))
    return K8sToleration(
        key=str(raw["key"]),
        operator=str(raw.get("operator", defaults.operator)),
        value=str(raw.get("value", defaults.value)),
        effect=str(raw.get("effect", defaults.effect)),
    )


def _build_k8s_ingress(raw: object) -> K8sIngress:
    if not isinstance(raw, dict) or "host" not in raw:
        raise ValueError("deployment.k8s.ingress must be a mapping with a `host`")
    defaults = K8sIngress(host=str(raw["host"]))
    ranges_raw = raw.get("allow_source_ranges") or ()
    if isinstance(ranges_raw, str) or not isinstance(ranges_raw, list | tuple):
        raise ValueError("deployment.k8s.ingress.allow_source_ranges must be a list of CIDRs")
    return K8sIngress(
        host=str(raw["host"]),
        ingress_class=str(raw.get("ingress_class", defaults.ingress_class)),
        cluster_issuer=str(raw.get("cluster_issuer", defaults.cluster_issuer)),
        tls_secret=str(raw.get("tls_secret", defaults.tls_secret)),
        allow_source_ranges=tuple(str(r) for r in ranges_raw),
    )


def _build_k8s(raw: dict) -> K8sDeployment:
    defaults = K8sDeployment(namespace=raw["namespace"])
    node_selector_raw = raw.get("node_selector")
    if node_selector_raw is None:
        node_selector: tuple[tuple[str, str], ...] = ()
    elif isinstance(node_selector_raw, dict):
        node_selector = tuple((str(k), str(v)) for k, v in node_selector_raw.items())
    else:
        raise ValueError("deployment.k8s.node_selector must be a mapping")

    tolerations_raw = raw.get("tolerations")
    if tolerations_raw is None:
        tolerations: tuple[K8sToleration, ...] = ()
    elif isinstance(tolerations_raw, list):
        tolerations = tuple(_build_k8s_toleration(item) for item in tolerations_raw)
    else:
        raise ValueError("deployment.k8s.tolerations must be a list")

    ingress_raw = raw.get("ingress")
    ingress = _build_k8s_ingress(ingress_raw) if ingress_raw is not None else None

    return K8sDeployment(
        namespace=raw["namespace"],
        kubeconfig=raw.get("kubeconfig"),
        kube_context=raw.get("kube_context"),
        cache_storage=K8sCacheStorage(raw.get("cache_storage", defaults.cache_storage)),
        storage_class=raw.get("storage_class"),
        storage_gb=int(raw.get("storage_gb", defaults.storage_gb)),
        cache_pvc_name=raw.get("cache_pvc_name"),
        cpu_request=str(raw.get("cpu_request", defaults.cpu_request)),
        cpu_limit=str(raw.get("cpu_limit", defaults.cpu_limit)),
        memory_request=str(raw.get("memory_request", defaults.memory_request)),
        memory_limit=str(raw.get("memory_limit", defaults.memory_limit)),
        object_storage_endpoint=raw.get("object_storage_endpoint"),
        priority_class_name=raw.get("priority_class_name"),
        node_selector=node_selector,
        tolerations=tolerations,
        ingress=ingress,
        secrets_volume_secret_name=raw.get("secrets_volume_secret_name"),
    )


def load_finelog_config(name_or_path: str) -> FinelogConfig:
    """Load a finelog config by name or path.

    Search order:
      1. `name_or_path` as a literal path (absolute or relative).
      2. `~/.config/marin/finelog/<name>.yaml`.
      3. Repo-bundled `lib/finelog/config/<name>.yaml`.
    """
    path = find_finelog_config(name_or_path)
    if path is not None:
        return _load_from_path(path)
    searched = "\n  ".join(str(p) for p in _config_search_paths(name_or_path))
    raise FileNotFoundError(f"finelog config '{name_or_path}' not found; searched:\n  {searched}")


def _load_from_path(path: Path) -> FinelogConfig:
    with path.open("r") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a yaml mapping at top level")

    deploy_raw = raw.get("deployment")
    if not isinstance(deploy_raw, dict):
        raise ValueError(f"{path}: missing or invalid `deployment` block")

    gcp = _build_gcp(deploy_raw["gcp"]) if "gcp" in deploy_raw else None
    k8s = _build_k8s(deploy_raw["k8s"]) if "k8s" in deploy_raw else None
    deployment = Deployment(gcp=gcp, k8s=k8s)

    auth_raw = raw.get("auth")
    if auth_raw is not None and not isinstance(auth_raw, list):
        raise ValueError(f"{path}: `auth` must be a list of layers")
    auth = _build_auth_layers(auth_raw, path) if auth_raw else ()

    forwarding_raw = raw.get("forwarding")
    if forwarding_raw is not None and not isinstance(forwarding_raw, dict):
        raise ValueError(f"{path}: `forwarding` must be a mapping")
    forwarding = _build_forwarding(forwarding_raw, path) if forwarding_raw else None

    return FinelogConfig(
        name=raw["name"],
        port=int(raw["port"]),
        image=raw["image"],
        remote_log_dir=raw.get("remote_log_dir", ""),
        deployment=deployment,
        client_url=raw.get("client_url"),
        auth=auth,
        forwarding=forwarding,
        query_index_cache_mb=(None if raw.get("query_index_cache_mb") is None else int(raw["query_index_cache_mb"])),
        query_metadata_cache_mb=(
            None if raw.get("query_metadata_cache_mb") is None else int(raw["query_metadata_cache_mb"])
        ),
        object_cache_gb=(None if raw.get("object_cache_gb") is None else int(raw["object_cache_gb"])),
        telemetry_migration_mode=TelemetryMigrationMode(raw.get("telemetry_migration_mode", "normal")),
        cluster=raw.get("cluster"),
    )


def derive_endpoint_uri(cfg: FinelogConfig) -> tuple[str, dict[str, str]]:
    """Map a finelog config onto an iris endpoint (uri, metadata) pair.

    Compatible with `iris.cluster.endpoints.resolve_endpoint_uri`.
    """
    if cfg.deployment.gcp is not None:
        gcp = cfg.deployment.gcp
        return (
            f"gcp://{cfg.name}",
            {"project": gcp.project, "zone": gcp.zone, "port": str(cfg.port)},
        )
    assert cfg.deployment.k8s is not None  # guaranteed by Deployment.__post_init__
    k8s = cfg.deployment.k8s
    return (
        f"k8s://{cfg.name}.{k8s.namespace}",
        {"port": str(cfg.port)},
    )


def tunnel_target_for(cfg: FinelogConfig) -> TunnelTarget:
    """Build a rigging tunnel target from a finelog deployment block.

    The GCP path forwards ``deployment.gcp.service_account`` as the SSH
    impersonation principal, matching the deploy CLI's own SSH calls, so this
    target works wherever ``finelog deploy status`` does.
    """
    if cfg.deployment.gcp is not None:
        gcp = cfg.deployment.gcp
        return GcpSshForwardTarget(
            project=gcp.project,
            zone=gcp.zone,
            instance=cfg.name,
            port=cfg.port,
            impersonate_service_account=gcp.service_account,
        )
    assert cfg.deployment.k8s is not None  # guaranteed by Deployment.__post_init__
    k8s = cfg.deployment.k8s
    return K8sPortForwardTarget(
        namespace=k8s.namespace,
        service=cfg.name,
        port=cfg.port,
        kubeconfig=str(Path(k8s.kubeconfig).expanduser()) if k8s.kubeconfig else None,
        context=k8s.kube_context,
    )
