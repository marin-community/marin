# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""K8sControllerProvider: controller lifecycle for Kubernetes (CoreWeave CKS) clusters.

Manages the controller Deployment, Service, ConfigMap, and S3 credential Secrets.
With ``controller.coreweave.synced_secrets`` the credential Secrets come from an
external sync (OpenBao through VSO): the deploy mounts them and never writes them.
The Namespace, RBAC, and NodePools are provisioned by `infra/pulumi`'s Pulumi program
(spec.md §4) — `verify_prerequisites` only checks they exist, never creates them.
Worker pods and node scaling are handled by K8sTaskProvider.
"""

import base64
import hashlib
import ipaddress
import json
import logging
import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

from rigging.filesystem.cluster_config import StoreType, store_config
from rigging.filesystem.s3_compat import configure_fsspec_s3, fsspec_s3_conf, s3_credentials
from rigging.secrets import (
    AWS_SHARED_CREDENTIALS_FILE_ENV,
    FILE_SCHEME,
    SECRETS_DIR_ENV,
    as_secret_spec,
    get_secret,
    is_secret_reference,
    resolve_secret_spec,
    secret_file_contents,
)
from rigging.timing import Deadline, Duration

from iris.cluster.config import (
    OPENBAO_SA_TOKEN_PATH,
    AuthConfig,
    ControllerVmConfig,
    CoreweavePlatformConfig,
    CoreweaveSyncedSecrets,
    IrisClusterConfig,
    assert_no_inlined_secrets,
    config_to_dict,
    resolve_principal_references,
)
from iris.cluster.node_agent import SERVICE_NAME as _NODE_AGENT_NAME
from iris.cluster.platforms.k8s.constants import (
    CONTROLLER_SECRET_NAME,
    CONTROLLER_SECRETS_DIR,
    COREWEAVE_INTERRUPTABLE_TOLERATION,
    DEFAULT_TASK_CACHE_DIR,
    EGRESS_LABEL,
    EGRESS_NETWORK_POLICY_PREFIX,
    NVIDIA_GPU_TOLERATION,
    SECRET_FILE_MODE,
    SECRET_GROUP,
    STORAGE_CREDENTIALS_FILE,
    STORAGE_SECRET_NAME,
    STORAGE_SECRETS_DIR,
)
from iris.cluster.platforms.k8s.egress_allowlist import allowlist_policy_manifest
from iris.cluster.platforms.k8s.kueue_manifests import (
    IRIS_WORKLOAD_PRIORITY_CLASSES,
    build_workload_priority_class,
)
from iris.cluster.platforms.k8s.nodepool_manifests import nodepool_name
from iris.cluster.platforms.k8s.rbac_manifests import (
    CONTROLLER_ROLE_NAME,
    NODE_AGENT_ROLE_NAME,
    NODE_AGENT_SERVICE_ACCOUNT,
    TASK_SECRET_ROLE_NAME,
    cluster_role_name,
    node_agent_qualified_role_name,
)
from iris.cluster.platforms.k8s.service import CloudK8sService, K8sService
from iris.cluster.platforms.k8s.types import (
    IRIS_PRIORITY_CLASS_SYSTEM,
    IRIS_PRIORITY_CLASSES,
    K8sResource,
    build_priority_class_manifest,
    parse_k8s_timestamp,
)
from iris.cluster.platforms.types import InfraError, Labels, local_queue_name
from iris.cluster.runtime.env import IRIS_NAMESPACE_ENV, IRIS_NODE_NAME_ENV
from iris.cluster.runtime.sandbox import EGRESS_BLOCKED_CIDRS, TaskNetwork

logger = logging.getLogger(__name__)

# How often to poll Deployment status during bootstrap (seconds)
_DEFAULT_POLL_INTERVAL = 10.0

# Maximum time to wait for the controller Deployment to become available (seconds).
# Includes time for the autoscaler to provision a node.
_DEPLOYMENT_READY_TIMEOUT = 2400.0

# Maximum time to wait for the controller Deployment to fully delete on `--fresh`
# restarts. Should exceed the controller pod's terminationGracePeriodSeconds.
_DEPLOYMENT_DELETE_TIMEOUT = 120.0

# Default kubectl timeout for CoreWeave operations (seconds).
# CoreWeave bare-metal provisioning/deprovisioning is slow; 60s is not enough.
_KUBECTL_TIMEOUT = 1800.0

# The controller tracks every task pod in memory and runs a CPU-heavy reconcile
# loop, so it needs generous headroom: a large fan-out (~1500 tokenize pods) OOMs
# it at less memory, and a CPU-starved event loop misses the /health probe and
# gets liveness-killed mid-reconcile (issue #6944). CPU is requested but left
# without a limit so the Pod is Burstable, not Guaranteed — the controller is
# never CFS-throttled at its guaranteed share and can burst onto spare node
# cores during reconcile spikes. Memory is capped to protect the node.
_CONTROLLER_CPU_REQUEST = "16"
_CONTROLLER_MEMORY_REQUEST = "64Gi"
_KUBERNETES_ARCH_LABEL = "kubernetes.io/arch"
_CONTROLLER_ARCH = "amd64"
# Relax the liveness/readiness deadline off the k8s defaults (1s / 3): a
# busy-but-alive controller must not be SIGKILLed just because a /health request
# queued behind a reconcile tick under heavy load.
_CONTROLLER_PROBE_TIMEOUT_SECONDS = 10
_CONTROLLER_PROBE_FAILURE_THRESHOLD = 6
# Node agents are independently recoverable and briefly unavailable during an
# image change. A percentage budget keeps large clusters from taking one pod at
# a time while bounding the number of nodes without fresh telemetry.
_NODE_AGENT_MAX_UNAVAILABLE = "10%"
# Secret holding the controller's own credentials, projected into the controller
# container alone. Application tasks must never be able to mint cluster tokens.
SIGNING_KEY_ENV_VAR = "IRIS_SIGNING_KEY"
PRINCIPAL_DIRECTORY_ENV_VAR = "IRIS_PRINCIPAL_DIRECTORY"
_CONTROLLER_SECRET_FIELDS = (
    ("signing_key", SIGNING_KEY_ENV_VAR),
    ("principal_directory", PRINCIPAL_DIRECTORY_ENV_VAR),
)

_CONTROLLER_STATE_PVC_NAME = "iris-controller-state"
# Must match main.py's LOCAL_STATE_DIR_DEFAULT — the path the controller
# process falls back to when storage.local_state_dir is unset.
_DEFAULT_STATE_MOUNT_PATH = "/var/cache/iris/controller"
_CONTROLLER_STATE_PVC_SIZE = "50Gi"
_OPENBAO_TOKEN_VOLUME_NAME = "openbao-sa-token"
# Kubernetes accepts no shorter projected token lifetime.
_OPENBAO_TOKEN_EXPIRATION_SECONDS = 600


def configure_client_s3(config: IrisClusterConfig) -> None:
    """Configure S3 env vars for fsspec access on CoreWeave (CoreWeave keys → AWS mapping).

    Maps the CoreWeave store's credential variables to their AWS equivalents and sets
    FSSPEC_S3 with the correct endpoint and addressing style. No-op if the config has no
    CoreWeave object storage endpoint.

    This configures the operator's own process, which runs outside the cluster, so it
    prefers ``external_object_storage_endpoint``; ``object_storage_endpoint`` is the
    pod's view and may name an address only a pod can resolve.
    """
    coreweave = config.platform.coreweave
    if coreweave is None:
        return
    endpoint = coreweave.external_object_storage_endpoint or coreweave.object_storage_endpoint
    if not endpoint:
        return
    credentials = s3_credentials(StoreType.COREWEAVE)
    key, secret = credentials if credentials else (None, None)
    configure_fsspec_s3(endpoint, key=key, secret=secret)


# ============================================================================
# Controller Deployment manifest builder
# ============================================================================


# The writes the controller makes to per-attempt Cilium policies (server-side apply).
_CILIUM_POLICY_WRITE_VERBS = frozenset({"create", "patch"})


def _grants_cilium_policy_writes(rules: list[dict]) -> bool:
    """Whether ClusterRole ``rules`` together grant create and patch on any cilium.io CiliumNetworkPolicy."""
    verbs: set[str] = set()
    for rule in rules:
        if rule.get("resourceNames"):
            continue
        if {"cilium.io", "*"} & set(rule.get("apiGroups", [])) and {"ciliumnetworkpolicies", "*"} & set(
            rule.get("resources", [])
        ):
            verbs.update(rule.get("verbs", []))
    return "*" in verbs or _CILIUM_POLICY_WRITE_VERBS <= verbs


class PrerequisitesNotProvisionedError(InfraError):
    """Raised by verify_prerequisites() when one or more IaC-provisioned prerequisites are absent.

    Message enumerates every missing object and prints the `pulumi up` remediation.
    """


def _ingress_class_from_provisioning(config: IrisClusterConfig) -> str | None:
    """Best-effort read of provisioning.coreweave.ingress.ingress_class.

    `config.provisioning` is an opaque dict Iris never validates (iac.config owns the typed
    schema) — a missing or malformed section just skips this one check rather than erroring.
    """
    coreweave = (config.provisioning or {}).get("coreweave") or {}
    ingress = coreweave.get("ingress") or {}
    ingress_class = ingress.get("ingress_class")
    return ingress_class if isinstance(ingress_class, str) else None


def _synced_secrets(config: IrisClusterConfig) -> CoreweaveSyncedSecrets | None:
    coreweave = config.controller.coreweave
    return coreweave.synced_secrets if coreweave is not None else None


def _projects_controller_env_secret(config: IrisClusterConfig) -> bool:
    """Whether controller-only credentials need a Secret volume."""
    return _synced_secrets(config) is not None or bool(
        config.auth and (config.auth.signing_key or config.auth.principal_directory)
    )


def resolve_controller_secrets(config: IrisClusterConfig) -> dict[str, str]:
    """Resolve configured controller credentials into their Kubernetes Secret keys."""
    if config.auth is None:
        return {}
    env = {}
    for field, variable in _CONTROLLER_SECRET_FIELDS:
        spec = getattr(config.auth, field)
        if not spec:
            continue
        env[variable] = resolve_secret_spec(spec).value
    return env


def _controller_secret_specs(config: IrisClusterConfig) -> tuple[tuple[str, ...], ...]:
    return (
        tuple(as_secret_spec(getattr(config.auth, field)) for field, _ in _CONTROLLER_SECRET_FIELDS)
        if config.auth
        else ()
    )


def _build_controller_deployment(
    *,
    namespace: str,
    image: str,
    port: int,
    node_selector: dict[str, str],
    extra_tolerations: Sequence[Mapping[str, str]] = (),
    secret_volumes: Sequence[dict] = (),
    environment: dict[str, str] | None = None,
    fresh: bool = False,
    state_mount_path: str = _DEFAULT_STATE_MOUNT_PATH,
    local_state_hostpath: bool = False,
    checkpoint_interval_seconds: float = 0,
    openbao_token_audience: str = "",
) -> dict:
    """Build the controller Deployment manifest as a dict.

    Controller credentials are mounted separately from task credentials. A
    non-empty ``openbao_token_audience`` mounts a service account token for that
    audience at ``OPENBAO_SA_TOKEN_PATH``. Kubelet renews the token.
    """
    mounts = [
        {
            "name": volume["name"],
            "mountPath": CONTROLLER_SECRETS_DIR if volume["name"] == CONTROLLER_SECRET_NAME else STORAGE_SECRETS_DIR,
            "readOnly": True,
        }
        for volume in secret_volumes
    ]
    token_volumes = []
    if openbao_token_audience:
        token_volumes.append(
            {
                "name": _OPENBAO_TOKEN_VOLUME_NAME,
                "projected": {
                    "sources": [
                        {
                            "serviceAccountToken": {
                                "audience": openbao_token_audience,
                                "expirationSeconds": _OPENBAO_TOKEN_EXPIRATION_SECONDS,
                                "path": OPENBAO_SA_TOKEN_PATH.name,
                            }
                        }
                    ]
                },
            }
        )
        mounts.append(
            {"name": _OPENBAO_TOKEN_VOLUME_NAME, "mountPath": str(OPENBAO_SA_TOKEN_PATH.parent), "readOnly": True}
        )
    # Reserve controller CPU/memory so Kubernetes doesn't classify this Pod as
    # BestEffort. Only memory has a limit, so the Pod is Burstable (not
    # Guaranteed): the controller can burst onto spare node CPU during reconcile
    # spikes instead of being throttled at its request. See the constants above.
    controller_resources = {
        "requests": {"cpu": _CONTROLLER_CPU_REQUEST, "memory": _CONTROLLER_MEMORY_REQUEST},
        "limits": {"memory": _CONTROLLER_MEMORY_REQUEST},
    }
    # The controller SQLite DB lives on a PersistentVolumeClaim (or, with
    # local_state_hostpath, a node-local directory), so two controller pods
    # must never mount the same local state dir at once. We guarantee that by
    # tearing the old Deployment down and waiting for it to fully disappear
    # before applying the new one (see start_controller); the Recreate
    # strategy is belt-and-suspenders for any in-place apply path.
    deploy_spec: dict = {
        "replicas": 1,
        "selector": {"matchLabels": {"app": "iris-controller"}},
        "strategy": {"type": "Recreate"},
        "template": {
            "metadata": {"labels": {"app": "iris-controller"}},
            "spec": {
                "serviceAccountName": "iris-controller",
                **({"securityContext": {"fsGroup": SECRET_GROUP}} if secret_volumes else {}),
                # Keep the controller at SYSTEM so lower-band pods cannot preempt
                # it off the shared control node (see IRIS_PRIORITY_CLASSES).
                "priorityClassName": IRIS_PRIORITY_CLASS_SYSTEM,
                "nodeSelector": node_selector,
                # Tolerate the NVIDIA GPU taint (so the controller can run on
                # GPU-only clusters with no CPU NodePool) and CoreWeave's
                # interruptable-capacity taint: freshly provisioned nodes carry
                # qos.coreweave.cloud/interruptable:NoExecute, which would
                # otherwise leave the controller Pending forever. Task pods
                # already tolerate both (see tasks.py). Harmless on untainted nodes.
                "tolerations": [
                    NVIDIA_GPU_TOLERATION,
                    COREWEAVE_INTERRUPTABLE_TOLERATION,
                    *(dict(t) for t in extra_tolerations),
                ],
                "containers": [
                    {
                        "name": "iris-controller",
                        "image": image,
                        "imagePullPolicy": "Always",
                        "command": [
                            ".venv/bin/python",
                            "-m",
                            "iris.cluster.controller.main",
                            "serve",
                            "--host=0.0.0.0",
                            f"--port={port}",
                            "--config=/etc/iris/config.json",
                            *(["--fresh"] if fresh else []),
                            *(
                                [f"--checkpoint-interval={checkpoint_interval_seconds}"]
                                if checkpoint_interval_seconds
                                else []
                            ),
                        ],
                        "ports": [{"containerPort": port}],
                        "env": [{"name": name, "value": value} for name, value in (environment or {}).items()],
                        "securityContext": {"capabilities": {"add": ["SYS_PTRACE"]}},
                        "resources": controller_resources,
                        "volumeMounts": [
                            *mounts,
                            {"name": "config", "mountPath": "/etc/iris", "readOnly": True},
                            {"name": "local-state", "mountPath": state_mount_path},
                        ],
                        "readinessProbe": {
                            "httpGet": {"path": "/health", "port": port},
                            "initialDelaySeconds": 10,
                            "periodSeconds": 10,
                            "timeoutSeconds": _CONTROLLER_PROBE_TIMEOUT_SECONDS,
                            "failureThreshold": _CONTROLLER_PROBE_FAILURE_THRESHOLD,
                        },
                        "livenessProbe": {
                            "httpGet": {"path": "/health", "port": port},
                            "initialDelaySeconds": 30,
                            "periodSeconds": 30,
                            "timeoutSeconds": _CONTROLLER_PROBE_TIMEOUT_SECONDS,
                            "failureThreshold": _CONTROLLER_PROBE_FAILURE_THRESHOLD,
                        },
                    },
                ],
                "volumes": [
                    *secret_volumes,
                    *token_volumes,
                    {"name": "config", "configMap": {"name": "iris-cluster-config"}},
                    (
                        {"name": "local-state", "hostPath": {"path": state_mount_path, "type": "DirectoryOrCreate"}}
                        if local_state_hostpath
                        else {
                            "name": "local-state",
                            "persistentVolumeClaim": {"claimName": _CONTROLLER_STATE_PVC_NAME},
                        }
                    ),
                ],
            },
        },
    }
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": "iris-controller",
            "namespace": namespace,
            "labels": {"app": "iris-controller"},
        },
        "spec": deploy_spec,
    }


def _build_node_agent_daemonset(
    *,
    namespace: str,
    image: str,
    cache_dir: str,
    storage_secret_volume: dict,
    cache_max_age: Duration | None = None,
    storage_health_env: dict[str, str] | None = None,
    storage_health_config: str = "disabled",
) -> dict:
    """Run the Iris physical-node collector once on every Kubernetes node.

    The storage health probe, when enabled, reads S3 credentials from ``storage_secret_volume``.
    """
    volume_mounts = [
        {"name": "config", "mountPath": "/etc/iris", "readOnly": True},
        {"name": "task-cache", "mountPath": cache_dir},
    ]
    volumes = [
        {"name": "config", "configMap": {"name": "iris-cluster-config"}},
        {"name": "task-cache", "hostPath": {"path": cache_dir, "type": "DirectoryOrCreate"}},
        {"name": "host-containerd", "hostPath": {"path": "/etc/containerd", "type": "Directory"}},
        {"name": "host-nvme", "hostPath": {"path": "/mnt/local", "type": "Directory"}},
    ]
    if storage_health_env is not None:
        volume_mounts.append({"name": storage_secret_volume["name"], "mountPath": STORAGE_SECRETS_DIR, "readOnly": True})
        volumes.append(storage_secret_volume)
    return {
        "apiVersion": "apps/v1",
        "kind": "DaemonSet",
        "metadata": {"name": _NODE_AGENT_NAME, "namespace": namespace},
        "spec": {
            "selector": {"matchLabels": {"app": _NODE_AGENT_NAME}},
            "updateStrategy": {
                "type": "RollingUpdate",
                "rollingUpdate": {"maxUnavailable": _NODE_AGENT_MAX_UNAVAILABLE},
            },
            "template": {
                "metadata": {
                    "labels": {"app": _NODE_AGENT_NAME},
                    "annotations": {
                        **(
                            {"iris.marin.community/storage-health-config": storage_health_config}
                            if storage_health_env is not None
                            else {}
                        ),
                        "iris.marin.community/cache-max-age-ms": (
                            str(cache_max_age.to_ms()) if cache_max_age is not None else "disabled"
                        ),
                    },
                },
                "spec": {
                    "serviceAccountName": NODE_AGENT_SERVICE_ACCOUNT,
                    **({"securityContext": {"fsGroup": SECRET_GROUP}} if storage_health_env is not None else {}),
                    "priorityClassName": IRIS_PRIORITY_CLASS_SYSTEM,
                    "hostNetwork": True,
                    "dnsPolicy": "ClusterFirstWithHostNet",
                    "terminationGracePeriodSeconds": 10,
                    "tolerations": [{"operator": "Exists"}],
                    "initContainers": [
                        {
                            "name": "runtime-storage",
                            "image": image,
                            "imagePullPolicy": "Always",
                            "command": [".venv/bin/python", "-m", "iris.cluster.node_agent.runtime_storage"],
                            "securityContext": {"runAsUser": 0, "runAsGroup": 0},
                            "resources": {
                                "requests": {"cpu": "50m", "memory": "32Mi"},
                                "limits": {"cpu": "1", "memory": "128Mi"},
                            },
                            "volumeMounts": [
                                {"name": "host-containerd", "mountPath": "/host-containerd"},
                                {"name": "host-nvme", "mountPath": "/mnt/local"},
                            ],
                        }
                    ],
                    "containers": [
                        {
                            "name": _NODE_AGENT_NAME,
                            "image": image,
                            "imagePullPolicy": "Always",
                            "command": [
                                ".venv/bin/python",
                                "-m",
                                "iris.cluster.node_agent",
                                "k8s",
                                "--config=/etc/iris/config.json",
                            ],
                            "env": [
                                *[{"name": key, "value": value} for key, value in (storage_health_env or {}).items()],
                                {
                                    "name": IRIS_NODE_NAME_ENV,
                                    "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}},
                                },
                                {
                                    "name": IRIS_NAMESPACE_ENV,
                                    "valueFrom": {"fieldRef": {"fieldPath": "metadata.namespace"}},
                                },
                            ],
                            "resources": {
                                "requests": {"cpu": "50m", "memory": "64Mi"},
                                "limits": {"cpu": "1", "memory": "512Mi"},
                            },
                            "volumeMounts": volume_mounts,
                        }
                    ],
                    "volumes": volumes,
                },
            },
        },
    }


def _build_controller_state_pvc(*, namespace: str) -> dict:
    """Build the PVC that stores the controller SQLite state."""
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": _CONTROLLER_STATE_PVC_NAME,
            "namespace": namespace,
            "labels": {"app": "iris-controller"},
        },
        "spec": {
            "accessModes": ["ReadWriteOnce"],
            "resources": {"requests": {"storage": _CONTROLLER_STATE_PVC_SIZE}},
        },
    }


# Namespace label the API server sets on every namespace (Kubernetes >= 1.21).
_NAMESPACE_NAME_LABEL = "kubernetes.io/metadata.name"
_DNS_NAMESPACE = "kube-system"
_DNS_PORT = 53


def _namespace_pods(namespace: str) -> dict:
    return {"namespaceSelector": {"matchLabels": {_NAMESPACE_NAME_LABEL: namespace}}}


def _internet_except(service_cidr: str) -> list[str]:
    blocked = [ipaddress.ip_network(cidr) for cidr in EGRESS_BLOCKED_CIDRS]
    if service_cidr:
        services = ipaddress.ip_network(service_cidr)
        if not any(services.subnet_of(network) for network in blocked if network.version == services.version):
            blocked.append(services)
    return [str(network) for network in blocked]


def build_egress_network_policy(namespace: str, network: TaskNetwork, service_cidr: str = "") -> dict:
    """Build the NetworkPolicy for pods whose egress label is ``network``.

    Both policies deny all ingress and allow egress to DNS in kube-system.
    INTERNET adds every IPv4 address outside ``EGRESS_BLOCKED_CIDRS`` and
    ``service_cidr``. Neither mode reaches the controller, finelog, worker RPC
    ports, other pods, or the metadata server. ``kubectl exec`` goes through
    the kubelet and is unaffected.
    """
    if network is TaskNetwork.CLUSTER:
        raise ValueError("cluster-network pods carry no egress NetworkPolicy")
    egress: list[dict] = [
        {
            "to": [_namespace_pods(_DNS_NAMESPACE)],
            "ports": [{"protocol": "UDP", "port": _DNS_PORT}, {"protocol": "TCP", "port": _DNS_PORT}],
        }
    ]
    if network is TaskNetwork.INTERNET:
        egress.append({"to": [{"ipBlock": {"cidr": "0.0.0.0/0", "except": _internet_except(service_cidr)}}]})
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": f"{EGRESS_NETWORK_POLICY_PREFIX}{network.value}", "namespace": namespace},
        "spec": {
            "podSelector": {"matchLabels": {EGRESS_LABEL: network.value}},
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [],
            "egress": egress,
        },
    }


def resolve_controller_storage_credentials(reference: str | Sequence[str] | None) -> tuple[str, str]:
    """Read the controller S3 pair from its configured or operator source."""
    if not reference:
        return _operator_storage_credentials()
    refs = as_secret_spec(reference)
    if not refs or not all(is_secret_reference(ref) for ref in refs):
        raise InfraError("controller.coreweave.storage_credentials_ref must be a secret reference")
    payload = resolve_secret_spec(refs).value
    try:
        credentials = json.loads(payload)
    except ValueError:
        raise InfraError("CoreWeave controller storage secret must contain a JSON key pair") from None
    store = store_config(StoreType.COREWEAVE)
    if isinstance(credentials, dict):
        key_id = credentials.get(store.key_id_env)
        key_secret = credentials.get(store.key_secret_env)
        if isinstance(key_id, str) and isinstance(key_secret, str) and key_id.strip() and key_secret.strip():
            return key_id.strip(), key_secret.strip()
    raise InfraError(f"CoreWeave controller storage secret requires {store.key_id_env} and {store.key_secret_env}")


def _operator_storage_credentials() -> tuple[str, str]:
    store = store_config(StoreType.COREWEAVE)
    key_id = get_secret(store.key_id_env)
    key_secret = get_secret(store.key_secret_env)
    if not key_id or not key_secret:
        raise InfraError(
            f"{store.key_id_env} and {store.key_secret_env} secrets are required for S3-compatible object storage"
        )
    return key_id, key_secret


def _storage_credential_files() -> tuple[tuple[str, str], ...]:
    """``(file name, CoreWeave key)`` pairs that deliver the controller's S3 pair.

    Rigging's CoreWeave store reads the ``CW_*`` names; generic S3 clients read the
    ``AWS_*`` names.
    """
    store = store_config(StoreType.COREWEAVE)
    return (
        (store.key_id_env, store.key_id_env),
        (store.key_secret_env, store.key_secret_env),
        ("AWS_ACCESS_KEY_ID", store.key_id_env),
        ("AWS_SECRET_ACCESS_KEY", store.key_secret_env),
    )


def _storage_secret_files(key_id: str, key_secret: str) -> dict[str, str]:
    store = store_config(StoreType.COREWEAVE)
    values = {store.key_id_env: key_id, store.key_secret_env: key_secret}
    return secret_file_contents(
        {path: values[key] for path, key in _storage_credential_files()},
        directory=Path(STORAGE_SECRETS_DIR),
    )


def controller_state_uses_s3(config: IrisClusterConfig) -> bool:
    """Whether controller state is stored in S3."""
    return config.storage.remote_state_dir.startswith("s3://")


def needs_controller_storage_credentials(config: IrisClusterConfig) -> bool:
    """Whether the controller or node-health probes use CoreWeave object storage."""
    provider = config.kubernetes_provider
    return controller_state_uses_s3(config) or bool(
        provider and provider.node_health and provider.node_health.storage is not None
    )


def _build_s3_task_env(endpoint: str) -> dict[str, str]:
    """Build the endpoint settings shared by infrastructure and task Pods."""
    store = store_config(StoreType.COREWEAVE)
    env: dict[str, str] = {}
    if endpoint:
        env["AWS_ENDPOINT_URL"] = endpoint
        env["AWS_REGION"] = "auto"
        env["AWS_DEFAULT_REGION"] = "auto"
        env["FSSPEC_S3"] = json.dumps(fsspec_s3_conf(endpoint))
        # The pod's node-local endpoint, under the name the CoreWeave store config reads,
        # so a bucket-routed filesystem in a task uses LOTA rather than the public VIP.
        env[store.endpoint_env] = endpoint
    return env


# ============================================================================
# Controller credential sources
# ============================================================================


def _apply_secret(kubectl: K8sService, namespace: str, name: str, values: Mapping[str, str]) -> None:
    """Create or replace an Opaque Secret of file-mounted credentials."""
    kubectl.apply_json(
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": name, "namespace": namespace},
            "type": "Opaque",
            "data": {key: base64.b64encode(value.encode()).decode() for key, value in values.items()},
        }
    )


class _ControllerSecretSource(Protocol):
    """Where the controller's signing key, principal directory, and S3 pair come from."""

    @property
    def storage_secret_name(self) -> str:
        """The Secret whose revision rolls the node agents."""
        ...

    def preflight(self, config: IrisClusterConfig) -> tuple[str, str] | None:
        """Validate the credentials without changing Kubernetes; return the S3 pair for rollout records."""
        ...

    def prepare(self, config: IrisClusterConfig) -> None:
        """Validate the credentials at the start of a deploy, before any cluster change."""
        ...

    def write(self, config: IrisClusterConfig) -> None: ...

    def delete(self, config: IrisClusterConfig) -> None: ...

    def controller_volume(self) -> dict: ...

    def storage_volume(self) -> dict: ...

    def storage_environment(self) -> dict[str, str]:
        """Settings the S3 clients in the controller and node agents need beyond the mounted files."""
        ...


class _WrittenSecrets:
    """Credentials the deploy resolves in the operator's shell and writes as Secrets.

    Preflight caches the values, so a deploy that follows a long image build
    writes the values that preflight validated.
    """

    storage_secret_name = STORAGE_SECRET_NAME

    def __init__(self, kubectl: K8sService, namespace: str):
        self._kubectl = kubectl
        self._namespace = namespace
        self._controller_secret_specs: tuple[tuple[str, ...], ...] = ()
        self._controller_env: dict[str, str] | None = None
        self._storage_credentials_ref: tuple[str, ...] = ()
        self._storage_credentials: tuple[str, str] | None = None

    def preflight(self, config: IrisClusterConfig) -> tuple[str, str] | None:
        env = resolve_controller_secrets(config)
        auth = (
            config.auth.model_copy(update={"principal_directory": env.get(PRINCIPAL_DIRECTORY_ENV_VAR, "")})
            if config.auth
            else None
        )
        resolve_principal_references(config.model_copy(update={"auth": auth}))
        cw = config.controller.coreweave
        assert cw is not None
        reference = as_secret_spec(cw.storage_credentials_ref) if cw.storage_credentials_ref else ()
        credentials = (
            resolve_controller_storage_credentials(reference)
            if reference and needs_controller_storage_credentials(config)
            else None
        )
        self._storage_credentials = credentials
        self._storage_credentials_ref = reference
        self._controller_secret_specs = _controller_secret_specs(config)
        self._controller_env = env
        return credentials if controller_state_uses_s3(config) else None

    def prepare(self, config: IrisClusterConfig) -> None:
        """Reuse the preflight values unless the config's references changed since."""
        cw = config.controller.coreweave
        assert cw is not None
        reference = as_secret_spec(cw.storage_credentials_ref) if cw.storage_credentials_ref else ()
        if (
            self._controller_env is None
            or self._controller_secret_specs != _controller_secret_specs(config)
            or self._storage_credentials_ref != reference
            or (reference and (self._storage_credentials is not None) != needs_controller_storage_credentials(config))
        ):
            self.preflight(config)

    def write(self, config: IrisClusterConfig) -> None:
        assert self._controller_env is not None
        if needs_controller_storage_credentials(config):
            credentials = self._storage_credentials or resolve_controller_storage_credentials(None)
            _apply_secret(self._kubectl, self._namespace, STORAGE_SECRET_NAME, _storage_secret_files(*credentials))
        if self._controller_env:
            _apply_secret(self._kubectl, self._namespace, CONTROLLER_SECRET_NAME, self._controller_env)

    def delete(self, config: IrisClusterConfig) -> None:
        if controller_state_uses_s3(config):
            self._kubectl.delete(K8sResource.SECRETS, STORAGE_SECRET_NAME)
        if _projects_controller_env_secret(config):
            self._kubectl.delete(K8sResource.SECRETS, CONTROLLER_SECRET_NAME)

    def controller_volume(self) -> dict:
        return {
            "name": CONTROLLER_SECRET_NAME,
            "secret": {"secretName": CONTROLLER_SECRET_NAME, "defaultMode": SECRET_FILE_MODE},
        }

    def storage_volume(self) -> dict:
        return {
            "name": STORAGE_SECRET_NAME,
            "secret": {"secretName": STORAGE_SECRET_NAME, "defaultMode": SECRET_FILE_MODE},
        }

    def storage_environment(self) -> dict[str, str]:
        return {AWS_SHARED_CREDENTIALS_FILE_ENV: STORAGE_CREDENTIALS_FILE}


class _SyncedSecrets:
    """Credentials an external sync (OpenBao through VSO) keeps in the namespace.

    The deploy reads them to validate, then only mounts them: it never writes or
    deletes them. The mounted files update in place when the sync rotates a
    value. Rigging reads them on each lookup, but clients built at startup,
    such as the controller's bundle store, keep the old value until the
    controller restarts.
    """

    def __init__(self, kubectl: K8sService, namespace: str, synced: CoreweaveSyncedSecrets):
        self._kubectl = kubectl
        self._namespace = namespace
        self._synced = synced
        self.storage_secret_name = synced.storage_credentials

    def preflight(self, config: IrisClusterConfig) -> tuple[str, str] | None:
        values = self._read({*self._controller_items(), *self._storage_items()})
        directory = values[(self._synced.principal_directory, PRINCIPAL_DIRECTORY_ENV_VAR)]
        auth = (config.auth or AuthConfig()).model_copy(update={"principal_directory": directory})
        resolve_principal_references(config.model_copy(update={"auth": auth}))
        if not controller_state_uses_s3(config):
            return None
        store = store_config(StoreType.COREWEAVE)
        secret = self._synced.storage_credentials
        return values[(secret, store.key_id_env)], values[(secret, store.key_secret_env)]

    def prepare(self, config: IrisClusterConfig) -> None:
        self.preflight(config)

    def write(self, config: IrisClusterConfig) -> None:
        """The sync owns the Secrets."""

    def delete(self, config: IrisClusterConfig) -> None:
        """The sync owns the Secrets and would recreate them."""

    def controller_volume(self) -> dict:
        return self._projected_volume(CONTROLLER_SECRET_NAME, self._controller_items())

    def storage_volume(self) -> dict:
        return self._projected_volume(STORAGE_SECRET_NAME, self._storage_items())

    def storage_environment(self) -> dict[str, str]:
        return {}

    def _controller_items(self) -> list[tuple[str, str, str]]:
        """``(secret, key, file name)`` triples for the controller-only volume."""
        return [
            (self._synced.signing_key, SIGNING_KEY_ENV_VAR, SIGNING_KEY_ENV_VAR),
            (self._synced.principal_directory, PRINCIPAL_DIRECTORY_ENV_VAR, PRINCIPAL_DIRECTORY_ENV_VAR),
        ]

    def _storage_items(self) -> list[tuple[str, str, str]]:
        return [(self._synced.storage_credentials, key, path) for path, key in _storage_credential_files()]

    def _read(self, items: Iterable[tuple[str, str, str]]) -> dict[tuple[str, str], str]:
        """Read each ``(secret, key)`` value, failing when a Secret is absent or a value is absent or blank."""
        secrets: dict[str, dict | None] = {}
        values: dict[tuple[str, str], str] = {}
        for name, key, _ in sorted(items):
            if name not in secrets:
                secrets[name] = self._kubectl.get_json(K8sResource.SECRETS, name)
            secret = secrets[name]
            if secret is None:
                raise InfraError(f"Synced Secret {self._namespace}/{name} does not exist")
            value = base64.b64decode((secret.get("data") or {}).get(key, "")).decode().strip()
            if not value:
                raise InfraError(f"Synced Secret {self._namespace}/{name} has no value for {key}")
            values[(name, key)] = value
        return values

    @staticmethod
    def _projected_volume(name: str, items: Sequence[tuple[str, str, str]]) -> dict:
        by_secret: dict[str, list[dict[str, str]]] = {}
        for secret, key, path in items:
            by_secret.setdefault(secret, []).append({"key": key, "path": path})
        return {
            "name": name,
            "projected": {
                "defaultMode": SECRET_FILE_MODE,
                "sources": [{"secret": {"name": secret, "items": entries}} for secret, entries in by_secret.items()],
            },
        }


# ============================================================================
# K8sControllerProvider
# ============================================================================


class K8sControllerProvider:
    """Controller lifecycle + connectivity for Kubernetes (CoreWeave CKS) clusters.

    Manages RBAC, ConfigMap, Deployment, Service, NodePools, and S3 credential
    Secrets. Implements the ControllerProvider protocol.
    """

    def __init__(
        self,
        config: CoreweavePlatformConfig,
        label_prefix: str,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        kubectl: K8sService | None = None,
    ):
        self._config = config
        self._namespace = config.namespace or "iris"
        self._region = config.region
        self._label_prefix = label_prefix
        self._iris_labels = Labels(label_prefix)
        if kubectl is not None:
            self._kubectl: K8sService = kubectl
        else:
            # KUBECONFIG (when exported) picks the file, but the configured context
            # always binds — so a stale env var cannot redirect operations to
            # whatever cluster that file's current-context happens to point at.
            self._kubectl = CloudK8sService(
                namespace=self._namespace,
                kubeconfig_path=None if os.environ.get("KUBECONFIG") else (config.kubeconfig_path or None),
                context=config.kube_context or None,
                timeout=_KUBECTL_TIMEOUT,
            )
        self._poll_interval = poll_interval
        self._shutdown_event = threading.Event()
        self._s3_enabled = False
        self._written_secrets = _WrittenSecrets(self._kubectl, self._namespace)

    @property
    def kubectl(self) -> K8sService:
        return self._kubectl

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def iris_labels(self) -> Labels:
        return self._iris_labels

    # -- ControllerProvider protocol methods -----------------------------------

    def discover_controller(self, controller_config: ControllerVmConfig) -> str:
        cw = controller_config.coreweave
        service_name = cw.service_name or "iris-controller-svc"
        port = cw.port or 10000
        return f"{service_name}.{self._namespace}.svc.cluster.local:{port}"

    def preflight_controller(self, config: IrisClusterConfig) -> tuple[str, str] | None:
        """Validate deploy-side secrets without changing Kubernetes resources.

        Returns the controller's S3 key ID and secret when its state is in S3, so
        the caller can use the same pair for rollout record I/O.
        """
        return self._secret_source(config).preflight(config)

    def _secret_source(self, config: IrisClusterConfig) -> _ControllerSecretSource:
        synced = _synced_secrets(config)
        if synced is None:
            return self._written_secrets
        return _SyncedSecrets(self._kubectl, self._namespace, synced)

    def start_controller(self, config: IrisClusterConfig, *, fresh: bool = False) -> str:
        """Start the controller, reconciling all resources. Returns address (host:port).

        Fully idempotent: always applies ConfigMap, Deployment, and Service
        (all no-ops if unchanged). wait_for_deployment_ready returns
        immediately if the Deployment is already available.
        """
        cw = config.controller.coreweave
        port = cw.port or 10000
        service_name = cw.service_name or "iris-controller-svc"
        if not cw.scale_group and not cw.node_selector:
            raise InfraError("CoreWeave controller config must set scale_group or node_selector")
        if cw.scale_group and cw.scale_group not in config.scale_groups:
            raise InfraError(
                f"Controller scale_group {cw.scale_group!r} not found in scale_groups: "
                f"{list(config.scale_groups.keys())}"
            )

        secrets = self._secret_source(config)
        secrets.prepare(config)

        # storage.local_state_dir set => mount it from node-local hostPath rather
        # than the default network-attached PVC.
        local_state_hostpath = bool(config.storage.local_state_dir)
        state_mount_path = config.storage.local_state_dir or _DEFAULT_STATE_MOUNT_PATH

        self.verify_prerequisites(config)

        # Resolve values only in the deploy process; rendered config carries paths.
        assert_no_inlined_secrets(config)
        self._s3_enabled = controller_state_uses_s3(config)
        default_env = _build_s3_task_env(self._config.object_storage_endpoint) if self._s3_enabled else {}
        storage_health = config.kubernetes_provider.node_health and config.kubernetes_provider.node_health.storage
        secrets.write(config)
        storage_environment = {
            **default_env,
            **config.defaults.task_env,
            SECRETS_DIR_ENV: STORAGE_SECRETS_DIR,
            **secrets.storage_environment(),
        }
        config = config.model_copy(deep=True)
        config.defaults.task_env = {**default_env, **config.defaults.task_env}
        self.ensure_egress_network_policies(config)

        if storage_health is not None:
            # A Secret revision rolls agents and fences reports from old clients.
            secret = self._kubectl.get_json(K8sResource.SECRETS, secrets.storage_secret_name)
            assert secret is not None
            environment_revision = hashlib.sha256(
                json.dumps(
                    [secret["metadata"]["uid"], secret["metadata"]["resourceVersion"], config.defaults.task_env],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            storage_health = storage_health.model_copy(update={"environment_revision": environment_revision})
            node_health = config.kubernetes_provider.node_health.model_copy(update={"storage": storage_health})
            config = config.model_copy(
                update={
                    "kubernetes_provider": config.kubernetes_provider.model_copy(update={"node_health": node_health})
                }
            )

        config_json = self._config_json_for_configmap(config)
        configmap_manifest = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "iris-cluster-config", "namespace": self._namespace},
            "data": {"config.json": config_json},
        }
        self._kubectl.apply_json(configmap_manifest)
        logger.info("ConfigMap iris-cluster-config applied")

        self.ensure_kueue_queues(config)
        self.ensure_priority_classes()
        cache_dir = config.kubernetes_provider.cache_dir or DEFAULT_TASK_CACHE_DIR
        self._kubectl.apply_json(
            _build_node_agent_daemonset(
                namespace=self._namespace,
                image=config.controller.image,
                cache_dir=cache_dir,
                storage_secret_volume=secrets.storage_volume(),
                cache_max_age=config.kubernetes_provider.cache_max_age,
                storage_health_env=(storage_environment if storage_health is not None else None),
                storage_health_config=(storage_health.model_dump_json() if storage_health is not None else "disabled"),
            )
        )
        logger.info("DaemonSet %s applied", _NODE_AGENT_NAME)
        if local_state_hostpath:
            logger.info("controller local state uses node-local hostPath %s (no PVC)", state_mount_path)
        else:
            self._kubectl.apply_json(_build_controller_state_pvc(namespace=self._namespace))
            logger.info("PersistentVolumeClaim %s applied", _CONTROLLER_STATE_PVC_NAME)

        broker = config.auth.storage_credentials_broker if config.auth is not None else None
        secret_volumes = [
            volume
            for volume, projected in (
                (secrets.storage_volume(), controller_state_uses_s3(config)),
                (secrets.controller_volume(), _projects_controller_env_secret(config)),
            )
            if projected
        ]
        deploy_kwargs = dict(
            namespace=self._namespace,
            image=config.controller.image,
            port=port,
            node_selector={
                _KUBERNETES_ARCH_LABEL: _CONTROLLER_ARCH,
                **({self._iris_labels.iris_scale_group: cw.scale_group} if cw.scale_group else {}),
                **({"kubernetes.io/hostname": cw.hostname} if cw.hostname else {}),
                **cw.node_selector,
            },
            extra_tolerations=cw.tolerations,
            secret_volumes=secret_volumes,
            environment={**config.defaults.task_env, **storage_environment},
            state_mount_path=state_mount_path,
            local_state_hostpath=local_state_hostpath,
            checkpoint_interval_seconds=config.controller.checkpoint_interval_seconds,
            openbao_token_audience=broker.k8s_auth_audience if broker is not None else "",
        )
        deploy_manifest = _build_controller_deployment(**deploy_kwargs, fresh=fresh)
        # Always stop the old controller before starting the new one. The
        # SQLite state PVC is ReadWriteOnce and a rolling update could briefly
        # mount it from two pods on the same node, corrupting the DB. Iris
        # restarts are fast and clients tolerate a short controller outage, so a
        # clean stop/start is simpler and safer than any overlap-avoidance hack.
        # The PVC is intentionally retained across the restart so the new
        # controller reuses the local DB (a --fresh controller wipes its DB
        # directory itself after starting).
        self._delete_controller_deployment_and_wait()
        self._kubectl.apply_json(deploy_manifest)
        logger.info("Controller Deployment iris-controller applied")

        svc_manifest = {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": service_name, "namespace": self._namespace},
            "spec": {
                "selector": {"app": "iris-controller"},
                "ports": [{"port": port, "targetPort": port}],
                "type": "ClusterIP",
            },
        }
        self._kubectl.apply_json(svc_manifest)
        logger.info("Controller Service %s applied", service_name)

        pdb_manifest = {
            "apiVersion": "policy/v1",
            "kind": "PodDisruptionBudget",
            "metadata": {"name": "iris-controller-pdb", "namespace": self._namespace},
            "spec": {
                "minAvailable": 1,
                "selector": {"matchLabels": {"app": "iris-controller"}},
            },
        }
        self._kubectl.apply_json(pdb_manifest)
        logger.info("PodDisruptionBudget iris-controller-pdb applied")

        self.wait_for_deployment_ready()
        self._kubectl.rollout_status(K8sResource.DEPLOYMENTS, "iris-controller")

        if fresh:
            self._persist_deployment_without_fresh(deploy_kwargs)

        return self.discover_controller(config.controller)

    def _persist_deployment_without_fresh(self, deploy_kwargs: dict) -> None:
        """Re-apply the controller Deployment with ``--fresh`` stripped from the pod command.

        ``--fresh`` baked into the pod ``command`` persists in the template, so any
        involuntary respawn (eviction, node upgrade, OOMKill) comes back ``--fresh``
        and wipes live job state — the failure in issue #6808. The fresh controller
        has already emitted an (empty) checkpoint by now, so re-applying without the
        flag makes ``--fresh`` mean "ignore existing state on this deploy" rather
        than "wipe on every restart forever".
        """
        logger.info("Re-applying controller Deployment without --fresh so the wipe is one-shot")
        self._kubectl.apply_json(_build_controller_deployment(**deploy_kwargs, fresh=False))
        self.wait_for_deployment_ready()
        self._kubectl.rollout_status(K8sResource.DEPLOYMENTS, "iris-controller")

    def restart_controller(self, config: IrisClusterConfig) -> str:
        return self.start_controller(config)

    def _delete_controller_deployment_and_wait(self) -> None:
        """Wait for the old controller to completely be stopped so we can reuse the PV."""
        self._kubectl.delete(K8sResource.DEPLOYMENTS, "iris-controller")
        deadline = Deadline.from_seconds(_DEPLOYMENT_DELETE_TIMEOUT)
        while not self._shutdown_event.is_set():
            deployment_gone = self._kubectl.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is None
            pods = self._kubectl.list_json(K8sResource.PODS, labels={"app": "iris-controller"})
            if deployment_gone and not pods:
                logger.info("Controller Deployment iris-controller and its Pods deleted")
                return
            if deadline.expired():
                pod_names = [p.get("metadata", {}).get("name", "") for p in pods]
                raise InfraError(
                    f"Controller Deployment iris-controller did not fully delete within "
                    f"{_DEPLOYMENT_DELETE_TIMEOUT}s (deployment_gone={deployment_gone}, "
                    f"pods still present: {pod_names})"
                )
            self._shutdown_event.wait(self._poll_interval)

    def stop_controller(self, config: IrisClusterConfig) -> None:
        cw = config.controller.coreweave
        service_name = cw.service_name or "iris-controller-svc"

        self._kubectl.delete(K8sResource.DEPLOYMENTS, "iris-controller")
        self._kubectl.delete(K8sResource.DAEMONSETS, _NODE_AGENT_NAME)
        self._kubectl.delete(K8sResource.SERVICES, service_name)
        self._kubectl.delete(K8sResource.PDBS, "iris-controller-pdb")
        self._kubectl.delete(K8sResource.CONFIGMAPS, "iris-cluster-config")
        self._kubectl.delete(K8sResource.PERSISTENT_VOLUME_CLAIMS, _CONTROLLER_STATE_PVC_NAME)
        self._secret_source(config).delete(config)

        # RBAC (ClusterRole/ClusterRoleBinding) is IaC-provisioned (spec.md §4), not deleted
        # here: verify_prerequisites hard-fails the next start_controller if it's missing, so
        # deleting it on stop would break a plain `iris cluster stop && iris cluster start`.
        logger.info("Controller resources deleted")

    def stop_all(
        self,
        config: IrisClusterConfig,
        dry_run: bool = False,
    ) -> list[str]:
        target_names = ["controller"]
        if dry_run:
            return target_names
        self.stop_controller(config)
        return target_names

    def tunnel(
        self,
        address: str,
        local_port: int | None = None,
    ) -> AbstractContextManager[str]:
        # address is like "iris-controller-svc.iris.svc.cluster.local:10000"
        host, port_str = address.rsplit(":", 1)
        service_name = host.split(".")[0]
        remote_port = int(port_str)
        return self._kubectl.port_forward(
            service_name=service_name,
            remote_port=remote_port,
            local_port=local_port,
        )

    def resolve_image(self, image: str, zone: str | None = None) -> str:
        return image

    def debug_report(self) -> None:
        """Log controller pod termination reason and previous container logs."""
        pods = self._kubectl.list_json(K8sResource.PODS, labels={"app": "iris-controller"})
        if not pods:
            logger.warning("Post-mortem: no controller pods found")
            return

        for pod in pods:
            name = pod.get("metadata", {}).get("name", "unknown")
            phase = pod.get("status", {}).get("phase", "Unknown")

            for cs in pod.get("status", {}).get("containerStatuses", []):
                restarts = cs.get("restartCount", 0)
                terminated = cs.get("lastState", {}).get("terminated", {})
                if terminated:
                    logger.warning(
                        "Post-mortem %s: phase=%s reason=%s exitCode=%s restarts=%d",
                        name,
                        phase,
                        terminated.get("reason"),
                        terminated.get("exitCode"),
                        restarts,
                    )
                else:
                    logger.warning("Post-mortem %s: phase=%s restarts=%d", name, phase, restarts)

            prev_logs = self._kubectl.logs(name, tail=50, previous=True)
            if prev_logs:
                logger.warning("Post-mortem %s previous logs:\n%s", name, prev_logs)

    def shutdown(self) -> None:
        self._shutdown_event.set()

    # -- IaC-provisioned prerequisites -------------------------------------------

    def rbac_cluster_role_name(self) -> str:
        """Namespace-qualified ClusterRole name to avoid collisions across Iris instances."""
        return cluster_role_name(self._namespace)

    def verify_prerequisites(self, config: IrisClusterConfig) -> None:
        """Assert IaC-provisioned prerequisites exist before starting the controller.

        Checks the Namespace, iris-controller ServiceAccount, namespace-qualified
        ClusterRole/ClusterRoleBinding, one NodePool per non-skipped scale group,
        the configured sandbox RuntimeClass, the Kueue ClusterQueue and its
        referenced ResourceFlavors, and (best-effort) the IngressClass.
        Iris-owned resources are provisioned by `infra/pulumi`; the sandbox
        RuntimeClass is CoreWeave's. This method creates nothing. Raises
        PrerequisitesNotProvisionedError enumerating every missing object if any are absent.
        """
        missing: list[str] = []

        if self._kubectl.get_json(K8sResource.NAMESPACES, self._namespace) is None:
            missing.append(f"Namespace/{self._namespace}")
        if self._kubectl.get_json(K8sResource.SERVICE_ACCOUNTS, "iris-controller") is None:
            missing.append(f"ServiceAccount/{self._namespace}/iris-controller")
        if self._kubectl.get_json(K8sResource.SERVICE_ACCOUNTS, NODE_AGENT_SERVICE_ACCOUNT) is None:
            missing.append(f"ServiceAccount/{self._namespace}/{NODE_AGENT_SERVICE_ACCOUNT}")
        role_name = self.rbac_cluster_role_name()
        if self._kubectl.get_json(K8sResource.CLUSTER_ROLES, role_name) is None:
            missing.append(f"ClusterRole/{role_name}")
        if self._kubectl.get_json(K8sResource.CLUSTER_ROLE_BINDINGS, role_name) is None:
            missing.append(f"ClusterRoleBinding/{role_name}")
        controller_role = self._kubectl.get_json(K8sResource.ROLES, CONTROLLER_ROLE_NAME)
        if controller_role is None:
            missing.append(f"Role/{self._namespace}/{CONTROLLER_ROLE_NAME}")
        elif config.kubernetes_provider.cilium is not None and not _grants_cilium_policy_writes(
            controller_role.get("rules", [])
        ):
            missing.append(
                f"Role/{self._namespace}/{CONTROLLER_ROLE_NAME} rule granting create and patch on cilium.io "
                "ciliumnetworkpolicies (kubernetes_provider.cilium)"
            )
        if self._kubectl.get_json(K8sResource.ROLE_BINDINGS, CONTROLLER_ROLE_NAME) is None:
            missing.append(f"RoleBinding/{self._namespace}/{CONTROLLER_ROLE_NAME}")
        if self._kubectl.get_json(K8sResource.ROLES, TASK_SECRET_ROLE_NAME) is None:
            missing.append(f"Role/{self._namespace}/{TASK_SECRET_ROLE_NAME}")
        if self._kubectl.get_json(K8sResource.ROLE_BINDINGS, TASK_SECRET_ROLE_NAME) is None:
            missing.append(f"RoleBinding/{self._namespace}/{TASK_SECRET_ROLE_NAME}")
        agent_cluster_role = node_agent_qualified_role_name(self._namespace)
        if self._kubectl.get_json(K8sResource.CLUSTER_ROLES, agent_cluster_role) is None:
            missing.append(f"ClusterRole/{agent_cluster_role}")
        if self._kubectl.get_json(K8sResource.CLUSTER_ROLE_BINDINGS, agent_cluster_role) is None:
            missing.append(f"ClusterRoleBinding/{agent_cluster_role}")
        if self._kubectl.get_json(K8sResource.ROLES, NODE_AGENT_ROLE_NAME) is None:
            missing.append(f"Role/{self._namespace}/{NODE_AGENT_ROLE_NAME}")
        if self._kubectl.get_json(K8sResource.ROLE_BINDINGS, NODE_AGENT_ROLE_NAME) is None:
            missing.append(f"RoleBinding/{self._namespace}/{NODE_AGENT_ROLE_NAME}")

        runtime_class = config.kubernetes_provider.sandbox_runtime_class
        if self._kubectl.get_json(K8sResource.RUNTIME_CLASSES, runtime_class) is None:
            missing.append(f"RuntimeClass/{runtime_class} (provided by CoreWeave, not by pulumi up)")

        label_prefix = config.platform.label_prefix
        for name, sg in config.scale_groups.items():
            cw = sg.slice_template.coreweave if sg.slice_template is not None else None
            if cw is None or not cw.instance_type:
                continue
            pool_name = nodepool_name(label_prefix, name)
            if self._kubectl.get_json(K8sResource.NODE_POOLS, pool_name) is None:
                missing.append(f"NodePool/{pool_name}")

        cluster_queue_name = config.kubernetes_provider.kueue.cluster_queue
        cluster_queue = self._kubectl.get_json(K8sResource.CLUSTER_QUEUES, cluster_queue_name)
        if cluster_queue is None:
            missing.append(f"ClusterQueue/{cluster_queue_name}")
        else:
            flavor_names = {
                flavor["name"]
                for resource_group in cluster_queue["spec"]["resourceGroups"]
                for flavor in resource_group["flavors"]
            }
            for flavor_name in sorted(flavor_names):
                if self._kubectl.get_json(K8sResource.RESOURCE_FLAVORS, flavor_name) is None:
                    missing.append(f"ResourceFlavor/{flavor_name}")

        ingress_class = _ingress_class_from_provisioning(config)
        if ingress_class and self._kubectl.get_json(K8sResource.INGRESS_CLASSES, ingress_class) is None:
            missing.append(f"IngressClass/{ingress_class}")

        if missing:
            raise PrerequisitesNotProvisionedError(
                "IaC-provisioned prerequisites missing: "
                + ", ".join(missing)
                + f". Run: cd infra/pulumi && pulumi stack select {config.name} && pulumi up"
            )

    # -- Kueue ------------------------------------------------------------------

    def ensure_kueue_queues(self, config: IrisClusterConfig) -> None:
        """Reconcile the namespaced Kueue LocalQueue this cluster dispatches into.

        The Kueue operator, ClusterQueue, ResourceFlavor and Topology CRs are
        cluster-global and admin-provisioned out of band (the CKS cluster is
        shared across tenants); see scripts/install_kueue.py. Iris owns
        only its own LocalQueue, binding its namespace to the admin ClusterQueue.
        The LocalQueue name is derived from label_prefix, not configured. Kueue is
        mandatory on the K8s backend (every pod is admitted through it), so a missing
        cluster_queue is a fail-fast misconfiguration, not a skip.
        """
        cluster_queue = config.kubernetes_provider.kueue.cluster_queue
        if not cluster_queue:
            raise ValueError(
                "kubernetes_provider.kueue.cluster_queue is required: the K8s backend admits every "
                "pod through Kueue. Provision it with scripts/install_kueue.py --with-queues."
            )
        name = local_queue_name(self._label_prefix)
        manifest = {
            "apiVersion": "kueue.x-k8s.io/v1beta1",
            "kind": "LocalQueue",
            "metadata": {"name": name, "namespace": self._namespace},
            "spec": {"clusterQueue": cluster_queue},
        }
        self._kubectl.apply_json(manifest)
        logger.info("LocalQueue %s applied (clusterQueue=%s)", name, cluster_queue)

    def ensure_priority_classes(self) -> None:
        """Create or update the Iris Pod and Kueue Workload priority classes.

        PriorityClass is cluster-scoped. Iris owns these names; any cluster
        running Iris gets them so pods are stamped without manual admin setup.

        Priority values (see IRIS_PRIORITY_CLASSES):
          iris-system     10000  — control plane, Iris, Finelog, and hero work
          iris-production  1000  — admin production work; below system
          iris-interactive   10  — normal user work
          iris-batch          5  — opportunistic
          iris-scavenger      0  — idle capacity only; can preempt CoreWeave NHC
        """
        for name, value, preemption_policy in IRIS_PRIORITY_CLASSES:
            manifest = build_priority_class_manifest(name, value, preemption_policy)
            existing = self._kubectl.get_json(K8sResource.PRIORITY_CLASSES, name)
            if existing and (existing.get("value") != value or existing.get("preemptionPolicy") != preemption_policy):
                # PriorityClass.value and preemptionPolicy are immutable. Existing
                # pods keep their admitted numeric priority after the class is
                # deleted, and new pods resolve the recreated class.
                logger.info("Replacing immutable PriorityClass %s", name)
                self._kubectl.delete(K8sResource.PRIORITY_CLASSES, name)
            self._kubectl.apply_json(manifest)
        for priority_class in IRIS_WORKLOAD_PRIORITY_CLASSES:
            self._kubectl.apply_json(build_workload_priority_class(priority_class.name, priority_class.value))
        logger.info(
            "PriorityClasses applied: %s; WorkloadPriorityClasses applied: %s",
            ", ".join(name for name, _, _ in IRIS_PRIORITY_CLASSES),
            ", ".join(priority_class.name for priority_class in IRIS_WORKLOAD_PRIORITY_CLASSES),
        )

    # -- Storage Detection ----------------------------------------------------

    # -- Storage credential delivery ----------------------------------------

    def ensure_egress_network_policies(self, config: IrisClusterConfig) -> None:
        """Create the policies for pods off the cluster network, one per egress policy.

        INTERNET and NONE get NetworkPolicies. ALLOWLIST gets the namespace-wide
        CiliumNetworkPolicy when ``kubernetes_provider.cilium`` is set.
        Never deleted on stop: they select only labeled pods, and removing one
        while such a pod runs would reconnect it to the controller or, for
        ALLOWLIST, cut it off from everything.
        """
        service_cidr = config.kubernetes_provider.service_cidr
        for network in (TaskNetwork.NONE, TaskNetwork.INTERNET):
            self._kubectl.apply_json(build_egress_network_policy(self._namespace, network, service_cidr))
        cilium = config.kubernetes_provider.cilium
        if cilium is not None:
            self._kubectl.apply_json(
                allowlist_policy_manifest(
                    self._namespace, config.defaults.egress_allowlist.allow, cilium.egress_endpoints
                )
            )

    # -- Deployment readiness --------------------------------------------------

    def wait_for_deployment_ready(self) -> None:
        """Poll controller Deployment until availableReplicas >= 1.

        Checks Pod-level events and conditions to detect fatal errors early
        (e.g. missing Secrets, image pull failures) rather than silently
        waiting for the full timeout.
        """
        deadline = Deadline.from_seconds(_DEPLOYMENT_READY_TIMEOUT)
        last_status_log = 0.0
        status_log_interval = 30.0
        prev_pod_state: tuple[str, str] | None = None

        while not self._shutdown_event.is_set():
            if deadline.expired():
                raise InfraError(
                    f"Controller Deployment iris-controller did not become available within {_DEPLOYMENT_READY_TIMEOUT}s"
                )
            data = self._kubectl.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
            if data is not None:
                available = data.get("status", {}).get("availableReplicas", 0)
                if available >= 1:
                    logger.info("Controller Deployment iris-controller is available")
                    return

                now = time.monotonic()
                if now - last_status_log >= status_log_interval:
                    last_status_log = now
                    remaining = int(deadline.remaining_seconds())
                    logger.info(
                        "Waiting for controller Deployment (availableReplicas=%d, %ds remaining)",
                        available,
                        remaining,
                    )

                pods = self._check_controller_pods_health()

                if pods:
                    pod = pods[0]
                    phase = pod.get("status", {}).get("phase", "Unknown")
                    node = pod.get("spec", {}).get("nodeName") or "<none>"
                    pod_state = (phase, node)
                    if pod_state != prev_pod_state:
                        logger.info("Controller pod: phase=%s node=%s", phase, node)
                        prev_pod_state = pod_state

            self._shutdown_event.wait(self._poll_interval)
        raise InfraError("K8sControllerProvider shutting down while waiting for controller Deployment")

    # Waiting reasons that indicate the container image cannot be pulled.
    _IMAGE_PULL_REASONS = frozenset({"ImagePullBackOff", "ErrImagePull", "InvalidImageName"})

    # Waiting reasons that indicate the container keeps crashing after start.
    _CRASH_LOOP_REASONS = frozenset({"CrashLoopBackOff"})

    # Minimum restarts before treating CrashLoopBackOff as fatal.
    _CRASH_LOOP_MIN_RESTARTS = 2

    def _check_controller_pods_health(self) -> list[dict]:
        """Check controller Pods for fatal conditions and fail fast.

        Detects three categories of unrecoverable failure:
        1. Image pull errors (ErrImagePull, ImagePullBackOff)
        2. Container crash loops (CrashLoopBackOff)
        3. Volume/secret mount failures (via events)
        """
        pods = self._kubectl.list_json(K8sResource.PODS, labels={"app": "iris-controller"})
        for pod in pods:
            pod_name = pod.get("metadata", {}).get("name", "")
            status = pod.get("status", {})

            for cs in status.get("containerStatuses", []) + status.get("initContainerStatuses", []):
                waiting = cs.get("state", {}).get("waiting", {})
                reason = waiting.get("reason", "")
                message = waiting.get("message", "")
                container_name = cs.get("name", "")
                restart_count = cs.get("restartCount", 0)

                if reason in self._IMAGE_PULL_REASONS:
                    raise InfraError(f"Controller Pod {pod_name} has fatal error: {reason}: {message}")

                if reason == "CreateContainerConfigError":
                    raise InfraError(f"Controller Pod {pod_name} has fatal error: {reason}: {message}")

                if reason in self._CRASH_LOOP_REASONS and restart_count >= self._CRASH_LOOP_MIN_RESTARTS:
                    log_tail = self._kubectl.logs(pod_name, container=container_name, tail=30, previous=True)
                    raise InfraError(
                        f"Controller Pod {pod_name} is in {reason} "
                        f"(restarts={restart_count}).\n"
                        f"Last logs:\n{log_tail}"
                    )

            conditions = status.get("conditions", [])
            for cond in conditions:
                if cond.get("type") == "ContainersReady" and cond.get("status") == "False":
                    cond_reason = cond.get("reason", "")
                    cond_message = cond.get("message", "")
                    if cond_reason:
                        logger.info("Controller Pod %s not ready: %s: %s", pod_name, cond_reason, cond_message)

        self._check_controller_pod_events()
        return pods

    # Known-fatal event reasons that will never self-resolve
    _FATAL_EVENT_REASONS = frozenset(
        {
            "FailedMount",
            "FailedAttachVolume",
        }
    )

    # Grace period before treating FailedMount as fatal.
    _MOUNT_FAILURE_GRACE_SECONDS = 90.0

    def _check_controller_pod_events(self) -> None:
        """Query events for controller Pods and fail fast on fatal warnings.

        Uses ``kubectl get events --field-selector`` to find Warning events
        for controller Pods. After a grace period, known-fatal events
        (e.g. FailedMount for a missing Secret) cause an immediate failure
        instead of waiting for the full deployment timeout.
        """
        pods = self._kubectl.list_json(K8sResource.PODS, labels={"app": "iris-controller"})
        for pod in pods:
            pod_name = pod.get("metadata", {}).get("name", "")
            if not pod_name:
                continue

            events = self._kubectl.get_events(
                field_selector=f"involvedObject.name={pod_name},type=Warning",
            )
            for event in events:
                reason = event.get("reason", "")
                message = event.get("message", "")
                count = event.get("count", 1)

                if reason in self._FATAL_EVENT_REASONS and count >= 3:
                    first_ts = event.get("firstTimestamp", "")
                    last_ts = event.get("lastTimestamp", "")
                    if first_ts and last_ts:
                        try:
                            first = parse_k8s_timestamp(first_ts)
                            last = parse_k8s_timestamp(last_ts)
                            span = (last - first).total_seconds()
                            if span >= self._MOUNT_FAILURE_GRACE_SECONDS:
                                raise InfraError(
                                    f"Controller Pod {pod_name} has fatal event: "
                                    f"{reason}: {message} (repeated {count}x over {span:.0f}s)"
                                )
                        except (ValueError, AttributeError):
                            pass

                    if count >= 10:
                        raise InfraError(
                            f"Controller Pod {pod_name} has fatal event: " f"{reason}: {message} (repeated {count}x)"
                        )

                if reason in self._FATAL_EVENT_REASONS:
                    logger.warning("Controller Pod %s: %s: %s (count=%d)", pod_name, reason, message, count)

    # -- Internal helpers ------------------------------------------------------

    def _config_json_for_configmap(self, config: IrisClusterConfig) -> str:
        """Serialize cluster config to JSON for the in-cluster ConfigMap."""
        # Reject literal secrets before rendering the broadly readable ConfigMap.
        # Controller auth references point to the controller-only Secret mount.
        assert_no_inlined_secrets(config)
        config_dict = config_to_dict(config)
        # Keep deploy-only settings out of the runtime config, including on rollback.
        coreweave_dict = config_dict["controller"].get("coreweave", {})
        coreweave_dict.pop("storage_credentials_ref", None)
        coreweave_dict.pop("synced_secrets", None)
        has_synced_secrets = _synced_secrets(config) is not None
        for field, name in _CONTROLLER_SECRET_FIELDS:
            if has_synced_secrets or (config.auth and getattr(config.auth, field)):
                config_dict.setdefault("auth", {})[field] = f"{FILE_SCHEME}{Path(CONTROLLER_SECRETS_DIR) / name}"
        cw_dict = config_dict.get("platform", {}).get("coreweave", {})
        cw_dict.pop("kubeconfig_path", None)
        cw_dict.pop("kube_context", None)
        return json.dumps(config_dict)
