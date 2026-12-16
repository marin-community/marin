# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for K8sControllerProvider (CoreWeave CKS).

Tests exercise the public interface using InMemoryK8sService (in-memory K8s
service). We test controller lifecycle, discovery, tunnel, RBAC, and
configuration. Worker/slice management is handled by K8sTaskProvider (not
K8sControllerProvider).
"""

import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import fsspec.config
import pytest
from iris.cluster.config import (
    OPENBAO_SA_TOKEN_PATH,
    AuthConfig,
    CiliumConfig,
    ControllerVmConfig,
    CoreweaveControllerConfig,
    CoreweavePlatformConfig,
    CoreweaveSliceConfig,
    CoreweaveSyncedSecrets,
    EgressAllowlistConfig,
    EgressEndpointsConfig,
    EndpointSpec,
    IrisClusterConfig,
    KubernetesProviderConfig,
    KueueConfig,
    NodeHealthConfig,
    NodeStorageHealthConfig,
    PlatformConfig,
    ScaleGroupConfig,
    SliceConfig,
    StorageConfig,
    StorageCredentialsBrokerConfig,
    load_config,
    resolve_config_secrets,
    resolve_principal_references,
    validate_config,
)
from iris.cluster.controller.auth import create_controller_auth
from iris.cluster.egress import BASE_EGRESS_ALLOWLIST
from iris.cluster.platforms.k8s.constants import DEFAULT_TASK_CACHE_DIR
from iris.cluster.platforms.k8s.controller import (
    _CONTROLLER_CPU_REQUEST,
    _CONTROLLER_MEMORY_REQUEST,
    _CONTROLLER_STATE_PVC_NAME,
    _CONTROLLER_STATE_PVC_SIZE,
    K8sControllerProvider,
    PrerequisitesNotProvisionedError,
    configure_client_s3,
)
from iris.cluster.platforms.k8s.egress_allowlist import allowlist_policy_manifest
from iris.cluster.platforms.k8s.fake import InMemoryK8sService
from iris.cluster.platforms.k8s.kueue_manifests import RESOURCE_FLAVOR_NAME, build_cluster_queue
from iris.cluster.platforms.k8s.nodepool_manifests import (
    CPU_TOPOLOGY_NODE_LABELS,
    compute_target_racks,
    nodepool_manifest,
    nodepool_name,
    nodepool_node_labels,
)
from iris.cluster.platforms.k8s.rbac_manifests import (
    CONTROLLER_ROLE_NAME,
    NODE_AGENT_ROLE_NAME,
    NODE_AGENT_SERVICE_ACCOUNT,
    controller_role_manifest,
    iris_rbac_manifests,
    namespace_manifest,
)
from iris.cluster.platforms.k8s.types import (
    K8sResource,
    iris_priority_class_manifest,
)
from iris.cluster.platforms.types import (
    InfraError,
    Labels,
)
from iris.cluster.types import AcceleratorType
from iris.cluster.worker.egress_dns import DomainAllowlist
from rigging.cw_oidc import TemporaryS3Credentials, write_aws_credentials_file
from rigging.timing import Duration, Timestamp


class _ControllerDeploymentK8sService(InMemoryK8sService):
    """Kubernetes boundary fake with a deterministic controller admission result."""

    def __init__(self, *, namespace: str = "iris", controller_pod: dict | None = None, logs: str = "") -> None:
        super().__init__(namespace=namespace)
        self.controller_pod = controller_pod
        self.controller_logs = logs

    def apply_json(self, manifest: dict) -> None:
        super().apply_json(manifest)
        if manifest.get("kind") != "Deployment" or manifest["metadata"]["name"] != "iris-controller":
            return
        if self.controller_pod is not None:
            super().apply_json(self.controller_pod)
            if self.controller_logs:
                self.set_logs(self.controller_pod["metadata"]["name"], self.controller_logs)
            return
        manifest.setdefault("status", {})["availableReplicas"] = manifest.get("spec", {}).get("replicas", 1)


def _controller_failure_pod(
    name: str,
    *,
    reason: str,
    message: str,
    phase: str,
    restart_count: int,
) -> dict:
    return {
        "kind": "Pod",
        "metadata": {"name": name, "namespace": "iris", "labels": {"app": "iris-controller"}},
        "spec": {},
        "status": {
            "phase": phase,
            "podIP": "10.0.0.1" if phase == "Running" else "",
            "conditions": [],
            "containerStatuses": [
                {
                    "name": "iris-controller",
                    "restartCount": restart_count,
                    "state": {"waiting": {"reason": reason, "message": message}},
                }
            ],
        },
    }


def _make_provider(
    region: str = "LGA1",
    namespace: str = "iris",
    label_prefix: str = "iris",
    k8s: InMemoryK8sService | None = None,
) -> tuple[K8sControllerProvider, InMemoryK8sService]:
    k8s = k8s or _ControllerDeploymentK8sService(namespace=namespace)
    config = CoreweavePlatformConfig(
        region=region,
        namespace=namespace,
    )
    provider = K8sControllerProvider(config=config, label_prefix=label_prefix, poll_interval=0.05, kubectl=k8s)
    return provider, k8s


@pytest.fixture(autouse=True)
def _s3_env_vars(monkeypatch):
    """Keep the operator's test keys local to this test."""
    monkeypatch.setitem(fsspec.config.conf, "s3", {})
    monkeypatch.setenv("CW_KEY_ID", "test-key-id")
    monkeypatch.setenv("CW_KEY_SECRET", "test-key-secret")


# ============================================================================
# Tests: discover_controller
# ============================================================================


def test_discover_controller_dns():
    """discover_controller returns correct K8s Service DNS name."""
    provider, _ = _make_provider()
    controller_config = ControllerVmConfig(
        coreweave=CoreweaveControllerConfig(
            port=10000,
            service_name="iris-controller-svc",
        )
    )
    address = provider.discover_controller(controller_config)
    assert address == "iris-controller-svc.iris.svc.cluster.local:10000"
    provider.shutdown()


def test_discover_controller_defaults():
    """discover_controller uses default port and service name when not set."""
    provider, _ = _make_provider(namespace="my-ns")
    controller_config = ControllerVmConfig(coreweave=CoreweaveControllerConfig())
    address = provider.discover_controller(controller_config)
    assert address == "iris-controller-svc.my-ns.svc.cluster.local:10000"
    provider.shutdown()


# ============================================================================
# Tests: start_controller / stop_controller / tunnel
# ============================================================================


def _make_cluster_config(
    port: int = 10000,
    service_name: str = "iris-controller-svc",
    image: str = "ghcr.io/marin-community/iris-controller:latest",
    remote_state_dir: str = "gs://test-bucket/bundles",
    controller_scale_group: str = "cpu-erapids",
) -> IrisClusterConfig:
    config = IrisClusterConfig(
        platform=PlatformConfig(
            label_prefix="iris",
            coreweave=CoreweavePlatformConfig(
                region="LGA1",
                namespace="iris",
            ),
        ),
        controller=ControllerVmConfig(
            image=image,
            coreweave=CoreweaveControllerConfig(
                port=port,
                service_name=service_name,
                scale_group=controller_scale_group,
            ),
        ),
        storage=StorageConfig(
            remote_state_dir=remote_state_dir,
        ),
        # Kueue is mandatory on the K8s backend.
        kubernetes_provider=KubernetesProviderConfig(kueue=KueueConfig(cluster_queue="iris-cq")),
        # The controller's scale group so start_controller can validate it.
        scale_groups={
            controller_scale_group: ScaleGroupConfig(
                buffer_slices=0,
                max_slices=10,
                slice_template=SliceConfig(
                    name_prefix=controller_scale_group,
                    num_vms=1,
                    coreweave=CoreweaveSliceConfig(instance_type="cd-gp-i64-erapids"),
                ),
            )
        },
    )
    return config


def _seed_prerequisites(k8s: InMemoryK8sService, cluster_config: IrisClusterConfig) -> None:
    """Populate the prerequisites that Pulumi owns in production."""
    namespace = cluster_config.platform.coreweave.namespace or "iris"
    label_prefix = cluster_config.platform.label_prefix
    service_account = "iris-controller"

    k8s.apply_json(namespace_manifest(namespace))
    for manifest in iris_rbac_manifests(namespace, service_account):
        k8s.apply_json(manifest)
    k8s.apply_json(
        {
            "apiVersion": "node.k8s.io/v1",
            "kind": "RuntimeClass",
            "metadata": {"name": cluster_config.kubernetes_provider.sandbox_runtime_class},
            "handler": "runsc",
        }
    )

    for name, sg in cluster_config.scale_groups.items():
        cw = sg.slice_template.coreweave if sg.slice_template is not None else None
        if cw is None or not cw.instance_type:
            continue
        num_vms = max(1, sg.slice_template.num_vms)
        min_nodes = sg.buffer_slices * num_vms
        max_nodes = sg.max_slices * num_vms
        pool_name = nodepool_name(label_prefix, name)
        k8s.apply_json(
            nodepool_manifest(
                pool_name,
                cw.instance_type,
                node_labels=nodepool_node_labels(
                    label_prefix,
                    name,
                    min_nodes=min_nodes,
                    topology_node_labels=(
                        CPU_TOPOLOGY_NODE_LABELS
                        if sg.resources is not None and sg.resources.device_type == AcceleratorType.CPU
                        else ()
                    ),
                ),
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                target_nodes=min_nodes,
                target_racks=compute_target_racks(cw.instance_type, max_nodes, name),
            )
        )

    cluster_queue = cluster_config.kubernetes_provider.kueue.cluster_queue
    if cluster_queue:
        k8s.apply_json(build_cluster_queue(cluster_queue))
    k8s.apply_json(
        {"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "ResourceFlavor", "metadata": {"name": RESOURCE_FLAVOR_NAME}}
    )


@pytest.mark.parametrize("hostname", ["", "controller-host"])
def test_start_controller_creates_controller_resources(hostname):
    """start_controller creates the runtime resources that remain Iris-owned."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    cluster_config.controller.coreweave.hostname = hostname
    cluster_config.endpoints["/system/log-server"] = EndpointSpec(uri="http://finelog:10001")
    _seed_prerequisites(k8s, cluster_config)

    address = provider.start_controller(cluster_config)

    assert address == "iris-controller-svc.iris.svc.cluster.local:10000"
    assert k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config") is not None
    assert k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is not None
    node_agent = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")
    assert node_agent is not None
    assert k8s.get_json(K8sResource.PERSISTENT_VOLUME_CLAIMS, _CONTROLLER_STATE_PVC_NAME) is not None
    assert k8s.get_json(K8sResource.SERVICES, "iris-controller-svc") is not None

    # S3 storage auth lives in the iris-storage-secrets Secret, not the ConfigMap.
    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert secret is not None
    assert "AWS_ACCESS_KEY_ID" in secret["data"]
    assert "AWS_SECRET_ACCESS_KEY" in secret["data"]

    # Verify the controller targets the configured scale group's amd64 nodes.
    iris_labels = Labels("iris")
    dep = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    deploy_spec = dep["spec"]
    node_selector = deploy_spec["template"]["spec"]["nodeSelector"]
    assert node_selector == {
        "kubernetes.io/arch": "amd64",
        iris_labels.iris_scale_group: "cpu-erapids",
        **({"kubernetes.io/hostname": hostname} if hostname else {}),
    }

    # Controller is stamped with the control-plane PriorityClass, and that class
    # is provisioned so the reference resolves at admission.
    assert deploy_spec["template"]["spec"]["priorityClassName"] == "iris-system"
    assert k8s.get_json(K8sResource.PRIORITY_CLASSES, "iris-system") is not None
    # The lowest band stays above CoreWeave's priority -1 health-check Pods and can preempt them.
    scavenger_priority_class = k8s.get_json(K8sResource.PRIORITY_CLASSES, "iris-scavenger")
    assert scavenger_priority_class is not None
    assert scavenger_priority_class["value"] == 0
    assert scavenger_priority_class["preemptionPolicy"] == "PreemptLowerPriority"
    assert k8s.get_json(K8sResource.PRIORITY_CLASSES, "iris-batch")["value"] == 5
    assert {
        name: k8s.get_json(K8sResource.WORKLOAD_PRIORITY_CLASSES, name)["value"]
        for name in (
            "iris-cpu-scavenger",
            "iris-accelerator-scavenger",
            "iris-coscheduled-scavenger",
            "iris-cpu-batch",
            "iris-accelerator-batch",
            "iris-coscheduled-batch",
            "iris-cpu-interactive",
            "iris-accelerator-interactive",
            "iris-coscheduled-interactive",
            "iris-cpu-production",
            "iris-accelerator-production",
            "iris-coscheduled-production",
            "iris-cpu-system",
            "iris-accelerator-system",
            "iris-coscheduled-system",
        )
    } == {
        "iris-cpu-scavenger": 0,
        "iris-accelerator-scavenger": 1,
        "iris-coscheduled-scavenger": 2,
        "iris-cpu-batch": 5,
        "iris-accelerator-batch": 6,
        "iris-coscheduled-batch": 7,
        "iris-cpu-interactive": 10,
        "iris-accelerator-interactive": 11,
        "iris-coscheduled-interactive": 12,
        "iris-cpu-production": 1000,
        "iris-accelerator-production": 1000,
        "iris-coscheduled-production": 1000,
        "iris-cpu-system": 10000,
        "iris-accelerator-system": 10000,
        "iris-coscheduled-system": 10000,
    }

    agent_spec = node_agent["spec"]["template"]["spec"]
    assert agent_spec["hostNetwork"] is True
    assert agent_spec["containers"][0]["command"] == [
        ".venv/bin/python",
        "-m",
        "iris.cluster.node_agent",
        "k8s",
        "--config=/etc/iris/config.json",
    ]

    # Credentials use read-only files; ordinary configuration stays in env.
    container = deploy_spec["template"]["spec"]["containers"][0]
    assert "envFrom" not in container
    assert {"name": "iris-storage-secrets", "mountPath": "/run/rigging/storage-secrets", "readOnly": True} in container[
        "volumeMounts"
    ]
    # CPU is requested but unlimited (Burstable QoS, not Guaranteed) so the
    # controller can burst onto spare node cores during reconcile spikes; memory
    # is capped to protect the node (issue #6944).
    assert container["resources"]["requests"] == {"cpu": _CONTROLLER_CPU_REQUEST, "memory": _CONTROLLER_MEMORY_REQUEST}
    assert container["resources"]["limits"] == {"memory": _CONTROLLER_MEMORY_REQUEST}
    # Recreate (not RollingUpdate): the old controller pod must be gone before
    # the new one mounts the ReadWriteOnce SQLite state PVC.
    assert deploy_spec["strategy"] == {"type": "Recreate"}
    assert {"name": "local-state", "mountPath": "/var/cache/iris/controller"} in container["volumeMounts"]
    assert {
        "name": "local-state",
        "persistentVolumeClaim": {"claimName": _CONTROLLER_STATE_PVC_NAME},
    } in deploy_spec[
        "template"
    ]["spec"]["volumes"]

    pvc = k8s.get_json(K8sResource.PERSISTENT_VOLUME_CLAIMS, _CONTROLLER_STATE_PVC_NAME)
    assert pvc["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert pvc["spec"]["resources"]["requests"]["storage"] == _CONTROLLER_STATE_PVC_SIZE

    provider.shutdown()


def test_start_controller_mounts_task_cache_in_node_agent_when_reclaim_enabled():
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    cluster_config.kubernetes_provider.cache_dir = "/mnt/local/iris-cache"
    cluster_config.kubernetes_provider.cache_max_age = Duration.from_hours(24)
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    node_agent = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")
    agent_spec = node_agent["spec"]["template"]["spec"]
    assert agent_spec["serviceAccountName"] == NODE_AGENT_SERVICE_ACCOUNT
    assert node_agent["spec"]["template"]["metadata"]["annotations"] == {
        "iris.marin.community/cache-max-age-ms": "86400000"
    }
    assert {"name": "task-cache", "mountPath": "/mnt/local/iris-cache"} in agent_spec["containers"][0]["volumeMounts"]
    assert {
        "name": "task-cache",
        "hostPath": {"path": "/mnt/local/iris-cache", "type": "DirectoryOrCreate"},
    } in agent_spec["volumes"]
    provider.shutdown()


def test_start_controller_runs_cache_recovery_agent_without_external_finelog():
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    provider.start_controller(cluster_config)

    node_agent = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")
    agent_spec = node_agent["spec"]["template"]["spec"]
    assert agent_spec["serviceAccountName"] == NODE_AGENT_SERVICE_ACCOUNT
    assert node_agent["spec"]["template"]["metadata"]["annotations"] == {
        "iris.marin.community/cache-max-age-ms": "disabled"
    }
    assert {"name": "task-cache", "mountPath": DEFAULT_TASK_CACHE_DIR} in agent_spec["containers"][0]["volumeMounts"]
    provider.shutdown()


def test_start_controller_local_state_dir_uses_hostpath_not_pvc():
    """Setting storage.local_state_dir mounts it via hostPath and creates no PVC."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    cluster_config.storage.local_state_dir = "/mnt/local/iris-controller-state"
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    assert k8s.get_json(K8sResource.PERSISTENT_VOLUME_CLAIMS, _CONTROLLER_STATE_PVC_NAME) is None
    dep = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    spec = dep["spec"]["template"]["spec"]
    container = spec["containers"][0]
    assert {"name": "local-state", "mountPath": "/mnt/local/iris-controller-state"} in container["volumeMounts"]
    assert {
        "name": "local-state",
        "hostPath": {"path": "/mnt/local/iris-controller-state", "type": "DirectoryOrCreate"},
    } in spec["volumes"]

    provider.shutdown()


@pytest.mark.parametrize(
    ("audience", "expected_tokens"),
    [("vault", [("vault", str(OPENBAO_SA_TOKEN_PATH))]), ("", [])],
)
def test_start_controller_mounts_the_openbao_token_the_storage_broker_reads(audience, expected_tokens):
    """A broker audience mounts a token for that audience where the broker reads it."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.auth = AuthConfig(
        storage_credentials_broker=StorageCredentialsBrokerConfig(
            openbao_addr="https://openbao.oa.dev",
            k8s_auth_mount="k8s-cw-rno2a",
            k8s_auth_role="iris-spoke-cw-rno2a",
            k8s_auth_audience=audience,
        )
    )
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    spec = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")["spec"]["template"]["spec"]
    token_sources = {
        volume["name"]: source["serviceAccountToken"]
        for volume in spec["volumes"]
        for source in volume.get("projected", {}).get("sources", [])
        if "serviceAccountToken" in source
    }
    mounted_tokens = [
        (token_sources[mount["name"]]["audience"], f"{mount['mountPath']}/{token_sources[mount['name']]['path']}")
        for mount in spec["containers"][0]["volumeMounts"]
        if mount["name"] in token_sources
    ]
    assert mounted_tokens == expected_tokens
    provider.shutdown()


def test_start_controller_does_not_capture_application_credentials(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "wb-secret")
    provider, k8s = _make_provider()
    config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    _seed_prerequisites(k8s, config)
    provider.start_controller(config)
    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert "WANDB_API_KEY" not in secret["data"]
    assert "wb-secret" not in json.dumps(k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config"))
    provider.shutdown()


def test_start_projects_the_managed_storage_pair_resolved_during_preflight(tmp_path, monkeypatch):
    source = tmp_path / "storage.json"
    source.write_text(json.dumps({"CW_KEY_ID": "deploy-key", "CW_KEY_SECRET": "deploy-secret"}))
    monkeypatch.setenv("CW_KEY_ID", "ambient-key")
    monkeypatch.setenv("CW_KEY_SECRET", "ambient-secret")
    provider, k8s = _make_provider()
    config = _make_cluster_config(remote_state_dir="s3://test-bucket/state")
    config.controller.coreweave.storage_credentials_ref = f"file:{source}"
    _seed_prerequisites(k8s, config)

    assert provider.preflight_controller(config) == ("deploy-key", "deploy-secret")
    assert k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets") is None
    source.unlink()
    provider.start_controller(config)

    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert base64.b64decode(secret["data"]["AWS_ACCESS_KEY_ID"]) == b"deploy-key"
    assert base64.b64decode(secret["data"]["AWS_SECRET_ACCESS_KEY"]) == b"deploy-secret"
    rendered = json.loads(k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")["data"]["config.json"])
    assert "storage_credentials_ref" not in rendered["controller"]["coreweave"]
    provider.shutdown()


def test_preflight_controller_caches_signing_key_without_mutating_kubernetes(monkeypatch):
    """The key validated before a rollout is the key projected after the image build."""
    monkeypatch.delenv("IRIS_SIGNING_KEY", raising=False)
    monkeypatch.setenv("TEST_OPERATOR_SIGNING_KEY", "key-before-build")
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.auth = AuthConfig(
        signing_key=["env:IRIS_SIGNING_KEY", "env:TEST_OPERATOR_SIGNING_KEY"],
    )
    _seed_prerequisites(k8s, cluster_config)

    provider.preflight_controller(cluster_config)

    assert k8s.get_json(K8sResource.SECRETS, "iris-controller-secrets") is None
    monkeypatch.setenv("TEST_OPERATOR_SIGNING_KEY", "key-after-build")
    provider.start_controller(cluster_config)

    secret = k8s.get_json(K8sResource.SECRETS, "iris-controller-secrets")
    assert base64.b64decode(secret["data"]["IRIS_SIGNING_KEY"]).decode() == "key-before-build"

    provider.shutdown()


@pytest.mark.parametrize("change_spec", [False, True])
def test_directory_only_deploy_keeps_payload_in_controller_secret(tmp_path: Path, monkeypatch, change_spec: bool):
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    monkeypatch.setattr("iris.cluster.platforms.k8s.controller.CONTROLLER_SECRETS_DIR", mounted)
    directory = tmp_path / "directory.json"
    before = {"human-999": "before@example.com"}
    after = {"human-999": "after@example.com"}
    directory.write_text(json.dumps(before))
    # A stale pod fallback in the operator shell must not replace the persistent source.
    monkeypatch.setenv("IRIS_PRINCIPAL_DIRECTORY", "stale")
    provider, k8s = _make_provider()
    config = _make_cluster_config()
    config.auth = AuthConfig(
        principal_directory=f"file:{directory}",
        allowed_submitters=["principal:human-999"],
    )
    _seed_prerequisites(k8s, config)
    provider.preflight_controller(config)
    assert k8s.get_json(K8sResource.SECRETS, "iris-controller-secrets") is None
    if change_spec:
        directory = tmp_path / "new-directory.json"
        config.auth.principal_directory = f"file:{directory}"
    directory.write_text(json.dumps(after))
    provider.start_controller(config)

    secret = k8s.get_json(K8sResource.SECRETS, "iris-controller-secrets")
    payload = base64.b64decode(secret["data"]["IRIS_PRINCIPAL_DIRECTORY"]).decode()
    expected = after if change_spec else before
    assert json.loads(payload) == expected
    configmap = k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")
    assert "before@example.com" not in json.dumps(configmap)
    assert "after@example.com" not in json.dumps(configmap)
    rendered = IrisClusterConfig.model_validate_json(configmap["data"]["config.json"])
    assert rendered.auth.allowed_submitters == ["principal:human-999"]
    (mounted / "IRIS_PRINCIPAL_DIRECTORY").write_text(payload)
    runtime = resolve_principal_references(resolve_config_secrets(rendered))
    auth = create_controller_auth(runtime.auth, cluster_name=runtime.name)
    assert auth.allowed_submitters == (expected["human-999"],)
    deployment = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    spec = deployment["spec"]["template"]["spec"]
    assert {v["secret"]["secretName"] for v in spec["volumes"] if "secret" in v} == {"iris-controller-secrets"}
    assert k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets") is None
    provider.shutdown()


_SYNCED = CoreweaveSyncedSecrets(
    signing_key="iris-test-signing-key",
    principal_directory="iris-test-principal-directory",
    storage_credentials="iris-test-storage-credentials",
)


def _apply_secret(k8s: InMemoryK8sService, name: str, values: dict[str, str]) -> None:
    k8s.apply_json(
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": name, "namespace": "iris"},
            "data": {key: base64.b64encode(value.encode()).decode() for key, value in values.items()},
        }
    )


def _seed_synced_secrets(k8s: InMemoryK8sService, *, key_secret: str = "synced-secret") -> None:
    """Write the Secrets VSO keeps in a spoke namespace, with its extra keys."""
    _apply_secret(k8s, _SYNCED.signing_key, {"IRIS_SIGNING_KEY": "synced-signing-pem", "public_key": "pub"})
    _apply_secret(
        k8s,
        _SYNCED.principal_directory,
        {"IRIS_PRINCIPAL_DIRECTORY": json.dumps({"human-1": "one@example.com"}), "_raw": "{}"},
    )
    _apply_secret(
        k8s,
        _SYNCED.storage_credentials,
        {"CW_KEY_ID": "synced-key", "CW_KEY_SECRET": key_secret, "IRIS_STORAGE_CREDENTIALS": "{}"},
    )


def _synced_config() -> IrisClusterConfig:
    config = _make_cluster_config(remote_state_dir="s3://test-bucket/state")
    config.name = "test-spoke"
    config.kubernetes_provider.controller_address = "http://iris-controller-svc.iris.svc.cluster.local:10000"
    config.defaults.worker.docker_image = "ghcr.io/marin-community/iris-task:latest"
    config.scale_groups.clear()
    config.controller.coreweave.scale_group = ""
    config.controller.coreweave.node_selector = {"role": "control-plane"}
    config.controller.coreweave.synced_secrets = _SYNCED
    config.auth = AuthConfig(allowed_submitters=["principal:human-1"])
    config.kubernetes_provider.node_health = NodeHealthConfig(
        storage=NodeStorageHealthConfig(scratch="s3://test-bucket/health")
    )
    return config


def _mounted_secret_files(k8s: InMemoryK8sService, pod_spec: dict) -> dict[str, str]:
    """Resolve every Secret-backed file the pod's first container sees to its value."""
    volumes = {volume["name"]: volume for volume in pod_spec["volumes"]}
    files: dict[str, str] = {}
    for mount in pod_spec["containers"][0]["volumeMounts"]:
        volume = volumes[mount["name"]]
        if "secret" in volume:
            sources = [{"name": volume["secret"]["secretName"]}]
        elif "projected" in volume:
            sources = [source["secret"] for source in volume["projected"]["sources"]]
        else:
            continue
        for source in sources:
            data = k8s.get_json(K8sResource.SECRETS, source["name"])["data"]
            for item in source.get("items") or [{"key": key, "path": key} for key in data]:
                files[f"{mount['mountPath']}/{item['path']}"] = base64.b64decode(data[item["key"]]).decode()
    return files


def test_synced_secrets_deploy_mounts_cluster_secrets_without_writing_any():
    provider, k8s = _make_provider()
    config = _synced_config()
    _seed_prerequisites(k8s, config)
    _seed_synced_secrets(k8s)

    assert provider.preflight_controller(config) == ("synced-key", "synced-secret")
    provider.start_controller(config)

    assert k8s.get_json(K8sResource.SECRETS, "iris-controller-secrets") is None
    assert k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets") is None
    configmap = k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")
    assert "synced-signing-pem" not in json.dumps(configmap)
    rendered = IrisClusterConfig.model_validate_json(configmap["data"]["config.json"])
    validate_config(rendered)

    pod_spec = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")["spec"]["template"]["spec"]
    files = _mounted_secret_files(k8s, pod_spec)
    assert files[str(rendered.auth.signing_key).removeprefix("file:")] == "synced-signing-pem"
    directory = files[str(rendered.auth.principal_directory).removeprefix("file:")]
    assert json.loads(directory) == {"human-1": "one@example.com"}
    env = {item["name"]: item.get("value") for item in pod_spec["containers"][0]["env"]}
    secrets_dir = env["RIGGING_SECRETS_DIR"]
    assert files[f"{secrets_dir}/AWS_ACCESS_KEY_ID"] == files[f"{secrets_dir}/CW_KEY_ID"] == "synced-key"
    assert files[f"{secrets_dir}/AWS_SECRET_ACCESS_KEY"] == files[f"{secrets_dir}/CW_KEY_SECRET"] == "synced-secret"
    assert "AWS_SHARED_CREDENTIALS_FILE" not in env

    agent_spec = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")["spec"]["template"]["spec"]
    agent_files = _mounted_secret_files(k8s, agent_spec)
    assert agent_files[f"{secrets_dir}/AWS_ACCESS_KEY_ID"] == "synced-key"
    assert "synced-signing-pem" not in agent_files.values()

    provider.stop_controller(config)
    for name in (_SYNCED.signing_key, _SYNCED.principal_directory, _SYNCED.storage_credentials):
        assert k8s.get_json(K8sResource.SECRETS, name) is not None
    provider.shutdown()


def test_synced_storage_rotation_rolls_node_agents_on_the_next_deploy():
    provider, k8s = _make_provider()
    config = _synced_config()
    _seed_prerequisites(k8s, config)
    _seed_synced_secrets(k8s)
    provider.start_controller(config)
    before = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")["spec"]["template"]["metadata"]

    _seed_synced_secrets(k8s, key_secret="rotated-secret")
    provider.start_controller(config)

    after = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")["spec"]["template"]["metadata"]
    assert after["annotations"] != before["annotations"]
    provider.shutdown()


@pytest.mark.parametrize(
    ("break_cluster", "error", "message"),
    [
        (lambda k8s: k8s.delete(K8sResource.SECRETS, _SYNCED.signing_key), InfraError, "does not exist"),
        (
            lambda k8s: _apply_secret(k8s, _SYNCED.storage_credentials, {"CW_KEY_ID": "synced-key"}),
            InfraError,
            "has no value for CW_KEY_SECRET",
        ),
        (
            lambda k8s: _apply_secret(k8s, _SYNCED.signing_key, {"IRIS_SIGNING_KEY": "\n"}),
            InfraError,
            "has no value for IRIS_SIGNING_KEY",
        ),
        (
            lambda k8s: _apply_secret(k8s, _SYNCED.principal_directory, {"IRIS_PRINCIPAL_DIRECTORY": "{}"}),
            ValueError,
            "principal:human-1 is missing",
        ),
    ],
    ids=["missing-secret", "missing-key", "blank-value", "unknown-principal"],
)
def test_synced_secrets_preflight_stops_before_changing_the_cluster(break_cluster, error, message):
    provider, k8s = _make_provider()
    config = _synced_config()
    _seed_prerequisites(k8s, config)
    _seed_synced_secrets(k8s)
    break_cluster(k8s)

    with pytest.raises(error, match=message):
        provider.start_controller(config)

    assert k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config") is None
    assert k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is None
    provider.shutdown()


def _s3_cluster_config(endpoint: str, external: str = "") -> IrisClusterConfig:
    return IrisClusterConfig(
        platform=PlatformConfig(
            coreweave=CoreweavePlatformConfig(
                object_storage_endpoint=endpoint,
                external_object_storage_endpoint=external,
            )
        )
    )


@pytest.mark.parametrize(
    "endpoint, external, expected",
    [
        # The operator's machine cannot resolve LOTA's private address, so the public
        # endpoint wins whenever the config supplies one.
        ("http://cwlota.com", "https://cwobject.com", "https://cwobject.com"),
        # An endpoint reachable from both sides (R2) needs no second address.
        ("https://acct.r2.cloudflarestorage.com", "", "https://acct.r2.cloudflarestorage.com"),
        # Either field alone is enough to configure the operator's client.
        ("", "https://cwobject.com", "https://cwobject.com"),
    ],
)
def test_operator_client_signs_against_the_externally_reachable_endpoint(endpoint, external, expected, monkeypatch):
    for var in ("AWS_ENDPOINT_URL", "AWS_REGION", "AWS_DEFAULT_REGION", "FSSPEC_S3"):
        monkeypatch.delenv(var, raising=False)

    configure_client_s3(_s3_cluster_config(endpoint, external))

    assert os.environ["AWS_ENDPOINT_URL"] == expected
    assert json.loads(os.environ["FSSPEC_S3"])["endpoint_url"] == expected


def test_operator_s3_client_renews_profile_credentials(tmp_path, monkeypatch):
    for name in (
        "CW_KEY_ID",
        "CW_KEY_SECRET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_ENDPOINT_URL",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "FSSPEC_S3",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    (tmp_path / "CW_KEY_ID").write_text("launch-key")
    (tmp_path / "CW_KEY_SECRET").write_text("launch-secret")
    profile = tmp_path / "credentials"
    monkeypatch.setenv("AWS_PROFILE", "default")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(profile))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(profile))

    requests = []

    class Store(BaseHTTPRequestHandler):
        def do_HEAD(self):
            requests.append((self.headers["Authorization"], self.headers["X-Amz-Security-Token"]))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()

    # The first key is already in the SDK's refresh window.
    soon = Timestamp.now().add(Duration.from_minutes(1)).as_formatted_date()
    later = Timestamp.now().add(Duration.from_hours(1)).as_formatted_date()
    write_aws_credentials_file(TemporaryS3Credentials("first", "secret", soon, "token-1"), profile)
    with HTTPServer(("127.0.0.1", 0), Store) as server, ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(server.serve_forever)
        try:
            configure_client_s3(_s3_cluster_config(f"http://127.0.0.1:{server.server_port}"))
            fs = fsspec.filesystem("s3", skip_instance_cache=True)
            fs.info("bucket/first")
            write_aws_credentials_file(TemporaryS3Credentials("second", "secret", later, "token-2"), profile)
            fs.info("bucket/second")
        finally:
            server.shutdown()

    first, second = requests
    assert "Credential=first/" in first[0] and first[1] == "token-1"
    assert "Credential=second/" in second[0] and second[1] == "token-2"


def test_operator_client_leaves_a_caller_supplied_endpoint_alone(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:9000")
    monkeypatch.delenv("FSSPEC_S3", raising=False)

    configure_client_s3(_s3_cluster_config("http://cwlota.com", "https://cwobject.com"))

    assert os.environ["AWS_ENDPOINT_URL"] == "http://localhost:9000"


def test_start_controller_reconciles_when_already_available():
    """start_controller reconciles all resources even if Deployment is already available."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    address = provider.start_controller(cluster_config)
    assert address == "iris-controller-svc.iris.svc.cluster.local:10000"

    # ConfigMap and Service should all be reconciled
    assert k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config") is not None
    assert k8s.get_json(K8sResource.SERVICES, "iris-controller-svc") is not None

    provider.shutdown()


def _controller_command(k8s: InMemoryK8sService) -> list[str]:
    dep = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    return dep["spec"]["template"]["spec"]["containers"][0]["command"]


def test_fresh_start_strips_fresh_from_persisted_deployment():
    """A --fresh start must not leave --fresh baked into the persisted pod command.

    Otherwise an involuntary pod respawn comes back --fresh and wipes live job
    state (issue #6808).
    """
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config, fresh=True)

    assert "--fresh" not in _controller_command(k8s)
    provider.shutdown()


def test_non_fresh_start_never_includes_fresh():
    """A normal (non-fresh) start deploys a pod command without --fresh."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    assert "--fresh" not in _controller_command(k8s)
    provider.shutdown()


def test_start_controller_stops_old_controller_before_reapply():
    """start_controller tears the old Deployment down before applying the new one.

    The controller SQLite state lives on a ReadWriteOnce PVC, so two controller
    pods must never run at once. start_controller must delete the existing
    Deployment (and wait for it to disappear) before re-applying, rather than
    letting a rolling update briefly run two pods.
    """
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    events: list[tuple[str, str]] = []
    real_delete = k8s.delete
    real_apply = k8s.apply_json

    def recording_delete(resource, name, **kwargs):
        if resource is K8sResource.DEPLOYMENTS and name == "iris-controller":
            events.append(("delete", name))
        return real_delete(resource, name, **kwargs)

    def recording_apply(manifest):
        if manifest.get("kind") == "Deployment" and manifest["metadata"]["name"] == "iris-controller":
            events.append(("apply", "iris-controller"))
        return real_apply(manifest)

    k8s.delete = recording_delete
    k8s.apply_json = recording_apply

    provider.start_controller(cluster_config)

    assert events == [("delete", "iris-controller"), ("apply", "iris-controller")]

    provider.shutdown()


def test_stop_controller_deletes_resources():
    """stop_controller deletes every Iris-owned runtime resource."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")

    # Pre-populate resources
    _apply_stub(k8s, "Deployment", "iris-controller")
    _apply_stub(k8s, "DaemonSet", "iris-node-agent")
    _apply_stub(k8s, "Service", "iris-controller-svc")
    _apply_stub(k8s, "ConfigMap", "iris-cluster-config")
    _apply_stub(k8s, "Secret", "iris-storage-secrets")
    _apply_stub(k8s, "PersistentVolumeClaim", _CONTROLLER_STATE_PVC_NAME)

    provider.stop_controller(cluster_config)

    assert k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is None
    assert k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent") is None
    assert k8s.get_json(K8sResource.SERVICES, "iris-controller-svc") is None
    assert k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config") is None
    assert k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets") is None
    assert k8s.get_json(K8sResource.PERSISTENT_VOLUME_CLAIMS, _CONTROLLER_STATE_PVC_NAME) is None
    provider.shutdown()


def test_stop_controller_leaves_iac_provisioned_rbac_alone():
    """stop_controller must not delete the ClusterRole/ClusterRoleBinding.

    These are IaC-provisioned (spec.md §4), not created by start_controller anymore;
    verify_prerequisites hard-fails the next start_controller if they're missing, so
    deleting them on stop would break a plain `iris cluster stop && iris cluster start`.
    """
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    role_name = provider.rbac_cluster_role_name()

    provider.stop_controller(cluster_config)

    assert k8s.get_json(K8sResource.CLUSTER_ROLES, role_name) is not None
    assert k8s.get_json(K8sResource.CLUSTER_ROLE_BINDINGS, role_name) is not None
    provider.shutdown()


def test_stop_controller_idempotent():
    """stop_controller succeeds even if resources don't exist."""
    provider, _ = _make_provider()
    cluster_config = _make_cluster_config()

    # No resources exist -- should not raise
    provider.stop_controller(cluster_config)
    provider.shutdown()


def test_stop_all_only_stops_controller():
    """stop_all only stops the controller (no worker slices to enumerate)."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()

    _apply_stub(k8s, "Deployment", "iris-controller")
    _apply_stub(k8s, "Service", "iris-controller-svc")
    _apply_stub(k8s, "ConfigMap", "iris-cluster-config")

    targets = provider.stop_all(cluster_config)

    assert targets == ["controller"]
    assert k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is None
    provider.shutdown()


def test_stop_all_dry_run():
    """stop_all with dry_run=True returns target names without deleting."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()

    _apply_stub(k8s, "Deployment", "iris-controller")

    targets = provider.stop_all(cluster_config, dry_run=True)

    assert targets == ["controller"]
    # Deployment should still exist
    assert k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller") is not None
    provider.shutdown()


# ============================================================================
# Tests: verify_prerequisites
# ============================================================================


def test_verify_prerequisites_raises_when_nothing_provisioned():
    """A fresh cluster with no IaC-provisioned prerequisites fails fast, enumerating them."""
    provider, _ = _make_provider()
    cluster_config = _make_cluster_config()

    with pytest.raises(PrerequisitesNotProvisionedError) as exc_info:
        provider.verify_prerequisites(cluster_config)

    message = str(exc_info.value)
    assert "Namespace/iris" in message
    assert "ServiceAccount/iris/iris-controller" in message
    assert f"ServiceAccount/iris/{NODE_AGENT_SERVICE_ACCOUNT}" in message
    assert "ClusterRole/iris-controller-iris" in message
    assert "ClusterRoleBinding/iris-controller-iris" in message
    assert f"Role/iris/{CONTROLLER_ROLE_NAME}" in message
    assert f"RoleBinding/iris/{CONTROLLER_ROLE_NAME}" in message
    assert "ClusterRole/iris-node-agent-iris" in message
    assert "ClusterRoleBinding/iris-node-agent-iris" in message
    assert f"Role/iris/{NODE_AGENT_ROLE_NAME}" in message
    assert f"RoleBinding/iris/{NODE_AGENT_ROLE_NAME}" in message
    assert "NodePool/iris-cpu-erapids" in message
    assert "RuntimeClass/gvisor" in message
    assert "ClusterQueue/iris-cq" in message
    assert "pulumi up" in message
    provider.shutdown()


def test_verify_prerequisites_passes_once_seeded():
    """Once every IaC-provisioned prerequisite exists, verify_prerequisites is a no-op."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    pools_before = {p["metadata"]["name"] for p in k8s.list_json(K8sResource.NODE_POOLS)}

    provider.verify_prerequisites(cluster_config)  # must not raise

    # Presence-only: verifying must not create, delete, or otherwise touch anything.
    assert {p["metadata"]["name"] for p in k8s.list_json(K8sResource.NODE_POOLS)} == pools_before
    assert k8s.get_json(K8sResource.NAMESPACES, "iris") is not None
    provider.shutdown()


def test_verify_prerequisites_uses_cluster_queue_resource_flavors():
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    k8s.delete(K8sResource.RESOURCE_FLAVORS, RESOURCE_FLAVOR_NAME)
    k8s.apply_json(
        {
            "apiVersion": "kueue.x-k8s.io/v1beta1",
            "kind": "ClusterQueue",
            "metadata": {"name": "iris-cq"},
            "spec": {
                "resourceGroups": [
                    {
                        "flavors": [
                            {"name": "existing-cpu", "resources": []},
                            {"name": "existing-gpu", "resources": []},
                        ]
                    }
                ]
            },
        }
    )
    for flavor in ("existing-cpu", "existing-gpu"):
        k8s.apply_json({"apiVersion": "kueue.x-k8s.io/v1beta1", "kind": "ResourceFlavor", "metadata": {"name": flavor}})

    # Presence validation follows the live ClusterQueue, independent of the
    # flavor name rendered by the currently checked-out IaC code.
    provider.verify_prerequisites(cluster_config)
    provider.shutdown()


def test_verify_prerequisites_reports_missing_cluster_queue_flavor():
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    k8s.delete(K8sResource.RESOURCE_FLAVORS, RESOURCE_FLAVOR_NAME)

    with pytest.raises(PrerequisitesNotProvisionedError) as exc_info:
        provider.verify_prerequisites(cluster_config)

    message = str(exc_info.value)
    assert f"ResourceFlavor/{RESOURCE_FLAVOR_NAME}" in message
    assert "ClusterQueue/iris-cq" not in message
    provider.shutdown()


def test_verify_prerequisites_reports_missing_configured_runtime_class():
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.kubernetes_provider.sandbox_runtime_class = "iris-gvisor-cpu"
    _seed_prerequisites(k8s, cluster_config)
    k8s.delete(K8sResource.RUNTIME_CLASSES, "iris-gvisor-cpu")

    with pytest.raises(PrerequisitesNotProvisionedError, match="RuntimeClass/iris-gvisor-cpu"):
        provider.verify_prerequisites(cluster_config)
    provider.shutdown()


def test_verify_prerequisites_reports_only_the_missing_pieces():
    """The error names exactly what's absent, not everything."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)
    k8s.delete(K8sResource.NODE_POOLS, "iris-cpu-erapids")

    with pytest.raises(PrerequisitesNotProvisionedError) as exc_info:
        provider.verify_prerequisites(cluster_config)

    message = str(exc_info.value)
    assert "NodePool/iris-cpu-erapids" in message
    assert "Namespace/iris" not in message
    assert "ClusterRole/iris-controller-iris" not in message
    provider.shutdown()


_CILIUM_POLICIES = {"apiGroups": ["cilium.io"], "resources": ["ciliumnetworkpolicies"]}


@pytest.mark.parametrize(
    ("cilium_rules", "granted"),
    [
        pytest.param([{**_CILIUM_POLICIES, "verbs": ["create", "patch"]}], True, id="create-and-patch"),
        pytest.param(
            [{**_CILIUM_POLICIES, "verbs": ["create"]}, {**_CILIUM_POLICIES, "verbs": ["patch"]}],
            True,
            id="split-across-rules",
        ),
        pytest.param([{"apiGroups": ["*"], "resources": ["*"], "verbs": ["*"]}], True, id="wildcard"),
        pytest.param([{**_CILIUM_POLICIES, "verbs": ["create"]}], False, id="no-patch"),
        pytest.param(
            [{"apiGroups": ["networking.k8s.io"], "resources": ["ciliumnetworkpolicies"], "verbs": ["create", "patch"]}],
            False,
            id="other-api-group",
        ),
        pytest.param(
            [{**_CILIUM_POLICIES, "verbs": ["create", "patch"], "resourceNames": ["iris-egress-allowlist"]}],
            False,
            id="named-policies-only",
        ),
        pytest.param([], False, id="absent"),
    ],
)
def test_verify_prerequisites_requires_cilium_policy_writes_on_cilium_clusters(cilium_rules, granted):
    """The controller writes per-attempt policies by server-side apply, which needs create and patch."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.kubernetes_provider.cilium = CiliumConfig()
    _seed_prerequisites(k8s, cluster_config)
    role = controller_role_manifest("iris")
    role["rules"] = [rule for rule in role["rules"] if "cilium.io" not in rule["apiGroups"]] + cilium_rules
    k8s.apply_json(role)

    if granted:
        provider.verify_prerequisites(cluster_config)
    else:
        with pytest.raises(PrerequisitesNotProvisionedError, match="ciliumnetworkpolicies"):
            provider.verify_prerequisites(cluster_config)
    provider.shutdown()


# ============================================================================
# Tests: tunnel
# ============================================================================


def test_tunnel_parses_address_and_forwards():
    """tunnel() parses address and delegates to K8sService.port_forward()."""
    provider, _ = _make_provider()
    controller_config = ControllerVmConfig(
        coreweave=CoreweaveControllerConfig(port=9999, service_name="my-svc"),
    )
    address = provider.discover_controller(controller_config)
    assert address == "my-svc.iris.svc.cluster.local:9999"

    with provider.tunnel(address) as url:
        assert url.startswith("http://127.0.0.1:")
    provider.shutdown()


# ============================================================================
# Tests: controller deployment details
# ============================================================================


def test_start_controller_deployment_command_references_config_json():
    """The controller Deployment command uses config.json (not config.yaml)."""
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    dep = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    container = dep["spec"]["template"]["spec"]["containers"][0]
    # Must reference config.json, not config.yaml
    config_args = [arg for arg in container["command"] if "config" in arg and arg.startswith("--config")]
    assert len(config_args) == 1
    assert config_args[0] == "--config=/etc/iris/config.json"

    provider.shutdown()


def test_configmap_strips_kubeconfig_path():
    """ConfigMap must not contain kubeconfig_path/kube_context so pods use in-cluster auth."""
    k8s = _ControllerDeploymentK8sService(namespace="iris")
    cw_config = CoreweavePlatformConfig(
        region="LGA1",
        namespace="iris",
        kubeconfig_path="/home/user/.kube/coreweave-iris",
        kube_context="marin_LGA1",
    )
    provider = K8sControllerProvider(config=cw_config, label_prefix="iris", poll_interval=0.05, kubectl=k8s)

    cluster_config = _make_cluster_config()
    cluster_config.platform.coreweave.kubeconfig_path = "/home/user/.kube/coreweave-iris"
    cluster_config.platform.coreweave.kube_context = "marin_LGA1"
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    cm = k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")
    cm_data = json.loads(cm["data"]["config.json"])
    cw_config_data = cm_data.get("platform", {}).get("coreweave", {})
    assert "kubeconfig_path" not in cw_config_data
    assert "kube_context" not in cw_config_data

    provider.shutdown()


def test_controller_endpoint_is_configuration_and_credentials_stay_in_secret():
    """The endpoint remains ordinary configuration alongside mounted credentials."""
    k8s = _ControllerDeploymentK8sService(namespace="iris")
    cw_config = CoreweavePlatformConfig(
        region="LGA1",
        namespace="iris",
        object_storage_endpoint="https://object.lga1.coreweave.com",
    )
    provider = K8sControllerProvider(config=cw_config, label_prefix="iris", poll_interval=0.05, kubectl=k8s)

    cluster_config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    cluster_config.platform.coreweave.object_storage_endpoint = "https://object.lga1.coreweave.com"
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert "AWS_ENDPOINT_URL" not in secret["data"]
    deployment = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    environment = {v["name"]: v["value"] for v in deployment["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert environment["AWS_ENDPOINT_URL"] == "https://object.lga1.coreweave.com"

    provider.shutdown()


# ============================================================================
# Tests: controller error handling
# ============================================================================


def test_start_controller_errors_without_scale_group():
    """start_controller raises when scale_group is not set."""
    provider, _ = _make_provider()
    config = IrisClusterConfig(
        platform=PlatformConfig(
            label_prefix="iris",
            coreweave=CoreweavePlatformConfig(region="LGA1", namespace="iris"),
        ),
        controller=ControllerVmConfig(
            image="ghcr.io/marin-community/iris-controller:latest",
            coreweave=CoreweaveControllerConfig(port=10000),
        ),
    )
    with pytest.raises(InfraError, match="must set scale_group"):
        provider.start_controller(config)
    provider.shutdown()


def test_start_controller_errors_with_invalid_scale_group():
    """start_controller raises when scale_group references a nonexistent group."""
    provider, _ = _make_provider()
    config = IrisClusterConfig(
        platform=PlatformConfig(
            label_prefix="iris",
            coreweave=CoreweavePlatformConfig(region="LGA1", namespace="iris"),
        ),
        controller=ControllerVmConfig(
            image="ghcr.io/marin-community/iris-controller:latest",
            coreweave=CoreweaveControllerConfig(port=10000, scale_group="nonexistent"),
        ),
    )
    with pytest.raises(InfraError, match="not found in scale_groups"):
        provider.start_controller(config)
    provider.shutdown()


def test_start_controller_errors_without_s3_credentials(monkeypatch):
    """start_controller raises when S3 storage is configured but CoreWeave credentials are not set."""
    monkeypatch.delenv("CW_KEY_ID", raising=False)
    monkeypatch.delenv("CW_KEY_SECRET", raising=False)
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="s3://my-bucket/bundles")
    _seed_prerequisites(k8s, cluster_config)

    with pytest.raises(InfraError, match="CW_KEY_ID and CW_KEY_SECRET"):
        provider.start_controller(cluster_config)
    provider.shutdown()


def test_start_controller_detects_crash_loop_backoff():
    """start_controller fails fast when the controller Pod enters CrashLoopBackOff."""
    crash_logs = (
        "ValueError: scale_groups.cpu-erapids.resources has unknown keys: memory_bytes\n"
        "Error: Failed to load cluster config\n"
    )
    k8s = _ControllerDeploymentK8sService(
        controller_pod=_controller_failure_pod(
            "iris-controller-abc123",
            reason="CrashLoopBackOff",
            message="back-off 40s restarting failed container",
            phase="Running",
            restart_count=3,
        ),
        logs=crash_logs,
    )
    provider, k8s = _make_provider(k8s=k8s)
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    with pytest.raises(InfraError, match="CrashLoopBackOff"):
        provider.start_controller(cluster_config)

    provider.shutdown()


def test_start_controller_detects_image_pull_failure():
    """start_controller fails fast on ImagePullBackOff."""
    k8s = _ControllerDeploymentK8sService(
        controller_pod=_controller_failure_pod(
            "iris-controller-abc123",
            reason="ImagePullBackOff",
            message="failed to pull image: 403 Forbidden",
            phase="Pending",
            restart_count=0,
        )
    )
    provider, k8s = _make_provider(k8s=k8s)
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    with pytest.raises(InfraError, match="ImagePullBackOff"):
        provider.start_controller(cluster_config)

    provider.shutdown()


def test_start_controller_crash_loop_includes_logs():
    """When CrashLoopBackOff is detected, the error includes container logs."""
    crash_logs = "ValueError: bad config key\nTraceback ...\n"
    k8s = _ControllerDeploymentK8sService(
        controller_pod=_controller_failure_pod(
            "iris-controller-xyz",
            reason="CrashLoopBackOff",
            message="back-off restarting",
            phase="Running",
            restart_count=5,
        ),
        logs=crash_logs,
    )
    provider, k8s = _make_provider(k8s=k8s)
    cluster_config = _make_cluster_config()
    _seed_prerequisites(k8s, cluster_config)

    with pytest.raises(InfraError, match="bad config key"):
        provider.start_controller(cluster_config)

    provider.shutdown()


def test_start_controller_skips_s3_for_gs_storage(monkeypatch):
    """start_controller succeeds without S3 credentials when using gs:// storage."""
    monkeypatch.delenv("CW_KEY_ID", raising=False)
    monkeypatch.delenv("CW_KEY_SECRET", raising=False)
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config(remote_state_dir="gs://test-bucket/bundles")
    _seed_prerequisites(k8s, cluster_config)

    address = provider.start_controller(cluster_config)

    assert address == "iris-controller-svc.iris.svc.cluster.local:10000"
    # GCS storage with no application credentials needs no task Secret.
    assert k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets") is None
    dep = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    container = dep["spec"]["template"]["spec"]["containers"][0]
    assert "envFrom" not in container

    provider.shutdown()


# ============================================================================
# Tests: ensure_kueue_queues
# ============================================================================


def test_ensure_kueue_queues_reconciles_local_queue():
    """A configured cluster_queue creates the derived LocalQueue ({label_prefix}-lq)
    in the cluster namespace, bound to the admin-provisioned ClusterQueue."""
    provider, k8s = _make_provider(namespace="iris", label_prefix="iris")
    cluster_config = _make_cluster_config()
    cluster_config.kubernetes_provider.kueue.cluster_queue = "iris-cq"

    provider.ensure_kueue_queues(cluster_config)

    lq = k8s.get_json(K8sResource.LOCAL_QUEUES, "iris-lq")
    assert lq is not None
    assert lq["metadata"]["namespace"] == "iris"
    assert lq["spec"]["clusterQueue"] == "iris-cq"
    provider.shutdown()


def test_ensure_kueue_queues_raises_without_cluster_queue():
    """Kueue is mandatory on the K8s backend, so a missing cluster_queue is a fail-fast
    misconfiguration rather than a silent skip."""
    provider, _ = _make_provider(label_prefix="iris")
    cfg = _make_cluster_config()
    cfg.kubernetes_provider.kueue.cluster_queue = ""
    with pytest.raises(ValueError, match=r"kueue\.cluster_queue is required"):
        provider.ensure_kueue_queues(cfg)
    provider.shutdown()


def test_iris_priority_class_manifest_rejects_unknown_band():
    """The Kueue installer pins its manager via this helper; an unknown band must
    raise rather than silently return a wrong-priority (or empty) manifest."""
    with pytest.raises(ValueError, match="unknown Iris priority class"):
        iris_priority_class_manifest("iris-nonexistent")


# ============================================================================
# Helpers
# ============================================================================


def _apply_stub(k8s: InMemoryK8sService, kind: str, name: str, namespace: str = "iris") -> None:
    """Apply a minimal stub resource into the in-memory K8s store."""
    k8s.apply_json({"kind": kind, "metadata": {"name": name, "namespace": namespace}, "spec": {}})


# ============================================================================
# Tests: egress NetworkPolicy
# ============================================================================


def _egress_policy_rules(k8s: InMemoryK8sService, mode: str) -> list[dict]:
    policy = k8s.get_json(K8sResource.NETWORK_POLICIES, f"iris-egress-{mode}")
    assert policy is not None
    spec = policy["spec"]
    assert spec["podSelector"] == {"matchLabels": {"iris.egress": mode}}
    assert set(spec["policyTypes"]) == {"Ingress", "Egress"}
    assert spec["ingress"] == []
    return spec["egress"]


_DNS_RULE = {
    "to": [{"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": "kube-system"}}}],
    "ports": [{"protocol": "UDP", "port": 53}, {"protocol": "TCP", "port": 53}],
}
_PRIVATE_RANGES = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16"]


@pytest.mark.parametrize(
    ("service_cidr", "blocked"),
    [
        pytest.param("10.16.0.0/16", _PRIVATE_RANGES, id="service-range-already-private"),
        pytest.param("198.18.0.0/15", [*_PRIVATE_RANGES, "198.18.0.0/15"], id="service-range-public"),
    ],
)
def test_start_controller_creates_one_network_policy_per_egress_policy(service_cidr, blocked):
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.kubernetes_provider.service_cidr = service_cidr
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    assert _egress_policy_rules(k8s, "none") == [_DNS_RULE]
    assert _egress_policy_rules(k8s, "internet") == [
        _DNS_RULE,
        {"to": [{"ipBlock": {"cidr": "0.0.0.0/0", "except": blocked}}]},
    ]


@pytest.mark.parametrize("cilium", [False, True])
def test_start_controller_creates_the_allowlist_policy_only_on_cilium_clusters(cilium):
    provider, k8s = _make_provider()
    cluster_config = _make_cluster_config()
    cluster_config.defaults.egress_allowlist = EgressAllowlistConfig(allow=["cwlota.com", "*.cwlota.com"])
    if cilium:
        lota = EgressEndpointsConfig(namespace="cw-object-storage", labels={"app.kubernetes.io/name": "lota"})
        cluster_config.kubernetes_provider.cilium = CiliumConfig(egress_endpoints=[lota])
    _seed_prerequisites(k8s, cluster_config)

    provider.start_controller(cluster_config)

    policy = k8s.get_json(K8sResource.CILIUM_NETWORK_POLICIES, "iris-egress-allowlist")
    if not cilium:
        # A cluster without Cilium has no CiliumNetworkPolicy resource to create.
        assert policy is None
        return
    spec = policy["spec"]
    sections = spec["egress"]
    fqdns = {next(iter(name.values())) for section in sections for name in section.get("toFQDNs", [])}
    lookups = DomainAllowlist(
        [
            next(iter(name.values()))
            for section in sections
            for port in section.get("toPorts", [])
            for name in port.get("rules", {}).get("dns", [])
        ],
        (),
    )
    endpoints = [selector for section in sections for selector in section.get("toEndpoints", [])]

    assert spec["endpointSelector"] == {"matchLabels": {"iris.egress": "allowlist"}}
    assert fqdns == {*BASE_EGRESS_ALLOWLIST, "cwlota.com", "*.cwlota.com"}
    assert all(lookups.allows(domain.replace("*", "bucket")) for domain in fqdns)
    assert not lookups.allows("attacker.example")
    # In-cluster names resolve, including the search-list candidates glibc tries before an absolute name.
    assert lookups.allows("iris-controller-svc.iris.svc.cluster.local")
    assert lookups.allows("us.aws.cdn.hf.co.iris.svc.cluster.local")
    assert {} in endpoints  # every pod in the Iris namespace
    assert {
        "matchLabels": {"k8s:io.kubernetes.pod.namespace": "cw-object-storage", "k8s:app.kubernetes.io/name": "lota"}
    } in endpoints


def test_local_task_egress_requires_openbao_sni_on_traefik_https() -> None:
    config = load_config(Path(__file__).parents[4] / "config" / "cw-us-east-02a.yaml")
    provider = config.kubernetes_provider
    assert provider is not None and provider.cilium is not None
    policy = allowlist_policy_manifest(
        provider.namespace, config.defaults.egress_allowlist.allow, provider.cilium.egress_endpoints
    )
    # Cilium sees the backend pod and port after service translation.
    destinations = [
        (labels, section.get("toPorts"))
        for section in policy["spec"]["egress"]
        for selector in section.get("toEndpoints", [])
        if (labels := selector.get("matchLabels", {})).get("k8s:io.kubernetes.pod.namespace") in {"traefik", "openbao"}
    ]
    assert destinations == [
        (
            {
                "k8s:io.kubernetes.pod.namespace": "traefik",
                "k8s:app.kubernetes.io/name": "traefik",
                "k8s:app.kubernetes.io/instance": "traefik-traefik",
            },
            [{"ports": [{"port": "8443", "protocol": "TCP"}], "serverNames": ["openbao.oa.dev"]}],
        )
    ]


@pytest.mark.parametrize("change", ["health_config", "literal_endpoint", "injected_credential"])
def test_storage_health_agent_receives_service_credentials_and_rolls_on_changes(monkeypatch, change):
    provider, k8s = _make_provider()
    config = _make_cluster_config(remote_state_dir="s3://test-bucket/bundles")
    config.kubernetes_provider.node_health = NodeHealthConfig(
        storage=NodeStorageHealthConfig(scratch="s3://test-bucket/health")
    )
    config.defaults.task_env["AWS_ENDPOINT_URL"] = "https://regional.example"
    _seed_prerequisites(k8s, config)
    provider.start_controller(config)
    agent = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")["spec"]["template"]
    container = agent["spec"]["containers"][0]
    assert {"operator": "Exists"} in agent["spec"]["tolerations"]
    assert "envFrom" not in container
    assert {"name": "iris-storage-secrets", "mountPath": "/run/rigging/storage-secrets", "readOnly": True} in container[
        "volumeMounts"
    ]
    assert {"name": "AWS_ENDPOINT_URL", "value": "https://regional.example"} in container["env"]
    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert "AWS_ACCESS_KEY_ID" in secret["data"]
    assert not any(item["name"] == "AWS_ACCESS_KEY_ID" for item in container["env"])
    original_config = k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")["data"]["config.json"]
    if change == "health_config":
        config.kubernetes_provider.node_health.storage.failure_threshold = 4
    elif change == "literal_endpoint":
        config.defaults.task_env["AWS_ENDPOINT_URL"] = "https://other-regional.example"
    else:
        monkeypatch.setenv("CW_KEY_SECRET", "rotated-test-token")
    provider.start_controller(config)
    changed = k8s.get_json(K8sResource.DAEMONSETS, "iris-node-agent")["spec"]["template"]
    assert changed["metadata"]["annotations"] != agent["metadata"]["annotations"]
    updated_config = k8s.get_json(K8sResource.CONFIGMAPS, "iris-cluster-config")["data"]["config.json"]
    assert original_config != updated_config
    assert "first-test-token" not in original_config
    assert "rotated-test-token" not in updated_config
    provider.shutdown()


def test_nodepool_manifest_emits_node_taints_only_when_configured():
    untainted = nodepool_manifest(
        "iris-cpu",
        "cd-gp-i64-erapids",
        node_labels={"iris.scale-group": "cpu"},
        min_nodes=1,
        max_nodes=2,
        target_nodes=1,
    )
    assert "nodeTaints" not in untainted["spec"]

    taints = [{"key": "iris.marin.community/control-plane", "value": "true", "effect": "NoSchedule"}]
    tainted = nodepool_manifest(
        "iris-control-plane",
        "cd-gp-i64-erapids",
        node_labels={"iris.scale-group": "control-plane"},
        node_taints=taints,
        min_nodes=1,
        max_nodes=1,
        target_nodes=1,
    )
    assert tainted["spec"]["nodeTaints"] == taints


def test_coreweave_controller_config_wires_scheduling_and_ordered_storage_refs(tmp_path):
    fallback_file = tmp_path / "storage.json"
    fallback_file.write_text(json.dumps({"CW_KEY_ID": "list-key", "CW_KEY_SECRET": "list-secret"}))
    missing_file = tmp_path / "absent.json"

    cw_cfg = CoreweaveControllerConfig.model_validate(
        {
            "port": 10000,
            "service_name": "iris-controller-svc",
            "storage_credentials_ref": [f"file:{missing_file}", f"file:{fallback_file}"],
            "node_selector": {"role": "control-plane"},
            "tolerations": [
                {
                    "key": "iris.marin.community/control-plane",
                    "operator": "Equal",
                    "value": "true",
                    "effect": "NoSchedule",
                }
            ],
        }
    )
    assert cw_cfg.storage_credentials_ref == (f"file:{missing_file}", f"file:{fallback_file}")

    provider, k8s = _make_provider()
    config = _make_cluster_config(remote_state_dir="s3://test-bucket/state")
    config.scale_groups.clear()
    config.controller.coreweave = cw_cfg
    _seed_prerequisites(k8s, config)

    assert provider.preflight_controller(config) == ("list-key", "list-secret")
    provider.start_controller(config)

    deploy = k8s.get_json(K8sResource.DEPLOYMENTS, "iris-controller")
    assert deploy is not None
    pod_spec = deploy["spec"]["template"]["spec"]
    assert pod_spec["nodeSelector"] == {"kubernetes.io/arch": "amd64", "role": "control-plane"}
    assert {
        "key": "iris.marin.community/control-plane",
        "operator": "Equal",
        "value": "true",
        "effect": "NoSchedule",
    } in pod_spec["tolerations"]
    secret = k8s.get_json(K8sResource.SECRETS, "iris-storage-secrets")
    assert secret is not None
    assert base64.b64decode(secret["data"]["AWS_ACCESS_KEY_ID"]) == b"list-key"
    assert base64.b64decode(secret["data"]["AWS_SECRET_ACCESS_KEY"]) == b"list-secret"
    provider.shutdown()
