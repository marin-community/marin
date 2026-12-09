# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Finelog Kubernetes safety contracts."""

import dataclasses

from finelog.deploy.config import (
    CidrAuthLayer,
    Deployment,
    FinelogConfig,
    ForwardingConfig,
    K8sCacheStorage,
    K8sDeployment,
    K8sIngress,
    K8sToleration,
    load_finelog_config,
)
from iac.kubernetes.finelog import (
    SECRETS_FILE_MODE,
    SECRETS_MOUNT_PATH,
    SECRETS_VOLUME_NAME,
    FinelogServerArgs,
    finelog_resource_args,
)
from rigging.provenance import Provenance


def _args(
    cache_storage: K8sCacheStorage = K8sCacheStorage.PERSISTENT_VOLUME,
    **k8s_overrides,
) -> FinelogServerArgs:
    config = FinelogConfig(
        name="finelog-cw",
        port=10001,
        image="ghcr.io/marin-community/finelog:latest",
        remote_log_dir="s3://logs/finelog/cw",
        deployment=Deployment(
            k8s=K8sDeployment(
                namespace="iris",
                cache_storage=cache_storage,
                storage_gb=250,
                **k8s_overrides,
            )
        ),
        auth=(CidrAuthLayer(cidrs=("10.0.0.0/8",)),),
        forwarding=ForwardingConfig(
            target="https://finelog.oa.dev",
            cluster="cw",
            signing_key=("gcp-secret://projects/1/secrets/finelog-cw-signing-key/versions/1",),
        ),
        query_index_cache_mb=512,
        object_cache_gb=200,
    )
    return FinelogServerArgs(
        config=config,
        build_context="/repo",
        dockerfile="lib/finelog/deploy/Dockerfile",
        cargo_profile="release",
        cache_image="ghcr.io/marin-community/finelog-cache:latest",
        config_name="cw",
        env_secret_name="finelog-cw-env",
        source_revision=Provenance(
            tree_hash="0123456",
            base_commit="89abcde",
            dirty=False,
            branch="main",
            built_by="finelog-test",
        ),
    )


def test_finelog_resource_args_reference_secret_without_secret_values() -> None:
    resources = finelog_resource_args(_args(), "image@sha256:digest")
    assert resources.deployment.spec is not None
    assert resources.deployment.spec.template.spec is not None
    container = resources.deployment.spec.template.spec.containers[0]
    assert container.env_from is not None
    assert container.env_from[0].secret_ref is not None

    assert container.env_from[0].secret_ref.name == "finelog-cw-env"
    assert container.env is not None
    assert {entry.name for entry in container.env} == {
        "FINELOG_ACK_DURABILITY",
        "FINELOG_AUTH_POLICY",
        "FINELOG_FORWARDING",
        "FINELOG_INDEX_CACHE_MB",
        "FINELOG_OBJECT_CACHE_GB",
        "FINELOG_PORT",
        "FINELOG_REMOTE_DIR",
    }
    assert "gcp-secret://" not in str(resources.deployment)


def test_finelog_passes_a_configured_cluster_name_to_the_server() -> None:
    args = _args()
    named = dataclasses.replace(args, config=dataclasses.replace(args.config, cluster="cw"))
    resources = finelog_resource_args(named, "image@sha256:digest")
    assert resources.deployment.spec is not None
    assert resources.deployment.spec.template.spec is not None
    env = resources.deployment.spec.template.spec.containers[0].env
    assert env is not None
    assert [entry.value for entry in env if entry.name == "FINELOG_CLUSTER"] == ["cw"]


def test_finelog_retains_deployment_history_for_rollback() -> None:
    resources = finelog_resource_args(_args(), "image@sha256:digest")
    assert resources.deployment.spec is not None

    assert resources.deployment.spec.revision_history_limit == 10


def test_finelog_node_local_cache_uses_bounded_ephemeral_storage() -> None:
    resources = finelog_resource_args(_args(K8sCacheStorage.NODE_LOCAL), "image@sha256:digest")
    assert resources.pvc is None
    assert resources.deployment.spec is not None
    pod_spec = resources.deployment.spec.template.spec
    assert pod_spec is not None

    volume = pod_spec.volumes[0]
    assert volume.empty_dir is not None
    assert volume.empty_dir.size_limit == "250Gi"
    assert volume.persistent_volume_claim is None

    container = pod_spec.containers[0]
    assert container.env is not None
    env = {entry.name: entry.value for entry in container.env}
    assert env["FINELOG_ACK_DURABILITY"] == "object-store"
    assert container.resources is not None
    assert container.resources.requests is not None
    assert container.resources.limits is not None
    assert container.resources.requests["ephemeral-storage"] == "250Gi"
    assert container.resources.limits["ephemeral-storage"] == "250Gi"


def test_finelog_persistent_cache_selects_local_disk_acknowledgement() -> None:
    resources = finelog_resource_args(_args(K8sCacheStorage.PERSISTENT_VOLUME), "image@sha256:digest")
    assert resources.deployment.spec is not None
    pod_spec = resources.deployment.spec.template.spec
    assert pod_spec is not None
    container = pod_spec.containers[0]
    assert container.env is not None
    env = {entry.name: entry.value for entry in container.env}

    assert env["FINELOG_ACK_DURABILITY"] == "local-disk"


def test_finelog_hub_placement_merges_arch_selector_and_renders_tolerations() -> None:
    resources = finelog_resource_args(
        _args(
            K8sCacheStorage.NODE_LOCAL,
            node_selector=(("marin.oa.dev/control-plane", "true"),),
            tolerations=(
                K8sToleration(key="marin.oa.dev/control-plane", operator="Equal", value="true", effect="NoSchedule"),
                K8sToleration(key="dedicated", operator="Exists", value="", effect="NoExecute"),
            ),
        ),
        "image@sha256:digest",
    )
    assert resources.deployment.spec is not None
    pod_spec = resources.deployment.spec.template.spec
    assert pod_spec is not None

    assert pod_spec.node_selector == {
        "kubernetes.io/arch": "amd64",
        "marin.oa.dev/control-plane": "true",
    }
    assert pod_spec.tolerations is not None
    assert [(t.key, t.operator, t.value, t.effect) for t in pod_spec.tolerations] == [
        ("marin.oa.dev/control-plane", "Equal", "true", "NoSchedule"),
        ("dedicated", "Exists", None, "NoExecute"),
    ]


def test_finelog_secrets_volume_mounts_readonly_with_restricted_mode() -> None:
    without_secret = finelog_resource_args(_args(), "image@sha256:digest")
    assert without_secret.deployment.spec is not None
    assert without_secret.deployment.spec.template.spec is not None
    assert [v.name for v in without_secret.deployment.spec.template.spec.volumes] == ["cache"]

    with_secret = finelog_resource_args(
        _args(secrets_volume_secret_name="finelog-hub-secrets"),
        "image@sha256:digest",
    )
    assert with_secret.deployment.spec is not None
    pod_spec = with_secret.deployment.spec.template.spec
    assert pod_spec is not None

    secrets_volume = next(v for v in pod_spec.volumes if v.name == SECRETS_VOLUME_NAME)
    assert secrets_volume.secret is not None
    assert secrets_volume.secret.secret_name == "finelog-hub-secrets"
    assert secrets_volume.secret.default_mode == SECRETS_FILE_MODE

    mounts = pod_spec.containers[0].volume_mounts
    assert mounts is not None
    secrets_mount = next(m for m in mounts if m.name == SECRETS_VOLUME_NAME)
    assert secrets_mount.mount_path == SECRETS_MOUNT_PATH
    assert secrets_mount.read_only is True


def test_finelog_ingress_renders_traefik_ipallowlist_and_tls() -> None:
    hub_config = load_finelog_config("marin-cw")
    hub_args = FinelogServerArgs(
        config=hub_config,
        build_context="/repo",
        dockerfile="lib/finelog/deploy/Dockerfile",
        cargo_profile="release",
        cache_image="ghcr.io/marin-community/finelog-cache:latest",
        config_name="marin-cw",
        env_secret_name="finelog-marin-hub-env",
        source_revision=Provenance(
            tree_hash="0123456",
            base_commit="89abcde",
            dirty=False,
            branch="main",
            built_by="finelog-test",
        ),
    )
    resources = finelog_resource_args(hub_args, "image@sha256:digest")

    assert resources.ingress_middleware == {
        "apiVersion": "traefik.io/v1alpha1",
        "kind": "Middleware",
        "metadata": {
            "name": "finelog-marin-hub-ipallowlist",
            "namespace": "finelog-hub",
            "labels": {"app": "finelog-marin-hub"},
        },
        "spec": {
            "ipAllowList": {
                "sourceRange": ["192.112.160.0/20", "166.19.0.0/16", "10.0.0.0/8"],
            }
        },
    }
    assert resources.ingress is not None
    assert resources.ingress.metadata is not None
    assert resources.ingress.metadata.name == "finelog-marin-hub"
    assert resources.ingress.metadata.namespace == "finelog-hub"
    assert resources.ingress.metadata.annotations == {
        "traefik.ingress.kubernetes.io/router.middlewares": "finelog-hub-finelog-marin-hub-ipallowlist@kubernetescrd",
        "cert-manager.io/cluster-issuer": "letsencrypt-http01-prod",
    }
    assert resources.ingress.spec is not None
    assert resources.ingress.spec.ingress_class_name == "traefik"
    assert isinstance(resources.ingress.spec.tls, list)
    assert resources.ingress.spec.tls[0].hosts == ["finelog.oa.dev"]
    assert resources.ingress.spec.tls[0].secret_name == "finelog-hub-tls"
    assert isinstance(resources.ingress.spec.rules, list)
    rule = resources.ingress.spec.rules[0]
    assert rule.host == "finelog.oa.dev"
    assert rule.http is not None
    backend = rule.http.paths[0].backend
    assert backend.service is not None
    assert backend.service.name == "finelog-marin-hub"
    assert backend.service.port is not None
    assert backend.service.port.number == 10001


def test_finelog_ingress_without_allowlist_omits_middleware() -> None:
    resources = finelog_resource_args(
        _args(
            ingress=K8sIngress(
                host="finelog.oa.dev",
                cluster_issuer="letsencrypt-http01-staging",
                tls_secret="finelog-tls",
            )
        ),
        "image@sha256:digest",
    )
    assert resources.ingress_middleware is None
    assert resources.ingress is not None
    assert resources.ingress.metadata is not None
    assert resources.ingress.metadata.annotations == {
        "cert-manager.io/cluster-issuer": "letsencrypt-http01-staging",
    }
