# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris Hub controller deployment on the CoreWeave control plane.

Codifies the `iris-hub` Kubernetes resources running on `cw-us-east-02a`:
- `ServiceAccount` (`iris-hub-controller`) bound to the OpenBao `iris-hub` K8s auth role
- VSO `VaultAuth` (`iris-hub-auth`) and `VaultStaticSecret`s for signing key,
  principal directory, and CoreWeave object-storage credentials
- Protected `PersistentVolumeClaim` (`iris-hub-state`, `protect=True`)
- `ConfigMap` (`iris-hub-config`) rendered from `lib/iris/config/marin.yaml`
- Traefik `Middleware` (`iris-hub-cloudflare-only`) restricting ingress to Cloudflare IPs
- `Deployment` (`iris-hub-controller`), `Service` (`iris-hub-controller-svc`),
  and Traefik + cert-manager `Ingress` (`iris.oa.dev`)
"""

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from cloudflare_access import IRIS_PUBLIC_HOST  # pyrefly: ignore[missing-import]
from iris.cluster.config import (
    PRINCIPAL_REFERENCE_PREFIX,
    assert_no_inlined_secrets,
    config_to_dict,
    load_config,
    resolve_principal_references,
)
from iris.cluster.platforms.k8s.service import CloudK8sService
from iris.cluster.platforms.k8s.types import K8sResource
from substrate import (  # pyrefly: ignore[missing-import]
    CONTROL_PLANE_NODE_SELECTOR,
    CONTROL_PLANE_TOLERATIONS,
    IRIS_HUB_NAMESPACE,
    IRIS_HUB_PORT,
    OPENBAO_NAMESPACE,
    PLANE_LABEL_KEY,
    PLANE_LABEL_VALUE,
)

IRIS_HUB_SERVICE_ACCOUNT = "iris-hub-controller"
IRIS_HUB_VAULT_AUTH_NAME = "iris-hub-auth"
IRIS_HUB_VAULT_ROLE = "iris-hub"
IRIS_HUB_VAULT_CONNECTION_REF = f"{OPENBAO_NAMESPACE}/default"
IRIS_HUB_STATE_PVC_NAME = "iris-hub-state"
IRIS_HUB_CONFIGMAP_NAME = "iris-hub-config"
IRIS_HUB_DEPLOYMENT_NAME = "iris-hub-controller"
IRIS_HUB_CONTAINER_NAME = "iris-controller"
IRIS_HUB_SERVICE_NAME = "iris-hub-controller-svc"
IRIS_HUB_INGRESS_NAME = "iris-hub"
IRIS_HUB_TLS_SECRET_NAME = "iris-hub-tls"
IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME = "iris-hub-cloudflare-only"
IRIS_HUB_APP_LABEL = "iris-hub-controller"
IRIS_HUB_PRIORITY_CLASS = "iris-system"

IRIS_HUB_SIGNING_KEY_SECRET = "iris-hub-signing-key"
IRIS_HUB_PRINCIPAL_DIRECTORY_SECRET = "iris-hub-principal-directory"
IRIS_HUB_STORAGE_CREDENTIALS_SECRET = "iris-hub-storage-credentials"

DEFAULT_CLUSTER_ISSUER = "letsencrypt-http01-prod"
DEFAULT_IRIS_HUB_IMAGE = (
    "ghcr.io/marin-community/iris-controller:logship-friendly-tokens-amd64"
    "@sha256:c422d88494f1f287e94c9f1cc1464a547242e44d709de106eeaffe3c6c0589e1"
)
DEFAULT_IRIS_HUB_CONFIG_PATH = Path(__file__).resolve().parents[2] / "lib" / "iris" / "config" / "marin.yaml"
DEFAULT_IRIS_HUB_STORAGE_SIZE = "20Gi"
DEFAULT_IRIS_HUB_STORAGE_CLASS = "shared-vast"
DEFAULT_IRIS_HUB_CHECKPOINT_INTERVAL = 600

IRIS_HUB_CW_S3_ENDPOINT = "http://cwlota.com"
IRIS_HUB_FSSPEC_S3_JSON = (
    '{"endpoint_url": "http://cwlota.com", '
    '"client_kwargs": {"region_name": "auto"}, '
    '"config_kwargs": {"connect_timeout": 30, "read_timeout": 120, '
    '"retries": {"max_attempts": 5, "mode": "standard"}, '
    '"max_pool_connections": 128, "s3": {"addressing_style": "virtual"}}, '
    '"listings_expiry_time": 0}'
)

# Official Cloudflare IPv4/IPv6 edge ranges allowed to reach `iris.oa.dev` via Traefik.
CLOUDFLARE_IP_RANGES: tuple[str, ...] = (
    "173.245.48.0/20",
    "103.21.244.0/22",
    "103.22.200.0/22",
    "103.31.4.0/22",
    "141.101.64.0/18",
    "108.162.192.0/18",
    "190.93.240.0/20",
    "188.114.96.0/20",
    "197.234.240.0/22",
    "198.41.128.0/17",
    "162.158.0.0/15",
    "104.16.0.0/13",
    "104.24.0.0/14",
    "172.64.0.0/13",
    "131.0.72.0/22",
    "2400:cb00::/32",
    "2606:4700::/32",
    "2803:f800::/32",
    "2405:b500::/32",
    "2405:8100::/32",
    "2a06:98c0::/29",
    "2c0f:f248::/32",
)


@dataclass(frozen=True)
class VaultStaticSecretSpec:
    """One OpenBao KV v2 secret synced into `iris-hub` by VSO."""

    name: str
    path: str
    mount: str = "secret"
    refresh_after: str = "5m"


IRIS_HUB_STATIC_SECRETS: tuple[VaultStaticSecretSpec, ...] = (
    VaultStaticSecretSpec(IRIS_HUB_SIGNING_KEY_SECRET, "iris/hub/signing-key"),
    VaultStaticSecretSpec(IRIS_HUB_PRINCIPAL_DIRECTORY_SECRET, "shared/principal-directory"),
    VaultStaticSecretSpec(IRIS_HUB_STORAGE_CREDENTIALS_SECRET, "iris/hub/storage-credentials"),
)


@dataclass(frozen=True)
class IrisHubStackArgs:
    """Arguments for deploying the Iris Hub controller stack in `iris-hub`."""

    ingress_class: str
    cluster_issuer: str
    image: str = DEFAULT_IRIS_HUB_IMAGE
    public_host: str = IRIS_PUBLIC_HOST
    config_path: Path = DEFAULT_IRIS_HUB_CONFIG_PATH
    storage_size: str = DEFAULT_IRIS_HUB_STORAGE_SIZE
    storage_class_name: str = DEFAULT_IRIS_HUB_STORAGE_CLASS
    checkpoint_interval: int = DEFAULT_IRIS_HUB_CHECKPOINT_INTERVAL
    namespace_dependency: pulumi.Resource | None = None
    nodepool_dependency: pulumi.Resource | None = None
    vso_dependency: pulumi.Resource | None = None

    def __post_init__(self) -> None:
        if not self.image:
            raise ValueError("IrisHubStackArgs.image must be non-empty")
        if not self.public_host:
            raise ValueError("IrisHubStackArgs.public_host must be non-empty")
        if self.checkpoint_interval <= 0:
            raise ValueError(f"IrisHubStackArgs.checkpoint_interval must be > 0, got {self.checkpoint_interval}")


def iris_access_emails(context: str, principal_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve only explicitly admitted hub users from the VSO-synced directory."""
    if not principal_ids:
        return ()
    config = load_config(DEFAULT_IRIS_HUB_CONFIG_PATH)
    assert config.auth is not None
    refs = [f"{PRINCIPAL_REFERENCE_PREFIX}{key}" for key in principal_ids]
    if any(config.auth.user_roles.get(ref) != "user" for ref in refs):
        raise ValueError("Each external Iris principal must have an explicit user role on the hub")
    cluster = CloudK8sService(namespace=IRIS_HUB_NAMESPACE, context=context)
    secret = cluster.get_json(K8sResource.SECRETS, IRIS_HUB_PRINCIPAL_DIRECTORY_SECRET)
    if secret is None:
        raise ValueError("Sync the Iris hub principal directory before enabling external access")
    config.auth.principal_directory = base64.b64decode(secret["data"]["IRIS_PRINCIPAL_DIRECTORY"]).decode()
    config.auth.user_roles = {ref: config.auth.user_roles[ref] for ref in refs}
    resolved = resolve_principal_references(config)
    assert resolved.auth is not None
    return tuple(resolved.auth.user_roles)


def serialize_iris_hub_config(config_path: Path = DEFAULT_IRIS_HUB_CONFIG_PATH) -> str:
    """Load, validate, and serialize `marin.yaml` to compact JSON for `iris-hub-config`."""
    cluster_config = load_config(config_path)
    assert_no_inlined_secrets(cluster_config)
    return json.dumps(config_to_dict(cluster_config), separators=(",", ":"))


def build_iris_hub_vault_auth_manifest() -> dict[str, Any]:
    """Build the VSO `VaultAuth` manifest binding `iris-hub-controller` to OpenBao."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultAuth",
        "metadata": {
            "name": IRIS_HUB_VAULT_AUTH_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
        },
        "spec": {
            "vaultConnectionRef": IRIS_HUB_VAULT_CONNECTION_REF,
            "method": "kubernetes",
            "mount": "kubernetes",
            "kubernetes": {
                "role": IRIS_HUB_VAULT_ROLE,
                "serviceAccount": IRIS_HUB_SERVICE_ACCOUNT,
                "audiences": ["vault"],
            },
        },
    }


def build_iris_hub_vault_static_secret_manifest(spec: VaultStaticSecretSpec) -> dict[str, Any]:
    """Build a VSO `VaultStaticSecret` manifest syncing one OpenBao KV v2 secret."""
    return {
        "apiVersion": "secrets.hashicorp.com/v1beta1",
        "kind": "VaultStaticSecret",
        "metadata": {
            "name": spec.name,
            "namespace": IRIS_HUB_NAMESPACE,
        },
        "spec": {
            "vaultAuthRef": IRIS_HUB_VAULT_AUTH_NAME,
            "mount": spec.mount,
            "type": "kv-v2",
            "path": spec.path,
            "refreshAfter": spec.refresh_after,
            "destination": {
                "create": True,
                "name": spec.name,
            },
        },
    }


def build_iris_hub_state_pvc_manifest(
    *,
    storage_size: str = DEFAULT_IRIS_HUB_STORAGE_SIZE,
    storage_class_name: str = DEFAULT_IRIS_HUB_STORAGE_CLASS,
) -> dict[str, Any]:
    """Build the protected `iris-hub-state` PersistentVolumeClaim manifest."""
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": IRIS_HUB_STATE_PVC_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
        },
        "spec": {
            "accessModes": ["ReadWriteOnce"],
            "storageClassName": storage_class_name,
            "resources": {
                "requests": {
                    "storage": storage_size,
                }
            },
        },
    }


def build_iris_hub_configmap_manifest(config_json: str) -> dict[str, Any]:
    """Build the `iris-hub-config` ConfigMap containing serialized `config.json`."""
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": IRIS_HUB_CONFIGMAP_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
        },
        "data": {
            "config.json": config_json,
        },
    }


def build_iris_hub_cloudflare_middleware_manifest() -> dict[str, Any]:
    """Build the Traefik IP allowlist Middleware permitting only Cloudflare edge IPs."""
    return {
        "apiVersion": "traefik.io/v1alpha1",
        "kind": "Middleware",
        "metadata": {
            "name": IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "ipAllowList": {
                "sourceRange": list(CLOUDFLARE_IP_RANGES),
            }
        },
    }


def build_iris_hub_deployment_manifest(
    *,
    image: str = DEFAULT_IRIS_HUB_IMAGE,
    checkpoint_interval: int = DEFAULT_IRIS_HUB_CHECKPOINT_INTERVAL,
) -> dict[str, Any]:
    """Build the `iris-hub-controller` Deployment pinned to control-plane nodes.

    SQLite runtime state uses node-local `emptyDir` rather than `shared-vast` NFS
    so database locks stay local while durable checkpoints replicate to S3.
    """
    node_selector = {
        "kubernetes.io/arch": "amd64",
        **CONTROL_PLANE_NODE_SELECTOR,
    }
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": IRIS_HUB_DEPLOYMENT_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
            "labels": {"app": IRIS_HUB_APP_LABEL},
        },
        "spec": {
            "replicas": 1,
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {"app": IRIS_HUB_APP_LABEL}},
            "template": {
                "metadata": {
                    "labels": {"app": IRIS_HUB_APP_LABEL},
                },
                "spec": {
                    "serviceAccountName": IRIS_HUB_SERVICE_ACCOUNT,
                    "priorityClassName": IRIS_HUB_PRIORITY_CLASS,
                    "nodeSelector": node_selector,
                    "tolerations": [dict(t) for t in CONTROL_PLANE_TOLERATIONS],
                    "containers": [
                        {
                            "name": IRIS_HUB_CONTAINER_NAME,
                            "image": image,
                            "imagePullPolicy": "IfNotPresent",
                            "command": [
                                ".venv/bin/python",
                                "-m",
                                "iris.cluster.controller.main",
                                "serve",
                                "--host=0.0.0.0",
                                f"--port={IRIS_HUB_PORT}",
                                "--config=/etc/iris/config.json",
                                f"--checkpoint-interval={checkpoint_interval}",
                            ],
                            "ports": [
                                {
                                    "name": "http",
                                    "containerPort": IRIS_HUB_PORT,
                                    "protocol": "TCP",
                                }
                            ],
                            "env": [
                                {"name": "AWS_ENDPOINT_URL", "value": IRIS_HUB_CW_S3_ENDPOINT},
                                {"name": "AWS_REGION", "value": "auto"},
                                {
                                    "name": "AWS_ACCESS_KEY_ID",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": IRIS_HUB_STORAGE_CREDENTIALS_SECRET,
                                            "key": "CW_KEY_ID",
                                        }
                                    },
                                },
                                {
                                    "name": "AWS_SECRET_ACCESS_KEY",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": IRIS_HUB_STORAGE_CREDENTIALS_SECRET,
                                            "key": "CW_KEY_SECRET",
                                        }
                                    },
                                },
                                {"name": "AWS_DEFAULT_REGION", "value": "auto"},
                                {"name": "CW_S3_ENDPOINT", "value": IRIS_HUB_CW_S3_ENDPOINT},
                                {"name": "FSSPEC_S3", "value": IRIS_HUB_FSSPEC_S3_JSON},
                            ],
                            "resources": {
                                "requests": {
                                    "cpu": "4",
                                    "memory": "16Gi",
                                },
                                "limits": {
                                    "memory": "32Gi",
                                },
                            },
                            "securityContext": {
                                "capabilities": {
                                    "add": ["SYS_PTRACE"],
                                }
                            },
                            "startupProbe": {
                                "httpGet": {"path": "/health", "port": IRIS_HUB_PORT},
                                "periodSeconds": 5,
                                "timeoutSeconds": 5,
                                "failureThreshold": 60,
                            },
                            "readinessProbe": {
                                "httpGet": {"path": "/health", "port": IRIS_HUB_PORT},
                                "initialDelaySeconds": 10,
                                "periodSeconds": 10,
                                "timeoutSeconds": 10,
                                "failureThreshold": 6,
                            },
                            "livenessProbe": {
                                "httpGet": {"path": "/health", "port": IRIS_HUB_PORT},
                                "initialDelaySeconds": 30,
                                "periodSeconds": 30,
                                "timeoutSeconds": 10,
                                "failureThreshold": 6,
                            },
                            "volumeMounts": [
                                {"name": "config", "mountPath": "/etc/iris", "readOnly": True},
                                {"name": "rigging-secrets", "mountPath": "/run/rigging/secrets", "readOnly": True},
                                {"name": "local-state", "mountPath": "/var/lib/iris"},
                            ],
                        }
                    ],
                    "volumes": [
                        {
                            "name": "config",
                            "configMap": {"name": IRIS_HUB_CONFIGMAP_NAME},
                        },
                        {
                            "name": "local-state",
                            "emptyDir": {},
                        },
                        {
                            "name": "rigging-secrets",
                            "projected": {
                                "defaultMode": 0o440,
                                "sources": [
                                    {
                                        "secret": {
                                            "name": IRIS_HUB_SIGNING_KEY_SECRET,
                                            "items": [{"key": "IRIS_SIGNING_KEY", "path": "IRIS_SIGNING_KEY"}],
                                        }
                                    },
                                    {
                                        "secret": {
                                            "name": IRIS_HUB_PRINCIPAL_DIRECTORY_SECRET,
                                            "items": [
                                                {
                                                    "key": "IRIS_PRINCIPAL_DIRECTORY",
                                                    "path": "IRIS_PRINCIPAL_DIRECTORY",
                                                }
                                            ],
                                        }
                                    },
                                    {
                                        "secret": {
                                            "name": IRIS_HUB_STORAGE_CREDENTIALS_SECRET,
                                            "items": [
                                                {
                                                    "key": "IRIS_STORAGE_CREDENTIALS",
                                                    "path": "IRIS_STORAGE_CREDENTIALS",
                                                },
                                                {"key": "CW_KEY_ID", "path": "CW_KEY_ID"},
                                                {"key": "CW_KEY_SECRET", "path": "CW_KEY_SECRET"},
                                            ],
                                        }
                                    },
                                ],
                            },
                        },
                    ],
                },
            },
        },
    }


def build_iris_hub_service_manifest() -> dict[str, Any]:
    """Build the ClusterIP Service exposing the Iris Hub controller on port 10000."""
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": IRIS_HUB_SERVICE_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
            "labels": {"app": IRIS_HUB_APP_LABEL},
        },
        "spec": {
            "type": "ClusterIP",
            "selector": {"app": IRIS_HUB_APP_LABEL},
            "ports": [
                {
                    "name": "http",
                    "port": IRIS_HUB_PORT,
                    "targetPort": IRIS_HUB_PORT,
                    "protocol": "TCP",
                }
            ],
        },
    }


def build_iris_hub_ingress_manifest(
    *,
    host: str = IRIS_PUBLIC_HOST,
    ingress_class: str = "traefik",
    cluster_issuer: str = "letsencrypt-http01-prod",
    tls_secret: str = IRIS_HUB_TLS_SECRET_NAME,
) -> dict[str, Any]:
    """Build the Traefik + cert-manager Ingress manifest for `iris.oa.dev`."""
    middleware_ref = f"{IRIS_HUB_NAMESPACE}-{IRIS_HUB_CLOUDFLARE_MIDDLEWARE_NAME}@kubernetescrd"
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "Ingress",
        "metadata": {
            "name": IRIS_HUB_INGRESS_NAME,
            "namespace": IRIS_HUB_NAMESPACE,
            "labels": {"app": IRIS_HUB_APP_LABEL},
            "annotations": {
                "cert-manager.io/cluster-issuer": cluster_issuer,
                "traefik.ingress.kubernetes.io/router.middlewares": middleware_ref,
            },
        },
        "spec": {
            "ingressClassName": ingress_class,
            "tls": [{"hosts": [host], "secretName": tls_secret}],
            "rules": [
                {
                    "host": host,
                    "http": {
                        "paths": [
                            {
                                "path": "/",
                                "pathType": "Prefix",
                                "backend": {
                                    "service": {
                                        "name": IRIS_HUB_SERVICE_NAME,
                                        "port": {"number": IRIS_HUB_PORT},
                                    }
                                },
                            }
                        ]
                    },
                }
            ],
        },
    }


class IrisHubStack(pulumi.ComponentResource):
    """Iris Hub controller, OpenBao VSO bindings, protected state PVC, and Ingress."""

    def __init__(
        self,
        name: str,
        args: IrisHubStackArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:IrisHubStack", name, None, opts)

        ns_deps: list[pulumi.Resource] = []
        if args.namespace_dependency is not None:
            ns_deps.append(args.namespace_dependency)

        vso_deps = list(ns_deps)
        if args.vso_dependency is not None:
            vso_deps.append(args.vso_dependency)

        def child_opts(
            *,
            depends_on: list[pulumi.Resource] | None = None,
            protect: bool | None = None,
            ignore_changes: list[str] | None = None,
        ) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
                protect=protect,
                ignore_changes=ignore_changes,
            )

        self.service_account = k8s.core.v1.ServiceAccount(
            "iris-hub-sa",
            metadata={
                "name": IRIS_HUB_SERVICE_ACCOUNT,
                "namespace": IRIS_HUB_NAMESPACE,
            },
            opts=child_opts(depends_on=ns_deps or None),
        )

        vault_auth_manifest = build_iris_hub_vault_auth_manifest()
        self.vault_auth = k8s.apiextensions.CustomResource(
            "iris-hub-vault-auth",
            api_version=vault_auth_manifest["apiVersion"],
            kind=vault_auth_manifest["kind"],
            metadata=vault_auth_manifest["metadata"],
            spec=vault_auth_manifest["spec"],
            opts=child_opts(depends_on=[*vso_deps, self.service_account]),
        )

        self.vault_static_secrets: dict[str, k8s.apiextensions.CustomResource] = {}
        for secret_spec in IRIS_HUB_STATIC_SECRETS:
            secret_manifest = build_iris_hub_vault_static_secret_manifest(secret_spec)
            self.vault_static_secrets[secret_spec.name] = k8s.apiextensions.CustomResource(
                f"vss-{secret_spec.name}",
                api_version=secret_manifest["apiVersion"],
                kind=secret_manifest["kind"],
                metadata=secret_manifest["metadata"],
                spec=secret_manifest["spec"],
                opts=child_opts(depends_on=[self.vault_auth]),
            )

        pvc_manifest = build_iris_hub_state_pvc_manifest(
            storage_size=args.storage_size,
            storage_class_name=args.storage_class_name,
        )
        self.state_pvc = k8s.core.v1.PersistentVolumeClaim(
            "iris-hub-state-pvc",
            metadata=pvc_manifest["metadata"],
            spec=pvc_manifest["spec"],
            opts=child_opts(
                depends_on=ns_deps or None,
                protect=True,
                ignore_changes=[
                    "metadata.annotations",
                    "metadata.finalizers",
                    "spec.volumeMode",
                    "spec.volumeName",
                ],
            ),
        )

        config_json = serialize_iris_hub_config(args.config_path)
        configmap_manifest = build_iris_hub_configmap_manifest(config_json)
        # Live hub rollouts own cm/iris-hub-config's config.json (see docs/ops/coreweave-operations.md),
        # matching spoke rollouts; Pulumi seeds the bootstrap ConfigMap without overwriting live updates.
        self.configmap = k8s.core.v1.ConfigMap(
            "iris-hub-config",
            metadata=configmap_manifest["metadata"],
            data=configmap_manifest["data"],
            opts=child_opts(
                depends_on=ns_deps or None,
                ignore_changes=["data"],
            ),
        )

        middleware_manifest = build_iris_hub_cloudflare_middleware_manifest()
        self.cloudflare_middleware = k8s.apiextensions.CustomResource(
            "iris-hub-cloudflare-middleware",
            api_version=middleware_manifest["apiVersion"],
            kind=middleware_manifest["kind"],
            metadata=middleware_manifest["metadata"],
            spec=middleware_manifest["spec"],
            opts=child_opts(depends_on=ns_deps or None),
        )

        deploy_deps: list[pulumi.Resource] = [
            self.service_account,
            self.configmap,
            *self.vault_static_secrets.values(),
        ]
        if args.nodepool_dependency is not None:
            deploy_deps.append(args.nodepool_dependency)

        deploy_manifest = build_iris_hub_deployment_manifest(
            image=args.image,
            checkpoint_interval=args.checkpoint_interval,
        )
        # Hub rollouts advance the container image and set kubectl.kubernetes.io/restartedAt;
        # ignore both so Pulumi does not downgrade the live controller or strip rollout annotations.
        self.deployment = k8s.apps.v1.Deployment(
            "iris-hub-controller",
            metadata=deploy_manifest["metadata"],
            spec=deploy_manifest["spec"],
            opts=child_opts(
                depends_on=deploy_deps,
                ignore_changes=[
                    "spec.template.spec.containers[0].image",
                    "spec.template.metadata.annotations",
                ],
            ),
        )

        service_manifest = build_iris_hub_service_manifest()
        self.service = k8s.core.v1.Service(
            "iris-hub-service",
            metadata=service_manifest["metadata"],
            spec=service_manifest["spec"],
            opts=child_opts(
                depends_on=ns_deps or None,
                ignore_changes=[
                    "spec.clusterIP",
                    "spec.clusterIPs",
                    "spec.internalTrafficPolicy",
                    "spec.ipFamilies",
                    "spec.ipFamilyPolicy",
                    "spec.sessionAffinity",
                ],
            ),
        )

        ingress_manifest = build_iris_hub_ingress_manifest(
            host=args.public_host,
            ingress_class=args.ingress_class,
            cluster_issuer=args.cluster_issuer,
        )
        self.ingress = k8s.networking.v1.Ingress(
            "iris-hub-ingress",
            metadata=ingress_manifest["metadata"],
            spec=ingress_manifest["spec"],
            opts=child_opts(depends_on=[self.service, self.cloudflare_middleware]),
        )

        self.register_outputs(
            {
                "serviceName": IRIS_HUB_SERVICE_NAME,
                "publicUrl": f"https://{args.public_host}",
                "image": args.image,
                "statePvcName": IRIS_HUB_STATE_PVC_NAME,
            }
        )
