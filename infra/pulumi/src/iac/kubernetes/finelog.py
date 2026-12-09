# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A Finelog server built and deployed to Kubernetes.

The component owns the image, Deployment, Service, and optional PersistentVolumeClaim.
Secret values remain outside Pulumi: callers name a pre-existing Kubernetes Secret,
and the Deployment references it through ``envFrom``.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from typing import Any

import pulumi
import pulumi_command as command
import pulumi_docker_build as docker_build
import pulumi_kubernetes as k8s
from finelog.deploy.bootstrap import CACHE_DIR
from finelog.deploy.build import finelog_source_build_args
from finelog.deploy.config import (
    K8S_APP_LABEL,
    K8S_CONTAINER_NAME,
    SOURCE_REVISION_ANNOTATION,
    FinelogConfig,
    K8sCacheStorage,
    auth_policy_json,
    k8s_cache_pvc_name,
    k8s_env_secret_name,
)
from iris.cluster.platforms.k8s.network_manifests import normalize_source
from rigging.provenance import Provenance
from rigging.secrets import SECRETS_DIR

CACHE_MOUNT_PATH = CACHE_DIR
CACHE_VOLUME_NAME = "cache"
EPHEMERAL_STORAGE_RESOURCE = "ephemeral-storage"
FINELOG_USER_ID = 1000
HEALTH_PATH = "/health"
NODE_ARCH = "amd64"
PROBE_FAILURE_THRESHOLD = 3
PROBE_TIMEOUT = 15
REVISION_HISTORY_LIMIT = 10
SECRETS_FILE_MODE = 0o440
SECRETS_MOUNT_PATH = str(SECRETS_DIR)
SECRETS_VOLUME_NAME = "rigging-secrets"
VERIFY_COMMAND = "uv run --frozen --package marin-finelog finelog deploy verify"


@dataclass(frozen=True)
class FinelogServerArgs:
    """Configuration for a Kubernetes Finelog deployment."""

    config: FinelogConfig
    build_context: str
    dockerfile: str
    cargo_profile: str
    cache_image: str
    config_name: str
    env_secret_name: str | None
    source_revision: Provenance
    adopt: bool = False

    def __post_init__(self) -> None:
        if self.config.deployment.k8s is None:
            raise ValueError("FinelogServer requires a Kubernetes deployment config")
        if k8s_env_secret_name(self.config) is not None and not self.env_secret_name:
            raise ValueError("S3 archives and forwarding require env_secret_name")
        if not self.source_revision.tree_hash or not self.source_revision.base_commit:
            raise ValueError("FinelogServer requires a Git source revision")


@dataclass(frozen=True)
class FinelogResourceArgs:
    """Typed inputs for the Kubernetes objects owned by ``FinelogServer``."""

    pvc: k8s.core.v1.PersistentVolumeClaimInitArgs | None
    deployment: k8s.apps.v1.DeploymentInitArgs
    service: k8s.core.v1.ServiceInitArgs
    ingress_middleware: dict[str, Any] | None = None
    ingress: k8s.networking.v1.IngressInitArgs | None = None


def _container_env(config: FinelogConfig) -> list[k8s.core.v1.EnvVarArgs]:
    assert config.deployment.k8s is not None
    ack_durability = (
        "object-store" if config.deployment.k8s.cache_storage is K8sCacheStorage.NODE_LOCAL else "local-disk"
    )
    env = [
        k8s.core.v1.EnvVarArgs(name="FINELOG_ACK_DURABILITY", value=ack_durability),
        k8s.core.v1.EnvVarArgs(name="FINELOG_PORT", value=str(config.port)),
        k8s.core.v1.EnvVarArgs(name="FINELOG_REMOTE_DIR", value=config.remote_log_dir),
    ]
    if config.query_metadata_cache_mb is not None:
        env.append(
            k8s.core.v1.EnvVarArgs(
                name="FINELOG_QUERY_METADATA_CACHE_MB",
                value=str(config.query_metadata_cache_mb),
            )
        )
    if config.query_index_cache_mb is not None:
        env.append(
            k8s.core.v1.EnvVarArgs(
                name="FINELOG_INDEX_CACHE_MB",
                value=str(config.query_index_cache_mb),
            )
        )
    if config.object_cache_gb is not None:
        env.append(
            k8s.core.v1.EnvVarArgs(
                name="FINELOG_OBJECT_CACHE_GB",
                value=str(config.object_cache_gb),
            )
        )
    if config.auth:
        env.append(k8s.core.v1.EnvVarArgs(name="FINELOG_AUTH_POLICY", value=auth_policy_json(config.auth)))
    if config.forwarding:
        env.append(k8s.core.v1.EnvVarArgs(name="FINELOG_FORWARDING", value=config.forwarding.to_env_json()))
    if config.cluster is not None:
        env.append(k8s.core.v1.EnvVarArgs(name="FINELOG_CLUSTER", value=config.cluster))
    return env


def finelog_resource_args(args: FinelogServerArgs, image_ref: pulumi.Input[str]) -> FinelogResourceArgs:
    """Build typed Deployment, Service, and optional PVC inputs for a Finelog server."""
    config = args.config
    assert config.deployment.k8s is not None
    deployment = config.deployment.k8s
    labels = {K8S_APP_LABEL: config.name}
    cache_size = f"{deployment.storage_gb}Gi"
    resource_requests = {"cpu": deployment.cpu_request, "memory": deployment.memory_request}
    resource_limits = {"cpu": deployment.cpu_limit, "memory": deployment.memory_limit}
    if deployment.cache_storage is K8sCacheStorage.NODE_LOCAL:
        resource_requests[EPHEMERAL_STORAGE_RESOURCE] = cache_size
        resource_limits[EPHEMERAL_STORAGE_RESOURCE] = cache_size

    pvc = None
    if deployment.cache_storage is K8sCacheStorage.NODE_LOCAL:
        cache_volume = k8s.core.v1.VolumeArgs(
            name=CACHE_VOLUME_NAME,
            empty_dir=k8s.core.v1.EmptyDirVolumeSourceArgs(size_limit=cache_size),
        )
    else:
        cache_pvc_name = k8s_cache_pvc_name(config)
        cache_volume = k8s.core.v1.VolumeArgs(
            name=CACHE_VOLUME_NAME,
            persistent_volume_claim=k8s.core.v1.PersistentVolumeClaimVolumeSourceArgs(claim_name=cache_pvc_name),
        )
    if deployment.cache_storage is K8sCacheStorage.PERSISTENT_VOLUME:
        cache_pvc_name = k8s_cache_pvc_name(config)
        pvc = k8s.core.v1.PersistentVolumeClaimInitArgs(
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=cache_pvc_name,
                namespace=deployment.namespace,
                labels=labels,
            ),
            spec=k8s.core.v1.PersistentVolumeClaimSpecArgs(
                access_modes=["ReadWriteOnce"],
                storage_class_name=deployment.storage_class,
                resources=k8s.core.v1.VolumeResourceRequirementsArgs(requests={"storage": cache_size}),
            ),
        )
    metadata = k8s.meta.v1.ObjectMetaArgs(
        name=config.name,
        namespace=deployment.namespace,
        labels=labels,
    )
    volume_mounts = [
        k8s.core.v1.VolumeMountArgs(
            name=CACHE_VOLUME_NAME,
            mount_path=CACHE_MOUNT_PATH,
        )
    ]
    volumes = [cache_volume]
    if deployment.secrets_volume_secret_name is not None:
        volumes.append(
            k8s.core.v1.VolumeArgs(
                name=SECRETS_VOLUME_NAME,
                secret=k8s.core.v1.SecretVolumeSourceArgs(
                    secret_name=deployment.secrets_volume_secret_name,
                    default_mode=SECRETS_FILE_MODE,
                ),
            )
        )
        volume_mounts.append(
            k8s.core.v1.VolumeMountArgs(
                name=SECRETS_VOLUME_NAME,
                mount_path=SECRETS_MOUNT_PATH,
                read_only=True,
            )
        )

    health_action = k8s.core.v1.HTTPGetActionArgs(path=HEALTH_PATH, port=config.port)
    container = k8s.core.v1.ContainerArgs(
        name=K8S_CONTAINER_NAME,
        image=image_ref,
        image_pull_policy="IfNotPresent",
        security_context=k8s.core.v1.SecurityContextArgs(capabilities=k8s.core.v1.CapabilitiesArgs(add=["SYS_PTRACE"])),
        ports=[k8s.core.v1.ContainerPortArgs(name="rpc", container_port=config.port, protocol="TCP")],
        env=_container_env(config),
        env_from=(
            [
                k8s.core.v1.EnvFromSourceArgs(
                    secret_ref=k8s.core.v1.SecretEnvSourceArgs(name=args.env_secret_name),
                )
            ]
            if args.env_secret_name
            else None
        ),
        volume_mounts=volume_mounts,
        resources=k8s.core.v1.ResourceRequirementsArgs(
            requests=resource_requests,
            limits=resource_limits,
        ),
        # Opening an existing store on a network-backed PVC can exceed one minute.
        startup_probe=k8s.core.v1.ProbeArgs(
            http_get=health_action,
            period_seconds=10,
            timeout_seconds=PROBE_TIMEOUT,
            failure_threshold=30,
        ),
        liveness_probe=k8s.core.v1.ProbeArgs(
            http_get=health_action,
            initial_delay_seconds=15,
            period_seconds=30,
            timeout_seconds=PROBE_TIMEOUT,
            failure_threshold=PROBE_FAILURE_THRESHOLD,
        ),
        readiness_probe=k8s.core.v1.ProbeArgs(
            http_get=health_action,
            initial_delay_seconds=5,
            period_seconds=10,
            timeout_seconds=PROBE_TIMEOUT,
            failure_threshold=PROBE_FAILURE_THRESHOLD,
        ),
    )
    pod_node_selector = {"kubernetes.io/arch": NODE_ARCH, **dict(deployment.node_selector)}
    tolerations = (
        [
            k8s.core.v1.TolerationArgs(
                key=toleration.key,
                operator=toleration.operator,
                value=toleration.value or None,
                effect=toleration.effect,
            )
            for toleration in deployment.tolerations
        ]
        if deployment.tolerations
        else None
    )
    pod_spec = k8s.core.v1.PodSpecArgs(
        # Native dependencies and rollback images are not uniformly multi-architecture.
        node_selector=pod_node_selector,
        tolerations=tolerations,
        # The image runs as UID/GID 1000; fsGroup makes the mounted cache writable.
        security_context=k8s.core.v1.PodSecurityContextArgs(fs_group=FINELOG_USER_ID),
        priority_class_name=deployment.priority_class_name,
        containers=[container],
        volumes=volumes,
    )

    ingress_middleware: dict[str, Any] | None = None
    ingress: k8s.networking.v1.IngressInitArgs | None = None
    if deployment.ingress is not None:
        ingress_cfg = deployment.ingress
        ingress_annotations: dict[str, str] = {}
        if ingress_cfg.allow_source_ranges:
            middleware_name = f"{config.name}-ipallowlist"
            ingress_middleware = {
                "apiVersion": "traefik.io/v1alpha1",
                "kind": "Middleware",
                "metadata": {
                    "name": middleware_name,
                    "namespace": deployment.namespace,
                    "labels": labels,
                },
                "spec": {
                    "ipAllowList": {
                        "sourceRange": [normalize_source(source) for source in ingress_cfg.allow_source_ranges],
                    }
                },
            }
            ingress_annotations["traefik.ingress.kubernetes.io/router.middlewares"] = (
                f"{deployment.namespace}-{middleware_name}@kubernetescrd"
            )
        if ingress_cfg.cluster_issuer:
            ingress_annotations["cert-manager.io/cluster-issuer"] = ingress_cfg.cluster_issuer
        ingress = k8s.networking.v1.IngressInitArgs(
            metadata=k8s.meta.v1.ObjectMetaArgs(
                name=config.name,
                namespace=deployment.namespace,
                labels=labels,
                annotations=ingress_annotations or None,
            ),
            spec=k8s.networking.v1.IngressSpecArgs(
                ingress_class_name=ingress_cfg.ingress_class,
                rules=[
                    k8s.networking.v1.IngressRuleArgs(
                        host=ingress_cfg.host,
                        http=k8s.networking.v1.HTTPIngressRuleValueArgs(
                            paths=[
                                k8s.networking.v1.HTTPIngressPathArgs(
                                    path="/",
                                    path_type="Prefix",
                                    backend=k8s.networking.v1.IngressBackendArgs(
                                        service=k8s.networking.v1.IngressServiceBackendArgs(
                                            name=config.name,
                                            port=k8s.networking.v1.ServiceBackendPortArgs(number=config.port),
                                        )
                                    ),
                                )
                            ]
                        ),
                    )
                ],
                tls=(
                    [
                        k8s.networking.v1.IngressTLSArgs(
                            hosts=[ingress_cfg.host],
                            secret_name=ingress_cfg.tls_secret,
                        )
                    ]
                    if ingress_cfg.tls_secret
                    else None
                ),
            ),
        )

    return FinelogResourceArgs(
        pvc=pvc,
        deployment=k8s.apps.v1.DeploymentInitArgs(
            metadata=metadata,
            spec=k8s.apps.v1.DeploymentSpecArgs(
                replicas=1,
                revision_history_limit=REVISION_HISTORY_LIMIT,
                # The store permits one writer; rollouts must stop the old pod first.
                strategy=k8s.apps.v1.DeploymentStrategyArgs(type="Recreate"),
                selector=k8s.meta.v1.LabelSelectorArgs(match_labels=labels),
                template=k8s.core.v1.PodTemplateSpecArgs(
                    metadata=k8s.meta.v1.ObjectMetaArgs(
                        labels=labels,
                        annotations={
                            SOURCE_REVISION_ANNOTATION: args.source_revision.tree_hash,
                        },
                    ),
                    spec=pod_spec,
                ),
            ),
        ),
        service=k8s.core.v1.ServiceInitArgs(
            metadata=metadata,
            spec=k8s.core.v1.ServiceSpecArgs(
                type="ClusterIP",
                selector=labels,
                ports=[
                    k8s.core.v1.ServicePortArgs(
                        name="rpc",
                        port=config.port,
                        target_port=config.port,
                        protocol="TCP",
                    )
                ],
            ),
        ),
        ingress_middleware=ingress_middleware,
        ingress=ingress,
    )


class FinelogServer(pulumi.ComponentResource):
    """Build and run a single-writer Finelog server on Kubernetes."""

    image_ref: pulumi.Output[str]
    namespace: pulumi.Output[str]
    service_name: pulumi.Output[str]

    def __init__(
        self,
        name: str,
        args: FinelogServerArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:kubernetes:FinelogServer", name, None, opts)
        config = args.config
        assert config.deployment.k8s is not None
        namespace = config.deployment.k8s.namespace

        image = docker_build.Image(
            "image",
            context=docker_build.BuildContextArgs(location=args.build_context),
            dockerfile=docker_build.DockerfileArgs(location=f"{args.build_context}/{args.dockerfile}"),
            build_args={
                "CARGO_PROFILE": args.cargo_profile,
                **finelog_source_build_args(args.source_revision),
            },
            cache_from=[
                docker_build.CacheFromArgs(
                    registry=docker_build.CacheFromRegistryArgs(ref=args.cache_image),
                )
            ],
            cache_to=[
                docker_build.CacheToArgs(
                    registry=docker_build.CacheToRegistryArgs(
                        ref=args.cache_image,
                        mode=docker_build.CacheMode.MAX,
                        compression=docker_build.CompressionType.ZSTD,
                        compression_level=3,
                        oci_media_types=True,
                        image_manifest=True,
                    )
                )
            ],
            platforms=[docker_build.Platform.LINUX_AMD64],
            # Resolve base image tags against the registry so a workstation's stale local
            # base image cannot carry an outdated trust store into the release.
            pull=True,
            tags=[config.image],
            push=True,
            build_on_preview=False,
            opts=pulumi.ResourceOptions(parent=self),
        )
        resources = finelog_resource_args(args, image.ref)
        command_dir = os.path.relpath(args.build_context, Path.cwd())

        def child_options(
            import_id: str,
            *,
            depends_on: list[pulumi.Resource] | None = None,
            ignore_changes: list[str] | None = None,
            protect: bool = False,
        ) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
                ignore_changes=ignore_changes,
                import_=import_id if args.adopt else None,
                protect=protect,
            )

        dependencies: list[pulumi.Resource] = []
        if resources.pvc is not None:
            pvc = k8s.core.v1.PersistentVolumeClaim(
                "pvc",
                args=resources.pvc,
                opts=child_options(f"{namespace}/{k8s_cache_pvc_name(config)}", protect=True),
            )
            dependencies.append(pvc)
        deployment = k8s.apps.v1.Deployment(
            "deployment",
            args=resources.deployment,
            opts=child_options(f"{namespace}/{config.name}", depends_on=dependencies),
        )
        command.local.Command(
            "verify",
            create=f"{VERIFY_COMMAND} {quote(args.config_name)}",
            dir=command_dir,
            triggers=[image.ref, args.source_revision.tree_hash],
            opts=pulumi.ResourceOptions(parent=self, depends_on=[deployment]),
        )
        service = k8s.core.v1.Service(
            "service",
            args=resources.service,
            opts=child_options(
                f"{namespace}/{config.name}",
                depends_on=[deployment],
                # Kubernetes assigns these immutable fields when the Service is
                # created. Preserve them when adopting an existing Service.
                ignore_changes=["spec.clusterIP", "spec.clusterIPs"],
            ),
        )
        ingress_deps: list[pulumi.Resource] = [service]
        if resources.ingress_middleware is not None:
            mw = resources.ingress_middleware
            middleware = k8s.apiextensions.CustomResource(
                "ingress-ipallowlist",
                api_version=mw["apiVersion"],
                kind=mw["kind"],
                metadata=mw["metadata"],
                spec=mw["spec"],
                opts=child_options(f"{namespace}/{mw['metadata']['name']}", depends_on=[service]),
            )
            ingress_deps.append(middleware)
        if resources.ingress is not None:
            k8s.networking.v1.Ingress(
                "ingress",
                args=resources.ingress,
                opts=child_options(f"{namespace}/{config.name}", depends_on=ingress_deps),
            )

        self.image_ref = image.ref
        self.namespace = pulumi.Output.from_input(namespace)
        self.service_name = pulumi.Output.from_input(config.name)
        self.register_outputs(
            {
                "image_ref": self.image_ref,
                "namespace": self.namespace,
                "service_name": self.service_name,
            }
        )
