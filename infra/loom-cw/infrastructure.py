# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One Loom for each owner, in a Kata VM on CoreWeave.

Each owner gets a StatefulSet with one pod, one persistent home volume, and one web address behind
Cloudflare Access. The owner signs in to Claude, Codex, and Antigravity inside the pod, so this
stack holds no credentials. The namespace and its NetworkPolicies belong to `infra/control-plane`.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

import pulumi
import pulumi_cloudflare as cloudflare
import pulumi_docker_build as docker_build
import pulumi_kubernetes as k8s
from access_proxy import PROXY_PORT, envoy_config  # pyrefly: ignore[missing-import]

NAMESPACE = "loom"
CONTAINER_NAME = "loom"
HOME = "/home/app"
# User and group ID of `app` in the Loom image.
APP_ID = 1000
# Loom trusts loopback callers as the machine owner, so it must listen on loopback only.
LOOM_PORT = 7878
LISTEN_ADDRESS = f"127.0.0.1:{LOOM_PORT}"
PROXY_IMAGE = (
    "envoyproxy/envoy:distroless-v1.40.2@sha256:09ca6f2140a61ad8df11779a4a30d52b48433d444466328494f9188c9c35eded"
)
# User and group ID of `envoy` in the proxy image.
PROXY_ID = 101
SOURCE_REPOSITORY = "https://github.com/marin-community/loom"
IMAGE_REPOSITORY = "ghcr.io/marin-community/loom"
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")

# The Loom image installs pinned versions of Claude and Codex at boot and leaves other tools to this
# hook. The Antigravity installer offers only the latest version. The Iris CLI gets its sign-in from
# cloudflared.
INSTALL_TOOLS = """\
command -v agy || curl -fsSL https://antigravity.google/cli/install.sh | bash
version=2026.12.2
checksum=758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2
target=$HOME/.local/bin/cloudflared
if ! echo "$checksum  $target" | sha256sum --check --status 2>/dev/null; then
  curl -fsSL -o "$target.new" \\
    "https://github.com/cloudflare/cloudflared/releases/download/$version/cloudflared-linux-amd64" &&
    echo "$checksum  $target.new" | sha256sum --check --status &&
    chmod +x "$target.new" &&
    mv "$target.new" "$target"
fi
"""


@dataclass(frozen=True)
class Owner:
    github_login: str
    email: pulumi.Input[str]
    """Address that Cloudflare Access admits to this owner's Loom."""


@dataclass(frozen=True)
class LoomConfig:
    kube_context: str
    loom_revision: str
    cloudflare_account_id: str
    cloudflare_zone_id: str
    traefik_target: str
    owners: Mapping[str, Owner]
    """Keyed by the short name used in Kubernetes object names and web addresses."""

    def __post_init__(self) -> None:
        if not GIT_COMMIT.fullmatch(self.loom_revision):
            raise ValueError(f"loomRevision must be a full commit SHA, got {self.loom_revision!r}")

    @classmethod
    def from_pulumi(cls) -> "LoomConfig":
        config = pulumi.Config()
        return cls(
            kube_context=config.require("kubeContext"),
            loom_revision=config.require("loomRevision"),
            cloudflare_account_id=config.require("cloudflareAccountId"),
            cloudflare_zone_id=config.require("cloudflareZoneId"),
            traefik_target=config.require("traefikTarget"),
            owners={
                name: Owner(github_login=login, email=config.require_secret(f"email-{name}"))
                for name, login in config.require_object("owners").items()
            },
        )


def build_image(revision: str) -> docker_build.Image:
    return docker_build.Image(
        "loom-image",
        context=docker_build.BuildContextArgs(location=f"{SOURCE_REPOSITORY}.git#{revision}"),
        build_args={"CARGO_PROFILE": "release", "LOOM_BUILD_REVISION": revision},
        labels={"org.opencontainers.image.source": SOURCE_REPOSITORY},
        platforms=[docker_build.Platform.LINUX_AMD64],
        tags=[f"{IMAGE_REPOSITORY}:{revision}"],
        build_on_preview=False,
        push=True,
    )


def proxy_container(access_audience: pulumi.Input[str]) -> k8s.core.v1.ContainerArgs:
    config = pulumi.Output.from_input(access_audience).apply(
        lambda audience: json.dumps(envoy_config(audience, LOOM_PORT), sort_keys=True)
    )
    return k8s.core.v1.ContainerArgs(
        name="access-proxy",
        image=PROXY_IMAGE,
        args=["--config-yaml", config],
        ports=[k8s.core.v1.ContainerPortArgs(name="http", container_port=PROXY_PORT)],
        security_context=k8s.core.v1.SecurityContextArgs(
            run_as_user=PROXY_ID,
            run_as_group=PROXY_ID,
            allow_privilege_escalation=False,
            capabilities=k8s.core.v1.CapabilitiesArgs(drop=["ALL"]),
        ),
        readiness_probe=k8s.core.v1.ProbeArgs(tcp_socket=k8s.core.v1.TCPSocketActionArgs(port="http")),
        resources=k8s.core.v1.ResourceRequirementsArgs(
            requests={"cpu": "100m", "memory": "128Mi"},
            limits={"cpu": "1", "memory": "512Mi"},
        ),
    )


def pod_spec(
    image: pulumi.Input[str],
    github_login: str,
    home_claim: pulumi.Input[str],
    access_audience: pulumi.Input[str],
) -> k8s.core.v1.PodSpecArgs:
    return k8s.core.v1.PodSpecArgs(
        runtime_class_name="cw-kata-qemu",
        # An interactive Iris job cannot evict Loom at the same priority.
        priority_class_name="iris-interactive",
        # Keeps Loom off GPU nodes. The control-plane nodes are tainted.
        node_selector={"node.coreweave.cloud/class": "cpu"},
        automount_service_account_token=False,
        enable_service_links=False,
        security_context=k8s.core.v1.PodSecurityContextArgs(
            run_as_non_root=True,
            run_as_user=APP_ID,
            run_as_group=APP_ID,
            fs_group=APP_ID,
            # The default gives the group access to every file at each start, which includes logins and SSH keys.
            fs_group_change_policy="OnRootMismatch",
        ),
        containers=[
            k8s.core.v1.ContainerArgs(
                name=CONTAINER_NAME,
                image=image,
                args=["loom", "server", "run", "--addr", LISTEN_ADDRESS],
                env=[
                    k8s.core.v1.EnvVarArgs(name="LOOM_OWNER_GITHUB", value=github_login),
                    k8s.core.v1.EnvVarArgs(name="LOOM_RUNNER", value="local"),
                    k8s.core.v1.EnvVarArgs(name="LOOM_INSTALL_CMD", value=INSTALL_TOOLS),
                ],
                security_context=k8s.core.v1.SecurityContextArgs(
                    allow_privilege_escalation=False,
                    capabilities=k8s.core.v1.CapabilitiesArgs(drop=["ALL"]),
                ),
                # An httpGet probe cannot connect to loopback inside the VM.
                readiness_probe=k8s.core.v1.ProbeArgs(
                    exec_=k8s.core.v1.ExecActionArgs(
                        command=["curl", "-fsS", "-o", "/dev/null", f"http://{LISTEN_ADDRESS}/api/ready"]
                    ),
                    period_seconds=10,
                    timeout_seconds=5,
                ),
                resources=k8s.core.v1.ResourceRequirementsArgs(
                    requests={"cpu": "1", "memory": "4Gi"},
                    limits={"cpu": "4", "memory": "16Gi"},
                ),
                volume_mounts=[k8s.core.v1.VolumeMountArgs(name="home", mount_path=HOME)],
            ),
            proxy_container(access_audience),
        ],
        volumes=[
            k8s.core.v1.VolumeArgs(
                name="home",
                persistent_volume_claim=k8s.core.v1.PersistentVolumeClaimVolumeSourceArgs(claim_name=home_claim),
            )
        ],
    )


def create_web_address(
    name: str, hostname: str, email: pulumi.Input[str], config: LoomConfig
) -> cloudflare.ZeroTrustAccessApplication:
    """Create the DNS record and the Access application that admits only `email`."""
    cloudflare.DnsRecord(
        f"{name}-dns",
        zone_id=config.cloudflare_zone_id,
        name=hostname,
        type="CNAME",
        content=config.traefik_target,
        # Cloudflare requires the automatic TTL on a proxied record.
        ttl=1,
        proxied=True,
    )
    return cloudflare.ZeroTrustAccessApplication(
        f"{name}-access",
        account_id=config.cloudflare_account_id,
        name=f"Loom {name}",
        domain=hostname,
        type="self_hosted",
        session_duration="24h",
        http_only_cookie_attribute=True,
        same_site_cookie_attribute="lax",
        policies=[
            cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                name="Loom owner",
                decision="allow",
                precedence=1,
                includes=[
                    cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(
                        email=cloudflare.ZeroTrustAccessApplicationPolicyIncludeEmailArgs(email=email)
                    )
                ],
            )
        ],
    )


def create_ingress(name: str, hostname: str, labels: Mapping[str, str], provider: k8s.Provider) -> None:
    opts = pulumi.ResourceOptions(provider=provider)
    metadata = k8s.meta.v1.ObjectMetaArgs(name=name, namespace=NAMESPACE, labels=labels)
    k8s.core.v1.Service(
        name,
        metadata=metadata,
        spec=k8s.core.v1.ServiceSpecArgs(
            selector=labels,
            ports=[k8s.core.v1.ServicePortArgs(name="http", port=PROXY_PORT, target_port="http")],
        ),
        opts=opts,
    )
    backend = k8s.networking.v1.IngressBackendArgs(
        service=k8s.networking.v1.IngressServiceBackendArgs(
            name=name, port=k8s.networking.v1.ServiceBackendPortArgs(name="http")
        )
    )
    k8s.networking.v1.Ingress(
        name,
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=name,
            namespace=NAMESPACE,
            labels=labels,
            annotations={"cert-manager.io/cluster-issuer": "letsencrypt-dns01-prod"},
        ),
        spec=k8s.networking.v1.IngressSpecArgs(
            ingress_class_name="traefik",
            tls=[k8s.networking.v1.IngressTLSArgs(hosts=[hostname], secret_name=f"{name}-tls")],
            rules=[
                k8s.networking.v1.IngressRuleArgs(
                    host=hostname,
                    http=k8s.networking.v1.HTTPIngressRuleValueArgs(
                        paths=[k8s.networking.v1.HTTPIngressPathArgs(path="/", path_type="Prefix", backend=backend)]
                    ),
                )
            ],
        ),
        opts=opts,
    )


def create_loom(
    owner_name: str, owner: Owner, image: pulumi.Input[str], config: LoomConfig, provider: k8s.Provider
) -> None:
    name = f"loom-{owner_name}"
    hostname = f"{name}.oa.dev"
    labels = {"app": "loom", "marin.oa.dev/loom-owner": owner_name}
    access = create_web_address(name, hostname, owner.email, config)
    create_ingress(name, hostname, labels, provider)
    home = k8s.core.v1.PersistentVolumeClaim(
        f"{name}-home",
        metadata=k8s.meta.v1.ObjectMetaArgs(name=f"{name}-home", namespace=NAMESPACE, labels=labels),
        spec=k8s.core.v1.PersistentVolumeClaimSpecArgs(
            access_modes=["ReadWriteOnce"],
            storage_class_name="shared-vast",
            resources=k8s.core.v1.VolumeResourceRequirementsArgs(requests={"storage": "100Gi"}),
        ),
        # The volume holds the owner's logins, sessions, and unpushed work.
        opts=pulumi.ResourceOptions(provider=provider, protect=True),
    )
    k8s.apps.v1.StatefulSet(
        name,
        metadata=k8s.meta.v1.ObjectMetaArgs(name=name, namespace=NAMESPACE, labels=labels),
        spec=k8s.apps.v1.StatefulSetSpecArgs(
            service_name=name,
            replicas=1,
            selector=k8s.meta.v1.LabelSelectorArgs(match_labels=labels),
            template=k8s.core.v1.PodTemplateSpecArgs(
                metadata=k8s.meta.v1.ObjectMetaArgs(labels=labels),
                spec=pod_spec(image, owner.github_login, home.metadata.name, access.aud),
            ),
        ),
        opts=pulumi.ResourceOptions(provider=provider),
    )


def create_infrastructure(config: LoomConfig) -> None:
    provider = k8s.Provider("loom-cw", context=config.kube_context)
    image = build_image(config.loom_revision)
    for owner_name, owner in config.owners.items():
        create_loom(owner_name, owner, image.ref, config, provider)
