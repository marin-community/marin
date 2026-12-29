# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One Loom for each owner, in a Kata VM on CoreWeave.

Each owner gets a StatefulSet with one pod and one persistent home volume. The owner signs in to
Claude, Codex, and Antigravity inside the pod, so this stack holds no credentials. The namespace
and its NetworkPolicies belong to `infra/control-plane`.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass

import pulumi
import pulumi_docker_build as docker_build
import pulumi_kubernetes as k8s

NAMESPACE = "loom"
CONTAINER_NAME = "loom"
HOME = "/home/app"
# User and group ID of `app` in the Loom image.
APP_ID = 1000
# Loom trusts loopback callers as the machine owner, so it must listen on loopback only.
LISTEN_ADDRESS = "127.0.0.1:7878"
SOURCE_REPOSITORY = "https://github.com/marin-community/loom"
IMAGE_REPOSITORY = "ghcr.io/marin-community/loom"
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")

# The Loom image installs pinned versions of Claude and Codex at boot and leaves other runtimes to
# this hook. The Antigravity installer offers only the latest version.
INSTALL_ANTIGRAVITY = "command -v agy || curl -fsSL https://antigravity.google/cli/install.sh | bash"


@dataclass(frozen=True)
class LoomConfig:
    kube_context: str
    loom_revision: str
    owners: Mapping[str, str]
    """GitHub login of each owner, keyed by the short name used in Kubernetes object names."""

    def __post_init__(self) -> None:
        if not GIT_COMMIT.fullmatch(self.loom_revision):
            raise ValueError(f"loomRevision must be a full commit SHA, got {self.loom_revision!r}")

    @classmethod
    def from_pulumi(cls) -> "LoomConfig":
        config = pulumi.Config()
        return cls(
            kube_context=config.require("kubeContext"),
            loom_revision=config.require("loomRevision"),
            owners=config.require_object("owners"),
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


def pod_spec(image: pulumi.Input[str], github_login: str, home_claim: pulumi.Input[str]) -> k8s.core.v1.PodSpecArgs:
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
                    k8s.core.v1.EnvVarArgs(name="LOOM_INSTALL_CMD", value=INSTALL_ANTIGRAVITY),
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
            )
        ],
        volumes=[
            k8s.core.v1.VolumeArgs(
                name="home",
                persistent_volume_claim=k8s.core.v1.PersistentVolumeClaimVolumeSourceArgs(claim_name=home_claim),
            )
        ],
    )


def create_loom(owner: str, github_login: str, image: pulumi.Input[str], provider: k8s.Provider) -> None:
    name = f"loom-{owner}"
    labels = {"app": "loom", "marin.oa.dev/loom-owner": owner}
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
                spec=pod_spec(image, github_login, home.metadata.name),
            ),
        ),
        opts=pulumi.ResourceOptions(provider=provider),
    )


def create_infrastructure(config: LoomConfig) -> None:
    provider = k8s.Provider("loom-cw", context=config.kube_context)
    image = build_image(config.loom_revision)
    for owner, github_login in config.owners.items():
        create_loom(owner, github_login, image.ref, provider)
