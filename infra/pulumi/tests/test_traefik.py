# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for CoreWeave Traefik federation allowlist provisioning."""

from typing import Any

import pulumi
import pulumi_kubernetes as k8s
import pytest
from iac.config import load_provisioning
from iac.coreweave.traefik import TraefikAddon, TraefikAddonArgs
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

REMOTE_SPOKE_ALLOWLIST = ["192.112.160.0/20", "166.19.0.0/16"]
HUB_COLOCATED_ALLOWLIST = ["192.112.160.0/20", "166.19.0.0/16", "10.0.0.0/8"]

EXPECTED_CLUSTER_ALLOWLISTS = {
    "cw-us-west-04a": REMOTE_SPOKE_ALLOWLIST,
    "cw-rno2a": REMOTE_SPOKE_ALLOWLIST,
    "cw-us-east-08a": REMOTE_SPOKE_ALLOWLIST,
    "cw-us-east-02a": HUB_COLOCATED_ALLOWLIST,
}


class _RecordingKubernetes(Mocks):
    def __init__(self) -> None:
        self.resources: dict[str, dict[str, Any]] = {}

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources[args.name] = dict(args.inputs)
        return f"{args.name}_id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


@pytest.mark.parametrize("cluster", sorted(EXPECTED_CLUSTER_ALLOWLISTS))
@pulumi.runtime.test
def test_traefik_addon_renders_live_federation_allowlist_per_cluster(cluster: str) -> pulumi.Output[None]:
    mocks = _RecordingKubernetes()
    pulumi.runtime.set_mocks(mocks, project="marin-iac", stack="test", preview=False)
    provisioning = load_provisioning(cluster).coreweave
    assert provisioning is not None

    registered: list[pulumi.Resource] = []
    custom_resource = k8s.apiextensions.CustomResource

    def record_resource(*args: Any, **kwargs: Any) -> k8s.apiextensions.CustomResource:
        resource = custom_resource(*args, **kwargs)
        registered.append(resource)
        return resource

    k8s.apiextensions.CustomResource = record_resource  # type: ignore[misc]
    try:
        TraefikAddon(
            "traefik",
            TraefikAddonArgs(
                cluster=cluster,
                namespace="iris",
                service_name="iris-controller-svc",
                port=10000,
                spec=provisioning.ingress,
            ),
            k8s_provider=k8s.Provider("k8s", kubeconfig=""),
        )
    finally:
        k8s.apiextensions.CustomResource = custom_resource  # type: ignore[misc]

    def _check(_: Any) -> None:
        middleware = mocks.resources["federation-ipallowlist"]
        assert middleware["spec"]["ipAllowList"]["sourceRange"] == EXPECTED_CLUSTER_ALLOWLISTS[cluster]

    return pulumi.Output.all(*(resource.urn for resource in registered)).apply(_check)
