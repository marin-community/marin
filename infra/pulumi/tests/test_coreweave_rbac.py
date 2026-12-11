# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pulumi
import pulumi_kubernetes as k8s
from iac.config import RbacSpec, load_provisioning
from iac.coreweave.rbac import (
    GRAFANA_OBSERVER_ROLE,
    LOOM_SESSION_ROLE,
    IrisRbac,
    IrisRbacArgs,
    grafana_observer_manifests,
    loom_session_manifests,
)
from iris.cluster.node_agent.kubernetes import CW_EXPORTERS_NAMESPACE
from iris.cluster.platforms.k8s.rbac_manifests import (
    CONTROLLER_ROLE_NAME,
    NODE_AGENT_ROLE_NAME,
    NODE_AGENT_SERVICE_ACCOUNT,
)
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

COREWEAVE_CLUSTERS = ("cw-us-east-02a", "cw-us-east-08a", "cw-rno2a", "cw-us-west-04a")


def test_grafana_observer_can_read_node_inventory_without_mutating_it():
    role, binding = grafana_observer_manifests(("cwtoken-current", "cwtoken-next"))

    assert role["metadata"]["name"] == GRAFANA_OBSERVER_ROLE
    assert role["rules"] == [
        {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "list", "watch"]},
        {
            "apiGroups": ["compute.coreweave.com"],
            "resources": ["nodepools"],
            "verbs": ["get", "list", "watch"],
        },
    ]
    assert binding["roleRef"]["name"] == GRAFANA_OBSERVER_ROLE
    assert [subject["name"] for subject in binding["subjects"]] == ["cwtoken-current", "cwtoken-next"]


def test_loom_session_can_connect_to_namespaced_pods_without_mutating_objects():
    role, binding = loom_session_manifests("iris", ("cwtoken-current", "cwtoken-next"))

    assert role["metadata"] == {
        "name": LOOM_SESSION_ROLE,
        "namespace": "iris",
        "labels": {
            "app.kubernetes.io/name": "marin-loom",
            "app.kubernetes.io/component": "session-connect",
        },
    }
    assert role["rules"] == [
        {
            "apiGroups": [""],
            "resources": ["pods/exec", "pods/portforward"],
            "verbs": ["create"],
        }
    ]
    assert binding["metadata"] == {
        "name": LOOM_SESSION_ROLE,
        "namespace": "iris",
        "labels": {
            "app.kubernetes.io/name": "marin-loom",
            "app.kubernetes.io/component": "session-connect",
        },
    }
    assert binding["roleRef"] == {
        "apiGroup": "rbac.authorization.k8s.io",
        "kind": "Role",
        "name": LOOM_SESSION_ROLE,
    }
    assert [subject["name"] for subject in binding["subjects"]] == ["cwtoken-current", "cwtoken-next"]


def test_loom_session_principals_remain_consistent_across_coreweave_clusters():
    usernames = []
    for cluster in COREWEAVE_CLUSTERS:
        coreweave = load_provisioning(cluster).coreweave
        assert coreweave is not None
        assert coreweave.loom_session_rbac is not None
        usernames.append(coreweave.loom_session_rbac.usernames)

    assert len(set(usernames)) == 1


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        return f"{args.name}-id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return dict(args.args), []


@pulumi.runtime.test
def test_iris_rbac_isolates_node_agent_and_scopes_controller_pod_exec_to_namespace() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)
    k8s_provider = k8s.Provider("k8s-test", kubeconfig="", context="test")
    rbac = IrisRbac("iris-rbac", IrisRbacArgs(namespace="iris", spec=RbacSpec()), k8s_provider=k8s_provider)

    def _assert_boundaries(_ids: list[str]) -> None:
        by_type_and_key: dict[tuple[str, str | None, str], dict[str, Any]] = {}
        for resource in mocks.resources:
            metadata = resource.inputs.get("metadata") or {}
            if metadata.get("name"):
                kind = resource.typ.rsplit(":", 1)[-1]
                by_type_and_key[(kind, metadata.get("namespace"), metadata["name"])] = resource.inputs

        # ClusterRole/iris-controller-iris must hold only cluster-scoped resources (no pods/exec).
        ctrl_cr = by_type_and_key[("ClusterRole", None, "iris-controller-iris")]
        ctrl_cr_resources = {r for rule in ctrl_cr["rules"] for r in rule["resources"]}
        assert ctrl_cr_resources == {"nodepools", "nodes", "runtimeclasses", "priorityclasses"}

        # Namespace-scoped Role/iris/iris-controller holds pods/exec, configmaps, Cilium policies, PDBs, workloads.
        ctrl_role = by_type_and_key[("Role", "iris", CONTROLLER_ROLE_NAME)]
        ctrl_role_resources = {r for rule in ctrl_role["rules"] for r in rule["resources"]}
        assert "pods/exec" in ctrl_role_resources
        assert "ciliumnetworkpolicies" in ctrl_role_resources
        assert "secrets" not in ctrl_role_resources

        # Dedicated iris-node-agent SA gets only nodes[get,patch], nodes/metrics[get], and read-only pod list
        # in `iris` and `cw-exporters` (zero pods/exec, zero secrets, zero mutations).
        assert ("ServiceAccount", "iris", NODE_AGENT_SERVICE_ACCOUNT) in by_type_and_key
        agent_cluster_role = by_type_and_key[("ClusterRole", None, "iris-node-agent-iris")]
        assert agent_cluster_role["rules"] == [
            {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "patch"]},
            {"apiGroups": [""], "resources": ["nodes/metrics"], "verbs": ["get"]},
        ]
        agent_cluster_role_binding = by_type_and_key[("ClusterRoleBinding", None, "iris-node-agent-iris")]
        assert agent_cluster_role_binding["subjects"] == [
            {"kind": "ServiceAccount", "name": NODE_AGENT_SERVICE_ACCOUNT, "namespace": "iris"}
        ]
        for ns, role_name in (("iris", NODE_AGENT_ROLE_NAME), (CW_EXPORTERS_NAMESPACE, "iris-node-agent-iris")):
            role = by_type_and_key[("Role", ns, role_name)]
            assert role["rules"] == [{"apiGroups": [""], "resources": ["pods"], "verbs": ["list"]}]
            binding = by_type_and_key[("RoleBinding", ns, role_name)]
            assert binding["subjects"] == [
                {"kind": "ServiceAccount", "name": NODE_AGENT_SERVICE_ACCOUNT, "namespace": "iris"}
            ]

    return pulumi.Output.all(
        rbac.controller_binding.id,
        rbac.node_agent_cluster_role_binding.id,
        rbac.node_agent_role_binding.id,
        rbac.node_agent_exporters_binding.id,
    ).apply(_assert_boundaries)
