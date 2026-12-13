# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""IrisRbac — the Namespace + controller RBAC ceded from the K8s platform's ensure_rbac().

IaC is the owner of these resources now. Manifests come from the shared
`iris.cluster.platforms.k8s.rbac_manifests` builders, so IaC and any imperative caller
(e.g. the GPU gang smoke harness) render identically.
"""

from dataclasses import dataclass

import pulumi
import pulumi_kubernetes as k8s
from iris.cluster.node_agent.kubernetes import CW_EXPORTERS_NAMESPACE
from iris.cluster.platforms.k8s.rbac_manifests import (
    NODE_AGENT_ROLE_NAME,
    NODE_AGENT_SERVICE_ACCOUNT,
    cluster_role_binding_manifest,
    cluster_role_manifest,
    cluster_role_name,
    controller_role_binding_manifest,
    controller_role_manifest,
    namespace_manifest,
    node_agent_cluster_role_manifest,
    node_agent_exporters_role_manifest,
    node_agent_qualified_role_name,
    node_agent_role_manifest,
    role_binding_manifest,
    service_account_manifest,
    task_secret_binding_manifest,
    task_secret_role_manifest,
)

from iac.config import RbacSpec
from iac.imports import NO_IMPORTS, ImportRegistrar

GRAFANA_OBSERVER_ROLE = "marin-grafana-node-reader"
LOOM_SESSION_ROLE = "marin-loom-session-connect"


def _managed_auth_user_subjects(usernames: tuple[str, ...]) -> list[dict[str, str]]:
    return [
        {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "User",
            "name": username,
        }
        for username in usernames
    ]


@dataclass(frozen=True)
class IrisRbacArgs:
    namespace: str  # from kubernetes_provider.namespace
    spec: RbacSpec


class IrisRbac(pulumi.ComponentResource):
    """Namespace, iris-controller ServiceAccount, and namespace-qualified ClusterRole +
    ClusterRoleBinding (`iris-controller-<namespace>`, to allow multiple Iris instances on
    one CKS cluster)."""

    def __init__(
        self,
        name: str,
        args: IrisRbacArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        imports: ImportRegistrar = NO_IMPORTS,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:coreweave:IrisRbac", name, None, opts)
        role_name = cluster_role_name(args.namespace)

        def child_opts(depends_on: list | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
            )

        namespace_resource = namespace_manifest(args.namespace)
        namespace = k8s.core.v1.Namespace(
            "namespace",
            metadata=namespace_resource["metadata"],
            spec=namespace_resource["spec"],
            opts=child_opts(),
        )
        imports.register(namespace, parent=self, provider_id=args.namespace)
        # Exposed so other addons that create objects in this namespace (e.g. TraefikAddon's
        # federation Middleware/Ingress) can depend_on it — Pulumi has no ordering guarantee
        # between sibling ComponentResources otherwise, and a fresh cluster has no namespace yet.
        self.namespace = namespace
        sa_manifest = service_account_manifest(args.namespace, args.spec.service_account)
        service_account = k8s.core.v1.ServiceAccount(
            "service-account",
            metadata=sa_manifest["metadata"],
            opts=child_opts(depends_on=[namespace]),
        )
        imports.register(
            service_account,
            parent=self,
            provider_id=f"{args.namespace}/{args.spec.service_account}",
        )
        role_manifest = cluster_role_manifest(role_name)
        cluster_role = k8s.rbac.v1.ClusterRole(
            "cluster-role",
            metadata=role_manifest["metadata"],
            rules=role_manifest["rules"],
            opts=child_opts(),
        )
        imports.register(cluster_role, parent=self, provider_id=role_name)
        binding_manifest = cluster_role_binding_manifest(role_name, args.namespace, args.spec.service_account)
        cluster_role_binding = k8s.rbac.v1.ClusterRoleBinding(
            "cluster-role-binding",
            metadata=binding_manifest["metadata"],
            role_ref=binding_manifest["roleRef"],
            subjects=binding_manifest["subjects"],
            opts=child_opts(depends_on=[cluster_role, service_account]),
        )
        imports.register(cluster_role_binding, parent=self, provider_id=role_name)
        secret_role = task_secret_role_manifest(args.namespace)
        task_secret_role = k8s.rbac.v1.Role(
            "task-secret-role",
            metadata=secret_role["metadata"],
            rules=secret_role["rules"],
            opts=child_opts(depends_on=[namespace]),
        )
        imports.register(
            task_secret_role, parent=self, provider_id=f"{args.namespace}/{secret_role['metadata']['name']}"
        )
        secret_binding = task_secret_binding_manifest(args.namespace, args.spec.service_account)
        task_secret_binding = k8s.rbac.v1.RoleBinding(
            "task-secret-binding",
            metadata=secret_binding["metadata"],
            role_ref=secret_binding["roleRef"],
            subjects=secret_binding["subjects"],
            opts=child_opts(depends_on=[task_secret_role, service_account]),
        )
        imports.register(
            task_secret_binding, parent=self, provider_id=f"{args.namespace}/{secret_binding['metadata']['name']}"
        )

        # Namespace-scoped controller Role/RoleBinding (pods, pods/exec, configmaps,
        # CiliumNetworkPolicies, PDBs, Kueue workloads) so the controller cannot exec
        # into or mutate pods outside its own Iris namespace.
        controller_role_doc = controller_role_manifest(args.namespace)
        controller_role = k8s.rbac.v1.Role(
            "controller-role",
            metadata=controller_role_doc["metadata"],
            rules=controller_role_doc["rules"],
            opts=child_opts(depends_on=[namespace]),
        )
        imports.register(
            controller_role, parent=self, provider_id=f"{args.namespace}/{controller_role_doc['metadata']['name']}"
        )
        controller_binding_doc = controller_role_binding_manifest(args.namespace, args.spec.service_account)
        controller_binding = k8s.rbac.v1.RoleBinding(
            "controller-role-binding",
            metadata=controller_binding_doc["metadata"],
            role_ref=controller_binding_doc["roleRef"],
            subjects=controller_binding_doc["subjects"],
            opts=child_opts(depends_on=[controller_role, service_account]),
        )
        self.controller_binding = controller_binding
        imports.register(
            controller_binding, parent=self, provider_id=f"{args.namespace}/{controller_binding_doc['metadata']['name']}"
        )

        # Dedicated least-privilege ServiceAccount and RBAC for the per-node
        # iris-node-agent DaemonSet so GPU worker nodes never hold iris-controller's
        # K8s RBAC or OpenBao iris-spoke-* identity.
        agent_sa_doc = service_account_manifest(args.namespace, NODE_AGENT_SERVICE_ACCOUNT)
        node_agent_sa = k8s.core.v1.ServiceAccount(
            "node-agent-service-account",
            metadata=agent_sa_doc["metadata"],
            opts=child_opts(depends_on=[namespace]),
        )
        imports.register(
            node_agent_sa,
            parent=self,
            provider_id=f"{args.namespace}/{NODE_AGENT_SERVICE_ACCOUNT}",
        )
        agent_cluster_role_name = node_agent_qualified_role_name(args.namespace)
        agent_cluster_role_doc = node_agent_cluster_role_manifest(agent_cluster_role_name)
        node_agent_cluster_role = k8s.rbac.v1.ClusterRole(
            "node-agent-cluster-role",
            metadata=agent_cluster_role_doc["metadata"],
            rules=agent_cluster_role_doc["rules"],
            opts=child_opts(),
        )
        imports.register(node_agent_cluster_role, parent=self, provider_id=agent_cluster_role_name)
        agent_cluster_role_binding_doc = cluster_role_binding_manifest(
            agent_cluster_role_name, args.namespace, NODE_AGENT_SERVICE_ACCOUNT
        )
        node_agent_cluster_role_binding = k8s.rbac.v1.ClusterRoleBinding(
            "node-agent-cluster-role-binding",
            metadata=agent_cluster_role_binding_doc["metadata"],
            role_ref=agent_cluster_role_binding_doc["roleRef"],
            subjects=agent_cluster_role_binding_doc["subjects"],
            opts=child_opts(depends_on=[node_agent_cluster_role, node_agent_sa]),
        )
        self.node_agent_cluster_role_binding = node_agent_cluster_role_binding
        imports.register(node_agent_cluster_role_binding, parent=self, provider_id=agent_cluster_role_name)

        agent_role_doc = node_agent_role_manifest(args.namespace)
        node_agent_role = k8s.rbac.v1.Role(
            "node-agent-role",
            metadata=agent_role_doc["metadata"],
            rules=agent_role_doc["rules"],
            opts=child_opts(depends_on=[namespace]),
        )
        imports.register(
            node_agent_role, parent=self, provider_id=f"{args.namespace}/{agent_role_doc['metadata']['name']}"
        )
        agent_role_binding_doc = role_binding_manifest(NODE_AGENT_ROLE_NAME, args.namespace, NODE_AGENT_SERVICE_ACCOUNT)
        node_agent_role_binding = k8s.rbac.v1.RoleBinding(
            "node-agent-role-binding",
            metadata=agent_role_binding_doc["metadata"],
            role_ref=agent_role_binding_doc["roleRef"],
            subjects=agent_role_binding_doc["subjects"],
            opts=child_opts(depends_on=[node_agent_role, node_agent_sa]),
        )
        self.node_agent_role_binding = node_agent_role_binding
        imports.register(
            node_agent_role_binding,
            parent=self,
            provider_id=f"{args.namespace}/{agent_role_binding_doc['metadata']['name']}",
        )

        exporters_role_doc = node_agent_exporters_role_manifest(
            args.namespace, exporters_namespace=CW_EXPORTERS_NAMESPACE
        )
        node_agent_exporters_role = k8s.rbac.v1.Role(
            "node-agent-exporters-role",
            metadata=exporters_role_doc["metadata"],
            rules=exporters_role_doc["rules"],
            opts=child_opts(),
        )
        imports.register(
            node_agent_exporters_role,
            parent=self,
            provider_id=f"{CW_EXPORTERS_NAMESPACE}/{exporters_role_doc['metadata']['name']}",
        )
        exporters_role_binding_doc = role_binding_manifest(
            agent_cluster_role_name,
            CW_EXPORTERS_NAMESPACE,
            NODE_AGENT_SERVICE_ACCOUNT,
            subject_namespace=args.namespace,
        )
        node_agent_exporters_binding = k8s.rbac.v1.RoleBinding(
            "node-agent-exporters-role-binding",
            metadata=exporters_role_binding_doc["metadata"],
            role_ref=exporters_role_binding_doc["roleRef"],
            subjects=exporters_role_binding_doc["subjects"],
            opts=child_opts(depends_on=[node_agent_exporters_role, node_agent_sa]),
        )
        self.node_agent_exporters_binding = node_agent_exporters_binding
        imports.register(
            node_agent_exporters_binding,
            parent=self,
            provider_id=f"{CW_EXPORTERS_NAMESPACE}/{exporters_role_binding_doc['metadata']['name']}",
        )
        self.register_outputs({})


@dataclass(frozen=True)
class GrafanaObserverRbacArgs:
    usernames: tuple[str, ...]


def grafana_observer_manifests(usernames: tuple[str, ...]) -> tuple[dict, dict]:
    """Return the cluster-inventory read role and its token-specific binding."""
    labels = {
        "app.kubernetes.io/name": "marin-grafana",
        "app.kubernetes.io/component": "k8s-observer",
    }
    role = {
        "metadata": {"name": GRAFANA_OBSERVER_ROLE, "labels": labels},
        "rules": [
            {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "list", "watch"]},
            {
                "apiGroups": ["compute.coreweave.com"],
                "resources": ["nodepools"],
                "verbs": ["get", "list", "watch"],
            },
        ],
    }
    binding = {
        "metadata": {"name": GRAFANA_OBSERVER_ROLE, "labels": labels},
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": GRAFANA_OBSERVER_ROLE,
        },
        "subjects": _managed_auth_user_subjects(usernames),
    }
    return role, binding


class GrafanaObserverRbac(pulumi.ComponentResource):
    """Node and NodePool read access for Grafana's CoreWeave Managed Auth identity."""

    def __init__(
        self,
        name: str,
        args: GrafanaObserverRbacArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        imports: ImportRegistrar = NO_IMPORTS,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:coreweave:GrafanaObserverRbac", name, None, opts)
        role_manifest, binding_manifest = grafana_observer_manifests(args.usernames)

        def child_opts(depends_on: list | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
            )

        cluster_role = k8s.rbac.v1.ClusterRole(
            "cluster-role",
            metadata=role_manifest["metadata"],
            rules=role_manifest["rules"],
            opts=child_opts(),
        )
        imports.register(cluster_role, parent=self, provider_id=GRAFANA_OBSERVER_ROLE)
        cluster_role_binding = k8s.rbac.v1.ClusterRoleBinding(
            "cluster-role-binding",
            metadata=binding_manifest["metadata"],
            role_ref=binding_manifest["roleRef"],
            subjects=binding_manifest["subjects"],
            opts=child_opts(depends_on=[cluster_role]),
        )
        imports.register(cluster_role_binding, parent=self, provider_id=GRAFANA_OBSERVER_ROLE)
        self.register_outputs({})


@dataclass(frozen=True)
class LoomSessionRbacArgs:
    namespace: str
    usernames: tuple[str, ...]
    namespace_dependency: pulumi.Resource


def loom_session_manifests(namespace: str, usernames: tuple[str, ...]) -> tuple[dict, dict]:
    """Return namespaced Pod connect access for Loom's CoreWeave identities."""
    labels = {
        "app.kubernetes.io/name": "marin-loom",
        "app.kubernetes.io/component": "session-connect",
    }
    metadata = {"name": LOOM_SESSION_ROLE, "namespace": namespace, "labels": labels}
    role = {
        "metadata": metadata,
        "rules": [
            {
                "apiGroups": [""],
                "resources": ["pods/exec", "pods/portforward"],
                "verbs": ["create"],
            }
        ],
    }
    binding = {
        "metadata": metadata,
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "Role",
            "name": LOOM_SESSION_ROLE,
        },
        "subjects": _managed_auth_user_subjects(usernames),
    }
    return role, binding


class LoomSessionRbac(pulumi.ComponentResource):
    """Pod exec and port-forward access for Loom in one Iris namespace."""

    def __init__(
        self,
        name: str,
        args: LoomSessionRbacArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:coreweave:LoomSessionRbac", name, None, opts)
        role_manifest, binding_manifest = loom_session_manifests(args.namespace, args.usernames)

        def child_opts(depends_on: list[pulumi.Resource] | None = None) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(parent=self, provider=k8s_provider, depends_on=depends_on)

        role = k8s.rbac.v1.Role(
            "role",
            metadata=role_manifest["metadata"],
            rules=role_manifest["rules"],
            opts=child_opts(depends_on=[args.namespace_dependency]),
        )
        k8s.rbac.v1.RoleBinding(
            "role-binding",
            metadata=binding_manifest["metadata"],
            role_ref=binding_manifest["roleRef"],
            subjects=binding_manifest["subjects"],
            opts=child_opts(depends_on=[role]),
        )
        self.register_outputs({})
