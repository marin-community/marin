# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Define Kubernetes namespace and RBAC manifests for Iris controllers and node agents."""

import copy

CONTROLLER_ROLE_NAME = "iris-controller"
TASK_SECRET_ROLE_NAME = "iris-task-secret-delivery"
NODE_AGENT_SERVICE_ACCOUNT = "iris-node-agent"
NODE_AGENT_ROLE_NAME = "iris-node-agent"

# Cluster-scoped permissions the iris-controller ServiceAccount needs at runtime.
# Namespace-scoped resources live in CONTROLLER_NAMESPACE_ROLE_RULES so a
# compromised controller cannot exec into pods or touch configmaps in other
# namespaces (e.g. openbao, iris-hub, kube-system).
CLUSTER_ROLE_RULES = [
    {
        "apiGroups": ["compute.coreweave.com"],
        "resources": ["nodepools"],
        "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
    },
    {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "list", "watch", "patch"]},
    {"apiGroups": ["node.k8s.io"], "resources": ["runtimeclasses"], "verbs": ["get"]},
    {
        # Iris creates iris-{system,production,interactive,batch,scavenger} PriorityClass objects at
        # startup so pods can be stamped without manual setup.
        "apiGroups": ["scheduling.k8s.io"],
        "resources": ["priorityclasses"],
        "verbs": ["get", "create", "update", "patch", "delete"],
    },
]

# Namespace-scoped permissions the iris-controller ServiceAccount needs in its own
# Iris namespace (`iris` or `iris-ci`).
CONTROLLER_NAMESPACE_ROLE_RULES = [
    {
        "apiGroups": [""],
        "resources": ["pods", "pods/exec", "pods/log"],
        "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
    },
    {
        "apiGroups": [""],
        "resources": ["configmaps"],
        "verbs": ["get", "list", "watch", "create", "update", "patch", "delete"],
    },
    {
        # Per-attempt Cilium egress policies. The controller writes them by
        # server-side apply; Kubernetes deletes each with its owning pod.
        "apiGroups": ["cilium.io"],
        "resources": ["ciliumnetworkpolicies"],
        "verbs": ["create", "patch"],
    },
    {
        "apiGroups": ["policy"],
        "resources": ["poddisruptionbudgets"],
        "verbs": ["get", "list", "create", "update", "patch", "delete"],
    },
    {
        # Kueue gang admission: Iris deletes the per-pod-group Workload to release a
        # torn-down gang's reserved quota (Kueue parks it in WaitingForReplacementPods
        # otherwise).
        "apiGroups": ["kueue.x-k8s.io"],
        "resources": ["workloads"],
        "verbs": ["get", "list", "watch", "delete"],
    },
]

# Minimal cluster-scoped permissions for the per-node iris-node-agent DaemonSet:
# reading its own Node and patching its storage-health annotation, plus reading
# its own kubelet's /metrics/resource endpoint (authorized via nodes/metrics).
NODE_AGENT_CLUSTER_ROLE_RULES = [
    {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "patch"]},
    {"apiGroups": [""], "resources": ["nodes/metrics"], "verbs": ["get"]},
]

# Read-only pod listing used by iris-node-agent to map local kubelet pod stats
# to Iris task/attempt IDs (in the Iris namespace) and discover the local node's
# dcgm-exporter pod IP (in the cluster's exporters namespace).
NODE_AGENT_POD_LIST_RULES = [
    {"apiGroups": [""], "resources": ["pods"], "verbs": ["list"]},
]


def cluster_role_name(namespace: str) -> str:
    """Namespace-qualified ClusterRole/ClusterRoleBinding name.

    Qualified so multiple Iris instances on one CKS cluster don't collide on these
    cluster-scoped resources.
    """
    return f"iris-controller-{namespace}"


def node_agent_qualified_role_name(namespace: str) -> str:
    """Namespace-qualified role name for iris-node-agent outside its own namespace."""
    return f"{NODE_AGENT_ROLE_NAME}-{namespace}"


def namespace_manifest(namespace: str) -> dict:
    """Return the controller's Namespace.

    Declares the default ``kubernetes`` finalizer explicitly: a caller applying this
    under server-side-apply with forced ownership (e.g. Pulumi's ``enable_patch_force``)
    otherwise prunes fields it doesn't declare, silently stripping the finalizer on adopt.
    """
    return {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": namespace},
        "spec": {"finalizers": ["kubernetes"]},
    }


def service_account_manifest(namespace: str, service_account: str) -> dict:
    """Return a ServiceAccount manifest in ``namespace``."""
    return {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": service_account, "namespace": namespace},
    }


def cluster_role_manifest(role_name: str) -> dict:
    """Return the namespace-qualified ClusterRole granting CLUSTER_ROLE_RULES."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRole",
        "metadata": {"name": role_name},
        "rules": copy.deepcopy(CLUSTER_ROLE_RULES),
    }


def cluster_role_binding_manifest(role_name: str, namespace: str, service_account: str) -> dict:
    """Return the ClusterRoleBinding tying ``service_account`` to ``role_name``."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRoleBinding",
        "metadata": {"name": role_name},
        "subjects": [{"kind": "ServiceAccount", "name": service_account, "namespace": namespace}],
        "roleRef": {"kind": "ClusterRole", "name": role_name, "apiGroup": "rbac.authorization.k8s.io"},
    }


def role_binding_manifest(
    role_name: str,
    namespace: str,
    service_account: str,
    *,
    subject_namespace: str | None = None,
) -> dict:
    """Return a RoleBinding in ``namespace`` tying ``service_account`` to ``role_name``."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {"name": role_name, "namespace": namespace},
        "subjects": [
            {
                "kind": "ServiceAccount",
                "name": service_account,
                "namespace": subject_namespace or namespace,
            }
        ],
        "roleRef": {"kind": "Role", "name": role_name, "apiGroup": "rbac.authorization.k8s.io"},
    }


def task_secret_role_manifest(namespace: str) -> dict:
    """Limit submitted credential management to the controller's namespace."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": TASK_SECRET_ROLE_NAME, "namespace": namespace},
        "rules": [{"apiGroups": [""], "resources": ["secrets"], "verbs": ["create", "patch", "delete"]}],
    }


def task_secret_binding_manifest(namespace: str, service_account: str) -> dict:
    return role_binding_manifest(TASK_SECRET_ROLE_NAME, namespace, service_account)


def controller_role_manifest(namespace: str) -> dict:
    """Return the namespace-scoped Role granting CONTROLLER_NAMESPACE_ROLE_RULES."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": CONTROLLER_ROLE_NAME, "namespace": namespace},
        "rules": copy.deepcopy(CONTROLLER_NAMESPACE_ROLE_RULES),
    }


def controller_role_binding_manifest(namespace: str, service_account: str) -> dict:
    """Return the RoleBinding tying ``service_account`` to ``iris-controller``."""
    return role_binding_manifest(CONTROLLER_ROLE_NAME, namespace, service_account)


def node_agent_cluster_role_manifest(role_name: str) -> dict:
    """Return the ClusterRole granting NODE_AGENT_CLUSTER_ROLE_RULES."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRole",
        "metadata": {"name": role_name},
        "rules": copy.deepcopy(NODE_AGENT_CLUSTER_ROLE_RULES),
    }


def node_agent_role_manifest(namespace: str) -> dict:
    """Return the namespace-scoped Role granting read-only pod listing in ``namespace``."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": NODE_AGENT_ROLE_NAME, "namespace": namespace},
        "rules": copy.deepcopy(NODE_AGENT_POD_LIST_RULES),
    }


def node_agent_exporters_role_manifest(namespace: str, *, exporters_namespace: str) -> dict:
    """Return the Role in ``exporters_namespace`` granting read-only pod listing for exporter discovery."""
    return {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": node_agent_qualified_role_name(namespace), "namespace": exporters_namespace},
        "rules": copy.deepcopy(NODE_AGENT_POD_LIST_RULES),
    }


def iris_rbac_manifests(namespace: str, controller_service_account: str = "iris-controller") -> list[dict]:
    """Return all ServiceAccount, ClusterRole, Role, and Binding manifests for one Iris namespace."""
    controller_cluster_role = cluster_role_name(namespace)
    agent_cluster_role = node_agent_qualified_role_name(namespace)
    return [
        service_account_manifest(namespace, controller_service_account),
        service_account_manifest(namespace, NODE_AGENT_SERVICE_ACCOUNT),
        cluster_role_manifest(controller_cluster_role),
        cluster_role_binding_manifest(controller_cluster_role, namespace, controller_service_account),
        controller_role_manifest(namespace),
        controller_role_binding_manifest(namespace, controller_service_account),
        task_secret_role_manifest(namespace),
        task_secret_binding_manifest(namespace, controller_service_account),
        node_agent_cluster_role_manifest(agent_cluster_role),
        cluster_role_binding_manifest(agent_cluster_role, namespace, NODE_AGENT_SERVICE_ACCOUNT),
        node_agent_role_manifest(namespace),
        role_binding_manifest(NODE_AGENT_ROLE_NAME, namespace, NODE_AGENT_SERVICE_ACCOUNT),
    ]
