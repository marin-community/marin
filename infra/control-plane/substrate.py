# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes control-plane substrate on CoreWeave CKS.

Provisions the tainted control-plane NodePool, isolated control-plane namespaces,
and strict default-deny NetworkPolicies that separate control-plane services
(OpenBao, Iris Hub, Finelog Hub, Loom) from untrusted Iris task workloads.
"""

from dataclasses import dataclass
from typing import Any

import pulumi
import pulumi_kubernetes as k8s

CONTROL_PLANE_LABEL_KEY = "marin.oa.dev/control-plane"
CONTROL_PLANE_LABEL_VALUE = "true"
SYSTEM_CRITICAL_LABEL_KEY = "cks.coreweave.cloud/system-critical"
KUEUE_NODE_LABEL_KEY = "iris.kueue"
PLANE_LABEL_KEY = "marin.oa.dev/plane"
PLANE_LABEL_VALUE = "control-plane"
K8S_NAMESPACE_NAME_LABEL = "kubernetes.io/metadata.name"

OPENBAO_NAMESPACE = "openbao"
IRIS_HUB_NAMESPACE = "iris-hub"
FINELOG_HUB_NAMESPACE = "finelog-hub"
LOOM_NAMESPACE = "loom"
GRAFANA_NAMESPACE = "grafana"
CERT_MANAGER_NAMESPACE = "cert-manager"
POSTGRES_NAMESPACE = "postgres"
MARINA_NAMESPACE = "marina"
MARINA_WEB_APP = "marina"
MARINA_HOURLY_APP = "marina-hourly"
MARINA_PUBLIC_APPLETS_APP = "marina-public-applets"
TRAEFIK_NAMESPACE = "traefik"
KUBE_SYSTEM_NAMESPACE = "kube-system"

CONTROL_PLANE_NAMESPACES: tuple[str, ...] = (
    OPENBAO_NAMESPACE,
    IRIS_HUB_NAMESPACE,
    FINELOG_HUB_NAMESPACE,
    LOOM_NAMESPACE,
    GRAFANA_NAMESPACE,
    POSTGRES_NAMESPACE,
    MARINA_NAMESPACE,
)

OPENBAO_API_PORT = 8200
OPENBAO_RAFT_PORT = 8201
IRIS_HUB_PORT = 10000
FINELOG_HUB_PORT = 10001
LOOM_PORT = 7878
GRAFANA_PORT = 8080
MARINA_PORT = 8080
POSTGRES_PORT = 5432
CNPG_WEBHOOK_PORT = 9443
ACME_HTTP01_SOLVER_PORT = 8089
DNS_PORT = 53
HTTPS_PORT = 443
K8S_API_PORT = 6443

# Blocked private / link-local CIDRs for Loom egress so compromised agent sessions
# cannot reach the Kubernetes API server, node metadata endpoints, or Iris task pods.
LOOM_BLOCKED_EGRESS_CIDRS: tuple[str, ...] = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.0.0/16",
)

CONTROL_PLANE_NODE_SELECTOR: dict[str, str] = {
    CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE,
}

CONTROL_PLANE_TOLERATIONS: list[dict[str, str]] = [
    {
        "key": CONTROL_PLANE_LABEL_KEY,
        "operator": "Equal",
        "value": CONTROL_PLANE_LABEL_VALUE,
        "effect": "NoSchedule",
    }
]


@dataclass(frozen=True)
class ControlPlaneNodePoolSpec:
    """Configuration for the dedicated control-plane CoreWeave NodePool."""

    name: str
    instance_type: str
    min_nodes: int = 3
    max_nodes: int = 3

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ControlPlaneNodePoolSpec.name must be non-empty")
        if not self.instance_type:
            raise ValueError("ControlPlaneNodePoolSpec.instance_type must be non-empty")
        if self.min_nodes < 1:
            raise ValueError(f"ControlPlaneNodePoolSpec.min_nodes must be >= 1, got {self.min_nodes}")
        if self.max_nodes < self.min_nodes:
            raise ValueError(
                f"ControlPlaneNodePoolSpec.max_nodes ({self.max_nodes}) must be >= min_nodes ({self.min_nodes})"
            )


@dataclass(frozen=True)
class ControlPlaneSubstrateArgs:
    """Arguments for the ControlPlaneSubstrate Pulumi component."""

    nodepool: ControlPlaneNodePoolSpec
    loom_port: int = LOOM_PORT


def build_control_plane_nodepool_manifest(spec: ControlPlaneNodePoolSpec) -> dict[str, Any]:
    """Build the CoreWeave `compute.coreweave.com/v1alpha1` NodePool manifest.

    Intentionally omits `iris.kueue: "true"` and applies a `NoSchedule` taint so
    Kueue and Iris GPU/CPU task pods never schedule onto control-plane nodes.
    """
    node_labels = {
        CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE,
        SYSTEM_CRITICAL_LABEL_KEY: "true",
    }
    return {
        "apiVersion": "compute.coreweave.com/v1alpha1",
        "kind": "NodePool",
        "metadata": {
            "name": spec.name,
            "labels": {
                CONTROL_PLANE_LABEL_KEY: CONTROL_PLANE_LABEL_VALUE,
                PLANE_LABEL_KEY: PLANE_LABEL_VALUE,
            },
        },
        "spec": {
            "computeClass": "default",
            "instanceType": spec.instance_type,
            "autoscaling": spec.min_nodes != spec.max_nodes,
            "minNodes": spec.min_nodes,
            "maxNodes": spec.max_nodes,
            "targetNodes": spec.min_nodes,
            "nodeLabels": node_labels,
            "nodeTaints": [
                {
                    "key": CONTROL_PLANE_LABEL_KEY,
                    "value": CONTROL_PLANE_LABEL_VALUE,
                    "effect": "NoSchedule",
                }
            ],
        },
    }


def build_control_plane_namespace_manifest(namespace: str) -> dict[str, Any]:
    """Build a control-plane Namespace manifest labeled `marin.oa.dev/plane: control-plane`."""
    return {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {
            "name": namespace,
            "labels": {
                PLANE_LABEL_KEY: PLANE_LABEL_VALUE,
            },
        },
    }


def _namespace_peer(namespace: str) -> dict[str, Any]:
    return {
        "namespaceSelector": {
            "matchLabels": {
                K8S_NAMESPACE_NAME_LABEL: namespace,
            }
        }
    }


def _namespace_pod_peer(namespace: str, *, app: str) -> dict[str, Any]:
    return {
        "namespaceSelector": {
            "matchLabels": {
                K8S_NAMESPACE_NAME_LABEL: namespace,
            }
        },
        "podSelector": {
            "matchLabels": {
                "app": app,
            }
        },
    }


def _default_deny_policy(namespace: str, *, policy_types: list[str]) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "podSelector": {},
        "policyTypes": policy_types,
    }
    if "Ingress" in policy_types:
        spec["ingress"] = []
    if "Egress" in policy_types:
        spec["egress"] = []
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": f"{namespace}-default-deny",
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": spec,
    }


def _acme_http01_solver_policy(namespace: str) -> dict[str, Any]:
    """Allow Traefik to reach ephemeral cert-manager HTTP-01 solver pods on port 8089."""
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": f"{namespace}-allow-acme-http01-solver",
            "namespace": namespace,
            "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
        },
        "spec": {
            "podSelector": {
                "matchLabels": {
                    "acme.cert-manager.io/http01-solver": "true",
                }
            },
            "policyTypes": ["Ingress"],
            "ingress": [
                {
                    "from": [_namespace_peer(TRAEFIK_NAMESPACE)],
                    "ports": [{"protocol": "TCP", "port": ACME_HTTP01_SOLVER_PORT}],
                }
            ],
        },
    }


def _postgres_network_policies() -> list[dict[str, Any]]:
    return [
        _default_deny_policy(POSTGRES_NAMESPACE, policy_types=["Ingress", "Egress"]),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "postgres-allow-ingress",
                "namespace": POSTGRES_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [{"podSelector": {}}],
                    },
                    {
                        "from": [
                            _namespace_peer(MARINA_NAMESPACE),
                            _namespace_peer(GRAFANA_NAMESPACE),
                            _namespace_peer(LOOM_NAMESPACE),
                            _namespace_peer(POSTGRES_NAMESPACE),
                        ],
                        "ports": [{"protocol": "TCP", "port": POSTGRES_PORT}],
                    },
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "postgres-allow-cnpg-webhook",
                "namespace": POSTGRES_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {
                    "matchLabels": {
                        "app.kubernetes.io/name": "cloudnative-pg",
                    }
                },
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "ports": [{"protocol": "TCP", "port": CNPG_WEBHOOK_PORT}],
                    }
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "postgres-allow-egress",
                "namespace": POSTGRES_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [{"podSelector": {}}],
                    },
                    {
                        "to": [_namespace_peer(KUBE_SYSTEM_NAMESPACE)],
                        "ports": [
                            {"protocol": "UDP", "port": DNS_PORT},
                            {"protocol": "TCP", "port": DNS_PORT},
                        ],
                    },
                    {
                        "ports": [{"protocol": "TCP", "port": K8S_API_PORT}],
                    },
                    {
                        "to": [_namespace_peer(OPENBAO_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_API_PORT}],
                    },
                    {
                        "to": [
                            {
                                "ipBlock": {
                                    "cidr": "0.0.0.0/0",
                                    "except": list(LOOM_BLOCKED_EGRESS_CIDRS),
                                }
                            }
                        ],
                        "ports": [{"protocol": "TCP", "port": HTTPS_PORT}],
                    },
                ],
            },
        },
    ]


def _marina_network_policies() -> list[dict[str, Any]]:
    return [
        _default_deny_policy(MARINA_NAMESPACE, policy_types=["Ingress", "Egress"]),
        _acme_http01_solver_policy(MARINA_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "marina-allow-ingress",
                "namespace": MARINA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [
                            _namespace_peer(TRAEFIK_NAMESPACE),
                            _namespace_peer(LOOM_NAMESPACE),
                            _namespace_peer(IRIS_HUB_NAMESPACE),
                        ],
                        "ports": [{"protocol": "TCP", "port": MARINA_PORT}],
                    }
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "marina-allow-egress",
                "namespace": MARINA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [_namespace_peer(KUBE_SYSTEM_NAMESPACE)],
                        "ports": [
                            {"protocol": "UDP", "port": DNS_PORT},
                            {"protocol": "TCP", "port": DNS_PORT},
                        ],
                    },
                    {
                        "to": [_namespace_peer(POSTGRES_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": POSTGRES_PORT}],
                    },
                    {
                        "to": [_namespace_peer(OPENBAO_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_API_PORT}],
                    },
                    {
                        "to": [
                            {
                                "ipBlock": {
                                    "cidr": "0.0.0.0/0",
                                    "except": list(LOOM_BLOCKED_EGRESS_CIDRS),
                                }
                            }
                        ],
                        "ports": [{"protocol": "TCP", "port": HTTPS_PORT}],
                    },
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "marina-web-allow-hub-egress",
                "namespace": MARINA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {
                    "matchLabels": {
                        "app": MARINA_WEB_APP,
                    }
                },
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [_namespace_peer(IRIS_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": IRIS_HUB_PORT}],
                    },
                    {
                        "to": [_namespace_peer(FINELOG_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": FINELOG_HUB_PORT}],
                    },
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "marina-hourly-allow-finelog-egress",
                "namespace": MARINA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {
                    "matchLabels": {
                        "app": MARINA_HOURLY_APP,
                    }
                },
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [_namespace_peer(FINELOG_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": FINELOG_HUB_PORT}],
                    },
                ],
            },
        },
    ]


def build_control_plane_network_policies(*, loom_port: int = LOOM_PORT) -> dict[str, list[dict[str, Any]]]:
    """Build strict NetworkPolicy manifests keyed by control-plane namespace.

    Each namespace receives an explicit default-deny policy paired with minimal
    allow rules:
    - `openbao`: port 8200 only from control-plane callers, `cert-manager`, and `traefik`;
      port 8201 Raft peer-to-peer within `openbao` only. The `iris` task namespace is never permitted.
    - `iris-hub`: controller port 10000 only from `traefik`, `loom`, `iris-hub`, `grafana`,
      and `marina` pods labeled `app: marina`.
    - `finelog-hub`: port 10001 only from `traefik`, `iris-hub`, `finelog-hub`, `grafana`,
      and `marina` pods labeled `app: marina` or `app: marina-hourly`.
    - `grafana`: ingress port 8080 only from `traefik`; egress allows DNS (53 to `kube-system`),
      `openbao:8200`, `iris-hub:10000`, `finelog-hub:10001`, `postgres:5432`, and public HTTPS
      (443 excluding RFC1918 and link-local ranges).
    - `loom`: ingress on `loom_port` only from `traefik`; egress allows DNS (53 to
      `kube-system`), public internet (`0.0.0.0/0` excluding RFC1918 and link-local),
      `openbao:8200`, `iris-hub:10000`, and `postgres:5432` — blocking K8s API server and
      `iris` pods.
    - `postgres`: internal-only (no public Ingress); ingress allows intra-namespace traffic,
      TCP 5432 from `marina`, `grafana`, `loom`, and `postgres`, and TCP 9443 to CNPG operator
      admission webhooks; egress allows self, DNS, TCP 6443 (unscoped by CIDR so pods can reach
      the cluster's Kubernetes API endpoints), `openbao:8200`, and public HTTPS (443 excluding
      RFC1918 and link-local) for Barman S3 backups.
    - `marina`: ingress port 8080 from `traefik`, `loom`, and `iris-hub` plus ACME HTTP-01
      solver; baseline egress allows DNS, `postgres:5432`, `openbao:8200`, and public HTTPS
      (443 excluding RFC1918 and link-local); `iris-hub:10000` and `finelog-hub:10001` egress
      is restricted to `app: marina`, with `finelog-hub:10001` also allowed for
      `app: marina-hourly` (never `app: marina-public-applets`).
    """
    openbao_policies = [
        _default_deny_policy(OPENBAO_NAMESPACE, policy_types=["Ingress"]),
        _acme_http01_solver_policy(OPENBAO_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "openbao-allow-control-plane",
                "namespace": OPENBAO_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [
                            _namespace_peer(IRIS_HUB_NAMESPACE),
                            _namespace_peer(FINELOG_HUB_NAMESPACE),
                            _namespace_peer(LOOM_NAMESPACE),
                            _namespace_peer(GRAFANA_NAMESPACE),
                            _namespace_peer(CERT_MANAGER_NAMESPACE),
                            _namespace_peer(POSTGRES_NAMESPACE),
                            _namespace_peer(MARINA_NAMESPACE),
                            _namespace_peer(TRAEFIK_NAMESPACE),
                            _namespace_peer(OPENBAO_NAMESPACE),
                        ],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_API_PORT}],
                    },
                    {
                        "from": [_namespace_peer(OPENBAO_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_RAFT_PORT}],
                    },
                ],
            },
        },
    ]

    iris_hub_policies = [
        _default_deny_policy(IRIS_HUB_NAMESPACE, policy_types=["Ingress"]),
        _acme_http01_solver_policy(IRIS_HUB_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "iris-hub-allow-ingress",
                "namespace": IRIS_HUB_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [
                            _namespace_peer(TRAEFIK_NAMESPACE),
                            _namespace_peer(LOOM_NAMESPACE),
                            _namespace_peer(IRIS_HUB_NAMESPACE),
                            _namespace_peer(GRAFANA_NAMESPACE),
                            _namespace_pod_peer(MARINA_NAMESPACE, app=MARINA_WEB_APP),
                        ],
                        "ports": [{"protocol": "TCP", "port": IRIS_HUB_PORT}],
                    }
                ],
            },
        },
    ]

    finelog_hub_policies = [
        _default_deny_policy(FINELOG_HUB_NAMESPACE, policy_types=["Ingress"]),
        _acme_http01_solver_policy(FINELOG_HUB_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "finelog-hub-allow-ingress",
                "namespace": FINELOG_HUB_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [
                            _namespace_peer(TRAEFIK_NAMESPACE),
                            _namespace_peer(IRIS_HUB_NAMESPACE),
                            _namespace_peer(FINELOG_HUB_NAMESPACE),
                            _namespace_peer(GRAFANA_NAMESPACE),
                            _namespace_pod_peer(MARINA_NAMESPACE, app=MARINA_WEB_APP),
                            _namespace_pod_peer(MARINA_NAMESPACE, app=MARINA_HOURLY_APP),
                        ],
                        "ports": [{"protocol": "TCP", "port": FINELOG_HUB_PORT}],
                    }
                ],
            },
        },
    ]

    loom_policies = [
        _default_deny_policy(LOOM_NAMESPACE, policy_types=["Ingress", "Egress"]),
        _acme_http01_solver_policy(LOOM_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "loom-allow-ingress-egress",
                "namespace": LOOM_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress", "Egress"],
                "ingress": [
                    {
                        "from": [_namespace_peer(TRAEFIK_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": loom_port}],
                    }
                ],
                "egress": [
                    {
                        "to": [_namespace_peer(KUBE_SYSTEM_NAMESPACE)],
                        "ports": [
                            {"protocol": "UDP", "port": DNS_PORT},
                            {"protocol": "TCP", "port": DNS_PORT},
                        ],
                    },
                    {
                        "to": [
                            {
                                "ipBlock": {
                                    "cidr": "0.0.0.0/0",
                                    "except": list(LOOM_BLOCKED_EGRESS_CIDRS),
                                }
                            }
                        ]
                    },
                    {
                        "to": [_namespace_peer(OPENBAO_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_API_PORT}],
                    },
                    {
                        "to": [_namespace_peer(IRIS_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": IRIS_HUB_PORT}],
                    },
                    {
                        "to": [_namespace_peer(POSTGRES_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": POSTGRES_PORT}],
                    },
                ],
            },
        },
    ]

    grafana_policies = [
        _default_deny_policy(GRAFANA_NAMESPACE, policy_types=["Ingress", "Egress"]),
        _acme_http01_solver_policy(GRAFANA_NAMESPACE),
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "grafana-allow-ingress",
                "namespace": GRAFANA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {
                        "from": [_namespace_peer(TRAEFIK_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": GRAFANA_PORT}],
                    }
                ],
            },
        },
        {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "grafana-allow-egress",
                "namespace": GRAFANA_NAMESPACE,
                "labels": {PLANE_LABEL_KEY: PLANE_LABEL_VALUE},
            },
            "spec": {
                "podSelector": {},
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [_namespace_peer(KUBE_SYSTEM_NAMESPACE)],
                        "ports": [
                            {"protocol": "UDP", "port": DNS_PORT},
                            {"protocol": "TCP", "port": DNS_PORT},
                        ],
                    },
                    {
                        "to": [_namespace_peer(OPENBAO_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": OPENBAO_API_PORT}],
                    },
                    {
                        "to": [_namespace_peer(IRIS_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": IRIS_HUB_PORT}],
                    },
                    {
                        "to": [_namespace_peer(FINELOG_HUB_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": FINELOG_HUB_PORT}],
                    },
                    {
                        "to": [_namespace_peer(POSTGRES_NAMESPACE)],
                        "ports": [{"protocol": "TCP", "port": POSTGRES_PORT}],
                    },
                    {
                        "to": [
                            {
                                "ipBlock": {
                                    "cidr": "0.0.0.0/0",
                                    "except": list(LOOM_BLOCKED_EGRESS_CIDRS),
                                }
                            }
                        ],
                        "ports": [{"protocol": "TCP", "port": HTTPS_PORT}],
                    },
                ],
            },
        },
    ]

    return {
        OPENBAO_NAMESPACE: openbao_policies,
        IRIS_HUB_NAMESPACE: iris_hub_policies,
        FINELOG_HUB_NAMESPACE: finelog_hub_policies,
        LOOM_NAMESPACE: loom_policies,
        GRAFANA_NAMESPACE: grafana_policies,
        POSTGRES_NAMESPACE: _postgres_network_policies(),
        MARINA_NAMESPACE: _marina_network_policies(),
    }


class ControlPlaneSubstrate(pulumi.ComponentResource):
    """CoreWeave control-plane NodePool, isolated namespaces, and NetworkPolicies."""

    def __init__(
        self,
        name: str,
        args: ControlPlaneSubstrateArgs,
        *,
        k8s_provider: pulumi.ProviderResource,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:Substrate", name, None, opts)

        def child_opts(
            *,
            depends_on: list[pulumi.Resource] | None = None,
            ignore_changes: list[str] | None = None,
        ) -> pulumi.ResourceOptions:
            return pulumi.ResourceOptions(
                parent=self,
                provider=k8s_provider,
                depends_on=depends_on,
                ignore_changes=ignore_changes,
            )

        nodepool_manifest = build_control_plane_nodepool_manifest(args.nodepool)
        ignore_changes = ["spec.targetNodes"] if args.nodepool.min_nodes != args.nodepool.max_nodes else []
        self.nodepool = k8s.apiextensions.CustomResource(
            f"nodepool-{args.nodepool.name}",
            api_version=nodepool_manifest["apiVersion"],
            kind=nodepool_manifest["kind"],
            metadata=nodepool_manifest["metadata"],
            spec=nodepool_manifest["spec"],
            opts=child_opts(ignore_changes=ignore_changes),
        )

        self.namespaces: dict[str, k8s.core.v1.Namespace] = {}
        for ns_name in CONTROL_PLANE_NAMESPACES:
            ns_manifest = build_control_plane_namespace_manifest(ns_name)
            self.namespaces[ns_name] = k8s.core.v1.Namespace(
                f"namespace-{ns_name}",
                metadata=ns_manifest["metadata"],
                opts=child_opts(),
            )

        self.network_policies: dict[str, list[k8s.networking.v1.NetworkPolicy]] = {}
        policies_by_ns = build_control_plane_network_policies(loom_port=args.loom_port)
        for ns_name, manifests in policies_by_ns.items():
            ns_resource = self.namespaces[ns_name]
            created: list[k8s.networking.v1.NetworkPolicy] = []
            for manifest in manifests:
                policy_name = manifest["metadata"]["name"]
                policy = k8s.networking.v1.NetworkPolicy(
                    f"netpol-{policy_name}",
                    metadata=manifest["metadata"],
                    spec=manifest["spec"],
                    opts=child_opts(depends_on=[ns_resource]),
                )
                created.append(policy)
            self.network_policies[ns_name] = created

        self.register_outputs(
            {
                "nodePoolName": args.nodepool.name,
                "namespaces": list(CONTROL_PLANE_NAMESPACES),
            }
        )
