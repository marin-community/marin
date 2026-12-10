# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for CloudNativePG PostgreSQL on CoreWeave."""

import os
from dataclasses import dataclass, replace

import pulumi
import pulumi_kubernetes as k8s
from cluster import (  # pyrefly: ignore[missing-import]
    BARMAN_PLUGIN_CHART_VERSION,
    CNPG_OPERATOR_CHART_VERSION,
    OBJECT_STORE_NAME,
    POSTGRES_CLUSTER_NAME,
    POSTGRES_DATABASES,
    POSTGRES_NAMESPACE,
    REPLICATION_TLS_SECRET_NAME,
    SERVER_TLS_SECRET_NAME,
    PostgresClusterStack,
    PostgresStackArgs,
    install_cnpg_operator,
)

_PULUMI_STACK_KEYS: tuple[str, ...] = (
    "storageClass",
    "instances",
    "storageSize",
    "walStorageSize",
    "postgresImage",
    "backupDestinationPath",
    "backupEndpointUrl",
    "backupRetentionPolicy",
    "backupSchedule",
)


@dataclass(frozen=True)
class PostgresConfig:
    """Cluster context and validated PostgreSQL stack configuration for `marin-postgres`."""

    cluster: str
    kube_context: str
    stack_args: PostgresStackArgs

    @classmethod
    def from_pulumi(cls) -> "PostgresConfig":
        cfg = pulumi.Config("marin-postgres")
        raw: dict[str, object] = {}
        for key in _PULUMI_STACK_KEYS:
            value = cfg.get_int(key) if key == "instances" else cfg.get(key)
            if value is not None:
                raw[f"marin-postgres:{key}"] = value
        return cls(
            cluster=cfg.require("cluster"),
            kube_context=cfg.require("kubeContext"),
            stack_args=PostgresStackArgs.from_config_mapping(raw),
        )


def deploy_postgres(config: PostgresConfig, *, k8s_provider: pulumi.ProviderResource) -> PostgresClusterStack:
    """Deploy the CloudNativePG operator, Barman S3 backup plugin, and Postgres cluster."""
    operator = install_cnpg_operator(
        "cloudnative-pg",
        namespace=POSTGRES_NAMESPACE,
        k8s_provider=k8s_provider,
    )
    stack = PostgresClusterStack(
        "marin-postgres",
        replace(config.stack_args, operator_dependencies=(operator,)),
        k8s_provider=k8s_provider,
    )

    pulumi.export("cluster", config.cluster)
    pulumi.export("namespace", POSTGRES_NAMESPACE)
    pulumi.export("postgresClusterName", POSTGRES_CLUSTER_NAME)
    pulumi.export("primaryService", f"{POSTGRES_CLUSTER_NAME}-rw.{POSTGRES_NAMESPACE}.svc.cluster.local")
    pulumi.export("readOnlyService", f"{POSTGRES_CLUSTER_NAME}-ro.{POSTGRES_NAMESPACE}.svc.cluster.local")
    pulumi.export("serverTlsSecret", SERVER_TLS_SECRET_NAME)
    pulumi.export("serverCaSecret", SERVER_TLS_SECRET_NAME)
    pulumi.export("clientCaSecret", REPLICATION_TLS_SECRET_NAME)
    pulumi.export("replicationTlsSecret", REPLICATION_TLS_SECRET_NAME)
    pulumi.export("objectStore", OBJECT_STORE_NAME)
    pulumi.export("databases", [db.name for db in POSTGRES_DATABASES])
    pulumi.export("cnpgOperatorChartVersion", CNPG_OPERATOR_CHART_VERSION)
    pulumi.export("barmanPluginChartVersion", BARMAN_PLUGIN_CHART_VERSION)
    return stack


def main() -> None:
    config = PostgresConfig.from_pulumi()
    if not os.environ.get("KUBECONFIG"):
        raise ValueError(
            f"postgres stack {config.cluster!r} requires KUBECONFIG; "
            "Pulumi reads Kubernetes credentials from the execution environment"
        )

    k8s_provider = k8s.Provider(
        "k8s",
        kubeconfig="",
        context=config.kube_context,
        enable_patch_force=True,
    )
    deploy_postgres(config, k8s_provider=k8s_provider)


if __name__ == "__main__":
    main()
