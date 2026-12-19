# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for the CoreWeave control plane, OpenBao, and Cloudflare Access."""

import os
from dataclasses import dataclass

import pulumi
import pulumi_kubernetes as k8s
from cert_issuers import (  # pyrefly: ignore[missing-import]
    LETSENCRYPT_DNS01_PROD_ISSUER,
    CertIssuersStack,
    CertIssuersStackArgs,
)
from cloudflare_access import (  # pyrefly: ignore[missing-import]
    CloudflareAccessArgs,
    CloudflareControlPlaneAccess,
)
from iris_hub import (  # pyrefly: ignore[missing-import]
    DEFAULT_CLUSTER_ISSUER,
    DEFAULT_IRIS_HUB_IMAGE,
    IrisHubStack,
    IrisHubStackArgs,
    iris_access_emails,
)
from openbao import (  # pyrefly: ignore[missing-import]
    OPENBAO_ACTIVE_SERVICE_URL,
    OPENBAO_CHART_VERSION,
    VSO_CHART_VERSION,
    OpenBaoPublicRoutes,
    OpenBaoStack,
    OpenBaoStackArgs,
)
from substrate import (  # pyrefly: ignore[missing-import]
    CONTROL_PLANE_NAMESPACES,
    GRAFANA_NAMESPACE,
    IRIS_HUB_NAMESPACE,
    LOOM_NAMESPACE,
    OPENBAO_NAMESPACE,
    ControlPlaneNodePoolSpec,
    ControlPlaneSubstrate,
    ControlPlaneSubstrateArgs,
)


@dataclass(frozen=True)
class ControlPlaneConfig:
    """Typed stack configuration for `marin-control-plane`."""

    cluster: str
    kube_context: str
    zone_id: str
    account_id: str
    node_pool_name: str
    instance_type: str
    min_nodes: int
    max_nodes: int
    ingress_class: str
    cluster_issuer: str
    traefik_target: str
    r2_endpoint: str
    r2_snapshot_bucket: str
    r2_snapshot_prefix: str
    enable_dns_cutover: bool
    enable_grafana_cutover: bool
    enable_marina_cutover: bool
    iris_hub_image: str
    iris_allowed_email_domain: str
    iris_allowed_principals: tuple[str, ...]
    marina_allowed_principals: tuple[str, ...]
    iris_allowed_idps: tuple[str, ...]

    @classmethod
    def from_pulumi(cls) -> "ControlPlaneConfig":
        cfg = pulumi.Config("marin-control-plane")
        return cls(
            cluster=cfg.require("cluster"),
            kube_context=cfg.require("kubeContext"),
            zone_id=cfg.require("zoneId"),
            account_id=cfg.require("accountId"),
            node_pool_name=cfg.require("nodePoolName"),
            instance_type=cfg.require("instanceType"),
            min_nodes=cfg.get_int("minNodes") or 3,
            max_nodes=cfg.get_int("maxNodes") or 3,
            ingress_class=cfg.get("ingressClass") or "traefik",
            cluster_issuer=cfg.get("clusterIssuer") or DEFAULT_CLUSTER_ISSUER,
            traefik_target=cfg.require("traefikTarget"),
            r2_endpoint=cfg.require("r2Endpoint"),
            r2_snapshot_bucket=cfg.require("r2SnapshotBucket"),
            r2_snapshot_prefix=cfg.get("r2SnapshotPrefix") or "openbao-snapshots",
            enable_dns_cutover=cfg.get_bool("enableDnsCutover") or False,
            enable_grafana_cutover=cfg.get_bool("enableGrafanaCutover") or False,
            enable_marina_cutover=cfg.get_bool("enableMarinaCutover") or False,
            iris_hub_image=cfg.get("irisHubImage") or DEFAULT_IRIS_HUB_IMAGE,
            iris_allowed_email_domain=cfg.get("irisAllowedEmailDomain") or "openathena.ai",
            iris_allowed_principals=tuple(cfg.require_object("irisAllowedPrincipals")),
            marina_allowed_principals=tuple(cfg.require_object("marinaAllowedPrincipals")),
            iris_allowed_idps=tuple(str(idp) for idp in cfg.require_object("irisAllowedIdps")),
        )


def deploy_control_plane(config: ControlPlaneConfig, *, k8s_provider: pulumi.ProviderResource) -> None:
    """Create the control-plane substrate, OpenBao stack, and Cloudflare Access resources."""
    substrate = ControlPlaneSubstrate(
        "substrate",
        ControlPlaneSubstrateArgs(
            nodepool=ControlPlaneNodePoolSpec(
                name=config.node_pool_name,
                instance_type=config.instance_type,
                min_nodes=config.min_nodes,
                max_nodes=config.max_nodes,
            ),
        ),
        k8s_provider=k8s_provider,
    )

    openbao_args = OpenBaoStackArgs(
        r2_endpoint=config.r2_endpoint,
        r2_snapshot_bucket=config.r2_snapshot_bucket,
        r2_snapshot_prefix=config.r2_snapshot_prefix,
        namespace_dependency=substrate.namespaces[OPENBAO_NAMESPACE],
        nodepool_dependency=substrate.nodepool,
    )
    openbao = OpenBaoStack(
        "openbao",
        openbao_args,
        k8s_provider=k8s_provider,
    )

    iris_hub_args = IrisHubStackArgs(
        ingress_class=config.ingress_class,
        cluster_issuer=config.cluster_issuer,
        image=config.iris_hub_image,
        namespace_dependency=substrate.namespaces[IRIS_HUB_NAMESPACE],
        nodepool_dependency=substrate.nodepool,
        vso_dependency=openbao.default_vault_connection,
    )
    IrisHubStack(
        "iris-hub",
        iris_hub_args,
        k8s_provider=k8s_provider,
    )

    cert_issuers = CertIssuersStack(
        "cert-issuers",
        CertIssuersStackArgs(
            vso_dependency=openbao.default_vault_connection,
            grafana_namespace_dependency=substrate.namespaces[GRAFANA_NAMESPACE],
            loom_namespace_dependency=substrate.namespaces[LOOM_NAMESPACE],
        ),
        k8s_provider=k8s_provider,
    )

    OpenBaoPublicRoutes(
        "openbao-public-routes",
        k8s_provider=k8s_provider,
        cluster_issuer=LETSENCRYPT_DNS01_PROD_ISSUER,
        ingress_class=config.ingress_class,
        depends_on=[openbao.openbao_release, cert_issuers.letsencrypt_dns01_prod],
    )

    cf_access = CloudflareControlPlaneAccess(
        "cloudflare-access",
        CloudflareAccessArgs(
            zone_id=config.zone_id,
            account_id=config.account_id,
            traefik_target=config.traefik_target,
            iris_allowed_email_domain=config.iris_allowed_email_domain,
            iris_allowed_emails=iris_access_emails(config.kube_context, config.iris_allowed_principals),
            marina_allowed_emails=iris_access_emails(config.kube_context, config.marina_allowed_principals),
            iris_allowed_idps=config.iris_allowed_idps,
            enable_dns_cutover=config.enable_dns_cutover,
            enable_grafana_cutover=config.enable_grafana_cutover,
            enable_marina_cutover=config.enable_marina_cutover,
        ),
    )

    pulumi.export("cluster", config.cluster)
    pulumi.export("nodePoolName", config.node_pool_name)
    pulumi.export("namespaces", list(CONTROL_PLANE_NAMESPACES))
    pulumi.export("openbaoAddress", OPENBAO_ACTIVE_SERVICE_URL)
    pulumi.export("openbaoPublicUrl", f"https://{openbao_args.public_host}")
    pulumi.export("openbaoHelmVersion", OPENBAO_CHART_VERSION)
    pulumi.export("vsoHelmVersion", VSO_CHART_VERSION)
    pulumi.export("raftBackupBucketPath", openbao_args.snapshot_s3_uri)
    pulumi.export("irisHubPublicUrl", f"https://{iris_hub_args.public_host}")
    pulumi.export("irisHubImage", iris_hub_args.image)
    pulumi.export("irisAccessAud", cf_access.iris_aud)
    pulumi.export("grafanaAccessAud", cf_access.grafana_aud)
    pulumi.export("marinaAccessAud", cf_access.marina_aud)
    pulumi.export("serviceTokenClientIds", cf_access.service_token_client_ids)
    pulumi.export("serviceTokenClientSecrets", cf_access.service_token_client_secrets)
    pulumi.export("dnsCutoverEnabled", config.enable_dns_cutover)
    pulumi.export("grafanaCutoverEnabled", config.enable_grafana_cutover)
    pulumi.export("marinaCutoverEnabled", config.enable_marina_cutover)
    pulumi.export("dnsRecords", sorted(cf_access.dns_records.keys()))
    pulumi.export("certClusterIssuers", list(cert_issuers.cluster_issuer_names))
    pulumi.export("certNamespacedIssuers", list(cert_issuers.namespaced_issuer_names))


def main() -> None:
    config = ControlPlaneConfig.from_pulumi()
    if not os.environ.get("KUBECONFIG"):
        raise ValueError(
            f"control-plane stack {config.cluster!r} requires KUBECONFIG; "
            "Pulumi reads Kubernetes credentials from the execution environment"
        )

    # Keep credentials and machine-local paths out of state.
    k8s_provider = k8s.Provider(
        "k8s",
        kubeconfig="",
        context=config.kube_context,
        enable_patch_force=True,
    )
    deploy_control_plane(config, k8s_provider=k8s_provider)


if __name__ == "__main__":
    main()
