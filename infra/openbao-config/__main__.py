# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for declarative OpenBao configuration on CoreWeave."""

import os

import pulumi
import pulumi_vault as vault
from openbao_config import (  # pyrefly: ignore[missing-import]
    DEFAULT_HUMAN_EMAIL_DOMAIN,
    OPENBAO_PUBLIC_URL,
    PRIMARY_CLUSTER,
    OpenBaoConfigStack,
    OpenBaoConfigStackArgs,
    parse_smoke_clusters_config,
    parse_spokes_config,
)


def main() -> None:
    cfg = pulumi.Config("marin-openbao-config")
    openbao_public_url = cfg.get("openbaoAddress") or OPENBAO_PUBLIC_URL
    # Admin endpoints (`/v1/sys/*`, `/v1/auth/*/role/*`, `/v1/identity/oidc/key/*`) are
    # blocked on `https://openbao.oa.dev`, so operators must port-forward `svc/openbao-active`
    # and set VAULT_ADDR explicitly (keeping `openbaoAddress` for the public OIDC issuer).
    provider_address = os.environ.get("VAULT_ADDR")
    if not provider_address:
        raise ValueError(
            "marin-openbao-config requires VAULT_ADDR in the operator environment "
            "(port-forward with `kubectl -n openbao port-forward svc/openbao-active 8200:8200` "
            "and `export VAULT_ADDR=http://127.0.0.1:8200`)"
        )
    primary_cluster = cfg.get("primaryCluster") or PRIMARY_CLUSTER
    human_allowed_email_domain = cfg.get("humanAllowedEmailDomain") or DEFAULT_HUMAN_EMAIL_DOMAIN
    operator_emails = tuple(str(email) for email in cfg.get_object("operatorEmails") or [])
    raw_spokes = cfg.get_object("spokes") or []
    spokes = parse_spokes_config(raw_spokes)
    raw_smoke_clusters = cfg.get_object("smokeClusters") or []
    smoke_clusters = parse_smoke_clusters_config(raw_smoke_clusters)

    if not os.environ.get("VAULT_TOKEN"):
        raise ValueError(
            "marin-openbao-config requires VAULT_TOKEN in the operator environment "
            "(run `BAO_ADDR=http://127.0.0.1:8200 bao login -method=oidc -role=operator` "
            'and `export VAULT_TOKEN="$(bao print token)"`)'
        )

    # Keep operator tokens out of Pulumi config and state; pulumi-vault reads VAULT_TOKEN
    # from the process environment directly.
    vault_provider = vault.Provider(
        "openbao",
        address=provider_address,
        skip_child_token=True,
    )

    OpenBaoConfigStack(
        "openbao-config",
        OpenBaoConfigStackArgs(
            openbao_public_url=openbao_public_url,
            operator_emails=operator_emails,
            spokes=spokes,
            smoke_clusters=smoke_clusters,
            primary_cluster=primary_cluster,
            human_allowed_email_domain=human_allowed_email_domain,
        ),
        vault_provider=vault_provider,
    )


if __name__ == "__main__":
    main()
