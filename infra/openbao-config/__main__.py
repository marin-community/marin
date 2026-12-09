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
    parse_spokes_config,
)


def main() -> None:
    cfg = pulumi.Config("marin-openbao-config")
    openbao_public_url = cfg.get("openbaoAddress") or OPENBAO_PUBLIC_URL
    # Allow VAULT_ADDR (e.g. a Day-0 local port-forward) to override the provider transport
    # endpoint without altering the public OIDC issuer, redirect URIs, or CI audience.
    provider_address = os.environ.get("VAULT_ADDR") or openbao_public_url
    primary_cluster = cfg.get("primaryCluster") or PRIMARY_CLUSTER
    human_allowed_email_domain = cfg.get("humanAllowedEmailDomain") or DEFAULT_HUMAN_EMAIL_DOMAIN
    operator_emails = tuple(str(email) for email in cfg.get_object("operatorEmails") or [])
    raw_spokes = cfg.get_object("spokes") or []
    spokes = parse_spokes_config(raw_spokes)

    if not os.environ.get("VAULT_TOKEN"):
        raise ValueError(
            "marin-openbao-config requires VAULT_TOKEN in the operator environment "
            "(run `BAO_ADDR=https://openbao.oa.dev bao login -method=oidc -role=operator` "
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
            primary_cluster=primary_cluster,
            human_allowed_email_domain=human_allowed_email_domain,
        ),
        vault_provider=vault_provider,
    )


if __name__ == "__main__":
    main()
