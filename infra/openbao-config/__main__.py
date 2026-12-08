# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for declarative OpenBao configuration on CoreWeave."""

import os

import pulumi
import pulumi_vault as vault
from openbao_config import (  # pyrefly: ignore[missing-import]
    OPENBAO_PUBLIC_URL,
    PRIMARY_CLUSTER,
    OpenBaoConfigStack,
    OpenBaoConfigStackArgs,
    parse_spokes_config,
)


def main() -> None:
    cfg = pulumi.Config("marin-openbao-config")
    openbao_address = cfg.get("openbaoAddress") or OPENBAO_PUBLIC_URL
    primary_cluster = cfg.get("primaryCluster") or PRIMARY_CLUSTER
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
        address=openbao_address,
        skip_child_token=True,
    )

    OpenBaoConfigStack(
        "openbao-config",
        OpenBaoConfigStackArgs(
            openbao_public_url=openbao_address,
            operator_emails=operator_emails,
            spokes=spokes,
            primary_cluster=primary_cluster,
        ),
        vault_provider=vault_provider,
    )


if __name__ == "__main__":
    main()
