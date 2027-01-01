# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marin service deployment commands."""

import click

from marin_deploy.finelog import finelog
from marin_deploy.marina_cw import attach_marina_cw_commands
from marin_deploy.pulumi import PULUMI_SERVICES, pulumi_service_group


@click.group()
def cli() -> None:
    """Deploy Marin-operated services."""


@click.group()
def marina() -> None:
    """Deploy Marina on CoreWeave Kubernetes."""


attach_marina_cw_commands(marina)

cli.add_command(finelog)
cli.add_command(marina)
for service in PULUMI_SERVICES:
    cli.add_command(pulumi_service_group(service))
