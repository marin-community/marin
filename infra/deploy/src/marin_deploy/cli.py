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


cli.add_command(finelog)
for service in PULUMI_SERVICES:
    group = pulumi_service_group(service)
    if service.name == "marina":
        attach_marina_cw_commands(group)
    cli.add_command(group)
