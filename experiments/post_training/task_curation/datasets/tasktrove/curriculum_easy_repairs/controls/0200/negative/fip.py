# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import click


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
def cli():
    click.echo("unexpected")
