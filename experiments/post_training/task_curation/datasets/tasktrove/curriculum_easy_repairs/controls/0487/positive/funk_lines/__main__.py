# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import typer

__version__ = "0.1.0"
app = typer.Typer(invoke_without_command=True)


@app.callback(invoke_without_command=True)
def main(version: bool = typer.Option(False, "--version")):
    if version:
        typer.echo("funk_lines " + __version__)
