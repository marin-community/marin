# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch one resolved SkyRL config as a Slurm job: ``python -m cloud.slurm.launch --config LAUNCH.yaml --slurm-config SLURM.yaml``.

This is ``cloud.iris.launch`` with the Slurm backend injected; the launch config is the same document an Iris launch
reads, and the Slurm placement settings live in their own file.
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from cloud.iris.launch import LaunchState, execute_launch
from cloud.slurm.config import load_slurm_config


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch SkyRL from one resolved Hydra config on Slurm")
    parser.add_argument("--config", required=True, type=Path, help="the resolved launch config, as for `iris launch`")
    parser.add_argument(
        "--slurm-config", required=True, type=Path, help="Slurm placement and runtime settings (SlurmConfig)"
    )
    parser.add_argument("--forward-env", action="append", default=[], metavar="NAME")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    # The Slurm backend imports the training/export stack; keep it out of argument parsing.
    from cloud.slurm.slurm_backend import SlurmBackend  # noqa: PLC0415

    forward_env = tuple(args.forward_env)
    backend = SlurmBackend(load_slurm_config(args.slurm_config), forward_env=forward_env)
    with contextlib.redirect_stdout(sys.stderr):
        result = execute_launch(args.config, backend=backend, forward_env=forward_env)
    json.dump(result.model_dump(mode="json"), sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if result.state in {LaunchState.PREPARED, LaunchState.SUBMITTED, LaunchState.SUCCEEDED} else 1


if __name__ == "__main__":
    sys.exit(main())
