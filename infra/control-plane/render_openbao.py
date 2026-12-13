# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the OpenBao Helm values or the Raft snapshot manifests as JSON.

The live `cw-us-east-02a` OpenBao objects were applied with the Helm CLI and
`kubectl`, not by `pulumi up` (the stack is not adopted yet). This prints the
objects that `OpenBaoStack` declares, for `helm upgrade -f` and `kubectl apply -f`:

    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py helm-values
    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py \\
        snapshot-manifests --stack cw-us-east-02a
"""

import argparse
import json
from pathlib import Path

import yaml
from openbao import (  # pyrefly: ignore[missing-import]
    OpenBaoStackArgs,
    build_backup_service_account_manifest,
    build_openbao_helm_values,
    build_raft_backup_cronjob_manifest,
)

CONTROL_PLANE_DIR = Path(__file__).resolve().parent
CONFIG_PREFIX = "marin-control-plane:"


def stack_openbao_args(stack: str) -> OpenBaoStackArgs:
    """Read the snapshot destination from `Pulumi.<stack>.yaml`."""
    config = yaml.safe_load((CONTROL_PLANE_DIR / f"Pulumi.{stack}.yaml").read_text())["config"]
    return OpenBaoStackArgs(
        r2_endpoint=config[f"{CONFIG_PREFIX}r2Endpoint"],
        r2_snapshot_bucket=config[f"{CONFIG_PREFIX}r2SnapshotBucket"],
        r2_snapshot_prefix=config[f"{CONFIG_PREFIX}r2SnapshotPrefix"],
    )


def snapshot_manifests(args: OpenBaoStackArgs) -> dict:
    """Return the snapshot ServiceAccount and CronJob as one `v1 List`."""
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [
            build_backup_service_account_manifest(),
            build_raft_backup_cronjob_manifest(
                s3_endpoint=args.r2_endpoint,
                snapshot_s3_uri=args.snapshot_s3_uri,
                schedule=args.backup_schedule,
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="output", required=True)
    subparsers.add_parser("helm-values", help="values for `helm upgrade openbao -f`")
    manifests = subparsers.add_parser("snapshot-manifests", help="ServiceAccount and CronJob for `kubectl apply -f`")
    manifests.add_argument("--stack", required=True, help="Pulumi stack whose config names the snapshot bucket")
    args = parser.parse_args()

    if args.output == "helm-values":
        print(json.dumps(build_openbao_helm_values(), indent=2))
        return
    print(json.dumps(snapshot_manifests(stack_openbao_args(args.stack)), indent=2))


if __name__ == "__main__":
    main()
