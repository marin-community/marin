# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the OpenBao Helm values or the Raft snapshot manifests as JSON.

The live `cw-us-east-02a` OpenBao objects were applied with the Helm CLI and
`kubectl`, not by `pulumi up` (the stack is not adopted yet). This prints the
objects that `OpenBaoStack` declares for the `OpenBaoStackArgs` that
`__main__.py` passes, for `helm upgrade -f` and `kubectl apply -f`:

    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py helm-values
    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py snapshot-manifests
"""

import argparse
import json

from openbao import (  # pyrefly: ignore[missing-import]
    OpenBaoStackArgs,
    build_backup_service_account_manifest,
    build_openbao_helm_values,
    build_raft_backup_cronjob_manifest,
)


def snapshot_manifests(args: OpenBaoStackArgs) -> dict:
    """Return the snapshot ServiceAccount and CronJob as one `v1 List`."""
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [
            build_backup_service_account_manifest(),
            build_raft_backup_cronjob_manifest(schedule=args.backup_schedule),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="output", required=True)
    subparsers.add_parser("helm-values", help="values for `helm upgrade openbao -f`")
    subparsers.add_parser("snapshot-manifests", help="ServiceAccount and CronJob for `kubectl apply -f`")
    output = parser.parse_args().output

    stack_args = OpenBaoStackArgs()
    if output == "helm-values":
        values = build_openbao_helm_values(
            replicas=stack_args.replicas, raft_data_size_limit=stack_args.raft_data_size_limit
        )
        print(json.dumps(values, indent=2))
        return
    print(json.dumps(snapshot_manifests(stack_args), indent=2))


if __name__ == "__main__":
    main()
