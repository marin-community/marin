# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print OpenBao Kubernetes objects as JSON for `helm upgrade -f` and `kubectl apply -f`.

The live `cw-us-east-02a` OpenBao objects were applied with the Helm CLI and
`kubectl`, not by `pulumi up` (the stack is not adopted yet). `helm-values` and
`manifests` print the objects that `OpenBaoStack` declares for the
`OpenBaoStackArgs` that `__main__.py` passes. `raft-prepare` prints the Job that
prepares the Raft directory of one control-plane node, and `raft-volume` prints
the `local` PersistentVolume of that node. Apply the volume only after the Job
completes, so that no PVC binds to a directory that the Job rejected:

    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py helm-values
    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py manifests
    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py raft-prepare --node <node>
    uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py raft-volume --node <node>
"""

import argparse
import json
from typing import Any

from openbao import (  # pyrefly: ignore[missing-import]
    ExistingRaftData,
    OpenBaoStackArgs,
    build_backup_service_account_manifest,
    build_openbao_helm_values,
    build_raft_backup_cronjob_manifest,
    build_raft_local_volume_manifest,
    build_raft_prepare_job_manifest,
    build_raft_storage_class_manifest,
)


def object_list(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"apiVersion": "v1", "kind": "List", "items": items}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="output", required=True)
    subparsers.add_parser("helm-values", help="values for `helm upgrade openbao -f`")
    subparsers.add_parser("manifests", help="Raft StorageClass, snapshot ServiceAccount, and snapshot CronJob")
    node_help = "control-plane node name (`kubernetes.io/hostname`)"
    raft_prepare = subparsers.add_parser("raft-prepare", help="Job that prepares one node's Raft directory")
    raft_prepare.add_argument("--node", required=True, help=node_help)
    raft_prepare.add_argument(
        "--existing-data",
        type=ExistingRaftData,
        choices=list(ExistingRaftData),
        default=ExistingRaftData.REJECT,
        help="`erase` deletes Raft data on the node; use it only when no PersistentVolume names the node",
    )
    raft_volume = subparsers.add_parser("raft-volume", help="one node's Raft PersistentVolume")
    raft_volume.add_argument("--node", required=True, help=node_help)
    args = parser.parse_args()

    stack_args = OpenBaoStackArgs()
    if args.output == "helm-values":
        output = build_openbao_helm_values(replicas=stack_args.replicas, raft_volume_size=stack_args.raft_volume_size)
    elif args.output == "manifests":
        output = object_list(
            [
                build_raft_storage_class_manifest(),
                build_backup_service_account_manifest(),
                build_raft_backup_cronjob_manifest(schedule=stack_args.backup_schedule),
            ]
        )
    elif args.output == "raft-prepare":
        output = build_raft_prepare_job_manifest(node=args.node, existing_data=args.existing_data)
    else:
        output = build_raft_local_volume_manifest(node=args.node, size=stack_args.raft_volume_size)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
