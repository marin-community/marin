# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task/runtime contract every review lane hashes into its reviewer requests.

The full-QC lane's input indexer (the retained-remainder contracts parquet over
a frozen population) walks the census family's population reader and lands with
that family's port; the SAMPLE lane needs only the contract itself.
"""

from taskcompendium.identity import canonical_sha256, task_spec_sha256
from taskcompendium.models import TaskSpec


def task_contract(task: TaskSpec, runtime: dict) -> dict[str, str]:
    return {
        "task_id": task.id,
        "task_sha256": task_spec_sha256(task),
        "runtime_sha256": canonical_sha256(runtime),
    }
