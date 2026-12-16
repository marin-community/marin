# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read and write versioned Big Mochi drop lists.

A drop list is a `task_spec` parquet table in an immutable version folder, beside a manifest that
records its base version, the builder and commit that wrote it, and the drops it added.
"""

import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
from levanter.infra.cli_helpers import get_git_commit
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.selection import TASK_SPEC_COLUMN

DROPS_FILENAME = "drops.parquet"
MANIFEST_FILENAME = "manifest.json"


def empty_drop_list() -> pa.Table:
    return pa.table({TASK_SPEC_COLUMN: pa.array([], pa.string())})


def read_drop_list(version_dir: StoragePath) -> pa.Table:
    return pq.read_table(io.BytesIO((version_dir / DROPS_FILENAME).read_bytes()))


def dropped_ids(table: pa.Table) -> set[str]:
    return {json.loads(spec)["id"] for spec in table.column(TASK_SPEC_COLUMN).to_pylist()}


def append_specs(base: pa.Table, specs: list[str]) -> pa.Table:
    new_rows = pa.table({TASK_SPEC_COLUMN: pa.array(specs, pa.string())})
    return pa.concat_tables([base, new_rows.cast(base.schema)])


def write_drop_version(
    new_dir: StoragePath,
    table: pa.Table,
    *,
    base_dir: StoragePath | None,
    base_rows: int,
    builder: str,
    commit: str | None,
    details: dict,
) -> None:
    """Write `table` and its manifest to `new_dir`, which must not exist yet."""
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    manifest = {
        "base": None if base_dir is None else str(base_dir / DROPS_FILENAME),
        "base_rows": base_rows,
        "rows": table.num_rows,
        "builder": builder,
        "commit": commit or get_git_commit(),
        **details,
    }
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    (new_dir / DROPS_FILENAME).write_bytes(buffer.getvalue())
    (new_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2))
