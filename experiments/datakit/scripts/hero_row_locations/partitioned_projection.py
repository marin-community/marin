# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write digest-pinned projection parts across a group of original files."""

from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import require, upload_content

PART_ROW_GROUP_ROWS = 65_536


def partition_tables(table: pa.Table, key_column: str, partitions: int) -> Iterator[tuple[int, pa.Table]]:
    """Group complete, fixed-size binary identities using the key's first byte."""
    column = table[key_column]
    require(
        0 < partitions <= 256 and pa.types.is_fixed_size_binary(column.type) and column.null_count == 0,
        "Projection needs complete fixed-size binary partition keys",
    )
    if not len(table):
        return
    width = column.type.byte_width
    first_bytes = np.concatenate(
        [
            np.frombuffer(chunk.buffers()[1], dtype=np.uint8, count=len(chunk) * width, offset=chunk.offset * width)[
                ::width
            ]
            for chunk in column.chunks
            if len(chunk)
        ]
    )
    buckets = first_bytes.astype(np.int16) % partitions
    order = np.argsort(buckets, kind="stable")
    ordered = table.take(pa.array(order))
    start = 0
    for partition, count in enumerate(np.bincount(buckets, minlength=partitions).tolist()):
        if count:
            yield partition, ordered.slice(start, count)
            start += count


def write_partitioned_tables(
    tables: Iterable[pa.Table],
    work: Path,
    output_root: str,
    *,
    schema: pa.Schema,
    key_column: str,
    partitions: int,
    max_part_bytes: int,
) -> dict[str, dict]:
    """Write one bounded Parquet artifact per nonempty partition for this task."""
    counts: dict[int, int] = {}
    writers: dict[int, pq.ParquetWriter] = {}
    with ExitStack() as stack:
        for table in tables:
            require(table.schema.equals(schema), "Projected rows changed schema")
            for index, part in partition_tables(table, key_column, partitions):
                if index not in writers:
                    writers[index] = stack.enter_context(
                        pq.ParquetWriter(work / f"part-{index:03d}.parquet", schema, compression="zstd")
                    )
                    counts[index] = 0
                writers[index].write_table(part, row_group_size=PART_ROW_GROUP_ROWS)
                counts[index] += len(part)
    refs = {}
    for index, count in sorted(counts.items()):
        part_path = work / f"part-{index:03d}.parquet"
        refs[str(index)] = {
            **upload_content(part_path, f"{output_root}/partition={index:03d}", part_path.name, max_part_bytes),
            "rows": count,
        }
    return refs
