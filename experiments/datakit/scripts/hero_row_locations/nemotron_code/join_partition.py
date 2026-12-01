# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join one verified UUID partition while retaining all physical witnesses."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

PARTITIONS = 64
OCCURRENCE = ["ledger_index", "normalized_row", "id", "quality_bucket"]
BINDING_FIELDS = {
    "provider_uuid": pa.binary(16),
    "id": pa.binary(16),
    "ledger_index": pa.int32(),
    "normalized_row": pa.int64(),
    "quality_bucket": pa.int32(),
    "is_main": pa.bool_(),
}
PROVIDER_FIELDS = {
    "provider_uuid": pa.binary(16),
    "file_index": pa.int32(),
    "file_row": pa.int64(),
}


def audit_partition(output: pa.Table, bindings: pa.Table, provider: pa.Table, partition: int) -> dict:
    """Prove each output is licensed by both inputs and every witness survived."""
    binding_keys = list(BINDING_FIELDS)
    provider_keys = list(PROVIDER_FIELDS)
    output_keys = [*binding_keys, "file_index", "file_row"]
    if set(output.column_names) != set(output_keys) or any(output[name].null_count for name in output_keys):
        raise ValueError("Audited output is missing a required value")
    output_bindings = output.group_by(binding_keys).aggregate([])
    if (
        output_bindings.num_rows != bindings.num_rows
        or output_bindings.join(bindings, keys=binding_keys, join_type="left anti").num_rows
    ):
        raise ValueError("Audited output has missing or unbound selected identities")
    output_coordinates = output.group_by(provider_keys).aggregate([])
    if output_coordinates.join(provider, keys=provider_keys, join_type="left anti").num_rows:
        raise ValueError("Audited output has an unbound original coordinate")
    if output.group_by(output_keys).aggregate([]).num_rows != output.num_rows:
        raise ValueError("Audited output repeats a physical witness")
    expected = bindings.group_by("provider_uuid").aggregate([("id", "count")])
    physical = provider.group_by("provider_uuid").aggregate([("file_row", "count")])
    counts = expected.join(physical, keys="provider_uuid")
    expected_rows = pc.sum(pc.multiply_checked(counts["id_count"], counts["file_row_count"])).as_py() or 0
    if counts.num_rows != expected.num_rows or output.num_rows != expected_rows:
        raise ValueError("Audited output drops an original main or alternate witness")
    return summarize_partition(output, bindings, partition)


def summarize_partition(output: pa.Table, bindings: pa.Table, partition: int) -> dict:
    """Count selected occurrences independently of physical witness multiplicity."""
    mains = bindings.filter(bindings["is_main"])
    matched_main = output.filter(output["is_main"])
    main_locations = matched_main.group_by(OCCURRENCE).aggregate([("file_row", "count")])
    if main_locations.num_rows != mains.num_rows:
        raise ValueError("Main witness counts differ after the join")
    bucket_counts = main_locations.group_by("quality_bucket").aggregate([("id", "count")])
    return {
        "partition": partition,
        "selected_main_occurrences": mains.num_rows,
        "main_physical_witnesses": matched_main.num_rows,
        "main_occurrences_with_multiple_physical_witnesses": (
            pc.sum(pc.greater(main_locations["file_row_count"], 1)).as_py() or 0
        ),
        "alternate_bindings": bindings.num_rows - mains.num_rows,
        "alternate_physical_witnesses": output.num_rows - matched_main.num_rows,
        "quality_counts": {str(row["quality_bucket"]): row["id_count"] for row in bucket_counts.to_pylist()},
    }


def validate_partition(table: pa.Table, fields: dict[str, pa.DataType], partition: int) -> None:
    """Require typed complete columns and the exact UUID partition."""
    if list(fields) != table.column_names:
        raise ValueError("Unexpected partition columns")
    for name, dtype in fields.items():
        if table[name].type != dtype or table[name].null_count:
            raise ValueError(f"Invalid or missing value in {name}")
    for chunk in table["provider_uuid"].chunks:
        if len(chunk):
            offset = 16 * chunk.offset
            raw = np.frombuffer(chunk.buffers()[1], dtype=np.uint8)
            first_byte = raw[offset : offset + 16 * len(chunk) : 16]
            if np.any(first_byte % PARTITIONS != partition):
                raise ValueError("UUID appears in the wrong partition")


def join_partition(
    bindings: pa.Table, provider: pa.Table, partition: int, provider_row_counts: list[int]
) -> tuple[pa.Table, dict]:
    """Join frozen occurrence bindings to original coordinates without collapsing duplicates."""
    if not 0 <= partition < PARTITIONS:
        raise ValueError("Partition index is out of range")
    validate_partition(bindings, BINDING_FIELDS, partition)
    validate_partition(provider, PROVIDER_FIELDS, partition)

    if provider.num_rows:
        file_indices = provider["file_index"].to_numpy()
        rows = provider["file_row"].to_numpy()
        if np.any((file_indices < 0) | (file_indices >= len(provider_row_counts))):
            raise ValueError("Physical provider file outside the pinned manifest")
        if np.any((rows < 0) | (rows >= np.asarray(provider_row_counts)[file_indices])):
            raise ValueError("Physical provider row outside the pinned file")
        if provider.group_by(["file_index", "file_row"]).aggregate([]).num_rows != provider.num_rows:
            raise ValueError("Provider partition repeats a physical coordinate")
    if bindings.group_by(list(BINDING_FIELDS)).aggregate([]).num_rows != bindings.num_rows:
        raise ValueError("The frozen index repeats a binding")
    identities = bindings.group_by("provider_uuid").aggregate([("id", "count_distinct")])
    if np.any(identities["id_count_distinct"].to_numpy() != 1):
        raise ValueError("A retained UUID binds multiple canonical IDs")

    mains = bindings.filter(bindings["is_main"])
    if mains.group_by(OCCURRENCE).aggregate([]).num_rows != mains.num_rows:
        raise ValueError("Frozen occurrence has multiple main UUID bindings")
    joined = bindings.join(provider, keys="provider_uuid", join_type="left outer")
    if joined["file_index"].null_count:
        raise ValueError("A frozen main or alternate UUID has no original provider witness")
    order = [(key, "ascending") for key in [*OCCURRENCE, "file_index", "file_row", "provider_uuid"]]
    return joined.sort_by(order), summarize_partition(joined, bindings, partition)
