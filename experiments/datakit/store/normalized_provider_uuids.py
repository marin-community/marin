# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover retained provider UUIDs without treating normalized ordinals as source rows."""

import hashlib
import json
import sqlite3
import time
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store.metadata import SQLITE_QUERY_IDS

NATIVE_UUID_BINDING_SCHEMA = pa.schema(
    [
        pa.field("id", pa.binary(16), nullable=False),
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("normalized_row", pa.int64(), nullable=False),
        pa.field("normalized_branch", pa.string(), nullable=False),
    ]
)

NATIVE_UUID_LOCATOR_SCHEMA = pa.schema(
    [
        pa.field("id", pa.binary(16), nullable=False),
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("is_selected_main", pa.bool_(), nullable=False),
        pa.field("file_row_offset", pa.int64(), nullable=False),
    ]
)


class ProviderUuidIdentity(NamedTuple):
    document_id: bytes
    is_selected_main: bool


class ProviderUuidShard(NamedTuple):
    key: str
    bindings: pa.Table
    expected_digest: str
    expected_main_rows: int


def native_uuid_selected_id_set_digest(identities: Iterable[bytes]) -> str:
    """Bind UUID-derived coordinates to the complete expected canonical-ID set."""
    digest = hashlib.sha256(b"marin-native-uuid-selected-ids-v1\0")
    for identity in sorted(set(identities)):
        if len(identity) != 16:
            raise ValueError("Canonical document IDs must contain 16 bytes")
        digest.update(identity)
    return digest.hexdigest()


def _snapshot(info: dict) -> dict:
    return {key: str(info[key]) for key in ("size", "ETag", "etag", "version_id", "mtime") if key in info}


def _column_bytes(parquet: pq.ParquetFile, names: set[str]) -> int:
    if parquet.metadata.num_rows == 0:
        return 0
    if not names.issubset(parquet.schema_arrow.names):
        raise ValueError("Normalized data lacks a required retained identity column")
    return sum(
        parquet.metadata.row_group(group).column(column).total_compressed_size
        for group in range(parquet.metadata.num_row_groups)
        for column in range(parquet.metadata.row_group(group).num_columns)
        if parquet.metadata.row_group(group).column(column).path_in_schema in names
    )


def _row_group_column_bytes(group: pq.RowGroupMetaData, names: set[str]) -> int:
    return sum(
        group.column(column).total_compressed_size
        for column in range(group.num_columns)
        if group.column(column).path_in_schema in names
    )


def _may_contain_selected_id(group: pq.RowGroupMetaData, wanted: list[str]) -> bool:
    column = next(group.column(i) for i in range(group.num_columns) if group.column(i).path_in_schema == "id")
    statistics = column.statistics
    if statistics is None or not statistics.has_min_max:
        return True
    minimum, maximum = statistics.min, statistics.max
    if not isinstance(minimum, str) or not isinstance(maximum, str):
        return True
    position = bisect_left(wanted, minimum)
    return position < len(wanted) and wanted[position] <= maximum


def provider_identity_key(value: object) -> bytes:
    """Encode a retained UUID or signed 64-bit provider ID as a join key."""
    if type(value) is int and -(2**63) <= value < 2**63:
        return value.to_bytes(16, "big", signed=True)
    if isinstance(value, str) and value:
        if value.startswith("<urn:uuid:") and value.endswith(">"):
            value = value[10:-1]
        return UUID(value).bytes
    raise ValueError("Invalid retained provider identity")


def _bindings(ids: list[str], values: list, rows: list[int], branch: str) -> pa.Table:
    identities = [bytes.fromhex(identity) for identity in ids]
    if any(len(identity) != 16 for identity in identities):
        raise ValueError("Canonical document IDs must contain 16 bytes")
    return pa.Table.from_arrays(
        [
            pa.array(identities, type=pa.binary(16)),
            pa.array([provider_identity_key(value) for value in values], type=pa.binary(16)),
            pa.array(rows, type=pa.int64()),
            pa.array([branch] * len(ids), type=pa.string()),
        ],
        schema=NATIVE_UUID_BINDING_SCHEMA,
    )


def native_uuid_binding_digest(bindings: pa.Table) -> str:
    """Hash the ordered, fixed-width identity pairs and their normalized witnesses."""
    if not bindings.schema.equals(NATIVE_UUID_BINDING_SCHEMA):
        raise ValueError("Unexpected retained-UUID binding schema")
    digest = hashlib.sha256(b"marin-native-uuid-bindings-v1\0")
    for batch in bindings.to_batches(max_chunksize=8192):
        for row in batch.to_pylist():
            if row["normalized_branch"] not in {"main", "dups"}:
                raise ValueError("Unknown normalization output branch")
            digest.update(row["id"])
            digest.update(row["provider_uuid"])
            digest.update(row["normalized_row"].to_bytes(8, "little"))
            digest.update(b"M" if row["normalized_branch"] == "main" else b"D")
    return digest.hexdigest()


def read_normalized_provider_uuids(
    selected: pa.Table,
    normalized_path: str,
    duplicate_path: str,
    provider_uuid_field: str,
    *,
    expected_order_sha256: str,
    max_read_bytes: int,
) -> tuple[pa.Table, dict]:
    """Read UUIDs for a frozen selection, retaining exact-duplicate witnesses.

    Both normalization branches must exist, including an empty duplicate file.
    The budget covers compressed ID/UUID columns actually read, excluding footer/
    cache overhead. Duplicate IDs are checked before fetching their UUID columns.
    No document text is read. Callers separately pin the normalization
    artifact and verify that the named UUID field came from the original provider.
    These are intermediate identity bindings, not original-file row coordinates.
    """
    if provider_uuid_field == "id":
        raise ValueError("The normalized id is a canonical content ID, not a retained provider UUID")
    if not set(pc.unique(selected.column("normalized_shard")).to_pylist()) <= {normalized_path}:
        raise ValueError("Selection names another normalized shard")
    ordered = hashlib.sha256()
    selected_rows = selected.select(["id", "normalized_row"]).to_pylist()
    for row in selected_rows:
        ordered.update(json.dumps([row["id"], row["normalized_row"]], separators=(",", ":")).encode() + b"\n")
    if ordered.hexdigest() != expected_order_sha256:
        raise ValueError("Selection differs from its frozen occurrence order")
    main_fs, main_key = filesystem_for(normalized_path)
    dup_fs, dup_key = filesystem_for(duplicate_path)
    main_before = _snapshot(main_fs.info(main_key))
    dup_before = _snapshot(dup_fs.info(dup_key))
    columns = {"id", provider_uuid_field}
    with (
        main_fs.open(main_key, "rb", block_size=65536) as main_stream,
        dup_fs.open(dup_key, "rb", block_size=65536) as dup_stream,
    ):
        main = pq.ParquetFile(main_stream, pre_buffer=False)
        duplicates = pq.ParquetFile(dup_stream, pre_buffer=False)
        projected = _column_bytes(main, columns)
        all_identity_bytes = projected + _column_bytes(duplicates, columns)
        if projected > max_read_bytes:
            raise ValueError("Retained identity columns exceed the native-UUID read budget")
        normalized = main.read(columns=["id", provider_uuid_field], use_threads=False)
        positions = selected.column("normalized_row")
        ids_match = pc.all(pc.equal(pc.take(normalized.column("id"), positions), selected.column("id")))
        if len(selected) and not ids_match.as_py():
            raise ValueError("Selected normalized row positions do not reproduce their canonical IDs")
        parts = [
            _bindings(
                selected.column("id").to_pylist(),
                pc.take(normalized.column(provider_uuid_field), positions).to_pylist(),
                positions.to_pylist(),
                "main",
            )
        ]
        wanted = pc.unique(selected.column("id"))
        sorted_wanted = sorted(wanted.to_pylist())
        offset = 0
        skipped_groups = id_groups = uuid_groups = 0
        if duplicates.metadata.num_rows:
            for number in range(duplicates.metadata.num_row_groups):
                group = duplicates.metadata.row_group(number)
                if not _may_contain_selected_id(group, sorted_wanted):
                    skipped_groups += 1
                    offset += group.num_rows
                    continue
                id_bytes = _row_group_column_bytes(group, {"id"})
                if projected + id_bytes > max_read_bytes:
                    raise ValueError("Retained identity columns exceed the native-UUID read budget")
                projected += id_bytes
                id_groups += 1
                ids = duplicates.read_row_group(number, columns=["id"], use_threads=False).column("id")
                mask = pc.is_in(ids, value_set=wanted)
                indices = pc.indices_nonzero(mask)
                if len(indices):
                    uuid_bytes = _row_group_column_bytes(group, {provider_uuid_field})
                    if projected + uuid_bytes > max_read_bytes:
                        raise ValueError("Retained identity columns exceed the native-UUID read budget")
                    projected += uuid_bytes
                    uuid_groups += 1
                    values = duplicates.read_row_group(number, columns=[provider_uuid_field], use_threads=False).column(
                        provider_uuid_field
                    )
                    parts.append(
                        _bindings(
                            pc.take(ids, indices).to_pylist(),
                            pc.take(values, indices).to_pylist(),
                            [offset + index for index in indices.to_pylist()],
                            "dups",
                        )
                    )
                offset += group.num_rows
    if main_before != _snapshot(main_fs.info(main_key)) or dup_before != _snapshot(dup_fs.info(dup_key)):
        raise ValueError("Normalized identity inputs changed during the read")
    result = pa.concat_tables(parts)
    return result, {
        "scope": "selected_normalized_shard_native_uuids",
        "complete_shard_bindings": True,
        "complete_source": False,
        "full_cluster_complete": False,
        "selected_order_sha256": expected_order_sha256,
        "normalized_path": normalized_path,
        "duplicate_path": duplicate_path,
        "normalized_snapshot": main_before,
        "duplicate_snapshot": dup_before,
        "provider_uuid_field": provider_uuid_field,
        "selected_main_rows": selected.num_rows,
        "selected_duplicate_rows": result.num_rows - selected.num_rows,
        "projected_column_bytes": projected,
        "all_identity_column_bytes": all_identity_bytes,
        "duplicate_groups_skipped_by_statistics": skipped_groups,
        "duplicate_id_groups_read": id_groups,
        "duplicate_uuid_groups_read": uuid_groups,
        "ordered_bindings_sha256": native_uuid_binding_digest(result),
    }


def initialize_provider_uuid_index(path: str, binding_sha256: str) -> None:
    """Create one source's packed UUID-to-canonical-ID index."""
    if Path(path).exists():
        raise FileExistsError(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA user_version=2;"
            "CREATE TABLE catalog (binding TEXT PRIMARY KEY) WITHOUT ROWID;"
            "CREATE TABLE records (provider_uuid BLOB PRIMARY KEY, id BLOB NOT NULL, "
            "is_main INTEGER NOT NULL) WITHOUT ROWID;"
            "CREATE TABLE shards (key TEXT PRIMARY KEY,digest TEXT NOT NULL,main_rows INTEGER NOT NULL,"
            "duplicate_rows INTEGER NOT NULL) WITHOUT ROWID;"
        )
        connection.execute("INSERT INTO catalog VALUES (?)", (binding_sha256,))
        connection.commit()


def _uuid_connection(path: str, binding_sha256: str) -> sqlite3.Connection:
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True)
    connection.execute("PRAGMA cache_size=-65536")
    if connection.execute("PRAGMA user_version").fetchone() != (2,):
        connection.close()
        raise ValueError("Provider UUID index lacks the selected-main identity layout")
    if connection.execute("SELECT binding FROM catalog").fetchall() != [(binding_sha256,)]:
        connection.close()
        raise ValueError("Provider UUID index belongs to another frozen source binding")
    return connection


def append_provider_uuid_bindings(
    path: str,
    binding_sha256: str,
    shard_key: str,
    bindings: pa.Table,
    *,
    expected_digest: str,
    expected_main_rows: int,
) -> dict:
    """Atomically append a checked shard; conflicting provider UUIDs roll back."""
    if native_uuid_binding_digest(bindings) != expected_digest:
        raise ValueError("UUID binding contents differ from their completion proof")
    main_rows = pc.sum(pc.equal(bindings.column("normalized_branch"), "main")).as_py() or 0
    if main_rows != expected_main_rows:
        raise ValueError("UUID binding main rows differ from the frozen selection")
    counts = (expected_digest, main_rows, bindings.num_rows - main_rows)
    with closing(_uuid_connection(path, binding_sha256)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute(
            "SELECT digest,main_rows,duplicate_rows FROM shards WHERE key=?", (shard_key,)
        ).fetchone()
        if previous is not None:
            if previous != counts:
                raise ValueError("An already indexed normalized shard has different bindings")
            return {"already_indexed": True, "main_rows": main_rows}
        try:
            # Visit adjacent B-tree keys together instead of dirtying random pages
            # throughout a multi-gigabyte index for every normalized shard.
            ordered = bindings.select(["provider_uuid", "id", "normalized_branch"]).sort_by(
                [("provider_uuid", "ascending")]
            )
            _insert_provider_uuid_records(connection, ordered)
        except sqlite3.IntegrityError as error:
            raise ValueError("A provider UUID identifies conflicting canonical document IDs") from error
        connection.execute("INSERT INTO shards VALUES (?,?,?,?)", (shard_key, *counts))
    return {"already_indexed": False, "main_rows": main_rows}


def _insert_provider_uuid_records(connection: sqlite3.Connection, bindings: pa.Table) -> None:
    for batch in bindings.to_batches(max_chunksize=8192):
        connection.executemany(
            "INSERT INTO records VALUES (?,?,?) ON CONFLICT(provider_uuid) DO UPDATE SET id="
            "CASE WHEN records.id=excluded.id THEN records.id ELSE NULL END, "
            "is_main=MAX(records.is_main,excluded.is_main)",
            ((row["provider_uuid"], row["id"], row["normalized_branch"] == "main") for row in batch.to_pylist()),
        )


def append_provider_uuid_binding_group(
    path: str,
    binding_sha256: str,
    shards: Sequence[ProviderUuidShard],
    *,
    max_group_rows: int,
    transaction_rows: int,
    work_deadline: float,
) -> dict:
    """Sort several verified shards together and checkpoint bounded insert groups.

    UUID ordering improves locality across shard boundaries. The row cap bounds
    the Arrow sort; transaction limits bound the WAL. A stopped or interrupted
    group retains committed records and its position, but no shard completion
    marker appears until the entire group commits. Resume requires the same
    ordered shard identities and binding digests.
    """
    if not shards or transaction_rows <= 0 or sum(s.bindings.num_rows for s in shards) > max_group_rows:
        raise ValueError("UUID binding group exceeds its explicit row limits")
    if len({s.key for s in shards}) != len(shards):
        raise ValueError("UUID binding group repeats a normalized shard")
    counts = []
    for shard in shards:
        if native_uuid_binding_digest(shard.bindings) != shard.expected_digest:
            raise ValueError("UUID binding contents differ from their completion proof")
        main = pc.sum(pc.equal(shard.bindings.column("normalized_branch"), "main")).as_py() or 0
        if main != shard.expected_main_rows:
            raise ValueError("UUID binding main rows differ from the frozen selection")
        counts.append((shard.key, shard.expected_digest, main, shard.bindings.num_rows - main))
    group_key = hashlib.sha256(b"marin-uuid-sorted-group-v1\0" + json.dumps(counts).encode()).hexdigest()
    ordered = pa.concat_tables([s.bindings for s in shards]).sort_by(
        [(name, "ascending") for name in ["provider_uuid", "id", "normalized_branch", "normalized_row"]]
    )
    with closing(_uuid_connection(path, binding_sha256)) as connection:
        previous = [
            connection.execute("SELECT digest,main_rows,duplicate_rows FROM shards WHERE key=?", (s.key,)).fetchone()
            for s in shards
        ]
        if any(p is not None for p in previous):
            if previous != [c[1:] for c in counts]:
                raise ValueError("UUID group mixes completed or changed shard bindings")
            return {"complete_group": True, "already_indexed": True, "processed_rows": ordered.num_rows}
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS uuid_group_progress (key TEXT PRIMARY KEY,rows INTEGER NOT NULL,"
                "processed_rows INTEGER NOT NULL) WITHOUT ROWID"
            )
            pending = connection.execute("SELECT key,rows,processed_rows FROM uuid_group_progress").fetchall()
            if pending:
                if len(pending) != 1 or pending[0][:2] != (group_key, ordered.num_rows):
                    raise ValueError("Unfinished UUID group belongs to different input bindings")
                processed = pending[0][2]
                if not 0 <= processed <= ordered.num_rows:
                    raise ValueError("Unfinished UUID group has an invalid committed position")
            else:
                processed = 0
                connection.execute("INSERT INTO uuid_group_progress VALUES (?,?,0)", (group_key, ordered.num_rows))
        while processed < ordered.num_rows:
            if time.monotonic() >= work_deadline:
                return {"complete_group": False, "already_indexed": False, "processed_rows": processed}
            group = ordered.slice(processed, transaction_rows)
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    _insert_provider_uuid_records(connection, group)
                    processed += group.num_rows
                    connection.execute(
                        "UPDATE uuid_group_progress SET processed_rows=? WHERE key=?", (processed, group_key)
                    )
            except sqlite3.IntegrityError as error:
                raise ValueError("Provider UUID group insert failed; current transaction rolled back") from error
            if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Provider UUID index WAL checkpoint was blocked")
        with connection:
            connection.executemany("INSERT INTO shards VALUES (?,?,?,?)", counts)
            connection.execute("DELETE FROM uuid_group_progress WHERE key=?", (group_key,))
    return {"complete_group": True, "already_indexed": False, "processed_rows": processed}


def lookup_provider_uuid_identities(
    path: str, binding_sha256: str, provider_uuids: Sequence[bytes]
) -> dict[bytes, ProviderUuidIdentity]:
    """Distinguish the selected main record from content-duplicate provider records."""
    with closing(_uuid_connection(path, binding_sha256)) as connection:
        return _lookup_provider_uuid_identities(connection, provider_uuids)


def _lookup_provider_uuid_identities(
    connection: sqlite3.Connection, provider_uuids: Sequence[bytes]
) -> dict[bytes, ProviderUuidIdentity]:
    values = list(dict.fromkeys(provider_uuids))
    result: dict[bytes, ProviderUuidIdentity] = {}
    for start in range(0, len(values), SQLITE_QUERY_IDS):
        batch = values[start : start + SQLITE_QUERY_IDS]
        for provider_uuid, identity, is_main in connection.execute(
            f"SELECT provider_uuid,id,is_main FROM records WHERE provider_uuid IN ({','.join('?' for _ in batch)})",
            batch,
        ):
            result[provider_uuid] = ProviderUuidIdentity(identity, bool(is_main))
    return result


def summarize_provider_uuid_index(path: str, binding_sha256: str) -> dict:
    with closing(_uuid_connection(path, binding_sha256)) as connection:
        count, main_uuids = connection.execute("SELECT COUNT(*),COALESCE(SUM(is_main),0) FROM records").fetchone()
        shards, main, duplicates = connection.execute(
            "SELECT COUNT(*),COALESCE(SUM(main_rows),0),COALESCE(SUM(duplicate_rows),0) FROM shards"
        ).fetchone()
    return {
        "provider_uuids": count,
        "main_provider_uuids": main_uuids,
        "indexed_shards": shards,
        "selected_main_rows": main,
        "duplicate_rows": duplicates,
    }


def project_provider_uuid_locators(
    provider_path: str,
    provider_uuid_field: str,
    index_path: str,
    binding_sha256: str,
    output_path: str,
    *,
    expected_provider_rows: int,
    max_read_bytes: int,
    max_sort_rows: int,
) -> dict:
    """Recover physical original rows by reading only the provider UUID column.

    Binary UUIDs and physical offsets are sorted within the explicit row cap
    before querying the index. Output rows return to physical order and retain
    every matching row, including exact content duplicates. This proves native
    identity linkage, not text-hash equality.
    Callers must bind the provider path/revision to the original source manifest
    and validate the full index and expected coverage before publishing a source.
    Partial or failed scans leave no output file.
    """
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError(output_path)
    if expected_provider_rows > max_sort_rows:
        raise ValueError("Original provider rows exceed the UUID sort memory budget")
    fs, key = filesystem_for(provider_path)
    before = _snapshot(fs.info(key))
    offset = matches = main_matches = 0
    identities: set[bytes] = set()
    try:
        with (
            closing(_uuid_connection(index_path, binding_sha256)) as connection,
            fs.open(key, "rb", block_size=65536) as stream,
        ):
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            if parquet.metadata.num_rows != expected_provider_rows:
                raise ValueError("Original provider row count differs from its source manifest")
            projected = _column_bytes(parquet, {provider_uuid_field})
            if projected > max_read_bytes:
                raise ValueError("Original provider UUID column exceeds its read budget")
            parts = []
            input_schema = pa.schema([("provider_uuid", pa.binary(16)), ("file_row_offset", pa.int64())])
            for batch in parquet.iter_batches(columns=[provider_uuid_field], batch_size=8192, use_threads=False):
                values = batch.column(0).to_pylist()
                parts.append(
                    pa.Table.from_arrays(
                        [
                            pa.array([provider_identity_key(value) for value in values], type=pa.binary(16)),
                            pa.array(range(offset, offset + batch.num_rows), type=pa.int64()),
                        ],
                        schema=input_schema,
                    )
                )
                offset += batch.num_rows
            inputs = pa.concat_tables(parts) if parts else pa.Table.from_batches([], schema=input_schema)
            ordered = inputs.sort_by([("provider_uuid", "ascending"), ("file_row_offset", "ascending")])
            del parts, inputs
            outputs = []
            for batch in ordered.to_batches(max_chunksize=8192):
                records = batch.to_pylist()
                found = _lookup_provider_uuid_identities(connection, [row["provider_uuid"] for row in records])
                rows = []
                for row in records:
                    uuid = row["provider_uuid"]
                    if uuid not in found:
                        continue
                    identity, is_main = found[uuid]
                    identities.add(identity)
                    main_matches += is_main
                    rows.append(
                        {
                            "id": identity,
                            "provider_uuid": uuid,
                            "is_selected_main": is_main,
                            "file_row_offset": row["file_row_offset"],
                        }
                    )
                if rows:
                    outputs.append(pa.Table.from_pylist(rows, schema=NATIVE_UUID_LOCATOR_SCHEMA))
                matches += len(rows)
            result = (
                pa.concat_tables(outputs) if outputs else pa.Table.from_batches([], schema=NATIVE_UUID_LOCATOR_SCHEMA)
            )
            result = result.sort_by([("file_row_offset", "ascending")])
            del outputs
            pq.write_table(result, destination, compression="zstd", row_group_size=8192)
        if offset != expected_provider_rows or before != _snapshot(fs.info(key)):
            raise ValueError("Original provider input changed during the UUID projection")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {
        "proof_type": "retained_provider_uuid",
        "complete_provider_file": True,
        "complete_source": False,
        "full_cluster_complete": False,
        "binding_sha256": binding_sha256,
        "provider_path": provider_path,
        "provider_snapshot": before,
        "provider_uuid_field": provider_uuid_field,
        "provider_rows": offset,
        "matching_provider_rows": matches,
        "selected_main_provider_rows": main_matches,
        "distinct_selected_ids": len(identities),
        "selected_id_set_sha256": native_uuid_selected_id_set_digest(identities),
        "projected_column_bytes": projected,
        "uuid_lookup_order": "provider_uuid_then_physical_offset",
        "text_read": False,
    }
