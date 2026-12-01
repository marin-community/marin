# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Index verified original-row candidates without storing repeated catalog JSON."""

import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store.metadata import SQLITE_QUERY_IDS
from experiments.datakit.store.normalized_provider_uuids import NATIVE_UUID_LOCATOR_SCHEMA
from experiments.datakit.store.upstream_locators import SourceManifest, locate_file_row, validate_locator_mapping

INDEX_CACHE_KIB = 262144


def compare_native_locators_with_text_index(
    native_path: str,
    reference_path: str,
    manifest: SourceManifest,
    provider_path: str,
    *,
    expected_matches: int,
    expected_native_sha256: str,
    expected_reference_sha256: str,
    max_native_bytes: int,
    max_reference_bytes: int,
) -> dict:
    """Compare every native physical witness with a pinned text-replay index.

    The reference must cover exactly one provider file with one output per row.
    This gate compares complete coordinate sets, including duplicate witnesses;
    matching counts or sampled coordinates alone cannot pass it.
    """
    reference = Path(reference_path)
    if reference.stat().st_size > max_reference_bytes:
        raise ValueError("Text-replay index exceeds its comparison read budget")
    digest = hashlib.sha256()
    with reference.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    if digest.hexdigest() != expected_reference_sha256:
        raise ValueError("Text-replay index bytes differ from their completion proof")
    fs, key = filesystem_for(native_path)
    if fs.size(key) > max_native_bytes:
        raise ValueError("Native locators exceed their comparison read budget")
    with fs.open(key, "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != expected_native_sha256:
        raise ValueError("Native locator bytes differ from their completion proof")
    parquet = pq.ParquetFile(pa.BufferReader(data))
    if not parquet.schema_arrow.equals(NATIVE_UUID_LOCATOR_SCHEMA) or parquet.metadata.num_rows != expected_matches:
        raise ValueError("Native locator schema or matching count differs from the frozen reference")
    file_index = next(i for i, file in enumerate(manifest.files) if file.path == provider_path)
    with tempfile.TemporaryDirectory() as temporary:
        local = Path(temporary) / "comparison.sqlite"
        with closing(sqlite3.connect(local.as_uri() + "?mode=rwc", uri=True)) as connection, connection:
            connection.execute(f"PRAGMA cache_size=-{INDEX_CACHE_KIB}")
            connection.execute("ATTACH DATABASE ? AS replay", (reference.resolve().as_uri() + "?mode=ro",))
            if connection.execute("SELECT sha256 FROM replay.catalog").fetchall() != [(manifest.sha256,)]:
                raise ValueError("Text-replay reference belongs to another source manifest")
            if connection.execute(
                "SELECT 1 FROM replay.documents WHERE text_sha256 IS NULL OR length(text_sha256)!=32 LIMIT 1"
            ).fetchone():
                raise ValueError("Reference lacks text-hash evidence")
            for table in ("documents", "alternatives"):
                if connection.execute(
                    f"SELECT 1 FROM replay.{table} WHERE file_index!=? OR output_index!=0 LIMIT 1", (file_index,)
                ).fetchone():
                    raise ValueError("Reference must cover only the requested one-output provider file")
            reference_rows = connection.execute(
                "SELECT (SELECT COUNT(*) FROM replay.documents)+(SELECT COUNT(*) FROM replay.alternatives)"
            ).fetchone()[0]
            if reference_rows != expected_matches:
                raise ValueError("Text-replay matching count differs from its frozen proof")
            connection.execute(
                "CREATE TABLE observed (id BLOB NOT NULL,file_row INTEGER NOT NULL,"
                "PRIMARY KEY(id,file_row)) WITHOUT ROWID"
            )
            for batch in parquet.iter_batches(columns=["id", "file_row_offset"], batch_size=8192):
                connection.executemany(
                    "INSERT INTO observed VALUES (?,?)",
                    ((row["id"], row["file_row_offset"]) for row in batch.to_pylist()),
                )
            mismatch = connection.execute(
                "WITH expected AS (SELECT id,file_row FROM replay.documents UNION ALL "
                "SELECT id,file_row FROM replay.alternatives) "
                "SELECT id,file_row FROM expected EXCEPT SELECT id,file_row FROM observed LIMIT 1"
            ).fetchone()
            if mismatch is not None:
                raise ValueError("Native and text-replay physical coordinate sets differ")
    return {
        "complete_file_comparison": True,
        "matching_physical_witnesses": expected_matches,
        "native_sha256": expected_native_sha256,
        "reference_sha256": expected_reference_sha256,
        "source_manifest_sha256": manifest.sha256,
        "provider_path": provider_path,
        "complete_source": False,
        "full_cluster_complete": False,
    }


def initialize_native_source_locator_index(path: str, manifest: SourceManifest, binding_sha256: str) -> None:
    """Create a native-identity index without inventing a text hash."""
    if Path(path).exists():
        raise FileExistsError(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
            "CREATE TABLE catalog (sha256 TEXT PRIMARY KEY) WITHOUT ROWID;"
            "CREATE TABLE native_binding (sha256 TEXT PRIMARY KEY) WITHOUT ROWID;"
            "CREATE TABLE documents (id BLOB PRIMARY KEY, file_index INTEGER NOT NULL, file_row INTEGER NOT NULL, "
            "output_index INTEGER NOT NULL, is_main INTEGER NOT NULL, match_count INTEGER NOT NULL) WITHOUT ROWID;"
            "CREATE TABLE alternatives (id BLOB NOT NULL REFERENCES documents(id), file_index INTEGER NOT NULL, "
            "file_row INTEGER NOT NULL, output_index INTEGER NOT NULL, is_main INTEGER NOT NULL, "
            "PRIMARY KEY(id,file_index,file_row,output_index)) WITHOUT ROWID;"
            "CREATE TABLE chunks (path TEXT PRIMARY KEY, digest TEXT NOT NULL, rows INTEGER NOT NULL) WITHOUT ROWID;"
            "CREATE TABLE native_progress (path TEXT PRIMARY KEY,digest TEXT NOT NULL,rows INTEGER NOT NULL,"
            "sort_sha TEXT NOT NULL,processed_rows INTEGER NOT NULL) WITHOUT ROWID;"
        )
        connection.execute("INSERT INTO catalog VALUES (?)", (manifest.sha256,))
        connection.execute("INSERT INTO native_binding VALUES (?)", (binding_sha256,))
        connection.commit()


def append_native_source_locator_file(
    path: str, manifest: SourceManifest, proof: dict, *, max_file_bytes: int, transaction_rows: int
) -> dict:
    """Index a complete UUID projection with bounded, resumable transactions.

    Validate the full file before writing. Each committed group records its
    sorted-row position and truncates the WAL. Interrupted files resume from that
    position; a file completion marker appears only after every group commits.
    The selected main identity is preferred and all physical alternatives survive.
    """
    if transaction_rows <= 0:
        raise ValueError("Native index transaction row limit must be positive")
    if proof["source_manifest_sha256"] != manifest.sha256:
        raise ValueError("Native locator proof belongs to another source manifest")
    if not proof["complete_provider_file"] or proof["proof_type"] != "retained_provider_uuid":
        raise ValueError("Native locator file has no complete identity proof")
    file_index = next(i for i, file in enumerate(manifest.files) if file.path == proof["provider_path"])
    if manifest.files[file_index].num_rows != proof["provider_rows"]:
        raise ValueError("Native provider row count differs from its source manifest")
    with _locator_connection(path, manifest) as connection:
        if connection.execute("SELECT sha256 FROM native_binding").fetchall() != [(proof["binding_sha256"],)]:
            raise ValueError("Native locator file belongs to another frozen UUID binding")
        expected = (proof["matches_sha256"], proof["matching_provider_rows"])
        previous = connection.execute("SELECT digest,rows FROM chunks WHERE path=?", (proof["matches"],)).fetchone()
        if previous is not None:
            if previous != expected:
                raise ValueError("Already indexed native file has different content")
            return {"already_indexed": True, "rows": previous[1]}
        fs, key = filesystem_for(proof["matches"])
        if fs.size(key) > max_file_bytes:
            raise ValueError("Native locator file exceeds its index read budget")
        with fs.open(key, "rb") as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != proof["matches_sha256"]:
            raise ValueError("Native locator bytes differ from their completion proof")
        parquet = pq.ParquetFile(pa.BufferReader(data))
        if not parquet.schema_arrow.equals(NATIVE_UUID_LOCATOR_SCHEMA):
            raise ValueError("Unexpected native locator schema")
        if parquet.metadata.num_rows != proof["matching_provider_rows"]:
            raise ValueError("Native locator rows differ from their completion proof")
        sort_columns = [(name, "ascending") for name in ["id", "file_row_offset", "is_selected_main", "provider_uuid"]]
        ordered = parquet.read().sort_by(sort_columns)
        if any(column.null_count for column in ordered.columns):
            raise ValueError("Native locator file contains null witnesses")
        if ordered.num_rows:
            bounds = pc.min_max(ordered.column("file_row_offset")).as_py()
            if bounds["min"] < 0 or bounds["max"] >= proof["provider_rows"]:
                raise IndexError("Native locator row is outside its original provider file")
        sort_sha = hashlib.sha256(json.dumps(sort_columns).encode()).hexdigest()
        progress = connection.execute(
            "SELECT digest,rows,sort_sha,processed_rows FROM native_progress WHERE path=?", (proof["matches"],)
        ).fetchone()
        if progress is not None:
            if progress[:3] != (*expected, sort_sha) or not 0 <= progress[3] <= ordered.num_rows:
                raise ValueError("Partial native file belongs to another completion proof or insertion order")
            processed = progress[3]
        else:
            processed = 0
            with connection:
                connection.execute(
                    "INSERT INTO native_progress VALUES (?,?,?,?,0)", (proof["matches"], *expected, sort_sha)
                )
        while processed < ordered.num_rows:
            group = ordered.slice(processed, transaction_rows)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                for batch in group.to_batches(max_chunksize=8192):
                    for row in batch.to_pylist():
                        _insert_native_witness(
                            connection, row["id"], (file_index, row["file_row_offset"], 0), int(row["is_selected_main"])
                        )
                processed += group.num_rows
                connection.execute(
                    "UPDATE native_progress SET processed_rows=? WHERE path=?", (processed, proof["matches"])
                )
            if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Native index WAL checkpoint was blocked")
        with connection:
            connection.execute("INSERT INTO chunks VALUES (?,?,?)", (proof["matches"], *expected))
            connection.execute("DELETE FROM native_progress WHERE path=?", (proof["matches"],))
    return {"already_indexed": False, "rows": expected[1]}


def _insert_native_witness(
    connection: sqlite3.Connection, identity: bytes, coordinate: tuple[int, int, int], main: int
) -> None:
    old = connection.execute(
        "SELECT file_index,file_row,output_index,is_main FROM documents WHERE id=?", (identity,)
    ).fetchone()
    if old is None:
        connection.execute("INSERT INTO documents VALUES (?,?,?,?,?,1)", (identity, *coordinate, main))
        return
    if coordinate == old[:3]:
        connection.execute("UPDATE documents SET is_main=MAX(is_main,?) WHERE id=?", (main, identity))
        return
    alternate = connection.execute(
        "SELECT is_main FROM alternatives WHERE id=? AND file_index=? AND file_row=? AND output_index=?",
        (identity, *coordinate),
    ).fetchone()
    if alternate is not None:
        main = max(main, alternate[0])
    if (-main, *coordinate) < (-old[3], *old[:3]):
        connection.execute(
            "DELETE FROM alternatives WHERE id=? AND file_index=? AND file_row=? AND output_index=?",
            (identity, *coordinate),
        )
        connection.execute("INSERT INTO alternatives VALUES (?,?,?,?,?)", (identity, *old))
        connection.execute(
            "UPDATE documents SET file_index=?,file_row=?,output_index=?,is_main=? WHERE id=?",
            (*coordinate, main, identity),
        )
    else:
        connection.execute(
            "INSERT INTO alternatives VALUES (?,?,?,?,?) ON CONFLICT(id,file_index,file_row,output_index) "
            "DO UPDATE SET is_main=MAX(is_main,excluded.is_main)",
            (identity, *coordinate, main),
        )
    if alternate is None:
        connection.execute("UPDATE documents SET match_count=match_count+1 WHERE id=?", (identity,))


def initialize_source_locator_index(path: str, manifest: SourceManifest) -> None:
    """Create a local compact index for one source's immutable provider catalog."""
    if Path(path).exists():
        raise FileExistsError(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
            "CREATE TABLE catalog (sha256 TEXT PRIMARY KEY) WITHOUT ROWID;"
            "CREATE TABLE documents (id BLOB PRIMARY KEY, file_index INTEGER NOT NULL, file_row INTEGER NOT NULL, "
            "output_index INTEGER NOT NULL, text_sha256 BLOB NOT NULL, match_count INTEGER NOT NULL) WITHOUT ROWID;"
            "CREATE TABLE alternatives (id BLOB NOT NULL REFERENCES documents(id), file_index INTEGER NOT NULL, "
            "file_row INTEGER NOT NULL, output_index INTEGER NOT NULL, "
            "PRIMARY KEY(id,file_index,file_row,output_index)) WITHOUT ROWID;"
            "CREATE TABLE chunks (path TEXT PRIMARY KEY, digest TEXT NOT NULL, rows INTEGER NOT NULL) WITHOUT ROWID;"
        )
        connection.execute("INSERT INTO catalog VALUES (?)", (manifest.sha256,))
        connection.commit()


@contextmanager
def _locator_connection(path: str, manifest: SourceManifest) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(f"PRAGMA cache_size=-{INDEX_CACHE_KIB}")
        if connection.execute("SELECT sha256 FROM catalog").fetchall() != [(manifest.sha256,)]:
            raise ValueError("Locator index belongs to a different source manifest")
        yield connection


def append_source_locator_chunk(path: str, manifest: SourceManifest, chunk: dict, *, max_chunk_bytes: int) -> dict:
    """Atomically append a checked chunk, retaining every distinct row witness.

    A repeated chunk is a no-op only when its recorded digest agrees. Interrupted
    or corrupt chunks roll back all changes, including duplicate-match counters.
    The canonical witness is the first physical coordinate in manifest order,
    independent of the order in which completed chunks reach the index.
    """
    if chunk["source_manifest_sha256"] != manifest.sha256:
        raise ValueError("Locator chunk belongs to a different source manifest")
    if not (chunk.get("complete_chunk") or chunk.get("complete_file")):
        raise ValueError("Locator chunk has no completion proof")
    files = {file.path: index for index, file in enumerate(manifest.files)}
    with _locator_connection(path, manifest) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute("SELECT digest, rows FROM chunks WHERE path=?", (chunk["matches"],)).fetchone()
        if previous is not None:
            if previous != (chunk["ordered_matches_sha256"], chunk["matching_outputs"]):
                raise ValueError("Already indexed chunk has different content")
            return {"already_indexed": True, "rows": previous[1]}
        fs, key = filesystem_for(chunk["matches"])
        if fs.size(key) > max_chunk_bytes:
            raise ValueError("Locator chunk exceeds the index read budget")
        digest = hashlib.sha256()
        observed = 0
        with fs.open(key, "rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=8192):
                for match in batch.to_pylist():
                    digest.update(json.dumps(match, sort_keys=True, separators=(",", ":")).encode() + b"\n")
                    if len(match["source_rows"]) != 1:
                        raise ValueError("Compact row indexing requires one original input row per candidate")
                    row = match["source_rows"][0]
                    validate_locator_mapping(manifest, row)
                    if row["file"] != chunk["provider_path"]:
                        raise ValueError("Locator candidate names another provider file")
                    identity = bytes.fromhex(match["id"])
                    text_hash = bytes.fromhex(match["text_sha256"])
                    if len(identity) != 16 or len(text_hash) != 32:
                        raise ValueError("Locator candidate has invalid content hashes")
                    coordinate = (files[row["file"]], row["file_row_offset"], match["provider_output_index"])
                    old = connection.execute(
                        "SELECT file_index,file_row,output_index,text_sha256 FROM documents WHERE id=?", (identity,)
                    ).fetchone()
                    if old is None:
                        connection.execute(
                            "INSERT INTO documents VALUES (?,?,?,?,?,1)", (identity, *coordinate, text_hash)
                        )
                    else:
                        if old[3] != text_hash:
                            raise ValueError("Different normalized texts share a selected document ID")
                        if coordinate != old[:3]:
                            alternate = coordinate
                            if coordinate < old[:3]:
                                alternate = old[:3]
                                connection.execute(
                                    "UPDATE documents SET file_index=?,file_row=?,output_index=? WHERE id=?",
                                    (*coordinate, identity),
                                )
                            inserted = connection.execute(
                                "INSERT OR IGNORE INTO alternatives VALUES (?,?,?,?)", (identity, *alternate)
                            ).rowcount
                            if inserted:
                                connection.execute(
                                    "UPDATE documents SET match_count=match_count+1 WHERE id=?", (identity,)
                                )
                    observed += 1
        if observed != chunk["matching_outputs"] or digest.hexdigest() != chunk["ordered_matches_sha256"]:
            raise ValueError("Locator chunk content differs from its completion proof")
        connection.execute("INSERT INTO chunks VALUES (?,?,?)", (chunk["matches"], digest.hexdigest(), observed))
    return {"already_indexed": False, "rows": observed}


def lookup_source_locator_candidates(
    path: str, manifest: SourceManifest, document_ids: Sequence[str]
) -> dict[str, list[list[dict]]]:
    """Fetch source-row witnesses for one selected shard, preserving alternatives."""
    identities = list(dict.fromkeys(bytes.fromhex(identity) for identity in document_ids))
    candidates: dict[bytes, list[tuple[int, int, int]]] = {}
    with _locator_connection(path, manifest) as connection:
        for start in range(0, len(identities), SQLITE_QUERY_IDS):
            batch = identities[start : start + SQLITE_QUERY_IDS]
            placeholders = ",".join("?" for _ in batch)
            for identity, file, row, output in connection.execute(
                f"SELECT id,file_index,file_row,output_index FROM documents WHERE id IN ({placeholders})", batch
            ):
                candidates[identity] = [(file, row, output)]
            for identity, file, row, output in connection.execute(
                f"SELECT id,file_index,file_row,output_index FROM alternatives WHERE id IN ({placeholders}) "
                "ORDER BY id,file_index,file_row,output_index",
                batch,
            ):
                candidates[identity].append((file, row, output))
    if len(candidates) != len(identities):
        raise ValueError("Selected documents lack original source-row witnesses")
    result = {}
    for identity, locations in candidates.items():
        groups = []
        for file_index, file_row, _output in locations:
            file = manifest.files[file_index].path
            locator = locate_file_row(manifest, file, file_row)
            groups.append(
                [
                    {
                        "source_ref": manifest.sha256,
                        "file": file,
                        "file_row_offset": file_row,
                        "row_offset": locator.row_offset,
                    }
                ]
            )
        result[identity.hex()] = groups
    return result


def summarize_source_locator_index(path: str, manifest: SourceManifest) -> dict:
    with _locator_connection(path, manifest) as connection:
        documents, locations = connection.execute(
            "SELECT COUNT(*),COALESCE(SUM(match_count),0) FROM documents"
        ).fetchone()
        alternatives = connection.execute("SELECT COUNT(*) FROM alternatives").fetchone()[0]
        chunks, outputs = connection.execute("SELECT COUNT(*),COALESCE(SUM(rows),0) FROM chunks").fetchone()
    if locations != documents + alternatives:
        raise ValueError("Locator index witness counts disagree with their physical coordinates")
    return {
        "distinct_documents": documents,
        "distinct_locations": locations,
        "alternate_locations": alternatives,
        "indexed_chunks": chunks,
        "indexed_matching_outputs": outputs,
    }
