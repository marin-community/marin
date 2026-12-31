# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scan the tokenized SFT stores a run trained on for copies of evaluation items.

Each store row (one conversation) is decoded with the store's tokenizer and reduced to case-folded
alphanumeric 13-word n-grams. A row is paired with a reference record when it holds at least
``MIN_SHARE`` of the record's n-grams; n-grams found in three or more records of one eval are template
text and are not counted.

A pair is a verified copy when the row holds at least ``STRONG_SHARE`` of the record's n-grams and the
shared text is long or nearly the whole record; see :func:`is_verified_copy`. The verified pairs are the
drop list that ``decontaminate_1005.py`` reads.

Four subcommands:

- ``index`` hashes ``{id, eval, text}`` reference records into an n-gram index.
- ``scan`` writes one pairs file per chunk of store rows, locally or on a Zephyr pool.
- ``collect`` gathers the pairs files and counters into one directory.
- ``drop-list`` verifies the collected pairs and joins them with the drop list of an earlier scan.

A rebuilt store has other rows at the positions an earlier scan recorded. To update a drop list, scan
only the stores whose ``cache_path`` changed and pass the earlier manifest and drop list to ``drop-list``;
it keeps the earlier rows of the unchanged stores only.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import logging
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.store.cache import CacheLedger
from levanter.store.jagged_array import JaggedArrayStore
from rigging.filesystem.cluster_config import StoreType
from rigging.filesystem.s3_compat import configure_coreweave_s3, s3_credentials
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo
from zephyr.runners import SubprocessRunner

from experiments.grug.moe_hero_ep.launch_hero_sft import SftStore
from experiments.sft_new_mix.decontaminate_1005 import SPLIT, TOKEN_FIELD, read_stores

logger = logging.getLogger(__name__)

NGRAM_LENGTH = 13
SHARED_RECORDS = 3
"""An n-gram in this many records of one eval is template text."""
MIN_SHARE = 0.1
"""Smallest share of a record's n-grams for a (row, record) pair to be written."""
STRONG_SHARE = 0.3
"""Share from which a pair is kept with a text snippet and checked as a copy."""
STRONG_MATCHED = 2
"""Smallest count of shared n-grams for a pair to be checked as a copy."""
LONG_RUN_WORDS = 20
LONG_RUN_DISTINCT_WORDS = 12
WHOLE_RECORD_SHARE = 0.8
WHOLE_RECORD_DISTINCT_WORDS = 6
DISTINCT_WORD_CHARS = 3
SNIPPET_CHARS = 20_000
SNIPPETS_PER_CHUNK = 2_000
CHUNK_TOKENS = 100_000_000
READ_ROWS = 64
COLLECT_THREADS = 32
WORD_CACHE_LIMIT = 4_000_000
WORD = re.compile(r"[a-z0-9]+")
_MULTIPLIERS = np.array(
    [int.from_bytes(hashlib.blake2b(bytes([k]), digest_size=8).digest(), "little") | 1 for k in range(NGRAM_LENGTH)],
    dtype=np.uint64,
)

PAIR_SCHEMA = pa.schema(
    [
        ("store", pa.string()),
        ("shard", pa.string()),
        ("row", pa.int64()),
        ("record", pa.string()),
        ("eval", pa.string()),
        ("share", pa.float64()),
        ("matched", pa.int64()),
        ("record_ngrams", pa.int64()),
        ("row_words", pa.int64()),
        ("snippet", pa.large_string()),
    ]
)
DROP_SCHEMA = pa.schema(
    [
        *(PAIR_SCHEMA.field(name) for name in ("store", "shard", "row", "record", "eval", "share", "matched")),
        ("run", pa.int64()),
        ("alpha", pa.int64()),
    ]
)
PAIRS_FILE = "pairs.parquet"
COUNTERS_FILE = "counters.json"


class _WordHashes(dict):
    def __missing__(self, word: str) -> int:
        if len(self) >= WORD_CACHE_LIMIT:
            self.clear()
        value = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
        self[word] = value
        return value


_WORD_HASHES = _WordHashes()


def ngram_hashes(text: str) -> np.ndarray:
    """One 64-bit hash per 13-word n-gram of ``text``, in text order."""
    words = WORD.findall(text.lower())
    count = len(words) - NGRAM_LENGTH + 1
    if count <= 0:
        return np.zeros(0, dtype=np.uint64)
    hashes = np.fromiter((_WORD_HASHES[word] for word in words), dtype=np.uint64, count=len(words))
    out = np.zeros(count, dtype=np.uint64)
    for k in range(NGRAM_LENGTH):
        out += hashes[k : k + count] * _MULTIPLIERS[k]
    return out


@dataclass(frozen=True)
class ReferenceIndex:
    """Reference n-gram hashes in sorted order, each with the records that hold it."""

    hashes: np.ndarray
    starts: np.ndarray
    records: np.ndarray
    record_ngrams: np.ndarray
    record_ids: tuple[str, ...]
    record_evals: tuple[str, ...]

    @cached_property
    def digest(self) -> str:
        """A content hash of the index, which binds scanned chunks to the index that scanned them."""
        content = hashlib.blake2b(digest_size=16)
        for array in (self.hashes, self.starts, self.records, self.record_ngrams):
            content.update(np.ascontiguousarray(array).tobytes())
        content.update(json.dumps([self.record_ids, self.record_evals]).encode())
        return content.hexdigest()


def build_index(rows: list[dict[str, str]]) -> ReferenceIndex:
    per_record = [np.unique(ngram_hashes(row["text"])) for row in rows]
    by_eval: dict[str, list[int]] = collections.defaultdict(list)
    for i, row in enumerate(rows):
        by_eval[row["eval"]].append(i)
    for members in by_eval.values():
        values, counts = np.unique(np.concatenate([per_record[i] for i in members]), return_counts=True)
        shared = values[counts >= SHARED_RECORDS]
        for i in members:
            per_record[i] = per_record[i][~np.isin(per_record[i], shared)]
    hashes = np.concatenate(per_record)
    owners = np.concatenate([np.full(len(h), i, dtype=np.int32) for i, h in enumerate(per_record)])
    order = np.argsort(hashes, kind="stable")
    unique, first = np.unique(hashes[order], return_index=True)
    return ReferenceIndex(
        hashes=unique,
        starts=np.append(first, len(hashes)).astype(np.int64),
        records=owners[order],
        record_ngrams=np.array([len(h) for h in per_record], dtype=np.int64),
        record_ids=tuple(row["id"] for row in rows),
        record_evals=tuple(row["eval"] for row in rows),
    )


def write_index(index: ReferenceIndex, path: str) -> None:
    buffer = io.BytesIO()
    np.savez(
        buffer,
        hashes=index.hashes,
        starts=index.starts,
        records=index.records,
        record_ngrams=index.record_ngrams,
        record_ids=np.array(index.record_ids),
        record_evals=np.array(index.record_evals),
    )
    with StoragePath(path).open("wb") as stream:
        stream.write(buffer.getvalue())


def read_index(path: str) -> ReferenceIndex:
    with StoragePath(path).open("rb") as stream:
        data = np.load(io.BytesIO(stream.read()))
    return ReferenceIndex(
        hashes=data["hashes"],
        starts=data["starts"],
        records=data["records"],
        record_ngrams=data["record_ngrams"],
        record_ids=tuple(data["record_ids"].tolist()),
        record_evals=tuple(data["record_evals"].tolist()),
    )


@dataclass(frozen=True)
class RecordMatch:
    record: int
    matched: int
    share: float
    positions: np.ndarray
    """The row's n-gram positions that hold one of the record's n-grams, in text order."""

    @property
    def strong(self) -> bool:
        return self.share >= STRONG_SHARE and self.matched >= STRONG_MATCHED


def match_records(hashes: np.ndarray, index: ReferenceIndex) -> list[RecordMatch]:
    """Records holding at least ``MIN_SHARE`` of their n-grams in a row."""
    if not len(hashes):
        return []
    slots = np.minimum(np.searchsorted(index.hashes, hashes), len(index.hashes) - 1)
    positions = np.flatnonzero(index.hashes[slots] == hashes)
    if not len(positions):
        return []
    record_slots: dict[int, list[int]] = collections.defaultdict(list)
    for slot in np.unique(slots[positions]).tolist():
        for record in index.records[index.starts[slot] : index.starts[slot + 1]].tolist():
            record_slots[record].append(slot)
    return [
        RecordMatch(
            record,
            len(owned),
            len(owned) / int(index.record_ngrams[record]),
            positions[np.isin(slots[positions], owned)],
        )
        for record, owned in record_slots.items()
        if len(owned) >= MIN_SHARE * index.record_ngrams[record]
    ]


def snippet(text: str, positions: np.ndarray) -> str:
    """The ``SNIPPET_CHARS`` of text that hold the most of ``positions``, from 500 characters before the first."""
    starts = np.array([m.start() for m in WORD.finditer(text.lower())], dtype=np.int64)[positions]
    held = np.searchsorted(starts, starts + SNIPPET_CHARS - 500) - np.arange(len(starts))
    start = max(0, int(starts[int(np.argmax(held))]) - 500)
    return text[start : start + SNIPPET_CHARS]


@dataclass(frozen=True)
class Chunk:
    """A run of rows in one shard of one store."""

    store: str
    shard: str
    shard_path: str
    row_start: int
    row_end: int

    @property
    def output_name(self) -> str:
        """Unique to the shard path and row range, so a rebuilt store never reuses an earlier chunk."""
        source = hashlib.blake2b(f"{self.shard_path}:{self.row_start}:{self.row_end}".encode(), digest_size=6)
        return f"{self.store.replace('/', '__')}/{self.shard}-{self.row_start:09d}-{source.hexdigest()}.parquet"

    def pairs_path(self, output_dir: str) -> str:
        return prefix_join(output_dir, "pairs/" + self.output_name)

    def counters_path(self, output_dir: str) -> str:
        """The counters file with the index digest; it is written last, so it marks the chunk as scanned."""
        return self.pairs_path(output_dir) + ".json"


def store_chunks(name: str, cache_path: str) -> list[Chunk]:
    """Split every shard of a store into row runs of about ``CHUNK_TOKENS`` tokens."""
    train = prefix_join(cache_path, SPLIT)
    ledger = CacheLedger.load(train)
    chunks = []
    for shard, rows in sorted(ledger.shard_rows.items()):
        if rows == 0:
            continue
        tokens = ledger.field_counts_by_shard[shard][TOKEN_FIELD]
        step = math.ceil(rows / max(1, math.ceil(tokens / CHUNK_TOKENS)))
        chunks += [
            Chunk(name, shard, prefix_join(train, shard), start, min(rows, start + step))
            for start in range(0, rows, step)
        ]
    return chunks


def _export_tensorstore_credentials() -> None:
    """Give tensorstore's default AWS credential chain the CoreWeave key pair."""
    if os.environ.get("AWS_ACCESS_KEY_ID"):
        return
    credentials = s3_credentials(StoreType.COREWEAVE)
    if credentials is None:
        raise ValueError("no CoreWeave S3 credentials for reading the stores")
    os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"] = credentials


def scan_chunk(chunk: Chunk, index: ReferenceIndex, tokenizer, output_dir: str) -> dict[str, int]:
    """Write the chunk's (row, record) pairs and return its counters.

    A chunk already written with the same index is not rescanned.
    """
    output = StoragePath(chunk.pairs_path(output_dir))
    counters_path = StoragePath(chunk.counters_path(output_dir))
    if counters_path.exists():
        written = json.loads(counters_path.read_text())
        if written["index"] == index.digest:
            return written["counters"]
        logger.info("rescanning %s: it was scanned with another index", chunk.output_name)
    store = JaggedArrayStore.open(
        prefix_join(chunk.shard_path, TOKEN_FIELD), mode="r", dtype=np.int32, cache_metadata=True
    )
    counters: collections.Counter[str] = collections.Counter()
    pairs = []
    snippets = 0
    for start in range(chunk.row_start, chunk.row_end, READ_ROWS):
        rows = range(start, min(chunk.row_end, start + READ_ROWS))
        for row, ids in zip(rows, store.get_batch_sync(rows), strict=True):
            text = tokenizer.decode(np.asarray(ids).tolist(), skip_special_tokens=False)
            hashes = ngram_hashes(text)
            counters["rows"] += 1
            counters["tokens"] += len(ids)
            counters["words"] += len(hashes) + NGRAM_LENGTH - 1 if len(hashes) else 0
            matches = match_records(hashes, index)
            if not matches:
                continue
            counters["rows_with_pairs"] += 1
            counters["rows_strong"] += any(match.strong for match in matches)
            for match in sorted(matches, key=lambda m: -m.share):
                kept = ""
                if match.strong and snippets < SNIPPETS_PER_CHUNK:
                    kept = snippet(text, match.positions)
                    snippets += 1
                pairs.append(
                    {
                        "store": chunk.store,
                        "shard": chunk.shard,
                        "row": row,
                        "record": index.record_ids[match.record],
                        "eval": index.record_evals[match.record],
                        "share": match.share,
                        "matched": match.matched,
                        "record_ngrams": int(index.record_ngrams[match.record]),
                        "row_words": len(hashes) + NGRAM_LENGTH - 1,
                        "snippet": kept,
                    }
                )
    counters["pairs"] = len(pairs)
    with output.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(pairs, schema=PAIR_SCHEMA), stream)
    counters_path.write_text(json.dumps({"index": index.digest, "counters": counters}))
    return dict(counters)


def _scan_shard(index_path: str, tokenizer_path: str, output_dir: str):
    def scan(chunks: Iterator[Chunk], _: ShardInfo) -> Iterator[dict[str, int]]:
        configure_coreweave_s3()
        _export_tensorstore_credentials()
        index = read_index(index_path)
        tokenizer = load_tokenizer(tokenizer_path)
        for chunk in chunks:
            yield scan_chunk(chunk, index, tokenizer, output_dir)

    return scan


def read_manifest_stores(manifest: str) -> dict[str, SftStore]:
    return read_stores(manifest)[1]


def rebuilt_stores(stores: dict[str, SftStore], previous: dict[str, SftStore]) -> dict[str, SftStore]:
    """The stores that an earlier manifest lacks or holds at another ``cache_path``."""
    return {
        name: store
        for name, store in stores.items()
        if name not in previous or previous[name].cache_path != store.cache_path
    }


def selected_stores(manifest: str, names: str, previous_manifest: str | None) -> dict[str, SftStore]:
    stores = read_manifest_stores(manifest)
    if previous_manifest is not None:
        stores = rebuilt_stores(stores, read_manifest_stores(previous_manifest))
    if names == "all":
        return stores
    return {name: stores[name] for name in names.split(",")}


def all_chunks(stores: dict[str, SftStore]) -> list[Chunk]:
    chunks = []
    for name, store in stores.items():
        chunks += store_chunks(name, store.cache_path)
    return chunks


def collect(chunks: list[Chunk], output_dir: str, destination: str) -> None:
    """Write every finished chunk's pairs to one file, and per-store counters with the unfinished chunks."""

    def read(chunk: Chunk) -> tuple[dict[str, int], pa.Table] | None:
        counters_path = StoragePath(chunk.counters_path(output_dir))
        if not counters_path.exists():
            return None
        with StoragePath(chunk.pairs_path(output_dir)).open("rb") as stream:
            return json.loads(counters_path.read_text()), pq.read_table(stream)

    counters: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    indexes = set()
    missing = []
    tables = []
    with concurrent.futures.ThreadPoolExecutor(COLLECT_THREADS) as pool:
        for chunk, result in zip(chunks, pool.map(read, chunks), strict=True):
            if result is None:
                missing.append(chunk.output_name)
                continue
            indexes.add(result[0]["index"])
            counters[chunk.store].update(result[0]["counters"])
            counters[chunk.store]["chunks"] += 1
            tables.append(result[1])
    if len(indexes) > 1:
        raise ValueError(f"The chunks were scanned with {len(indexes)} different indexes; rescan with one index")
    with StoragePath(prefix_join(destination, PAIRS_FILE)).open("wb") as stream:
        pq.write_table(pa.concat_tables(tables) if tables else PAIR_SCHEMA.empty_table(), stream)
    StoragePath(prefix_join(destination, COUNTERS_FILE)).write_text(
        json.dumps({"stores": counters, "missing_chunks": missing}, indent=1, sort_keys=True)
    )
    logger.info("collected %d chunks; %d not finished", len(tables), len(missing))


@dataclass(frozen=True)
class SharedText:
    """The text a row snippet shares with one reference record."""

    run_words: int
    """Words in the longest run of consecutive shared n-grams."""
    distinct_words: int
    """Distinct non-numeric words of three or more characters inside shared n-grams."""


def shared_text(row_snippet: str, record_text: str) -> SharedText:
    record_words = WORD.findall(record_text.lower())
    record_ngrams = {tuple(record_words[i : i + NGRAM_LENGTH]) for i in range(len(record_words) - NGRAM_LENGTH + 1)}
    words = WORD.findall(row_snippet.lower())
    longest = current = 0
    distinct: set[str] = set()
    for i in range(len(words) - NGRAM_LENGTH + 1):
        ngram = words[i : i + NGRAM_LENGTH]
        if tuple(ngram) not in record_ngrams:
            current = 0
            continue
        current += 1
        longest = max(longest, current)
        distinct.update(word for word in ngram if len(word) >= DISTINCT_WORD_CHARS and not word.isdigit())
    return SharedText(longest + NGRAM_LENGTH - 1 if longest else 0, len(distinct))


def is_verified_copy(share: float, shared: SharedText) -> bool:
    """Whether a strong pair is a copy: a long shared run of real words, or nearly the whole record."""
    long_run = shared.run_words >= LONG_RUN_WORDS and shared.distinct_words >= LONG_RUN_DISTINCT_WORDS
    whole_record = share >= WHOLE_RECORD_SHARE and shared.distinct_words >= WHOLE_RECORD_DISTINCT_WORDS
    return long_run or whole_record


def verified_pairs(pairs: pa.Table, reference: dict[tuple[str, str], str]) -> pa.Table:
    """The strong pairs of a scan that are copies, with the shared-text measures of each."""
    rows = pairs.to_pylist()
    verified = []
    for row in rows:
        if row["share"] < STRONG_SHARE or row["matched"] < STRONG_MATCHED:
            continue
        if not row["snippet"]:
            position = (row["store"], row["shard"], row["row"], row["record"])
            raise ValueError(f"The scan kept no snippet of strong pair {position}; scan it in smaller chunks")
        shared = shared_text(row["snippet"], reference[row["eval"], row["record"]])
        if is_verified_copy(row["share"], shared):
            verified.append(
                {
                    **{name: row[name] for name in DROP_SCHEMA.names if name in row},
                    "run": shared.run_words,
                    "alpha": shared.distinct_words,
                }
            )
    return pa.Table.from_pylist(verified, schema=DROP_SCHEMA)


@dataclass(frozen=True)
class EarlierScan:
    """The manifest an earlier scan read and the drop list it wrote."""

    manifest: str
    drop_list: str


def write_drop_list(
    scan_dir: str, reference_path: str, stores: dict[str, SftStore], earlier: EarlierScan | None, output: str
) -> None:
    """Verify a collected scan and write the drop list of ``stores``.

    With an earlier scan, the collected scan must cover every store rebuilt since; the other stores keep
    their earlier drop rows.
    """
    counters = json.loads(StoragePath(prefix_join(scan_dir, COUNTERS_FILE)).read_text())
    required = stores if earlier is None else rebuilt_stores(stores, read_manifest_stores(earlier.manifest))
    unscanned = sorted(set(required) - set(counters["stores"]))
    if counters["missing_chunks"] or unscanned:
        raise ValueError(f"The scan is not finished: stores {unscanned}, chunks {counters['missing_chunks']}")
    with StoragePath(prefix_join(scan_dir, PAIRS_FILE)).open("rb") as stream:
        pairs = pq.read_table(stream)
    with StoragePath(reference_path).open("rb") as stream:
        records = pq.read_table(stream, columns=["id", "eval", "text"]).to_pylist()
    reference = {(record["eval"], record["id"]): record["text"] for record in records}
    if len(reference) != len(records):
        raise ValueError(f"{reference_path} repeats an (eval, id) pair")
    # Pairs of scanned stores that the drop list does not take from this scan would duplicate earlier rows.
    scanned = pairs.filter(pc.is_in(pairs["store"], value_set=pa.array(sorted(required), type=pa.string())))
    tables = [verified_pairs(scanned, reference)]
    logger.info("%d verified pairs in %d scanned stores", len(tables[0]), len(required))
    if earlier is not None:
        with StoragePath(earlier.drop_list).open("rb") as stream:
            earlier_pairs = pq.read_table(stream, columns=DROP_SCHEMA.names).cast(DROP_SCHEMA)
        unchanged = pa.array(sorted(set(stores) - set(required)), type=pa.string())
        kept = earlier_pairs.filter(pc.is_in(earlier_pairs["store"], value_set=unchanged))
        logger.info("%d of %d earlier pairs are in unchanged stores", len(kept), len(earlier_pairs))
        tables.append(kept)
    with StoragePath(output).open("wb") as stream:
        pq.write_table(pa.concat_tables(tables), stream)


def scan_chunks(
    chunks: list[Chunk], index_path: str, tokenizer_path: str, output_dir: str, workers: int, worker_ram: str
) -> None:
    """Scan every chunk: in this process when ``workers`` is 0, else on a Zephyr pool of that size."""
    scan = _scan_shard(index_path, tokenizer_path, output_dir)
    if workers == 0:
        results = list(scan(iter(chunks), ShardInfo(shard_idx=0, total_shards=1)))
    else:
        resources = ResourceConfig(cpu=1, ram=worker_ram, disk="16g")
        context = ZephyrContext(
            name="sft-decon-scan",
            resources=resources,
            coordinator_resources=ResourceConfig(cpu=1, ram="8g", preemptible=False),
            max_workers=workers,
            stage_runner_factory=SubprocessRunner,
        )
        pipeline = Dataset.from_list(chunks).map_shard(scan)
        results = context.execute(pipeline, map_task_resources=resources).results
    total: collections.Counter[str] = collections.Counter()
    for counters in results:
        total.update(counters)
    logger.info("total: %s", dict(total))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index")
    index.add_argument("--reference", required=True, help="Parquet file of {id, eval, text} records.")
    index.add_argument("--index", required=True)
    scan = sub.add_parser("scan")
    scan.add_argument("--index", required=True)
    scan.add_argument("--workers", type=int, required=True, help="Zephyr workers; 0 scans in this process.")
    scan.add_argument("--worker-ram", default="8g")
    gather = sub.add_parser("collect")
    gather.add_argument("--destination", required=True, help="Directory for the collected pairs and counters.")
    for command in (scan, gather):
        command.add_argument("--manifest", required=True, help="Store manifest in the 10/05 layout.")
        command.add_argument("--rebuilt-since", help="Earlier manifest; select only the stores rebuilt since it.")
        command.add_argument("--stores", default="all", help="Comma-separated store names, or 'all'.")
        command.add_argument("--output-dir", required=True, help="Directory of the per-chunk pairs files.")
    drop = sub.add_parser("drop-list")
    drop.add_argument("--manifest", required=True, help="Store manifest that the drop list describes.")
    drop.add_argument("--scan", required=True, help="Directory that 'collect' wrote.")
    drop.add_argument("--reference", required=True, help="Parquet file of {id, eval, text} records.")
    drop.add_argument("--earlier-manifest", help="Manifest of an earlier scan, with --earlier-drop-list.")
    drop.add_argument("--earlier-drop-list", help="Drop list of the earlier scan.")
    drop.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_logging(logging.INFO)
    configure_coreweave_s3()

    if args.command == "index":
        with StoragePath(args.reference).open("rb") as stream:
            rows = pq.read_table(stream).to_pylist()
        built = build_index(rows)
        write_index(built, args.index)
        logger.info("indexed %d records, %d n-grams", len(rows), len(built.hashes))
        return
    if args.command == "drop-list":
        if (args.earlier_manifest is None) != (args.earlier_drop_list is None):
            parser.error("--earlier-manifest and --earlier-drop-list go together")
        earlier = EarlierScan(args.earlier_manifest, args.earlier_drop_list) if args.earlier_manifest else None
        write_drop_list(args.scan, args.reference, read_manifest_stores(args.manifest), earlier, args.output)
        return
    stores = selected_stores(args.manifest, args.stores, args.rebuilt_since)
    tokenizers = {store.tokenizer for store in stores.values()}
    if len(tokenizers) != 1:
        raise ValueError(f"stores use several tokenizers: {sorted(tokenizers)}")
    chunks = all_chunks(stores)
    logger.info("%d stores, %d chunks", len(stores), len(chunks))
    if args.command == "collect":
        collect(chunks, args.output_dir, args.destination)
        return
    scan_chunks(chunks, args.index, tokenizers.pop(), args.output_dir, args.workers, args.worker_ram)


if __name__ == "__main__":
    main()
