# FineStore

FineStore is a small transactional store for immutable Parquet data on local disk,
GCS, and S3-compatible object storage. It covers workloads that need to batch many
small records or named byte objects without running a catalog service.

One conditional mutable object, `HEAD`, is the visibility boundary. It points to an
immutable manifest containing the complete active file set for every table. A
successful write returns the version of `HEAD` as a `CommitToken`. Readers resolve
`HEAD` once and keep that manifest for the lifetime of their `ReadView`.

## Transactions

Register table contracts on the store, then use a transaction when several tables
and objects must become visible together:

```python
from finestore.store import DataStore

with DataStore.open("gs://bucket/purchases", writer_id="worker-0") as store:
    store.table("purchases", primary_key=("order_id",))

    with store.transaction() as transaction:
        receipt_uri = transaction.write_object("receipts/o-1", b"paid")
        transaction.table("purchases").add(
            {"order_id": "o-1", "amount": 12, "receipt_uri": receipt_uri}
        )
        assert transaction.lookup("receipts/o-1") == b"paid"

    token = transaction.token
```

`store.transaction(message=...)`, and the same argument to
`store.unbounded_transaction()`, records why a change was made and who made it. The
manifest of the commit the transaction publishes holds them as `commit_info`, with that
commit's sequence and publication time, and `ReadView.commit_info` returns the record of
the pinned commit. `author=` defaults to the user who launched the process, as
`rigging.provenance.launch_user()` resolves it, so a remote Iris worker records the
submitting user. FineStore stores the author as given and does not verify it.
On a non-empty archive, a transaction with no writes returns the checked
commit token without publishing a new commit.

`transaction.read(table, keys)` returns the newest rows for those primary keys from
the transaction's pinned snapshot. It also guards the keys, as `require_unchanged`
guards a whole table: if another writer commits any of them after that snapshot,
whether the key existed or not, the commit raises `RowConflict` instead of replacing
the newer row. A drop or replacement of the table raises `CommitConflict`. Rows the
transaction writes without reading them are not checked. `store.update(table, keys, edit, message=...)`
is the read-modify-write form for `OnConflict.SUPERSEDE` tables. It reads the rows,
writes `edit(row)` for each, and on `RowConflict` backs off and runs `edit` again on the
newer rows, so `edit` must be safe to repeat.

Appends to registered tables and named object writes retain their Arrow buffers
in memory. Each appended table produces one level-zero Parquet shard. FineStore
writes every shard and an immutable full manifest before it conditionally advances
`HEAD`. Until that final write succeeds, none of the transaction is visible.

Ordinary table appends use the same commit path. `store.flush()` atomically publishes
the currently claimed buffers from all registered tables. `table.flush()` publishes
only that table. If writing or publication fails, claimed store buffers are restored
for retry. Immutable files written before a failed publication are harmless orphans
and can be collected later.

A flush uploads each new shard, writes a manifest, and publishes it with one
compare-and-swap of `HEAD`. A writer that loses the compare-and-swap rebases its change
onto the new `HEAD` and retries with backoff. Every writer to a root shares its `HEAD`,
so commits to one root are serialized; writers that need more aggregate commit
throughput should write to separate roots. A flush retries compare-and-swap conflicts
for up to an hour.

## Transactional table changes

A transaction can create, rename, or drop tables. Use a private table to stream
a rebuild, then rename it into place and write its completion marker:

```python
from finestore.layout import TableMetadata, TableNameConflict

with store.transaction(base=source_view) as transaction:
    transaction.require_unchanged("source")
    table = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
    table.extend(rebuilt_rows)
    transaction.rename_table("scratch", "results", on_conflict=TableNameConflict.REPLACE)
    transaction.write_object("build-complete", b"done")
```

The temporary name is visible inside the transaction. Readers see one final
namespace after the `HEAD` update. A rename moves the manifest references and
keeps the shard paths. Renaming to an occupied name raises unless the caller
sets `TableNameConflict.REPLACE`. Dropping an existing table removes it from
the final namespace. A created table can be published empty.

Created tables write Arrow batches up to the transaction's byte budget. An
unbounded transaction uses the store buffer budget for these batches. A single
row may exceed the budget. The commit checks names changed by DDL and any
extra names passed to `require_unchanged`. Concurrent content changes fail
with `CommitConflict`. Physical compaction can proceed while data is staged.

An abandoned transaction can leave unreferenced shards under `data/_staged/`.
Published tables can reference paths there, so reclamation must account for
active staging transactions and retained snapshots.

Renaming, dropping, or replacing a previously published table advances its incarnation.
Append handles registered under an earlier incarnation fail with
`CommitConflict`. Flush buffered appends before changing a table in the same store.
After the change, call `store.table(...)` to register a fresh handle. If another
store changed a registered table, reopen before writing to it. Pinned reads retain
their earlier view.

The first publication of a table uses the existing manifest format. An
incarnation change requires the `table-incarnations-v1` manifest feature.
Upgrade readers such as Marina's EvalDash before writers that drop or replace
existing tables.

Pass `expected=view.table_version(table)` to `finestore.admin.drop_table` when
an earlier operation, such as a backup, relied on an exact file set. A drop
that removes an active table clears the seal.

## Reads

```python
from finestore.reader import ReadView

view = ReadView("gs://bucket/purchases")
purchase = view.point("purchases", order_id="o-1")
receipt = view.resolve(purchase["receipt_uri"])
token = view.token
```

A view pins one manifest. Commits and compactions that happen afterward do not change
its results. Create a new view to observe a newer token.

`ReadView.at(root, commit_id)` reads the immutable manifest named by that commit ID:

```python
past = ReadView.at("gs://bucket/purchases", token.commit_id)
```

FineStore itself never deletes data files, so a published commit stays readable unless
a bucket lifecycle rule, such as a `ttl=Nd` prefix, removes its objects. An unknown or
deleted commit raises `FileNotFoundError`.

Each view caches the immutable byte ranges requested by Parquet, including footers
and selected row-group columns, across all shard handles. The cache shares a
64 MiB budget across tables and evicts the least recently used ranges when full.
Reads larger than the budget bypass the cache. `ReadView(root, cache_bytes=...)`
sets the budget. Zero disables the cache. Cached bytes remain compressed, and blob
readers retain their row-batch limits.

`scan` supports column projection and `==`, `!=`, and `in` filters. FineStore unifies
compatible Parquet schemas across active shards and keeps the row from the latest
user commit for each primary key before applying filters on non-key columns. Compaction
preserves each row's original commit sequence, so reorganizing files never makes an
older value outrank a concurrent write.

Use [`ReadView.shard_batches`](src/finestore/reader.py) to summarize wide rows.
For example, count tokens in each conversation in `batch.rows` and attach the
counts to `batch.identity` in the same order. Combine the results from all shards
and call `finestore.merge.newest_rows` to keep the latest result per key.
This reader can fetch small shards in one request when they fit in the view’s
cache. It reads selected ranges from larger shards.

Each shard records the range of primary keys it holds when the key columns are
strings and integers. A lookup with `==` on a prefix of the primary key, or `in` on its
first column, skips shards whose range excludes the value.

Shard metadata also records the minimum and maximum original row commits. Exact
primary-key lookups and named-object descriptor lookups visit candidates by
descending maximum row commit. Once a key's winning row is newer than every unread
candidate, its lookup stops. A compacted file's publication age does not determine its
rows' precedence. Shards without row-commit bounds use publication as a conservative
upper bound.
Table point lookups still read candidate schemas to preserve columns introduced by
schema evolution; descriptor lookups can skip older files entirely.

## Named objects and caches

`DataStore.write_object(name, data, metadata)` writes bytes into the reserved `blobs`
table and returns `finestore://blobs/<name>`. Named objects participate in the same
transaction and commit token as ordinary table rows.

Objects up to 128 KiB remain inline in the `blobs` row. Larger objects use a
descriptor and up to 8 MiB rows in the internal `_finestore_blob_parts` table. The
descriptor and parts become visible in one manifest commit, and `ReadView.open_blob`
streams either encoding through one file interface. The first chunked-object commit adds the
`chunked-blobs-v1` required manifest feature, so an older reader fails closed instead
of returning a descriptor as an empty payload. Existing inline objects and archives
need no migration. Existing larger inline values remain readable.

`write_object` still accepts a complete `bytes` value. `read_blob` remains the
convenience API that returns a complete `bytes` value, while `open_blob` returns a
forward-only binary file object for incremental reads. Chunk-count and declared-size
validation completes when the stream reaches EOF; closing it early intentionally skips
whole-object validation. Each part occupies its own Parquet row group, and a part read
holds one row group and reads at most one more ahead, so a streaming reader does not
materialize all of an object's parts. File-set materialization streams committed parts into the
destination file to avoid another complete copy. A transaction's `max_bytes` limit
still applies; `FineStoreDirectory` treats its byte limit as a multi-file batch target
and admits one larger file.

`ReadView.blob_metadata(name)` reads a named object's metadata from the same pinned
snapshot as its bytes. It returns `None` for an absent object and a dictionary for
an existing object. `EvaluationStore.add_source_artifacts` commits one attempt's
native files and their metadata together, including chunked files that exceed the
normal transaction buffer limit. A caller can publish completion after this method
returns; a failed transaction publishes none of its files.

Blob descriptor shards use at most 1024 rows per row group; ordinary tables use at most
16,384 rows and 4 MB of Arrow data. Named-object lookups scan descriptors in 64-row batches
with one batch and one fragment of readahead per shard, single-threaded decoding,
and no Parquet pre-buffering. This bounds decoding of unrequested inline values after compaction. Shard files open
without fsspec read-ahead, so a small column read does not fetch adjacent blob payloads.
Returned values
still occupy memory, and dispersed keys can require reading most row groups;
bounded decoding does not remove row-group read amplification. `read_blobs` reads
all requested descriptors together and gathers chunked parts in one parts scan.
Descriptor shards are read with at most four threads per lookup; version resolution
uses the whole committed snapshot. Blob reads keep their bounded decoding and
disable whole-fragment prefetch.

`ReadView.read_diagnostics()` returns a snapshot of cumulative `read_blobs`
work, including single-value `read_blob` calls. It reports requested and found
names, descriptor-scan and payload-assembly seconds, descriptor lookups,
selected descriptor shards, and returned value bytes. Returned bytes measure
decoded output, not physical storage traffic. `PersistentKvCache.read_diagnostics()`
also reports unique requested keys, memory hits, storage hits, and misses across
`load` and `load_many` calls. These totals are recorded automatically. Finelog
telemetry exports counters for reads, names, bytes, and cache outcomes, plus
histograms for descriptor time, payload time, and descriptor-shard fanout.

Two adapters build cache behavior on this primitive:

- `finestore.cache.PersistentKvCache` stores serialized autotuning and compiled-kernel
  results by key. The process memory tier serves repeated reads. Remote writes queue in
  the background; each batch is bounded by value bytes and object count, then published
  in one transaction. Normal interpreter shutdown gives queued writes up to 10 seconds
  to finish. A stalled write is then abandoned so cache storage cannot hold process
  shutdown. `cache.close()` waits for queued writes when a caller wants deterministic
  resource cleanup.
- `finestore.fileset.FineStoreDirectory` materializes a committed named-object set
  into a local directory and publishes newly created files in payload-bounded batches.
  Iris uses it for XLA's per-fusion autotune directory, replacing the ZIP mirror.
  A fetch preserves a regular local file when its bytes match the committed blob;
  missing or different local files, including those that cannot be opened for
  reading, are atomically replaced.
  `FileSetFetchLimits` lets callers cap fetched files, bytes, and time. Reaching
  a limit stops the fetch or subsequent uploads without failing the caller.
  A mirror excludes files present at construction from later uploads. Concurrent
  mirrors can still grow the shared remote set beyond their individual limits.

Both adapters are caches: callers choose whether a failure is a miss or a startup error. Cache
cleanup does not acknowledge persistence or return a commit token. Use
`DataStore.transaction()` when a write must become visible before the caller continues.
The core `DataStore` and `ReadView` APIs propagate storage and commit errors.

`PersistentKvCache` appends `/v2` to its supplied root, including roots resolved by
`for_prefix`. `location()` returns this versioned archive path. Older unversioned
caches remain untouched; the new cache fills as callers regenerate missing values.

`PersistentKvCache` tolerates expired objects on lifecycle-managed storage. Reads
exclude confirmed missing shards from their local snapshot and omit incomplete
chunked values, while retaining healthy hits. An expired schema can be interpreted
from the cache tables' fixed contracts. Reads never modify storage.

Shard loss advances a cache history floor to the greatest row-commit upper bound
of the missing shards. Reads ignore rows at or below the floor in both descriptor
and chunk tables, preventing overwritten values from reappearing. Newer rows remain
usable, including those sharing a file with older rows. This also invalidates
unrelated older entries, which are regenerated as cache misses.

Before its first write, then at most daily while writing, each cache writer checks
the live shards and schemas. It atomically publishes the history floor and removes
missing or wholly invalidated shard references. It recreates expired schemas and
refreshes objects older than half the `ttl=Nd` period in the root path.
S3 and GCS refreshes use server-side copies of the same
bytes; local storage updates modification times. Shorter TTLs shorten the check
interval to one quarter of the TTL. A read that encounters a missing shard requests
another check on the next write. A writer whose maintenance failed because an
object expired is replaced after repair.

Permission and transport errors do not remove references. These recovery rules
apply only to the disposable key/value cache; ordinary archives remain strict.
An idle cache can still expire, and its next write repairs the remaining manifest.
Recovered caches declare the required `cache-history-floor-v1` feature; readers
that do not support it reject the archive. The floor persists across subsequent
writes and compactions, and compaction drops invalidated rows from mixed shards.

## Compaction

The store's maintenance thread flushes on its configured interval and uses bounded
leveled compaction. Level-zero shards are compacted after 16 active files, followed by
limits of 4 shards at levels one and two. Level three is terminal, so one maintenance
pass performs at most three compactions per table. `store.maintain()` exposes the same
operation for deterministic callers. `compact_table(root, table)` compacts all active shards
for explicit materialization and sealing.

One writer per archive compacts at a time. Maintenance holds a lease, the
`_maintenance` object under the root, while it compacts; a writer that cannot take the
lease flushes and leaves compaction to the holder. A holder that stops without releasing
the lease loses it once the lease goes stale. Each new holder publishes a higher
`maintainer_epoch` in the manifest, and a compaction prepared under an older epoch is
rejected rather than rebased, so a stalled maintainer cannot overwrite its successor's
work. `seal()` compacts even while another writer holds the lease; the epoch check still
protects it. Lease, commit, conflict, and compaction events are exported as
`finestore_*` telemetry counters.

`close()` also runs a best-effort level-zero merge after its final flush. A closing
writer that holds the maintenance lease, or can take it, merges the level-zero shards of
each registered table from every writer within a bounded input budget; otherwise it
leaves them to the current maintainer. A wave of closing writers therefore elects one
merger instead of racing replacement commits. Concurrent writers must use distinct
writer IDs (the default IDs are unique). Transient storage failures are retried a
bounded number of times before propagating. The merge adds close latency; its budget
bounds stored input, not wall time or decoded memory.

`PersistentKvCache.close()` performs this pass during explicit shutdown. Its process-exit
handler only requests maintenance shutdown after the bounded cache-write drain, so
compaction or another flush cannot block interpreter exit.

Close-time compaction does not repair archives left by terminated writers or guarantee
one shard across repeated writer sessions. Ordinary leveled maintenance still handles
larger groups; explicit compaction remains available across all active shards.

Compaction pins a manifest and merges its input shards as sorted runs, reading one
Parquet row group at a time from each. Flushed and compacted shards are already sorted
by primary key. An unsorted input, such as a flush with a row missing a key column or a
shard migrated from format 1, is sorted whole in memory, and a compaction holds all of
its unsorted inputs at once. The merge keeps only the newest version of each key, so
the output shards of one compaction hold disjoint, ascending key ranges, and the seal
records the superseded rows it removed. Otherwise memory holds, per input, the decoded row
group being merged and up to 4 MB of later groups read ahead on a thread pool, plus the
rows at the merge frontier. When the compressed inputs
total at most 16 MiB, compaction prefetches whole shards with up to 16 concurrent reads
and caches them for both schema and row reads. Larger compactions retain bounded streaming
reads. Output shards are cut at about `compaction_target_bytes` of decoded data, configurable on `DataStore` or as
`target_bytes` on `compact_table`; one row group always fits, so a single large row
group or row can exceed it. Reads apply the same newest-version rule: `iter_rows`
streams the merge across a view's shards in primary-key order, reading each shard as
compaction does, and `scan` resolves versions in one vectorised pass.
The manifest replaces the input paths with the output shards through the same `HEAD`
compare and swap. If another compactor removes an input first, the losing output remains
unreferenced and the operation is a benign no-op. If another writer adds a shard,
the replacement can rebase while preserving the new shard.

Compaction does not delete source objects. An older read view may still reference
them. Physical garbage collection needs a separate retention rule, such as sealed
archive retention or reader leases; it is outside the current API.

## Layout

```text
{root}/
    _archive.json                         format marker changed only by migrations
    HEAD                                  conditional commit pointer
    _maintenance                          compaction lease, present while held
    manifests/{commit_id}.json            immutable complete snapshots
    schemas/{content_hash}.json            immutable table contracts
    data/{table}/w={writer}/g={level}/... immutable Parquet shards
```

Only `HEAD` is mutable. The `HEAD` document names a manifest, commit id, and logical
sequence. A manifest names every active shard, its writer and compaction generation,
row, sequence, and primary-key bounds, byte size, SHA-256 digest, each table's metadata
object, the current maintainer epoch, optional seal state, and the `commit_info` of an
attributed transaction. Writers compute shard integrity metadata while streaming
Parquet, so it does not require another object-store read.

Manifest models preserve unknown optional JSON fields when an older writer rebases a
commit. Such a writer copies its parent's `commit_info` into the commits it publishes;
the record names the sequence of the commit it describes, so readers ignore the copy.
A manifest can also name `required_features`; readers reject features they do not
implement before exposing a view. This lets future optional metadata remain
additive while mandatory semantics fail closed without forcing unrelated archives to
change their format version.

Writable archives require real conditional object writes:

- local disk: `flock` plus a content version;
- GCS: object generations and `if_generation_match`;
- S3: ETags with `If-None-Match` or `If-Match`.

Other fsspec schemes are rejected for writes because last-writer-wins publication
cannot provide transaction atomicity. They may be added after their backend exposes
an equivalent compare-and-swap primitive.

## Recovery and lifecycle

- A process that stops before advancing `HEAD` leaves the previous commit intact.
- A process that stops after advancing `HEAD` completed the transaction.
- A cache writer may stop at either point. The named value is absent or fully committed;
  a partial transaction is never visible.
- A compare-and-swap loss reloads `HEAD` and rebases disjoint additions. A compaction
  rebases only while all of its exact inputs remain active and the maintainer epoch it
  was prepared under is still current.
- A maintainer that stops without releasing its lease blocks compaction by other
  writers, including close-time merges, until the lease goes stale. Flushes never wait
  on it.
- Opening a sealed archive for writing publishes a commit that clears its seal.
  `store.seal()` flushes, compacts, and records seal metadata in a final manifest.

Format migrations live in `finestore.migrations` as a linear revision chain. Each
`mNNNN_<name>.py` revision declares its source and target format versions and must be
safe to retry. `_archive.json` is the applied-version ledger, so a separate migration
table would duplicate the archive's visibility state.

Each revision also declares whether it is safe to run while opening an archive for
writing. `DataStore.open()` applies a complete chain only when every required revision
opts in. `ReadView()` never mutates storage; an older archive raises
`FormatVersionError` with instructions to call `finestore.migrations.migrate(root)`.
An archive from a newer FineStore build instructs either caller to upgrade the package.

`finestore.migrations.LegacyReadView(root)` is the explicit format-v1 compatibility
reader. It captures one listing of the v1 table shards, applies the same primary-key
supersession rules as `ReadView`, and reads sealed or unsealed archives without changing
them. Format v1 has no `HEAD`, so `LegacyReadView.token` is always `None` and a concurrent
writer can span the listing snapshot. Use it for transitional inspection and dashboards;
workloads that require an atomic multi-table snapshot must migrate to format v2.

The application that owns an archive runs migrations after quiescing its writers. For
evaluation archives, the fleet operator runs
`experiments.evaluation.migrations.cli upgrade-format` before deploying format-v2
readers. The v1-to-v2 revision is write-open-safe when the archive is sealed. A writable
open then publishes existing Parquet shards through an initial manifest and keeps the
legacy objects without copying payload data. Migration reads each payload once to bind
its byte size and SHA-256 digest into the v2 manifest. An unsealed archive still
requires the owner to quiesce and seal its writers first.

## Package boundary

`marin-finestore` contains storage, transactions, read views, compaction, generic cache adapters,
and the versioned `finestore.eval` schema and table API. Harbor and Evalchemy map their own native
formats into that contract and use the table API to write dashboard-ready `samples` and `steps`
without depending on `marin-core`. The contract also defines evaluator-neutral `rollouts_vN` rows
keyed by evaluation identity, turn, and part; Marin converts the evaluator-owned rows into the table
for the current schema version.
Evaldash reads the same schemas. Marin separately records each evaluation or RL attempt in Finelog's
`marin.rollout_runs` discovery table, with a URI pointing back to its rollout store. FineStore
contains no evaluator conversion policy, Finelog integration, or Marin pipeline dependency.

`finestore.rl.mismatch_probe` defines the frozen-response, scorer and manifest tables
shared by MarinSkyRL producers and Marin's mismatch reports. Tokenizer identity,
relative updates and absolute trainer steps are typed provenance fields. This
contract sits next to `finestore.eval` so producers need only `marin-finestore`
and CPU report readers need no trainer or inference-engine dependencies.

`finestore.rl.run_records` defines numeric metrics keyed by `(attempt_id, step, name)`
and typed attempt fields keyed by `(attempt_id, field)` in the same store under
`<export_root>/run-records`. The evaluations table stores scored task rows keyed by
`(attempt_id, step, evaluation, task_id)`. Evaluators without rollout IDs use
`evaluation_traces` for turn dumps, keyed by `(attempt_id, step, evaluation, trace_index)`.
`finestore.rl.rollouts` reads native train and eval transcripts and their
attempts from the same store. See the [SkyRL guide](../../docs/dev-guide/skyrl.md)
for the reader entry points.

`finestore.rl.run_diagnostics` adds three tables to the same store. `rollout_fates`
records each rollout's outcome (trained, dropped or no signal, and why) with its policy
lag, rewards and trainer-versus-sampler log-ratio summary, keyed by `(attempt_id, rollout_id)`.
`token_traces` keeps per-token scores for a bounded set of flagged rollouts under the same key.
`update_health` records each optimizer step's loss, gradient-norm z-score and nonfinite
counts, keyed by `(attempt_id, step)`.

`update_attempt` commits a writer's supplied fields;
omitted fields remain stored and explicit null clears a field. Native configuration,
terminal result, startup information and checkpoint ancestry have separate fields.
`read_attempt_metrics` joins only that attempt and its known bounded ancestors;
joined steps expose `metric_attempt_ids` for per-metric attribution. A step reset
starts a fresh metric history while retaining its checkpoint provenance.
`attempt_lineage` exposes those bounded attempt records to history and timing readers.
