# Finelog architecture: modules, control flow, migration, and rollout

How the Finelog service stores versioned tables as immutable objects, how control flows through the Rust crate (`rust/src/`), how a legacy table migrates to the object-native format, and how changes are validated and rolled out.

## Module map

```mermaid
flowchart TB
    subgraph server["server/ — RPC surfaces"]
        Stats[stats_service<br/>WriteRows, RegisterTable, Query]
        Logs[log_service<br/>FetchLogs]
        Fwd[forwarding<br/>cross-cluster sweep]
    end

    subgraph table["store/table/ — per-table core"]
        TM[mod.rs: TableManager<br/>registry, routing, run_work]
        RT[runtime.rs: TableRuntime<br/>append path, locks, policy]
        IB[ingest.rs: IngestBuffer<br/>short-lock append + seq]
        SV[segment_view.rs: SegmentView]
        FL[flush.rs: flush_local / flush_to_objects]
        IA[index_artifacts.rs]
        SM[spec_migration.rs: advance]
        MW[maintenance.rs: TableWork, run]
        TC[controller.rs: TableController<br/>fence, revisions, publication]
    end

    subgraph state["store/catalog/ — local metadata"]
        DB[Catalog: the only SQL speaker<br/>namespaces / table_specs / segments<br/>object_segments / cursors]
        PJ[projection.rs]
    end

    subgraph durable["store/state_store/ — durable authority"]
        OSS[object.rs + tree.rs<br/>catalog nodes + HEAD CAS]
    end

    subgraph objects["store/object_store/ — bytes"]
        OS[object_store.rs: ObjectStore trait]
        Remote[remote.rs]
        Cached[cached.rs]
        Legacy[legacy.rs]
    end

    subgraph work["work engines"]
        CP[compaction/: planner, executor,<br/>object_driver, local_driver]
        IX[indices/: IndexRegistry, FIDX,<br/>cache, per-kind builders]
        LG[store/legacy/: archive, layout<br/>retiring with legacy tables]
    end

    MS[maintenance/scheduler.rs<br/>the only cadence owner]
    QE[query/: planner, provider,<br/>optimizer, pruning]
    Store[store/store.rs<br/>composition root]

    Stats --> TM
    Logs --> QE
    Fwd --> QE
    Fwd -->|cursor commit| TM
    Stats -->|Query| QE

    Store -. constructs .-> TM
    Store -. constructs .-> MS
    Store -. constructs .-> OS
    Store -. constructs .-> OSS

    TM --> RT
    RT --> IB
    RT --> SV
    RT --> TC
    MS -->|TableWork| TM
    TM -->|run_work| MW
    MW --> FL
    MW --> SM
    MW --> IA
    MW --> CP
    MW --> LG

    TC --> OSS
    TC --> OS
    OSS --> OS
    TC -->|rebuild projection| DB

    FL --> TC
    SM --> CP
    SM --> TC
    CP --> OS
    CP --> IX
    CP -->|lease commit| TC
    IA --> IX
    IA --> TC

    QE -->|pin Arc TableSnapshot| TM
    QE -->|localize selected| OS
    QE --> IX

    OS -. impl .-> Remote
    OS -. impl .-> Cached
    OS -. impl .-> Legacy
    Cached -->|wraps| Remote
```

The ownership rule: `ObjectStore` owns bytes and localization; `TableController` owns liveness and allocates revisions; `ObjectTableStateStore` durably checks fenced revisions; the compaction drivers own transformation; `IndexRegistry` owns derived artifacts; the query engine owns planning; `MaintenanceScheduler` owns all cadence. `TableRuntime` owns one table's concurrency envelope (append fast path, flush serialization, policy cells) while durable transitions stay with the controller; `Store` is the composition root and the service facade the RPC layer calls.

## Durable state

Each object-backed table has one authority: a mutable HEAD, replaced by compare-and-swap, which selects one immutable catalog history. The history is a bounded parent-linked tree: most publications append a typed delta and periodic checkpoints materialize the complete table state. Unselected siblings are harmless upload-before-CAS orphans, not alternate authorities.

```text
<remote>/_finelog/tables/<table>/HEAD.json                    mutable pointer: generation, writer fence, tip ref
<remote>/_finelog/tables/<table>/catalogs/<gen>-<uuid>.json   immutable checkpoint or parent-linked delta
<remote>/_finelog/tables/<table>/objects/<uuid>.parquet       immutable data segments
<remote>/_finelog/tables/<table>/indices/<uuid>.fidx          immutable index bundles
<remote>/_finelog/tables/<table>/projections/<uuid>.parquet   immutable covering-projection artifacts
```

Every durable mutation — flush, compaction, index backfill, registration, activation, abort, retire, forwarding settlement, tombstone — updates one logical `TableState`. Forwarding settlement advances one target cursor and removes every object segment covered by the minimum configured target cursor in the same transaction. The state store computes a typed delta whose segment portion is one `UpdateSegments { additions, removals }` operation and whose metadata portion carries the resulting schema, migration, cursor, and high-water values. One publication may summarize several already-local-durable mutations, so generations increase strictly but need not be adjacent. The immutable node is uploaded first, then HEAD selects it with a fenced CAS. A failed CAS leaves an orphan node; an ambiguous response is settled only when HEAD selects that exact node and materialized state.

Recovery reads HEAD once, follows exact parent references back to a checkpoint, reverses that suffix, and folds it forward. A checkpoint is forced after 64 deltas or 1 MiB of serialized delta payload, bounding startup work independently of table size. Nodes identify one another by object ID and byte length only; provider version fields, ETags, and content hashes are not part of logical identity. Every node also records release deadlines for objects removed by its delta. GC retains the complete ancestry needed by every live or rollback-visible tip, then removes expired tree spans and released data only after their deadlines.

SQLite is the local persistent journal and query projection for object-backed tables; it may be ahead of HEAD while remote publication is owed. Recovery selects the higher catalog revision. A higher local revision can replace objects still named by the older remote HEAD after a locally committed compaction, retention pass, or relay settlement; recovery publishes that revision as a child of the claimed remote tip. An equal or lower local revision is rebuilt from the selected remote state. For legacy tables SQLite remains the single authority, guarded by the data-dir flock rather than a durable state store. Dropping a table publishes a durable tombstone; HEAD is never deleted. A missing HEAD with no catalog nodes means "never published", while a missing HEAD over surviving nodes is external damage. Such a table is **degraded**: reads and local accumulation continue, but publication is refused until an operator restores the known selected HEAD. An arbitrary or merely newest sibling is never inferred as authoritative.

Object-backed forwarding relays do not compact or build query indexes. They retain unsettled L0 objects, ship a greatest contiguous sequence prefix, and publish one settlement per namespace turn. The publication removes covered segments from the live snapshot immediately. Released bytes remain available to pinned queries and rollback states for the table's retention window; the collector deletes the exact release once that window expires. Relay catalog and collection work uses a separate I/O semaphore, so it cannot occupy the query-serving maintenance slots.

The published `persisted_high_water` carries the table's sequence allocator watermark, not just the max seq in published segments: a legacy import excludes archive-only rows and retirement deletes legacy catalog rows, so published segments can top out below sequence numbers the table already issued. Publishes clamp the mark monotone across revisions, and recovery seeds the allocator past it, so a recovered writer never reissues a sequence number.

## Control flow

### Write path

```mermaid
sequenceDiagram
    participant W as WriteRows RPC
    participant TM as TableManager
    participant IB as IngestBuffer
    participant MS as Scheduler
    participant FL as flush.rs
    participant OS as ObjectStore
    participant TC as TableController
    participant SS as ObjectTableStateStore

    W->>TM: append(table, batch)
    TM->>IB: validate, assign seq, append (short lock)
    IB-->>W: persist target seq
    MS->>TM: TableWork::Flush (aged or full buffer)
    TM->>FL: flush_to_objects
    FL->>IB: seal batch
    FL->>OS: stage immutable Parquet locally (UUID name, pinned)
    FL->>TC: commit_owing_publication(next TableState)
    TC-->>IB: advance local persisted watermark (local-disk ACK)
    TC->>OS: upload staged objects
    TC->>SS: fenced CAS commit (publication; retried by maintenance)
    SS-->>TC: new CommitToken
    TC->>TC: publish Arc<TableSnapshot>; rebuild SQLite projection
    TC-->>IB: advance published watermark (object-store ACK)
```

The append fast path never waits on durable I/O or the controller, and the flush path is **local-first**: it stages the UUID-named Parquet in the local cache and commits the local catalog before publication. Node-local deployments acknowledge only after the immutable objects and fenced catalog state reach object storage. Persistent-volume deployments may instead acknowledge the local commit while publication continues; only that mode can lose an acknowledged unpublished tail after total volume loss. A remote outage blocks object-store acknowledgements and leaves local-disk acknowledgements owed to HEAD until maintenance publishes them. On an ambiguous CAS (response lost), the controller re-reads HEAD and compares the writer fence, generation, exact selected node, and canonical materialized catalog value: the commit is durable, still owed, or fenced.

No buffer, catalog, or query lock spans a remote-storage operation. Publication runs after the flush releases its global permit and per-table lock. Object-store acknowledgement waits on the resulting published-watermark notification without retaining either lock. A tracked background task drives the per-table publication mailbox, where owed revisions coalesce so a hot table publishes its newest state instead of one HEAD swap per flush. GCS rate-limits mutations of one object name to roughly one per second, so the mailbox also keeps 429 backoff outside the local flush critical section.

Before its first publication after boot, a controller reconciles once against the remote: one listing of the table's `objects/` prefix, re-uploading any live referenced object that exists only in the local cache (a crash between ack and upload), and refusing to publish when a referenced object exists in neither place — that root and this catalog describe different histories. Every later publish uploads just the staged set it is carrying, with no listing.

### Read path

```mermaid
sequenceDiagram
    participant C as Query / FetchLogs / forwarder
    participant QE as query engine
    participant TM as TableManager
    participant OS as ObjectStore
    participant IX as IndexRegistry
    participant DF as DataFusion

    C->>QE: SQL / log read (deadline ≤ table max_query_time)
    QE->>TM: pin Arc<TableSnapshot> per referenced table
    QE->>QE: prune by snapshot metadata (seq/key bounds, partitions)
    loop selected segments only
        QE->>OS: cached_path(source ref)?
        OS-->>QE: local file, or remote URL + background warm
        QE->>IX: open advertised artifact refs (fail-open)
    end
    QE->>DF: cached files + remote URLs + pinned metadata
    DF-->>C: rows
```

Reads plan from immutable pinned snapshots and touch only what pruning selected. Each selected segment scans from its cached file when one exists; otherwise the scan reads the object's remote URL directly (the provider's backend is registered with DataFusion's runtime at store open) while a background fetch warms the cache for the next query — a cold cache never blocks a read. Index artifacts are opened by the immutable references the state advertises — never by deriving a sidecar path — and an uncached artifact is warmed in the background while this scan reads the source Parquet. Direct clients (Python/DuckDB) read HEAD and the published projection from object storage without the server.

The cache itself (`cached.rs`): a hit checks file size, returns the local file, and refreshes its recency without reading its contents. A truncated file is removed and fetched again; same-size changes are not detected. A fill downloads under a store-wide concurrency bound, checks the byte length, and lands the file by atomic rename. Writes are dual-ported — an upload's bytes also seed the cache, streamed uploads spool to the cache file while they transfer — so the flush → query path never re-downloads its own output. With `FINELOG_OBJECT_CACHE_GB` set, maintenance evicts least-recently-used cache files beyond the capacity, unlinking only behind the query-visibility write lock; unset retains everything. Staged files — written locally but not yet uploaded — are pinned and never evicted, because until publication they are the only copy.

### Maintenance dispatch

```mermaid
flowchart LR
    MS[MaintenanceScheduler<br/>cadence, fairness, limits] -->|TableWork kind| TM[TableManager::run_work]
    TM --> MW[table/maintenance.rs::run]
    MW -->|Flush| FL[flush.rs]
    MW -->|SpecMigration| SM[spec_migration.rs::advance]
    MW -->|Compaction| OD[compaction::object_driver /<br/>local_driver::compact_once]
    MW -->|IndexArtifacts| IA[index_artifacts.rs::maintain]
    MW -->|LegacyArchive| LG[legacy::archive / layout]
    MW -->|ObjectCollection| TC[controller: state GC,<br/>owed publications]
```

The scheduler owns cadence only; it names a `TableWork` kind and one call dispatches into the owning module. While a spec migration is pending it owns the whole cycle, because compaction or eviction would destroy its sources. Compaction runs under a `MaintenanceLease` that pins the definition version and exact inputs and rebases at commit time, so concurrent flushes commit freely; a lost lease leaves outputs as unreferenced objects for GC.

Object GC retains superseded catalog revisions for the longer of `max_query_time` and `rollback_window_ms`, then sweeps unreferenced objects across the `objects/`, `indices/`, and `projections/` prefixes after a 24-hour orphan grace period, and refuses to delete anything from a fenced writer. The reference set keeps every object a retained state names: data source, index bundle, and each projection artifact. A table whose migration was aborted stays on this GC path through its retained HEAD, so the aborted transition's objects age out normally; the intended residue is HEAD plus the current catalog revision.

### Cross-process fencing

```mermaid
sequenceDiagram
    participant A as writer A (old pod)
    participant H as HEAD
    participant B as writer B (replacement)

    A->>H: commit rev N (CAS ok, fence A)
    B->>H: claim_writer (CAS: fence A → fence B)
    A->>H: commit rev N+1 (CAS token stale, fence mismatch)
    H-->>A: fenced
    A->>A: stop writes, report table unready
    B->>H: commit rev N+1 (fence B) — ok
```

A process claims each table's fence at recovery (or at first commit for a runtime-registered table). Every later commit revalidates the fence recorded in HEAD, so a stale pod cannot advance a table a replacement owns.

### Recovery

Recovery is metadata-only: load each table's durable state, claim the fence, rebuild the SQLite projection when it is behind HEAD, and seed the sequence allocator past the published high-water mark — no data objects are downloaded, and cache contents never create visibility. Two states need recognition rather than rebuild:

- A durable state whose active and desired versions are both the legacy version 0 (an aborted first migration) selects the legacy path as authority. Recovery keeps the claimed fence, rebuilds nothing, and the retained HEAD neither blocks the boot nor prevents re-registering the table.
- A version-0 segment entry whose source points into the legacy archive rather than the object layout (an archive-only row retained until retirement) is rollback bookkeeping; cold recovery skips it, because its bytes are not in the object layout. Retirement does not release its archive key, because the table never deletes archive files; collection prunes an archive key that an older state released, without deleting the file.
- A remote root holding catalog documents but no HEAD marks the table degraded (see "Durable state" above): serving and local accumulation continue, publication is refused until an operator restores HEAD and restarts.

## Migration: legacy table → object-native

A table opts in via a `RegisterTable` RPC carrying a `TableSpec` with `operating_policy.l0_mode = L0_MODE_OBJECT_STORE` (`server/stats_service.rs`). There is no migration service and no activation RPC. Under object-store acknowledgement, a new table registered without a `TableSpec` gets a version-1 object-backed one, and startup gives one to each version-0 table that was never written and has no forwarding cursor (`Store::convert_unwritten_legacy_tables`). Otherwise the default remains `LEGACY_LOCAL`, and a version-0 table with rows needs the migration below.

Registration classifies the change (`store/table_spec.rs::definition_requires_rewrite`):

- **Metadata-only** (same physical layout, or an empty table): activates in one state commit, carrying existing segments.
- **Compatible rewrite** (layout/sort/partition change over existing rows — including *version 0*, a legacy table with no recorded definition): records a pending transition; background maintenance does the rest.
- **Incompatible logical change** (key change, dropped/retyped column, new required column): rejected up front.

```mermaid
stateDiagram-v2
    [*] --> DUAL_WRITE: RegisterTable vN+1 (compatible rewrite)\nfence_seq = MAX(max_seq), rows_total = migratable rows
    DUAL_WRITE --> BACKFILL: maintenance tick
    BACKFILL --> BACKFILL: rewrite ≤4 sources/tick through the\ncompaction executor, checkpoint by source identity
    BACKFILL --> VERIFY: structural completion — every source\nexamined, none pending
    VERIFY --> OBSERVING: activate in one commit\n(under the visibility write lock)
    OBSERVING --> RETIRED: rollback_window_ms elapsed\nretire source segments
    DUAL_WRITE --> [*]: AbortTableMigration
    BACKFILL --> [*]: AbortTableMigration
    VERIFY --> [*]: AbortTableMigration
    OBSERVING --> [*]: AbortTableMigration (rollback)
    RETIRED --> [*]
```

Semantics that make this safe:

- **Local sources only.** A version-0 import operates on rows the table still holds locally. Archive-only (`REMOTE`) rows are excluded from `rows_total` and never read — the legacy archive is never a migration source, so old remote data is never rewritten. A catalog row whose bytes exist neither on disk nor in the archive is dropped as unserveable: no reader can produce its rows and no source can supply them.
- **Structural completion.** The universe can shrink under the backfill (eviction, dropped phantom rows), so it finishes when a tick has examined every remaining source and found each already rewritten, restating the reported row total each tick — not when a count frozen at registration is reached.
- **Single-write-plus-alias.** After the fence, new rows are written once in the target layout and referenced from *both* the source and target query views until activation, so reads never lose data mid-migration and no row is written twice.
- **Fenced backfill.** Only sources with `max_seq ≤ fence_seq` are rewritten; each is checkpointed by a deterministic metadata identity over its object ID or path, provider token, byte size, sequence bounds, and row count, so a crash resumes exactly where it stopped. `fence_seq` is `MAX(max_seq)` over every segment, archive-only ones included — counting a segment the backfill will not touch can only raise the fence, the safe direction.
- **Coalesced batches.** One tick rewrites up to `migration_batch_sources` sources (default 1024, bounded by a decoded-bytes cap) through a single multi-input compaction and one fenced commit carrying every covered checkpoint identity, so a table of tens of thousands of small legacy segments pays per-batch rather than per-segment commit and HEAD costs. Backfill holds the table's flush gate only while snapshotting the catalog to assemble its batch — never across localization, rewrite, or commit — so concurrent writes ack normally under a running backfill.
- **Reads stay correct throughout.** The table serves from the filesystem path until `active_table_spec_version > 0`; the published state aliases both versions until activation.
- **Rollback window.** The observation window comes from `rollback_window_ms` (default 1 h), independent of `max_query_time`; retired objects are retained for the longer of the two. Abort before retirement restores the source version cleanly, reassigning post-fence writes back to it.
- **Adoption ends.** Retiring a version-0 import sets `table_heads.filesystem_adoption_disabled` durably (and recovery re-establishes it from published state, never lowering it). From then on the legacy directory is never a load source for that table, and `store/legacy/` mechanics stop applying to it.

Separately, `finelog-migrate` (in the image) is the older one-off `telemetry_v1` root-table splitter with its own prepare/verify/publish/retire procedure in `lib/finelog/OPS.md`; it is unrelated to the TableSpec machinery.

## Testing and rollout

### Local

1. **Unit + composed scenarios** (no credentials, deterministic): `cargo test` in `lib/finelog/rust` covers the fenced-commit, tombstone, recovery, lease-rebase, and migration contracts pointwise, and `tests/scenarios/` holds one file per failure case, each driving a real `Store` through the public surface plus the `test-util` seams over a local object directory. Protocol scenarios (crash-during-backfill-with-open-lease, fence-steal-with-ambiguous-CAS, cold-restart-from-objects-alone) check per-step invariants (monotonic revisions, HEAD consistency, referenced-object existence, gap-free sequences); incident journeys (legacy-import rehearsal, registration race, missing remote object, sustained remote outage, headless HEAD-restore repair, additive schema evolution across a migration) reproduce rollout failure points and validate the operator-visible outcome. New failure cases get their own module under `tests/scenarios/` over the shared `support` fixture. `FaultInjectingObjectStore` in `test_support` (compiled under the `test-util` feature, never in the served binary) is the reusable fault seam. The Python e2e suite (`uv run pytest tests` in `lib/finelog`) exercises the embedded server end to end.
2. **Shadow mode over a copied store**: copy a real store's *local* directory (catalog SQLite + newest segments + `.fidx` sidecars — not the bucket, which holds no index bundles), then boot `finelog-server --mode shadow --log-dir <copy>`. Shadow runs no maintenance — nothing compacts, evicts, migrates, or publishes — so the copy is a pure read rehearsal. The server refuses shadow with a `gs://`/`s3://` remote or forwarding configured. The benchmark harnesses (`finelog.benchmarks.query_measurement`, `log_query_bench`, `grafana_dashboard_bench`) run result-digest and latency comparisons against such a copy; `--debug-admin` additionally exposes `/debug/maintain`, `/debug/segments`, and `/debug/backdate` for parity harnesses (never in production).
3. **Migration rehearsal on the copy**: boot the copy in *live* mode with `--remote-log-dir` pointing at a disposable prefix (a local directory or a `ttl=1d` GCS path), register the object-backed TableSpec, and let maintenance run the version-0 import end to end — backfill, activation, observation, retirement — comparing row counts, sequence coverage, and order-independent per-column query digests against the shadow baseline before migration, after migration, after compaction, and again from a second server cold-recovering the remote layout into an empty local store.

### marin-dev

`marin-dev` is the natural staging target: its own archive (`gs://marin-us-central2/finelog/marin-dev`), cidr-only auth, no forwarding.

1. Build and publish the image (`ops-docker-images.yaml` or `finelog build-image`).
2. `uv run python lib/finelog/scripts/safe_deploy.py rollout marin-dev` — records the old digest, health-checks (`/health` body: `ok` vs `degraded`), auto-rolls-back on failure.
3. Register **one** table with an object-backed TableSpec; watch the migration phases through `/api/segments` and the stats introspection; verify queries and dashboards against pre-migration digests.
4. Rehearse the escape hatches on that table: `AbortTableMigration` mid-backfill, and rollback during the observation window.
5. Restart the service after activation to prove metadata-only recovery against the real bucket (no eager downloads, sequence continuity).

### Production

1. **Order**: hub before senders (`OPS.md` rule) — `safe_deploy rollout marin` for the GCE hub, then per CoreWeave cluster `uv run marin-deploy finelog rollout <cluster>`, preceded by `finelog deploy sync-secret <cluster>` when its Secret inputs changed (captures the Deployment revision, `pulumi up`, verifies ingest health, restores the ReplicaSet on failure; `Recreate` strategy keeps the single-writer invariant). `lib/finelog/scripts/deploy_forwarding.py` runs this order one step at a time, with the rollback gate and forwarding checks (`OPS.md`, "Deploying a change to the forwarding servers").
2. **Binary first, migration second.** The new binary serves legacy tables unchanged; nothing migrates until a TableSpec is registered. Roll the fleet, observe, then canary the object-backed spec on one production table.
3. **Canary gates**: the fencing design makes a botched rollout safe by construction — an old pod that comes back cannot advance HEAD once the new pod claims the fence. `retain_orphans` suppresses legacy-archive orphan deletion while a version-0 import is in flight.
4. **Rollback**: `safe_deploy rollback` / `marin-deploy finelog rollback --to-revision N` for the binary; `AbortTableMigration` or the observation-window rollback for a table-level retreat. Binary rollback is safe only before the new binary's first boot applies its ordered catalog schema migrations — an older binary refuses a newer catalog version — so after first boot the binary path is roll-forward. Table-level retreat stays available through each table's observation window either way.

### What retires when

`store/legacy/` (flat-key archive sync, eviction, layout rewriting), filesystem adoption, and the process-wide query-visibility lock all exist for legacy tables only. Each table that completes its version-0 import stops using them; when the last legacy table converts, they are deleted. The remaining deferred engineering work is provider-native multipart streaming for compaction outputs.
