# Marin storage tooling

Storage reporting for the `marin-*` GCS buckets, telemetry for CoreWeave
object storage, and bulk copies from CoreWeave prefixes.

## Storage report (on demand)

> **The weekly automation is retired (2026-09).** The `marin-*` buckets are
> scanned daily by [gcs.oa.dev](https://gcs.oa.dev) ([Open-Athena/marin-gcs-usage](https://github.com/Open-Athena/marin-gcs-usage)),
> which posts a running monthly digest thread (weekly bullets in the opening
> post, one reply per scan, owners per prefix) to Discord `#gcs-usage`. Use
> the tooling below for a manual run or a cross-check.

`generate_report.py` is a one-command orchestrator: it opens a tunnel to the
Iris cluster, submits the compute as Iris jobs, then publishes from the laptop
(the same tooling ran from a GitHub Actions runner until 2026-09).

```
scan_fs (Iris) ─> dedup (Zephyr) ─> render_report (DuckDB) ─> gist + Discord
```

```bash
# Full run, publish a public gist (default)
uv run scripts/ops/storage/generate_report.py

# Secret gist plus a Discord summary
uv run scripts/ops/storage/generate_report.py --gist secret --discord internal-discuss

# Reuse prior stages (cheap iteration): skip scan / dedup / report as needed
uv run scripts/ops/storage/generate_report.py --skip-scan --skip-dedup --skip-report
```

Key flags: `--gist {public,secret,none}`, `--discord <channel>`, `--workers N`,
`--history-dir`, `--run-id` (defaults to the UTC date; keeps Iris job names
unique across runs), `--change-threshold-gib`, `--dry-run`.

**Week-over-week diff.** Each run archives a compact per-`(bucket, dir_prefix)`
snapshot (prefixes ≥ 1 GiB, ~1 MiB) to `--history-dir`. The next run flags
prefixes whose size moved ≥ 100 GiB since the prior snapshot, split into
**Increases** (shown first) and **Decreases**. The first run establishes a
baseline. Snapshots are dated UTC; a run never diffs against a same-date
snapshot.

**Modules:** `scan_fs.py` (distributed object scan over GCS, CoreWeave, and R2
via `rigging.filesystem`), `render_report.py` (DuckDB
rollup + diff + markdown), `generate_report.py` (orchestrate + publish).

**Automation.** None. The `ops-storage-report` workflow that ran this weekly
from GitHub Actions was deleted in 2026-09 (see above); run `generate_report.py`
from a laptop with a reachable `marin` controller. Discord posting uses the
channel webhook resolved by `scripts/ops/discord.py` (no bot).

**Prereqs:** `gh` (for `--gist`), `gcloud` + ADC (fetch `report.md`), a
reachable `marin` controller, and the channel webhook for `--discord`.

## Bulk copy between CoreWeave prefixes

`copy_prefix.py` copies every object below one CoreWeave prefix to another. It
submits an Iris job through the `marin` hub, which hands it off to the
CoreWeave cluster in the source's region (`--run-near destination` picks the
destination's). Zephyr workers stream the files:

```bash
export CW_KEY_ID=<key-id> CW_KEY_SECRET=<key-secret>
uv run scripts/ops/storage/copy_prefix.py \
  --from s3://marin-us-east-02a/marin/<prefix> \
  --to s3://marin-us-east-08a/marin/<prefix> \
  --dry-run                       # list the source and shard records from this machine; submits no job
```

The job packs source files, in key order, into 32 GiB shards and splits any
shard with more than 2,000 files. Each Zephyr
worker copies one shard eight files at a time with the per-object checks of
`fsutil verified-copy`. Uploads use fixed 50 MiB parts and publish only when
complete. Each upload's ETag is checked against the bytes read, and objects
smaller than one part are read back and hashed. These checks prove that a
destination object holds the bytes the worker read.

The bytes read are also compared with the source's own ETag when that ETag is an
MD5 of the content: a single upload, or a multipart upload whose part size the
store reports. A mismatch fails the file. Every other file is copied and
recorded as not checked against the source, with one of these reasons:
`no_etag`, `etag_not_md5`, `encrypted`, `part_size_unavailable`, `uneven_parts`,
or `recorded_before_check` for a shard copied before the check existed. For
such a file, that the bytes read are what the source stores rests on HTTPS and
the size check. For a multipart file that matched, the record also stores the
part size and part count, so its ETag can be recomputed from any copy of the
bytes after the source is gone. Before a multipart mismatch fails a file, the tool checks that
the first and last parts fit an even layout; it does not look at the parts in
between, so a file with uneven middle parts and matching ends would fail
rather than count as `uneven_parts`. The dry run prints how many source ETags are single uploads,
multipart, or other; the completion record and the last line of output count
the checked and unchecked files. After every file in a shard
passes, the worker writes the shard's record under
`<destination>.copy-status/shards/`. When all shards are done, the job checks
every destination object's size and ETag against the records and writes
`<destination>.copy-status/complete.json` last.

Rerunning the same command resumes the copy one whole shard at a time. A shard
is skipped when its record exists and every destination object still matches
it; every other shard is copied again in full. A
shard's ID covers its files' keys, sizes, and source ETags, so a changed source
file is copied again. Destination files outside the source are left untouched
and unchecked. `--max-workers` (default 50, at 2 CPUs and 8 GB each) bounds the
Zephyr pool so the copy fits in the CPU node pool. `--priority batch` runs the
job and its workers in the preemptible batch band; the default leaves the band
to Iris, which runs a job submitted from a machine as interactive.

CoreWeave rejects `CopyObject` between buckets in different regions
(`InvalidRegion`), so every byte passes through a worker. The source must be
a CoreWeave prefix; R2 is not supported yet.

### Copying to a Hugging Face bucket

`--to hf://buckets/<owner>/<bucket>/<prefix>` copies a CoreWeave prefix into a
Hugging Face bucket. The bucket must already exist; the tool creates none.
Export `HF_TOKEN` with write access to it alongside the CoreWeave key. Iris
forwards both to the job. The job runs near the source.

```bash
export CW_KEY_ID=<key-id> CW_KEY_SECRET=<key-secret> HF_TOKEN=<token>
uv run scripts/ops/storage/copy_prefix.py \
  --from s3://marin-us-east-02a/marin/<prefix> \
  --to hf://buckets/<owner>/<bucket>/<prefix> \
  --dry-run
```

A bucket file has no ETag, so the checks differ from a CoreWeave destination:

- A worker copies one shard's files to its own disk first, with the same
  source checks, so each worker's disk request is its largest shard plus 8 GiB.
  The dry run prints the largest file and that disk size.
- Each worker gets 32 GB of memory instead of 8 GB. With 8 GB, workers were
  killed for memory while uploading a shard. In a complete copy on 100 workers
  (2026-12-04) the peak per worker was 15.8 GB at the median and 23.8 GB at most
  (`memory_peak_mb` in the `iris.task` Finelog table), so 32 GB leaves about a
  third spare.
- Set `--max-workers` below what the cluster's CPU pool holds at 32 GB a worker.
  Iris prefers the CPU pool for a worker, but one that does not fit can be placed
  on an accelerator node, where it takes CPU and memory and no GPU. On
  `cw-us-east-08a` the pool is 4 nodes of 64 vCPUs and 512 GB
  (`lib/iris/config/cw-us-east-08a.yaml`, read 2026-12-04), one of which also
  runs the Iris controller: about 56 to 60 workers, fewer with other CPU work
  running. The copy of 2026-12-04 ran 100, so by those numbers about 40 landed
  outside the pool; their placement was not looked up.
- The worker computes each file's Xet hash from the bytes on its disk, uploads
  the files, and requires the bucket to list each one with that size and hash.
  A file that already has them is not uploaded again. A bucket file with other
  content is never replaced: the shard fails until someone removes the file,
  and the dry run counts the files already at the paths to copy. A file this
  run uploaded that then differs is deleted and the shard fails.
- Shard records store each file's Xet hash and the SHA-256 of the bytes read
  from CoreWeave. Resume and the final pass compare the listed size and Xet
  hash with the records. Records are read back up to 1,000 per request, because
  the Hub limits requests per five minutes and one request per record stalled
  the final check of a large copy for as long as it took to wait the limit out.
- A source file above 500 GB stops the job before any copy; Hugging Face
  rejects such a file.

An interrupted run leaves the files it uploaded and no record for the
unfinished shard. The rerun reads that shard again and uploads only what the
bucket lacks. Nothing is ever deleted at the source.

## CoreWeave storage telemetry

Grafana reads CoreWeave object-storage usage and quotas directly from the
CoreWeave Prometheus API (`https://observe.coreweave.com`). The
`coreweave-observe` datasource sends a token that has the Observability Viewer
role. The token is in OpenBao at `secret/grafana/coreweave-observe` (key
`COREWEAVE_OBSERVE_TOKEN`). No collector writes these values to Finelog.

The rules and the Storage dashboard use 2 metrics:

- `billing:object_storage_used_bytes:total` gives the used bytes for each
  bucket, zone, and storage class.
- `cwobject_quota_info` gives the active quota for each zone (`quota_zone`
  label) and storage class.

The queries use only the `STANDARD` storage class. They add the bucket bytes
for each zone and compare the sum with the zone quota. The group
`coreweave-storage` in `infra/grafana/provisioning/alerting/rules.yaml` has the
queries.

| Rule | Fires when | Delivery |
|---|---|---|
| `CoreWeaveStorageQuotaExceeded` | Usage is above the zone quota for 5 minutes | Critical, `#marin-alerts` |
| `CoreWeaveStorageQuotaPredicted` | The usage trend gets above the quota in 24 hours | Warning, `#marin-alerts`, again after 4 hours |
| `CoreWeaveStorageHeadroomLow` | The usage trend gets above the quota in 72 hours, and usage is below the quota | Warning, `#marin-alerts`, daily 15:00–16:00 `America/Los_Angeles` |
| `CoreWeaveStorageTelemetryMissing` | The usage metric has no samples for 12 hours, a zone has usage but no active quota, or the API returns an error | Warning, `#marin-alerts` |

The trend is the faster positive slope (`deriv`) of the zone usage over the
last 24 hours and over the last 72 hours, with one point each hour. If the
slope is not positive, the forecast is the current usage. The slope needs at
least 2 of these hourly points. Until a new zone has them, it has no forecast,
and the 2 forecast rules do not evaluate it. Forecasts assume that recent growth
continues. New writes and cleanup make them less accurate.

The `storage-afternoon` interval and the `storage-daily` policy in
`infra/grafana/provisioning/alerting/` own the daily schedule. The 23-hour
repeat lets the next afternoon get a reminder after daylight saving time starts.

When a storage warning fires:

1. Open the Storage dashboard and find the zones and buckets that grow.
2. Open the [CoreWeave size-over-time viewer](https://cw-s3.oa.dev/?v=time).
   Compare its scan time with the dashboard.
3. Trace the growing prefixes to jobs or experiment records before you name a
   person. Mention an owner in the alert thread only after you verify the
   evidence and their Slack user ID.
4. Arrange cleanup, or move new writes to a different zone.

For a quota warning, also compare the zone values with the
[CoreWeave quota page].

When `CoreWeaveStorageTelemetryMissing` fires, first do a check of the token
and the API:

```bash
TOKEN=$(bao kv get -field=COREWEAVE_OBSERVE_TOKEN secret/grafana/coreweave-observe)
curl -sS -H "Authorization: Bearer $TOKEN" \
  'https://observe.coreweave.com/api/v1/query?query=count(billing:object_storage_used_bytes:total)'
```

A 302 to `console.coreweave.com/login` shows that CoreWeave rejected the token.
Cloudflare in front of the API rejects the `Python-urllib` User-Agent (error
1010). `curl` and Grafana do not have this problem.

When the alert has the label `missing="quota"`, the quota alerts cannot evaluate
that zone. Compare the zone with the active quotas on the [CoreWeave quota page].

[CoreWeave quota page]: https://docs.coreweave.com/products/storage/object-storage/manage-quotas
