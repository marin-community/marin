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

`coreweave_usage.py` reads two CoreWeave metrics and writes their current
values to the Finelog `storage.usage` table:

- `billing:object_storage_used_bytes:total` gives the used bytes for each
  bucket, zone, and storage class.
- `cwobject_quota_info` gives the active quota for each zone and storage class.

Each row has these fields:

```text
provider       coreweave
metric         used_bytes or quota_bytes
zone           CoreWeave availability zone
bucket         bucket name for used_bytes; empty for quota_bytes
storage_class  CoreWeave storage class
value_bytes    raw metric value in bytes
observed_at    time of the CoreWeave metric sample
collected_at   time of the collector run
```

The collector does not calculate storage cost. It keeps the source byte values
so Grafana can compare used storage with the current CoreWeave quota. It fails
if a used zone has no quota series. It does not use a fixed quota value.

Run a local check with a CoreWeave token that has the Observability Viewer
role:

```bash
COREWEAVE_API_TOKEN=... \
  uv run python -m scripts.ops.storage.coreweave_usage --dry-run
```

`.github/workflows/ops-coreweave-storage.yaml` schedules the collector hourly at
minute 17. The workflow writes to the `marin` Finelog server through the
standard GCP SSH tunnel. It needs the repository secret
`COREWEAVE_API_TOKEN` and fails without it, because a green run that collects
nothing hides a frozen dashboard. The collector does not run on an Iris
CoreWeave controller or worker, so restarting those services does not restart
collection.

GitHub scheduled runs are best effort. Production runs have been 4–10 hours
apart despite the hourly cron; see the
[collection-gap incident](https://marina.oa.dev/echo/wiki/1036).

The Grafana `Storage` dashboard shows bucket bytes and quota use for each zone.
The `CoreWeaveStorageQuotaExceeded` rule pages after usage stays above the live
zone quota for five minutes. The critical notification reaches Slack and opens
the Loom ops agent on that alert thread. The rule reads the quota metric, so it
also follows a later quota change.

`CoreWeaveStorageHeadroomLow` warns when recent growth projects a zone and
storage class will exhaust its current quota within 72 hours. The daily warning
applies while measured usage is below quota.
Its alert links the [CoreWeave size-over-time viewer](https://cw-s3.oa.dev/?v=time)
and opens a Loom storage investigation. Compare the viewer's scan timestamp,
bucket and prefix growth with the live quota samples in the Storage dashboard.
Trace growing prefixes to jobs or experiment records before attributing writes
to a person. Mention an owner in the alert thread only after verifying both the
evidence and their Slack user ID; otherwise report the likely source and the
uncertainty without a mention.
Grafana evaluates it every five minutes and delivers notifications to
`#marin-alerts` between 15:00 and 16:00
`America/Los_Angeles` each day, leaving at least an hour before a 17:00 finish.
The notification repeats after 23 hours, so the next afternoon is eligible
even when daylight saving time begins. Changed alert groups can notify again
within the window. The `storage-afternoon` interval and `storage-daily` policy
in `infra/grafana/provisioning/alerting/` own this schedule.

`CoreWeaveStorageQuotaPredicted` warns at any time of day when recent growth
projects usage above the current quota within 24 hours of the evaluation.
It uses the faster positive linear regression over the last 24 or 72 hours,
measured at the source `observed_at` timestamps. The 24-hour estimate needs at
least three distinct observations spanning eight hours; the 72-hour estimate
needs at least six spanning twenty-four hours. These windows tolerate the
observed collection cadence. Both warnings use these trends. Their horizons are
24 hours and 72 hours from evaluation and include the age of the latest source
observation. Repeated collections of the same source timestamp count once.
Insufficient history or no positive trend leaves the forecast at current usage.
The 24-hour exhaustion warning repeats every four hours while it fires.

The critical page and both warnings share one query that groups bucket bytes
by zone and storage class, deduplicates retried collection rows, and uses the
newest snapshot for each group. The critical page reads measured quota use.
The warnings read the projection. They require a collection and source
observation from the last twelve hours. Their five-minute pending period
suppresses brief changes between evaluations.
Forecasts assume recent growth continues. Collection gaps, unexpected new
writes, and cleanup limit their accuracy. Check the Storage dashboard's bucket
curves to identify the active writers and arrange cleanup or redirect new
writes before leaving for the day.

The `CoreWeaveStorageTelemetryMissing` rule sends one Slack warning when the
newest collector timestamp is more than twelve hours old. It reads `collected_at`,
so the warning reports whether the workflow delivered telemetry without
creating one alert for every bucket and quota series. Check the workflow
history first:

```bash
gh run list --workflow ops-coreweave-storage.yaml --limit 10
```

If GitHub did not create a run during the window, restore collection with
`gh workflow run ops-coreweave-storage.yaml`. If a run failed, inspect it with
`gh run view <run-id> --log-failed`. `collected_at` is when the workflow fetched
a row, while `observed_at` is the CoreWeave metric timestamp. Compare them in
Finelog when the workflow succeeds but the Storage dashboard appears frozen.

For a quota warning, check the zone values in the Storage dashboard and in the
[CoreWeave quota page].

These rules read the `storage.usage` namespace, which exists only after the
collector writes its first rows. Until then Finelog reports the namespace as
missing. The daily headroom warning keeps its last state on query errors.
Other storage rules alert on non-retryable query errors. Run the collector
once when you add a rule that reads a new namespace. A retryable
Finelog service failure returns no data and stays normal; `FinelogFleetUnhealthy`
reports the outage instead.

[CoreWeave quota page]: https://docs.coreweave.com/products/storage/object-storage/manage-quotas
