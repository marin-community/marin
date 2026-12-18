# Marin storage tooling

Storage reporting for the `marin-*` GCS buckets and telemetry for CoreWeave
object storage.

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
