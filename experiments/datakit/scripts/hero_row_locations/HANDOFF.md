# Hero provider row locations, December 14, 2026

[Issue #11999](https://github.com/marin-community/marin/issues/11999) tracks the
metadata release. This checkpoint measures how many selected document occurrences
have verified provider locations. Repeated selections count separately. It covers
16,360,711,569 of 16,378,072,942 occurrences (99.894%). The text reconstruction
of [cluster 22](../../../../docs/reproducibility/hero-cluster22-handoff.md)
is a separate milestone. Harrier joins and public release remain outstanding.

## Recompute coverage

From the repository root with Marin dependencies and CoreWeave East read access,
run the [pinned replay](replay_20261214.sh). It reads the frozen selection,
160 locator receipts and the earlier cluster 6, 13 and 22 evidence. It writes
the report to stdout. It does not launch workers or read raw provider corpora.

```bash
bash experiments/datakit/scripts/hero_row_locations/replay_20261214.sh > /tmp/hero-coverage.json
jq '.clusters | to_entries[] | select(.value.target_reached == false)' /tmp/hero-coverage.json
jq '[.clusters[].remaining_by_source | to_entries[]] | group_by(.key) |
    map({source: .[0].key, missing: map(.value) | add}) | sort_by(-.missing)' /tmp/hero-coverage.json
```

[The rollup](all_cluster_coverage.py) checks cluster, source and quality bucket
totals. It takes the larger of overlapping legacy and current counts for each
source in a cluster to avoid double counting. The 99.5% threshold applies
separately to each cluster. Only cluster 30 falls short, with 496,951,751
verified out of 500,097,511. It needs 645,273 more. Common Crawl Focus accounts
for 3,028,099 unresolved occurrences there and 14,826,340 of the 17,361,373
unresolved across all clusters. Other sources account for 2,535,033.

## HPLT evidence

All 366,134,320 selected HPLT occurrences matched. The join combined 144
original files and 159 files with current coordinates. The final checks on
shards 226 and 642 verified UUID order and exact text across 11,328,436
eligible rows. Current coordinates do not establish historical byte offsets.
See [text verification](hplt_current_text_witness.py),
[coordinate recovery](hplt_current_coordinates.py) and
[partition audit](compact_source_replay.py). Both the join and the independent
audit finished on all 64 workers. The replay includes the sealed receipt
with SHA-256 `4ac341682b7523311ba1eb8e5d298a47efe8c27e7fb56d5cd115fe3f69fd8d73`.

## Resume Common Crawl Focus

At 17:39:55 UTC on December 14 the first conditional GET for archive 457's CDX
returned HTTP 503 from Amazon S3 through CloudFront, without Retry-After or any
usable payload. The trial stopped there. Archive 777 also returned 503 in the
previous run. The cause is unknown. Ask the provider about access to the
supplemental prefix or a mirror with matching content.

The table gives campaign indices, provider objects and expected byte counts.
Use one conditional GET per object with the quoted ETag in If-Match, identity
encoding and no redirects. Allow at least two seconds between starts. Stop on
the first error. Check both CDX files before fetching either WAT.

| Archive | Object | Bytes | ETag |
| --- | --- | ---: | --- |
| 457 | [CDX](https://data.commoncrawl.org/projects/cc-open-athena-test/CC-SUPPLEMENTAL-2026-22/segments/20260522204839/cdx/warc/CC-SUPPLEMENTAL-2026-22-20260522204937-20260523014937-00223.cdx.gz) | 1099903 | `"b7cbc4c5c027219aa782c711509ed267"` |
| 777 | [CDX](https://data.commoncrawl.org/projects/cc-open-athena-test/CC-SUPPLEMENTAL-2026-22/segments/20260523153827/cdx/warc/CC-SUPPLEMENTAL-2026-22-20260523153923-20260523193923-00047.cdx.gz) | 1038104 | `"0cd0e0d348dff7bf4c7cd7752c1ac909"` |
| 457 | [WAT](https://data.commoncrawl.org/projects/cc-open-athena-test/CC-SUPPLEMENTAL-2026-22/segments/20260522204839/wat/CC-SUPPLEMENTAL-2026-22-20260522204937-20260523014937-00223.warc.wat.gz) | 83810567 | `"4fd9ac87ac6a3a8281ad8cbd64616aa9-10"` |
| 777 | [WAT](https://data.commoncrawl.org/projects/cc-open-athena-test/CC-SUPPLEMENTAL-2026-22/segments/20260523153827/wat/CC-SUPPLEMENTAL-2026-22-20260523153923-20260523193923-00047.warc.wat.gz) | 74978402 | `"bd5c38d188ca0f8dcd0074aeba7bb616-9"` |

Archive 457 CDX SHA-256 is `1a338e6a85a7c6de3696147bd028d02aea7473f5a52e8979a0bef0e5a13a381d`.

Archive 777 CDX SHA-256 is `bd09447135c5ca898cf18d3dc78e59fcdd35205d145e32f41332a99be1eb80de`.

The full inventory has 4,573 pairs. Preserve the 392 verified pairs.
Only continue after all four test reads and both physical claim audits pass.
Verify the prior WAT digest for archive 265. Keep reads serial with bounded
retries and stop on persistent 503s. Reconcile all pairs with the frozen
claims and their multiplicities before adding a new receipt to the rollup.
The trial requires no original WARC downloads.

The campaign runner and local caches remain in the original checkout under
`scratch/hero-all-clusters-focus-20261205/`. The sibling directory
`hero-all-clusters-20261204/` contains `focus-trial-handoff.json`,
`focus_trial.py`, the failed trial status and logs. Preserve the failed
attempt and use a fresh trial record when retrying. The reader checks prior
request history. A fresh clone can recompute coverage from private storage
but needs the campaign workspace to resume the interrupted scan.
