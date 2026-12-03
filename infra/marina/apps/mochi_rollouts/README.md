# Mochi rollouts

Open the [Mochi rollout applet](https://applets.marina.oa.dev/a/4e4b5c39-f669-4d7c-bc16-89eefd8c1df4/).
Choose a retained run or paste an `s3://` or `gs://` rollout path.
The app lists the training ZIPs across steps and caches the listing in your
browser tab. Filter by step or archive ID, then select a rollout to open its
conversation beside the list. If a ZIP contains several records, use the
record selector above the transcript. The address bar links to that selection.
Visible rows show the outcome, stop reason, and reward for their first
conversation. The selected row follows the conversation you open. The
browser loads and caches summaries as you scroll.
The app also opens JSON, JSONL, and their gzip variants.
Open **Sampled charts** to use the original .129 and v2-mix-026 sample
views and their campaign and validation reports. The private sample assets
ship with the viewer at `sampled/index.html`.

The dropdown uses retained storage paths verified against the
[Mochi data-mix campaign](https://github.com/marin-community/marin-logbooks/issues/91).
When adding a run, check that the archive contains rollout records before adding
its mix name and version to `web/archives.ts`.

## Release the viewer

Use the release helper to carry the sampled charts forward from a retained
private revision. It downloads the bundle to a temporary directory, checks the
asset hashes during the build, and calls `marina release` with the observed base
revision. Publishing requires the chart bundle.

```bash
uv run python infra/marina/apps/mochi_rollouts/web/release_with_charts.py
```

Add `--release-branch BRANCH` for a pushed integration branch or
`--dry-run` to check the package without publishing. Local builds without
a staged sample bundle can still browse rollout paths.
