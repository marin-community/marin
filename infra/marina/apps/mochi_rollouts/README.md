# Mochi rollouts

Open the [Mochi rollout applet](https://applets.marina.oa.dev/a/4e4b5c39-f669-4d7c-bc16-89eefd8c1df4/).
Choose a retained run or paste an `s3://` or `gs://` rollout path. For SkyRL
`schema_v7` archives, follow the phase and step folders, then choose a ZIP
and a record. The app also opens JSON, JSONL, and their gzip variants.
The original sampled charts are linked from the app.

The dropdown uses retained storage paths verified against the
[Mochi data-mix campaign](https://github.com/marin-community/marin-logbooks/issues/91).
When adding a run, check that the archive contains rollout records before adding
its mix name and version to `web/app.js`.
