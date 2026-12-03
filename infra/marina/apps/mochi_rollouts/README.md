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
The app links to the original sampled charts while revision 3 is retained.
Links to the two private sample datasets stay available after Marina prunes
that revision.

The dropdown uses retained storage paths verified against the
[Mochi data-mix campaign](https://github.com/marin-community/marin-logbooks/issues/91).
When adding a run, check that the archive contains rollout records before adding
its mix name and version to `web/archives.ts`.
