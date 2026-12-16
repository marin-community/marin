# Hublot

Open `/hublot/` in Marina and enter an exact Finelog run ID, Iris job path, or
execution UID. A link with `?run=<execution-id>` opens the recorded run.
Hublot searches the last seven days on the Marin Finelog hub. For older
execution UIDs, it uses retained Iris attempt records to find a run's SkyRL
telemetry. Iris began writing these records in November 2026. Coverage varies
by cluster. If automatic lookup fails, try the run's UTC start date. Links
opened with a date keep it in the URL. If a name matches multiple executions,
choose one by cluster and job. The time bar controls the chart range.

For active runs, **Overview** checks Finelog every 15 seconds. The dot beside
**Live** turns into a spinner during each check. Select a time range or pause
to inspect it. Choose **Follow latest** to resume. **Stale** means a read
failed, a check is overdue or telemetry has gone quiet.

Select a stage or stream to open its inspector. Select a batch wait in the
Trainer card to focus the shared time range. Inference shows request counts,
KV cache usage, and mean prefill and decode time per finished request when
those samples are available. Model input and Model output show fleet token
rates. Select **Per GPU** when the configured inference GPU count is available.
The graph samples fleet request counts and token rates automatically for the
selected time range. The Inference chart reuses those counts and samples timing
or KV cache usage when you select that tab. Each sampled point covers up to
30 seconds. Hublot also loads detail for every chart in the selected range,
including charts you have yet to open. The progress bar appears when you
open a run, select a new range or request detail. Select **Load detail**
to move a chart ahead of background reads.
Select ten minutes or less for 10-second points and per-engine charts.
Checkpoint and evaluation bands use the trainer's logged timer names and durations.
White chart backgrounds mark gaps between recorded phases.

## Buffer

Open **Buffer** or choose **Replay rollout buffer** in Trainer. Drag the timeline
or pick a step. **Wait starts** shows what the trainer still needs. **Just before**
and **Just after** show the whole batch leaving at once. Each bar division
represents one batch quota. Policy age counts updates since dispatch. Groups
assigned to later batches cannot fill the next batch. Leases include work that
has yet to start. Scrubbing pauses refresh. Choose **Return to live** to catch up.

With buffer snapshots, the pane shows the last reading at the cursor and leaves
gaps between missing readings. On older rolling runs Hublot estimates arrivals
from the final retry of each response and selections from the trainer waits.
Replay needs one archived attempt matching the Iris job. Hublot waits for
SkyRL to report `rollout_retries` for every response before counting a group.
It reads the quotas from startup logs and the family column from a versioned
training panel. Each step shows how many batch assignments Hublot estimated
from completion order when trainer records were missing. If the trainer
selected a group that the archive lacks, the selection stays unavailable.
Choose **Check latest** or **Return to live** to pick up late records.

## Rollouts

**Rollouts** checks the archive every 10 seconds while you follow an active
run. An attempt may finish long before it appears here. The worker can wait
for the other samples in its group and for grading before saving the group.

Moving over the rows or using the table pauses updates. A shared link opens
the saved snapshot. Choose **Follow latest** to resume, or **Check latest**
to refresh a filtered or paged view once. After training ends, use **Check
latest** to pick up late attempts. **Columns** saves your choices in this
browser. If the browser blocks storage, the choices last until you leave the tab.

Select **By task** to find repeated failures. Each row
shows how many attempts failed and how many were retries. Hublot groups
attempts by task ID and lists training and each evaluation separately.
Failures include recorded errors, infrastructure failures, invalid tasks and
invalid submissions. The table shows how many failures were invalid submissions.
A zero reward or a missing grade alone doesn't count as a failure.

Select a task to compare its samples. Retries share a sample number with
the first attempt. Open an attempt to read the messages, tool calls or
recorded error. **Copy link** includes the archive snapshot and the selected
message. The back links restore the page, sort and search.

**Generated tokens** adds up the tokens in all replies for one attempt.
**Longest response (tokens)** counts the tokens in its longest reply.
When the archive includes
`timing/conversation`, Hublot shows the time from the first model call
through the last, including gaps between turns and excluding final grading.
A dash means the attempt has no measurement. Some runs record time only
for the final attempt of each sample.

Search checks prompts, replies, tool calls and results across all pages.
When you select a task, search results include only its attempts.
Select a match to open the exact field in the stored JSON.

## Finelog reads

Marina authorizes access to the named app and proxies its read API. Hublot
looks up the controller start and end first. It reads settings and recorded
phases for the resolved window of 10 seconds to 7 days. Rollout metrics load
after the timeline. Wide windows show counts, rates, and mean durations in
time buckets. A finished attempt can add activity to earlier buckets. Hublot
shows idle buckets between recorded attempts once the rollout pages finish.
Zooming keeps cached rollout points visible while Hublot reads the selected
range. Select ten minutes or less for individual attempts, wait
distributions, and recorded tool breakdowns when the records fit. If the
full step history exceeds the read limit, Hublot loads the recorded phases
in pages and shows the timeline after those pages arrive. Opening Dispatch
also loads the records needed for wait coverage and prompt occupancy.
The graph reads up to
twelve short slices, starting near recent activity. Open charts can read
more samples while waiting for detail, up to 72 slices per overview.
The first request reads up to four slices. Later requests read up to twelve
and skip the intervening data. Background detail reads requests and token
rates before inference timing and KV cache. Opening a tab brings its metrics
forward in the queue. Selections over two hours start with a 20-minute page.
Later pages cover up to two hours. Charts fill in as each page arrives.
Each Marina worker runs one Hublot read at a time and waits at least two seconds
after a background read before accepting another. Detail uses time buckets
for long windows and engine samples for short ones. Changing the time range
updates the queue to the new range.
Finelog adds observed counter increments across engines and skips resets and
gaps. For timing, Hublot matches each engine's request count and duration sum
within 50 ms. A missing or ambiguous pair leaves a gap. Finelog averages
gauges within each engine before combining engines.
Counter reads include 15 seconds of samples on either side. The overview looks
30 minutes ahead for spans that finish outside the window. Hublot asks for a
shorter window when a read reaches the record, size, or time limit.

The signal definitions in `web/src/contracts.js` drive both the browser charts
and the server predicates. Run `npm run sync-query-contract` in `web/` after
changing a signal. The app build checks the generated Python contract.

## Run sidecar

A run can serve its own Hublot from its Iris task. Start the sidecar as a
background process beside the run's entry point, from the repository root:

```sh
python -m infra.marina.apps.hublot.backend.sidecar \
  --archive s3://bucket/path/run-records
```

The sidecar registers the Iris endpoint `hublot`. Open
`/proxy/<namespace>.hublot/` on the Iris dashboard origin, for example
`https://iris.oa.dev/proxy/user.job.hublot/`. That link opens the run's
**Rollouts** view.

The sidecar reads the task's regional Finelog store, because the federation
hub admits only controller tokens. It reads rollouts from `--archive` and does
not look up the archive in Finelog. It serves rollouts only for its own task
attempt, which is the run's execution, and rejects other executions. It runs the `build_command` from
`applet.toml` in a background thread, with the task image's Node. The API
serves during the build. The page shows a build message until the build
finishes. A build failure writes a warning to the task log, and the page stays
unavailable. The sidecar runs in its own process, so a Hublot failure does not
stop the run. The job needs egress to `registry.npmjs.org` for `npm ci`.

## Validate and release

```sh
npm --prefix infra/marina/apps/hublot/web test
uv run --package marin-marina --group test pytest infra/marina/apps/hublot/tests
HUBLOT_FINELOG_URL=cf-access+https://iris.oa.dev/proxy/system.log-server \
  uv run marina release infra/marina/apps/hublot --local
```

The loopback preview uses your cached Iris login for Finelog. For S3 archives,
mint and export temporary credentials before starting the preview. Follow the
[CoreWeave login guide](../../../../docs/ops/coreweave-user-migration.md).
Open `/hublot/` at the printed origin. In production, the app uses the Marina
service identity and VPC path to the internal Finelog hub, as Zephyr does.

A Marina operator can register the named app after merge using the normal
application release from a clean current-main checkout. For Rollouts, first
verify that the deployed Marina runtime includes FineStore's projected scan and
that Marina's storage identity can read the archive prefixes users will browse.

```sh
uv run marina release infra/marina/apps/hublot --base-version 0
```

After release, sign in at the production `/hublot/` route and open the
largest reference window in the private handoff. Check that the full window loads.
