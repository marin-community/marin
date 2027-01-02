# Hublot

Open `/hublot/` in Marina and enter an exact Finelog run ID, Iris job path, or
execution UID. A link with `?run=<execution-id>` opens the recorded run.
Hublot searches the last seven days on the Marin Finelog hub. For older
execution UIDs, it uses retained Iris attempt records to find a run's SkyRL
telemetry. Iris began writing these records in November 2026. Coverage varies
by cluster. If automatic lookup fails, try the run's UTC start date. Links
opened with a date keep it in the URL. If a name matches multiple executions,
choose one by cluster and job. The time bar controls the chart range.

Switching panes keeps the current run in tab memory for up to an hour.
You can return to your charts, buffer position and last rollout page.
Hidden panes stop polling. **Open run** starts a fresh read. Reloading
or closing the tab clears the data.

For active runs, **Overview** checks Finelog every 15 seconds after the
previous check finishes. **Checked** shows the last successful check.
**Latest activity** shows when the run last reported work. A worker
snapshot alone leaves that time unchanged. **Partial** means some chart
data or timings are outstanding. Older curves stay visible while Hublot
updates them. A failed check, 45 seconds without a successful check or
two minutes of quiet telemetry marks the display **Stale**. Select a point
or range to pause. Choose **Follow latest** to resume.

When workers report unfinished responses, open the active count to see
each task family's count and oldest age at the last snapshot. Each response
counts once through retries and individual grading. A complete empty
snapshot means idle. Missing workers or runs without this signal show
unknown. Snapshots over a minute old are stale and drop out after five
minutes. These ages cover the whole response. Completion events alone
cannot tell which tool or model call is still running.

In Rollouts on the graph, **Batch failures** shows submission failures and
their share of training trials. **Submission failure %** plots that share.
Hublot matches the count to one trial total from the same producer, step
and payload kind. A missing, zero or ambiguous total leaves a gap. The
evaluation summary uses attempts from the corresponding evaluations.

Select a stage or stream to open its inspector. Select a batch wait in the
Trainer card to focus the shared time range. Inference shows request counts,
KV cache usage, and mean prefill and decode time per finished request when
those samples are available. Model input and Model output show fleet token
rates. Prefill input counts prompt tokens, including cached tokens. Decode
counts generated tokens. **Per GPU** divides the fleet rates or the number
of running requests by the configured inference GPU count. A missing or
inconsistent count hides this option.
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

Open **Buffer** or choose **Replay rollout buffer** in Trainer. Scrub the
timeline or pick a step. **Wait starts** shows which groups are missing.
**Just before** and **Just after** show the batch leaving at admission.
Each bar division represents one batch quota. Policy age is the next batch step
minus the dispatch policy step. Groups held for later batches cannot fill
the next one. Outstanding leases span all batches.

Replay uses recorded SkyRL buffer snapshots for rolling and full-batch
runs. It shows up to seven days and leaves gaps where readings are missing.
Without snapshots, buffer counts are unknown. Scrubbing pauses refresh.
**Return to live** and **Check latest** reread the window for late snapshots.

## Rollouts

**Rollouts** checks the archive every 10 seconds while you follow an active
run. An unchanged archive commit keeps the current table in place. A new
commit refreshes the selected page. An attempt may finish long before it appears here. The worker can wait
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

## Performance checks

Open **Warnings** beside the live status to see the latest example of
each problem in view. Overlapping examples share one entry. **Observed**
reports a measurement. **Possible** suggests an explanation to check.
An exclamation mark identifies affected stages.

Choose an entry to pause and compare its charts. The shaded interval
marks the evidence. Move the pointer or use the arrow keys to compare
values across charts. **Previous range** restores the range. **Follow
latest** resumes live updates. Your pinned charts stay open.

Checks use complete updates and fixed minutes, independent of the
Inspector. Engine and environment checks use the latest 15 complete
minutes in view. Batch records cover up to 24 hours and 2,000 steps.
Family checks require recorded snapshots. Hublot reads up to 1,200
snapshots or 512 KB. Zoom to check an earlier interval. A missing signal
can prevent a warning. Only **Measure failed attempts in archive** opens
the archive index for these checks. Its totals cover saved completions
during the interval. Admission can happen much later.

A cold prefix cache is expected after weights change. Hublot compares
hits per queried token with the two complete minutes before a training
sync. Each minute needs at least a million queried tokens. Recovery
shows when the first full minute came within 10 percentage points of
the baseline. Gaps stop the comparison.

A single cold sample stays quiet. A warning needs at least two low
samples across one or more publications. Together, the hit shortfalls
at the baseline rates must reach half a minute of typical query volume.
Without a publication marker, Hublot can still detect a drop in reuse
but cannot time recovery.

## Finelog reads

Marina authorizes access to the named app and proxies its read API. Hublot
looks up the controller start and end first. It reads settings and recorded
phases for the resolved window of 10 seconds to 7 days.
Live checks pick up delayed records even when the latest timestamp
stays fixed. Rollout metrics load after the timeline. Wide windows
show counts, rates, and mean durations in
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
and skip the intervening data. Request counts and token rates load
automatically. Opening the timing or KV cache tab requests those counters.
Selections over two hours start with a 20-minute page.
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
