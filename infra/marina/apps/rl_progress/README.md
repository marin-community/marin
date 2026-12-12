# RL iteration progress

Maintained source for the private [RL progress dashboard](https://applets.marina.oa.dev/a/6c971887-1e22-45b1-9dcb-dd775829df57/).
The stable UUID is declared in `applet.toml`. Preserve it when releasing updates.

The tracker defaults to models with completed main controls. Choose **All models**
to see other experiments. Filter by kind, status, user, preset or name, issue number,
or whether the attempt started in the past 7 or 30 days. The URL hash keeps the
table filters when you share the page.

**Overview** shows completed main controls on the current version, the last observed
nightly result, pending handoffs, and runs beyond twice the median completed control
duration. **Presets** adds version markers, a task-family selector, and optional
control spread, step-0 references and truncation. A control band uses the sample
standard deviation of up to five recent eligible controls when their scores share
an evaluation identity. Points show the candidate's difference in control SD units.
Speed presets show the recorded phase medians. Asynchronous phases can overlap.

Use **Compare** to select two attempts from the plot or table. The comparison shows
both attempts and the configuration keys that differ. **Runs** sorts by the last
recorded kept storage size. Hublot opens by native run ID and includes the Rollouts
tab link for attempts with an archived agentic rollout. **Compute** groups reserved
compute and failures by terminal week and preset. Storage totals count each listed
output root once. Missing storage, timing and inference telemetry appears as unavailable.

The table starts with the newest 25 matching runs. **Show more** adds the next 25.
Each row has an attempt picker and links to recorded W&B, Grafana, issue, commit,
and Iris details. Click the row or press Enter to open its selected attempt.
The detail dialog also links to the recorded branch or PR, composed configuration,
and grader report. A run-only link (`#run=<run_id>`) selects the latest attempt.
Add `&attempt=<attempt_id>` to select an exact attempt.

Rows with a gate report show objectives, guards, invariants, verdict and effect.
Controls and ungated experiments without reports have one status note. The detail
view includes the base version, settings, per-step family, AAII category and
difficulty means, and scored and attempted answer counts.
The attempt details link to a grader report when one was published. It shows
training and evaluation success rates and verifier coverage by task and subset,
with failure counts and grading latency by subset.

The Preset menu lists presets with completed main controls. Preset progress plots
those controls in time order. Evaluation score segments compare stored task digests
and evaluation protocols. Timing segments compare preset version, timing scope and
update count. The global line connects every control point in **Time** mode.
The **Training H100-hours** axis places points by their recorded training compute
and counts attempts with unknown training compute. The URL remembers the axis.
The **Compute** column includes the configured accelerator count and reserved
hours from the attempt's Iris window. Both views use 2.5 H100-hours per GB200-hour
based on peak dense BF16 throughput. The trainer window excludes evaluation
and spans its own setup and shutdown.
Enable **Show branch runs** to plot branch scores. Select a point to open its
exact native attempt. The Mini Eval chart pools scores over evaluations present
at every scored checkpoint. Select an individual evaluation to view its own
series. Recorded step compute adds cumulative trainer cycle GPU-hours beside
the step label.

Malformed records are skipped individually and named in a visible note.

## Data contract

The app's release migration creates its `rl_runs` table in the application schema.
Each `(run_id, attempt_id)` identifies one updatable JSON record. The index groups native
attempts of the same model, preset, user and composed comparison configuration. Repeat
publication refreshes that attempt's record. Null provenance fields, issue, gate, gate result and
grader report fields preserve their stored values.
The app uses format 1. A terminal record takes precedence over a running update
for the same attempt.

Native failures and failed training or evaluation invariants set `status: failed` and name `failed_facts`.
Training grader errors are reported in rollout metrics; they do not fail an ungated run's status.
Records carry native identity, source and engine facts, and the launcher's issue.
The planned update count and measured update indices come from the run's effective configuration;
the detail view shows them beside the observed optimizer count. Missing stored values are unknown.
The gate result contains the report's objectives, guards, invariants, verdict and effect; controls and
train-long have no gate verdict. Update counts use stored metrics and checkpoint parents.
Lineage duration sums those native jobs' stored windows. Missing lineage records leave both
measurements unknown; a missing window leaves elapsed time unknown with a timing note.
Terminal publications also store their own reserved and training GPU-hours and
cumulative measured step compute in `compute`. The tracker uses those native
values or derives historical values from an archived Iris allocation and time
window. The compute display uses each attempt's own window.

`POST /api/runs` validates each submitted record with the shared
`finestore.rl.rl_progress.AttemptSummary`, upserts its index and attempt key and returns the stored
record. `GET /api/runs` returns stored summaries. The tracker uses
`GET /api/runs?tracker=true` for its table and history values. The list includes
`has_launch_config` and `has_grader_report` and reports records that fail list
validation in `skipped_records`. The detail view opens a single attempt through
`GET /api/attempt`, which validates the detailed record. The configuration link
uses `GET /api/configuration` with the same run and attempt IDs. See the
[Snowball publication rules](../../../../docs/recipes/rl-experiments.md#dashboard-publication)
for record semantics and publication retries.

## Validate and release

From the repository root:

```bash
node --check infra/marina/apps/rl_progress/dist/app.js
uv run pytest -m integration infra/marina/tests/test_rl_progress.py
uv run marina validate infra/marina/apps/rl_progress
uv run marina release infra/marina/apps/rl_progress --local --json
```

Check cold-loaded run and attempt hash links, refresh after repeat publication,
and the detail dialog's scrolling body, close control, Escape,
and backdrop dismissal. Stop the local stack with Ctrl-C.

The `rl-progress` CI job runs the packaged API and `marina journey rl_progress`
browser tests.

Release the shared runtime and history app together. The applet identity
is declared in `applet.toml`. EvalDash uses its deployed URL for attempt
backlinks. Republishing an indexed attempt records its native ID for
backlinks from older evaluations.

For production, follow [Marina's release procedure](../../README.md). Inspect the
current private revision, then release with its exact `--base-version`. Verify
the deployed assets, selected revision and all
stored records after release. Do not change access mode or rewrite historical
results as part of a frontend update.
