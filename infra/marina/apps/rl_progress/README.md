# RL iteration progress

Maintained source for the private [RL progress dashboard](https://applets.marina.oa.dev/a/6c971887-1e22-45b1-9dcb-dd775829df57/).
The stable UUID is declared in `applet.toml`. Preserve it when releasing updates.

The tracker defaults to models with recorded main controls. In **Runs**, choose **All models**
to see other experiments. Filter by kind, status, user, preset or name, issue number,
or whether the attempt started in the past 7 or 30 days. The URL hash keeps the
table filters when you share the page.

**Overview** offers registered presets with recorded runs, followed by main controls and their
nightly results. It selects Big Mochi when that preset has records.
The weekly compute panel loads when it enters the viewport. Reservations are
split across UTC weeks, and failures count in the week the attempt ended.

**Presets** aligns result, speed, compute and measured inference idle on one timeline.
Use **Step** on Overview to compare curves for the three newest runs. The legend names each run
and its segments. Use the **Runs** picker to change the selection and select a chart point to open
the run. **Run order** and **Date** show attempt history. Version marks open the settings
difference. Score tooltips show step-0 gain, evaluation truncation and
comparison with the latest five eligible controls when all five carry comparable
measurements. The scatter uses recorded reserved or training H100-equivalent hours.
The tracker counts 2.5 H100-hours for each GB200-hour based on peak dense BF16 throughput.

**Runs** starts with 25 matching runs. Sort using a numeric column header or click
**Show more**. Select a row or press Enter to open its attempt drawer. A run-only link
(`#run=<run_id>`) opens the latest attempt. Add `&attempt=<attempt_id>` for an exact attempt.

The drawer summarizes one attempt. **Open run page** follows checkpoint links across stops and
resumes. Use **Step**, **Training time** or **H100-h** to see evaluation scores. Select a step
to inspect its benchmark scores, coverage and truncation. A benchmark
score links to its EvalDash record when available. Open marks identify incomplete checkpoints,
and a change in evaluation comparability starts a new line. Use **Compare** to read two attempts
and their configuration differences.

**Hublot** opens the attempt in Marina. **Rollouts** opens its saved rollouts when an archive
has recorded rows. **Live Hublot** is available while the run is active and its Iris sidecar has
registered. Nightly control health publishes the descriptions from the progress preset registry.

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
uses `GET /api/configuration` with the same run and attempt IDs. `GET /api/evals` loads
checkpoint scores for the attempt and its checkpoint ancestors. See the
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
and the drawer at wide and narrow widths. Check the close control, Escape and narrow backdrop dismissal. Stop the local stack with Ctrl-C.

Run `marina journey rl_progress` locally to exercise the packaged app in Chromium.

Release the shared runtime and history app together. The applet identity
is declared in `applet.toml`. EvalDash uses its deployed URL for attempt
backlinks. Republishing an indexed attempt records its native ID for
backlinks from older evaluations.

For production, follow [Marina's release procedure](../../README.md). Inspect the
current private revision, then release with its exact `--base-version`. Verify
the deployed assets, selected revision and all
stored records after release. Do not change access mode or rewrite historical
results as part of a frontend update.
