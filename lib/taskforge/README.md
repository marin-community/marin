# taskforge

`taskforge` builds verified tasks from proposals. One agentic **author** session writes a `TaskSpec`
and its controls, **validation** runs solver trials, control replays and adversarial review
against the lowered task, and a pure **review** rule turns that evidence into accept, modify or
abandon. Every effect (model call, shell command, file read, grade) is recorded in an event log,
so a crashed workpiece resumes by replay: model calls come back from the log, commands are
re-executed on a fresh machine.

This file covers how to run it.

## Layout

| path | what |
|---|---|
| `src/taskforge/effects/` | effect types, the event log, replay, observers, `Hold`/`Restart`/`Transient` |
| `src/taskforge/resources/` | executors: inference (per-role waiting backend), environments, grading, rollouts, the round-owned verifier machine |
| `src/taskforge/harness/` | the agentic loop and its tools (`shell`, `read_file`, `write_file`, `grade`, `submit`, `validate`, `report`, `finish`, web) |
| `src/taskforge/stages/` | `author`, `validate`, `review`; the review rules; prompt summaries |
| `src/taskforge/model/` | frozen data: proposal, workpiece, task spec, verdicts, decisions |
| `src/taskforge/llm/` | the GLM transport kept from the previous Taskforge: client, policy, structured output, wire helpers |
| `src/taskforge/policy/` | the policy record: `defaults/policy.json` and `defaults/prompts/<role>/*.md` |
| `src/taskforge/lowering.py` | `TaskSpec` → `TaskRolloutSpec` for the host; the only place that chooses machines |
| `src/taskforge/arms.py` | the S and T transition tables |
| `src/taskforge/coordinator.py` | stage → exit → edge loop, budgets, bounded stage replay |
| `src/taskforge/driver.py` | CLI: runs a shard of proposals, publishes to S3, resumes |
| `src/taskforge/wiring.py` | builds resources and config from the policy for a host |
| `experiments/taskforge/run_taskforge.py` | submits one Iris driver job per shard |

## The two arms

Both arms run the same stages; they differ in one transition table.

- **S, separate sessions.** author → submit → validate → review. On *modify*, a new author
  conversation starts, seeded with the findings and the previous submission's files.
- **T, validate as a tool.** The author's tool set gains `validate`. Calling it suspends the
  session, runs the validate stage, and returns a compact summary as the tool's reply; the full
  result is written to `.validation/<n>.json` in the workspace. When `arm_t.reuse_validation` is
  enabled (the default) and the author submits the exact same draft unchanged after a single
  complete `validate` call in the same session, submit reuses that validation and goes directly to
  review; otherwise submit runs validation as in S.

On every author entry, including revision rounds, the workspace holds the proposal (if there is one), the previous
submission's `task.json`, `controls.json` and resources, and any validation results. A caller can add
its own files, such as reference data, with `TaskforgeConfig.workspace` (a `WorkspaceHydration`; the
default adds none). Only the author sees them; a file reaches solvers or graders only through the task.

## Repairing tasks from another source

A workpiece starts from a proposal or from an existing `TaskSpec` written elsewhere (the conversion
into a `TaskSpec` happens outside Taskforge). A source task has no proposal. Its controls come
from the source when it supplies them, and otherwise it has none. It starts at **validate** rather
than author, so its first round measures the task and any supplied controls as the source wrote them. A task whose
controls meet their expected grades and whose solver pass rate is in the band is accepted without
an author session. Review otherwise decides as for any task, and a source task without controls
always gets *modify*, since controls are how review checks the grader. On *modify*, a new author session opens with
`author.system` rendered with `author.repair_mode`, `author.repair`, and the review findings. The workspace is seeded with
`original_task.json` (the unmodified source task), the current `task.json`, its resources, and the validation evidence;
there is no `proposal.json`. Later rounds run in the chosen arm with the same solver trials as generation, except
repaired tasks accept directly when all solvers pass (`repair.harden_too_easy: false`) rather than running a
hardening round, and `submit`/`validate` enforce preservation checks (`answer_type`, `capabilities`,
deterministic-to-judge swaps, prompt expansion, and token overlap) against `original_task.json`. The modify after
the first review isn't charged against `budget.max_modify_rounds`, so a source task gets as many author sessions
as a proposal, and when it asks for missing controls it also reports the measured solve rate.

A workpiece's `origin` is `generated`, holding its `proposal`, or `repaired`, holding the task as
its source delivered it in `source`; `workpiece.json` keeps it beside the latest `submission`. The
driver sets policy `source.task_id` and `source.task_source` from the source task, and lowering
refuses a revision that changes either, since they join the task to its source: the author's
`submit` reports it in the same session. A relaunch whose input file no longer matches the published
workpiece, or whose published events have no workpiece, fails without publishing, rather than
resuming another version's event stream; use a new `--output` for a re-converted input.

## Running on the cluster

Everything runs as Iris jobs on `cw-rno2a`. The entry point is the launcher, which submits one
driver job per shard; each driver works through its share of the proposals with `--concurrency`
workpieces in flight, one shellbox Iris sandbox per machine.

### Credentials

Export these in the same shell as the launch (never commit or print them):

| variable | used for |
|---|---|
| `CW_KEY_ID`, `CW_KEY_SECRET` | your personal CoreWeave object-storage key: reading proposals, publishing outputs |
| `GLM_API_KEY` | the interactive-tier model token: author, solver and adversary model calls through the relay |
| `GLM_RELAY_JOB` | the Iris relay job that tunnels to the model routers: endpoint resolution; one relay serves both `glm-5.3` and `deepseek-v4.1-flash` |
| `PARALLEL_API_KEY` | the author's web tools (optional) |

`GLM_BASE_URL` may replace `GLM_RELAY_JOB` for a direct endpoint; set exactly one. The launcher
passes the four keys as `--secret NAME env:NAME`, so their values stay off the `iris job run`
command line; the driver reads them from Iris secret files.

### Inputs

- **Proposals**: a sample file such as
  `s3://marin-us-east-02a/marin/taskforge/acceptance-measure/20261103/sample.json` (192
  proposals, ranked; wave 1 is ranks 0–31). Each entry points at a proposal JSON whose header
  carries `environment` (`reasoning`, `shellsim`, `container`). The driver skips environments not
  in `proposals.environments` (default: reasoning and shellsim) and prints `SKIP <id>: environment=container`.
- **Source tasks**: a `*.task.json` file holding a `TaskSpec` JSON object, in place of a proposal
  file. Its controls go beside it in `<name>.controls.json`, a JSON list of `Control` values in the
  format the author writes `controls.json`; the file is optional, and a candidate file on a task
  without a machine fails the input. `--inputs` accepts either kind of file, as well as a manifest or a prefix that lists them. A source task
  keeps its file name, without the suffix, as its output identity, and the proposal filters
  (`proposals.environments`, `proposals.verifications`) do not apply to it.
- **Policy overlay**: a JSON object of `key: value` pairs layered over
  `src/taskforge/policy/defaults/policy.json`, stored on S3. The pilots use
  `{"adversary.roster": ["adversary"]}` because the default roster is empty.
- **Ranks**: `--ranks 0,1,2` selects proposals by rank; no trailing comma (BSD `seq -s,` adds
  one, strip it with `sed 's/,$//'`).

### Launch

From the repository root (`uv` needs the workspace `pyproject.toml`):

```bash
export CW_KEY_ID=... CW_KEY_SECRET=... GLM_API_KEY=... PARALLEL_API_KEY=...
export GLM_RELAY_JOB=/<user>/<relay-job>
ROOT=s3://marin-us-east-02a/marin/forge/pilot-<date>
uv run --frozen fsutil cp policy.json $ROOT/policy.json
for arm in S T; do
  uv run --frozen experiments/taskforge/run_taskforge.py \
    --inputs s3://marin-us-east-02a/marin/taskforge/acceptance-measure/20261103/sample.json \
    --ranks "$(seq -s, 0 31 | sed 's/,$//')" --arm $arm \
    --output $ROOT/$arm --policy $ROOT/policy.json \
    --job-prefix forge-pilot-<date>-$(echo $arm | tr A-Z a-z) \
    --drivers 7 --concurrency 4 --cpu 8 --memory 32GB --disk 100GB
done
```

Each input maps to `int(sha256(str(input_key)), 16) % 4096`; drivers process their
half-open `--bucket-range a:b` in manifest order. The launcher splits buckets evenly
across `--drivers N`; `--driver-range a:b` launches only those driver indices. To replace
drivers 24–31 of a 32-driver fleet with 16 drivers, cancel them, then launch with
`--drivers 64 --driver-range 48:64` and a new job prefix. This covers the same 3072:4096
bucket span without changing the other drivers, output paths, or resume behavior.
Keep `--buckets 4096` fixed across relaunches. The launcher passes `--max-retries 3`,
`--sync-package marin-taskforge`, pins the build-parallelism variables to `--cpu`, and leaves jobs
preemptible; a preempted driver resumes from its published checkpoints. Job names are
`/<user>/<prefix>-<driver-index>`.

The driver prints every policy value it resolves next to the declared one (`POLICY key
declared=… resolved=…`) and the model each role uses (`MODEL role=author model=… endpoint=…`).
Read those lines first when a run looks wrong.

### Watching

`iris job logs` works only while a federated job is running, and `job list` is dominated by
the sandbox child jobs, so watch drivers by name:

```bash
uv run --frozen iris --cluster=marin job describe /<user>/forge-pilot-<date>-s-0 | grep '^State:'
uv run --frozen iris --cluster=marin job logs /<user>/forge-pilot-<date>-s-0 --max-lines 400
```

Sandboxes are child jobs named `/<user>/<driver>/shellbox-<id>`; `job describe` on one shows
why it died (`OOMKilled`, preempted, did not start).

### Outputs

Each workpiece publishes to `<output>/<capability>/<slot>/`:

| file | contents |
|---|---|
| `events.jsonl` | the full effect log: every request, result, tool call, retry, scope; uploaded after 25 events or 60 s, whichever comes first |
| `workpiece.json` | the frozen workpiece: origin (`generated` with its proposal, or `repaired` with the source task), submission, evidence per round, decisions, terminal |
| `status.json` | `terminal` (`accepted`, `abandoned`, `held`, or `null` while running) and when the upload started |

A driver restarted against the same output resumes each workpiece from these files and prints
`SKIP <id>: published terminal=<state>` for every published terminal, `held` included. Held
workpieces are resumed only when the launch passes `--resume-held`; use it under a new job prefix
after an infrastructure outage (sandbox admission, a provider gap longer than
`provider.unavailable_wait`). Model calls replay from the event log; shell commands are
re-executed on fresh machines, so a resumed author session takes minutes before new events appear.
Replay reuses recorded model results only while the re-executed commands return the output that
was recorded; after the first difference, the remaining model calls run again.
Cancelling a driver sends SIGTERM to each workpiece process, which exits without a final snapshot:
its `status.json` keeps `terminal: null`, and the next launch resumes it without `--resume-held`.

Outputs written before `workpiece.json` recorded `origin` (with top-level `proposal` and `source`
fields instead) cannot be resumed or reported. A driver restarted against such an output fails
every published workpiece, finished ones included, when it loads its `workpiece.json`, and leaves
the published files in place; `report` fails on the same files. Rerun those inputs into a new
`--output`.

While a driver is working on a workpiece, its `status.json` reads `terminal: null` with
`upload_started_at`; the hub's `job describe` for a finished federated driver can keep saying
`running` indefinitely, so judge progress by these files and by the driver's pods, not by job state.

Run `uv run --frozen python -m taskforge.driver report <output-root> [--since-hours N]`
with the storage credentials above. It reads published snapshots and event parts concurrently,
computes one `WorkpieceMetrics` row per workpiece (`src/taskforge/metrics.py`), and prints each
summary for all workpieces and again for each origin present (`generated` or `repaired`),
every line prefixed `origin=`. A summary has terminal/reason counts, accepted/hour over 1/6/24 hours,
accepted tasks without an author session, author sessions per accepted task, `author.image`
fallbacks, timed-out author and adversary commands, sandbox starts per workpiece with their start
seconds and failures, tokens by role in total and per accepted task,
end-to-end seconds of finished workpieces, the solve rate of accepted tasks as first validated and
as accepted, stage durations, and consecutive-event latency proxies.
Each sandbox `create` records a `MachineStarted` event with the Iris job id, image, requested CPU
and memory, and the seconds it took to schedule, pull and start; a machine's lifetime and measured
usage come from Iris, joined on that job id. Each driver process records a `WorkpieceStarted` event
with the input, arm, policy settings, prompt digest and its own Iris task. Replayed results do not add token
spend or latency samples. Solver usage comes from recorded rollout steps; other roles follow
their scopes. Missing stage scopes (currently review) print `n/a`. Percentiles use nearest rank.
`--since-hours` includes workpieces active in that window and filters metric events by time;
acceptance windows are clipped to it, with rates divided by the clipped duration. Acceptance
uses the terminal decision timestamp, not file upload time. Empty roots and unreadable artifacts
fail instead of silently producing an incomplete tally.

## What the policy controls

The keys in `defaults/policy.json`, by group. Override any of them in the overlay.

- **Models**: `author.model` (DeepSeek V4.1 Flash), `solver.model` and `adversary.model` (GLM-5.3),
  each with `<role>.context_tokens`. There is no output cap; the prompt limit is the model's window.
- **Review band**: `band.low`/`band.high` on the solver pass rate; `solver.k` trials. A generated task
  that is *too easy* gets one hardening round and is then accepted with `accepted_with: too_easy`,
  reverting to the earlier submission if the hardening broke something. Repaired tasks skip hardening
  unless `repair.harden_too_easy` is set, and enforce `repair.min_prompt_token_jaccard`,
  `repair.max_prompt_length_ratio`, and `repair.max_prompt_length_slack` at `submit`/`validate`.
- **Budgets**: `budget.max_modify_rounds`, `budget.max_validation_retries`, `budget.max_validate_calls` (`0` = unlimited executed Arm T `validate` calls per session).
- **Arm T transitions**: `arm_t.reuse_validation` (reuse a single complete tool validation on an unchanged Arm T submit; set `false` for unbiased S-vs-T arm comparisons).
- **Adversary**: `adversary.roster` (names of adversary harnesses; empty by default),
  `adversary.image`. A finding is a demonstrated claim with a candidate and an expected grade;
  the review counts only claims the grader confirms, re-graded on a fresh verifier when the grader
  uses a verifier machine or an LLM judge. An adversary
  whose context window or output budget runs out before it reports is `exhausted`: the task can
  still be accepted, and the Accept's reasons say the search budget ran out, not that it validated the task.
- **Sandboxes**: `author.image`, `author.workdir`, `sandbox.memory_mb`, `sandbox.source_images`, `grader.timeout`,
  `solver.*` timeouts (the turn and attempt timeouts are raised to cover `provider.unavailable_wait`).
- **Provider**: `provider.unavailable_wait` (a busy provider is waited out, with
  `provider.backoff_*`), `provider.stall_timeout`, `provider.max_connections`.
- **Tools**: `tools.output_chars`; longer output is saved to `.tool-output/<digest>.txt` in the
  workspace and the model gets the head plus the path.

Prompts live in `defaults/prompts/<role>/`; the author's system prompt renders the live
`TaskSpec` and control schemas, and the adversary's user prompt renders the task without file
payloads (they are in the workdir).

## Environments

Lowering accepts three task environments: none (the solver answers in the conversation),
ShellSim, and the one pinned python container (`GRADER_BASE_IMAGE`). Any other image is refused
at the author's `validate`/`submit` with a message naming the fix. The author works in
the pinned container, and the adversary in the task's own machine when it has one, with the task's
resources hydrated. Within a workpiece, `EnvMachinePool` reuses `GRADER_BASE_IMAGE` containers per role (so author and
adversary visits do not share containers) when the environment has a reset-safe workspace directory
under `/app`, `/workspace`, `/tests`, or `/tmp` (excluding `/tmp/.shellbox*`) and no setup commands,
packages, build context, custom execution user, or pre-setup resources. Between leases (on the next
checkout), `ResettableMachine.reset()` clears `/app`, `/workspace`, `/tests`, `/tmp` (preserving
`/tmp/.shellbox*`), the workdir, and new top-level entries. The pool discards machines after
unexpected operation failures or file-tool writes targeting outside the reset roots (including
symlink escapes and `/tmp/.shellbox*`). Changes made by shell commands in existing directories
outside those roots can survive into the next lease. Custom source-task images and environments
with setup commands or pre-setup resources are never pooled.

A task from another source usually brings its own containers: a SWE-rebench task names the
image that holds its repository and tests, and often a separate grader image. The driver admits
exactly those images: it sets `sandbox.source_images` to the source task's own task and grader
images before the workpiece runs, and Iris runs them like any other container, with no container
nested inside another. A policy overlay may not set that key or the `source.task_*` keys. Lowering then refuses any other task
or grader image for that task, the pinned image included unless the source used it, so a revision
can't move the task onto another image. The images must
already be built and pinned; Taskforge doesn't build images. The author of a task whose image is a
source image works in that task's environment, setup commands and working directory included,
instead of `author.image`, with the task's files installed before its setup runs, so it sees what
the solver and grader see. Its system prompt describes that machine and tells it to keep the source
images, also when it falls back to `author.image`. A generated task has no source images, so
nothing changes for generation runs.

A task environment whose own setup commands fail is evidence about the task, not a machine fault to
retry. Validation records each such trial and control as an invalid task, so review returns it to
the author with the failing command and its output, without a solve rate, since those trials
measured nothing. The author of a source task whose environment
won't start works in `author.image` instead, with the task's files hydrated, and its conversation
says why.

## Running locally

Only the tests run locally; the pipeline does not.

```bash
uv run --frozen --package marin-taskforge --group test pytest lib/taskforge/tests -q -p no:cacheprovider
cd lib/taskforge && uv run --frozen pyrefly check
```

`tests/test_end_to_end.py` drives both arms through fakes (inference, environments, grading);
`tests/resources/` covers each executor. Any change that touches the sandbox backend must also
run on `cw-rno2a` before it is relaunched into a pilot: the fakes have passed while the real
backend failed three times.

## Known limits

- `container` proposals are skipped until image support exists beyond the pinned image.
- Bubblewrap cannot run unprivileged in an Iris Kubernetes task (#10692); the verifier machine
  is a long-lived shellbox Iris sandbox.
- A cancelled driver publishes no final snapshot for its in-flight workpieces; the next launch
  resumes them from their last checkpoint (see Outputs).
- S3 output roots (`marin/forge/...`), Iris job prefixes (`forge-pilot-*`), sandbox paths
  (`.forge-candidates/`, `/tmp/forge-hydration-*`) and the event-log encoding markers
  (`__forge_*__`) keep the `forge` name of the pilot runs. Event logs name events by module
  path, so logs written by the `forge` pilots do not replay under `taskforge`.
