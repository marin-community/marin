# Evaluation tasks

Evaluation corpora pair canonical `TaskSpec` rows with a benchmark protocol and
per-row execution inputs. Marin's evaluation application executes the corpus and
writes raw attempts to FineStore. Evaldash summary computation and raw-archive ingestion
remain separate work; this path produces no headline score or legacy
`record.json`.

## Ownership and data contracts

| Owner | Responsibility |
| --- | --- |
| `experiments/post_training/task_curation/` | Pinned acquisition, environments, artifact graphs, and dataset-specific cohort and budget declarations |
| `taskcompendium.importers.evalchemy` | Source parsing, prompts, conversion, item builders, rubrics, and source grading programs |
| `taskcompendium.evaluation` | Typed metadata, corpus readers, response policy, and pure cohort selection |
| `taskcompendium.pipeline.evaluation` | Population-preserving corpus publication |
| `verifyit` | Shared comparisons, mathematical equivalence, judge transport, and structured verdicts |
| `marin.rollouts.evaluation` | Corpus scheduling, attempt bookkeeping, FineStore writes, resume, and reuse of stored model responses |
| `rolloutengine` | Single-attempt execution, harnesses, and chat, completion, and likelihood transport |
| `experiments.evaluation.task_driver` | CLI, endpoint and credential binding, retry/backoff, Shellbox factories, and Iris submission |
| Shellbox | Machine isolation, resource access, and outer execution deadlines |

`EvaluationCorpusRecipe` in `experiments.evaluation.preparation` binds source
acquisition, prompt compilation, an `EvaluationProtocol`, and an item builder.
Benchmark data and evaluation choices live under `experiments/evaluation/benchmarks/`;
`experiments.evaluation.catalog` assembles their supported configurations.
Shot count and request format are evaluation settings. Preparation compiles their
final prompts before publication, preserving source-order sampling and immutable
TaskSpec identities. The shared curation inventory registers default evaluation
recipes alongside training sources.

Import `EvaluationProtocol`, `EvaluationItem`, `OperationKind`, and `SummaryKind`
from `taskcompendium.evaluation.spec`. The protocol's `schema_version` is `3`,
independent of TaskSpec and corpus-manifest schema versions. It records sampling,
trial seeds, metric meanings, summary semantics, context policy, and the expected
full source population. `EvaluationItem` joins each task to its original source
position and stores additional operation inputs, summary groups, and private
reference text when needed. Raw-generation prompts come from TaskSpec's context.

TaskSpec tags and string-valued labels are projected into normalized Parquet.
`task_rows(root, tags=("eval",), labels={...})` queries those columns without
decoding conversations or grader resources. A protocol's `CohortPolicy` matches
ordered `TaskGroup` declarations against those annotations, in source or
round-robin order. Groups can require a minimum model context. Missing active
groups and overlapping group matches fail rather than changing the cohort.

Dataset-specific declarations live beside their recipes. MRCR declares its
bin/needle label groups there; neither the generic schema nor the selector knows
MRCR. GraphWalks declares a reference-token output budget and prefix probe using
generic `ContextPolicy` fields. Reference counts use the run's pinned tokenizer.
LongBench v2 publishes each prompt in full and middle-truncated to a fixed ladder
of `o200k_base` token budgets, as ranked chat prompt variants. A `fit_context` run
sends the largest variant that fits the served context and output budget, so the
truncation is part of the published corpus and every model receives every item.

Operations distinguish chat generation, raw-text generation, choice likelihood,
continuation likelihood, and agent episodes. Chat preserves the source conversation without an
added submission instruction. Likelihood preserves context/continuation token
boundaries and source normalization. Ordinary protocols limit candidate rows
before context preflight. Protocols with `LimitStage.ELIGIBLE`, including MRCR
and GraphWalks, refill after context exclusions until the eligible-row limit is
met or candidates are exhausted. Both apply limits before trial expansion.
Context selection records exclusions and token
budgets; it never silently truncates an oversized chat prompt.

An `AgentEpisode` operation runs a multi-turn harness on a task machine. Its
`harness` declares the agent: `ShellAgent`, `TerminusAgent`, `MiniSweAgent`, or `PiAgent`
with Pi's version pin, thinking level, compaction reserve and setup timeout. It also declares
`EpisodeLimits`: turn and token limits, the model-turn timeout, the agent's
`total_turn_timeout`, the verifier timeout, and the `attempt_timeout` backstop. `None`
sets no limit. Agent protocols declare generation sampling, which applies to every
shell and Terminus request, followed by the model's `agent.agent_kwargs.extra_body`,
as Harbor's agents send it; Pi sends its own sampling, output limit and thinking
switch, and the protocol's `max_tokens` becomes Pi's per-reply limit. mini-swe-agent
likewise sends its own requests, with the protocol's `max_tokens` as its largest reply.
A Pi run also needs the model's `agent.agent_kwargs.thinking_format`, which says how Pi
switches the served model's thinking. The model's `agent.agent_kwargs.model_format`,
`openai` by default or `k2_horizon`, is Harbor's mini-swe-agent history format.
`agent.agent_kwargs.interleaved_thinking`, `"true"` or `"false"` (the default), is whether
Terminus resends each reply's reasoning with the history. Agent protocols declare no context policy: the harness renders its own prompts, so selection admits rows without
counting prompt tokens. Each agent item also carries `EpisodeInputs` from the source
task: an optional `agent_timeout` and `verifier_timeout`, which replace the
protocol's values, a network policy, and optional CPU, memory, storage, and GPU
requests, which replace the run's task-machine resources. Publication rejects an
agent item without episode inputs, inputs on any other item, and resolved timeouts
whose agent and verifier budgets reach the attempt backstop.

`experiments.evaluation.benchmarks.agentic` declares the Harbor datasets. Each pins
the packages its Harbor policy ran and stages one archive per package, in Harbor
Hub's layout, from one of three sources: a Hugging Face dataset commit
(`HarborRepoSource`), a Harbor Hub release by content digest (`HarborHubSource`), or,
for a Harbor registry dataset, the GitHub archive of the registry's commit, checked
against its SHA-256 (`HarborArchiveSource`). Each package lowers with
`taskcompendium.importers.harbor`, and the dataset pins its container images through
a checked-in lock in `experiments/evaluation/benchmarks/harbor_images/`. The package's
agent and verifier timeouts, resources and network policy become the item's
`EpisodeInputs`. The attempt backstop is four hours unless a dataset declares a longer
one for packages whose agent and verifier timeouts sum past it. Each reply is limited
to the policy's output limit, Harbor's default of 8,192 tokens when the policy sets
none, or the run's smaller budget. A package the importer cannot lower is a rejection,
and a corpus with a rejection does not publish. A dataset's grading rule runs each
package's `tests/test.sh` by default.
Packages whose tests call an LLM judge with host credentials instead use a rule from
`experiments.evaluation.benchmarks.harbor_judges`, which captures the answer file and
grades it on the host with a judge that sends the script's request; such a dataset
sets `requires_judge`, and its runs name the rule's judge model in their judge
identity. FinanceAgent's tools also read `SEC_EDGAR_API_KEY`, `SERPAPI_API_KEY`,
`MODEL_FOR_TOOLS` and `OPENAI_API_KEY` on the task machine, which its runs supply
through `task_secrets`. A dataset's `edits` change its packages before lowering;
FinanceAgent's replace LiteLLM in its image and `retrieve_information` tool with the
OpenAI SDK. Refresh a lock after changing a dataset's source:

```bash
uv run python -m experiments.evaluation.benchmarks.agentic lock <lock>
```

An agent-episode `EvaluationCorpusRecipe` in `experiments.evaluation` declares its
`AgentEpisode` as `agent`, and publication rejects items that run another operation.
The launcher plans and records that harness before the corpus is built. Each
registered harness has a revision in
`marin.evaluation.task_worker.EPISODE_HARNESS_REVISIONS`; bump it when the harness's
prompts, parsing, tools or options change.

Use CalVer for authored recipe and protocol revisions. Keep upstream commit
pins, content hashes, and schema versions in their own fields. A changed
converter, grader asset, or protocol can change corpus identity. Publish a fresh
corpus and use a new result root when identity changes.

## Curate and run

Select evaluation sources explicitly; default training curation excludes them.
QUICK publishes the complete declared evaluation population, skips RL admission
and review, and refuses missing, rejected, or rewritten rows.

```bash
uv run --package marin-core --group test python \
  -m experiments.post_training.task_curation.driver \
  --mode quick --source evalchemy-math500 \
  --cache-dir ~/.cache/marin/eval-curation \
  --output-root scratch/eval-curation --max-workers 2 --run
```

The command reports the corpus root and records it in `campaign.json`. Local
source overrides use the curation CLI's `--input-file` and `--input` options;
their byte hashes enter artifact identity.

If a grader environment has not been built, run the build command printed by
the missing-artifact error, then retry curation. The command preserves the
selected artifact root. For remote evaluation, use a shared `--artifact-root`
for curation and the same `MARIN_PREFIX` for environment builds. Locks stored
under a local `--cache-dir` belong to local runs.

Create `run-config.json` using `EvaluationRunConfig` from
`marin.rollouts.evaluation`. Replace model, tokenizer, and serving fields
with the identities of the actual endpoint:

```json
{
  "model": {
    "name": "YOUR_MODEL",
    "revision": "YOUR_MODEL_REVISION",
    "tokenizer": "YOUR_TOKENIZER",
    "tokenizer_revision": "YOUR_TOKENIZER_REVISION",
    "context_window": 32768,
    "serving": {"backend": "vllm", "version": "YOUR_VERSION", "hardware": "YOUR_HARDWARE"}
  },
  "max_tokens": 4096,
  "source_limit": 8,
  "limits": {
    "max_turns": 1, "max_total_tokens": null,
    "model_turn_timeout": 600, "tool_turn_timeout": 60,
    "total_turn_timeout": 600, "attempt_timeout": 900,
    "verifier_timeout": 240, "cleanup_timeout": 15
  }
}
```

```bash
uv run --package marin-core --group test python \
  -m experiments.evaluation.task_driver --local \
  --dataset "$CORPUS_ROOT" \
  --config run-config.json --endpoint-file endpoint.txt \
  --output scratch/eval-run
```

Set `CORPUS_ROOT` to the completed corpus root reported by curation, rather than
assuming a path beneath its output directory. `endpoint.txt` contains the
OpenAI-compatible base URL. Supply its credential in
`OPENAI_API_KEY`, or select another variable with `--api-key-env`. Repeat
`--dataset` for mixed-corpus runs; `source_limit` applies separately to each
corpus before trial expansion. Set the Shellbox worker's order and backend
options in `EvaluationRunConfig.deployment`. Library callers pass an open
Shellbox context to the evaluation runtime.

Concurrency defaults to 64 attempts across generation and grading. The explicit
run `max_tokens` is further bounded by the protocol and available context. A null
run seed preserves source trial seeds; an explicit seed uses base-plus-trial.
The `experiments.evaluation` launcher sets run seed 0 when none is given and the
model is served where per-request seeds are accepted. TPU vLLM rejects a seed
on sampled requests, so those runs stay unseeded unless a seed is given.
Omitted source sampling options stay omitted: for example, `top_p: null` lets the
served generation configuration apply. Record those serving defaults with the
model identity.

Set `generation_extra_body` in the run config for endpoint-specific request
options. For Grug or Snowball served without a reasoning parser, use
`"generation_extra_body": {"skip_special_tokens": false}` to keep
`<|end_think|>` in the response. The NUPA scorer needs that boundary to exclude
reasoning. The option is recorded in the run descriptor; changing it requires a
new result root.

Agent episodes require a `task_machine` in the run configuration. Its resources
are defaults for items that set none. The worker's `deployment` configures
the Shellbox deployment used by both agents and verifiers.
The episode's limits replace the run's turn, token, agent, verifier, and attempt
limits; a finite protocol `model_turn_timeout` is extended to the run's larger
`model_turn_timeout` (keeping `null` unlimited), and the run still supplies
`tool_turn_timeout` and `cleanup_timeout`. Machine
settings are part of the run identity, so changing the backend requires a new result
root. The worker supports `local`, `docker`, `daytona`, and `shellsim` deployments.
Daytona requires `deployment.options.daytona.api_key_env` in the run config.
Curated runs use `DAYTONA_EVAL_API_KEY`. The launcher forwards
credentials declared by the deployment and installs its Shellbox extras. The
Daytona factory reads the credential when it opens a provider connection.
Harness names resolve through
`marin.evaluation.task_worker.episode_harnesses`; library callers pass their own
`harnesses` mapping to `run_evaluation`.

Task machine variables can read a credential with `${NAME}` or `${NAME:-default}`.
Declare each name in `task_secrets`. The worker rejects tasks that request an
undeclared name. For a curated launch, set `run.task_secrets` to the ordered
secret references for each name, as you would for `judge_api_key`.
For `task_driver`, put each credential in a [named file](../tutorials/installation.md#credentials-for-iris-jobs)
on the submitting machine. Local runs read these files directly. For remote runs,
set `IRIS_ENABLE_INSECURE_SECRET=1` when submitting from a workstation so Iris
delivers the per-run endpoint and credentials to the worker. For curated
`experiments.evaluation.cli launch` runs on CoreWeave, prefer storing static
credentials in OpenBao (`iris secret put`) and passing `--secret-ref`. The run
descriptor records only the names.

Omit `--local` to submit a disposable Iris CPU worker (non-privileged;
deployments that include the local bubblewrap backend run in a Kubernetes user
namespace, which Docker-worker clusters reject). Shellbox's bubblewrap backend
needs permission to create namespaces; local execution needs a host with the
same support. Grader machines deny network access unless the
grader's environment declares the `network` capability, and take the CPU, memory
and disk of the task's own machine; a Harbor package whose separate verifier asks for more
than its agent is not published. Choose a cluster near the corpora, results,
and inference endpoint, and use shared storage roots for remote jobs.
Use `python -m experiments.evaluation.task_driver --help` for worker resources,
cluster selection, and pass limits.

Judge tasks also require `--judge-endpoint`, a credential selected by
`--judge-api-key-env`, and a `judge` object in the run configuration:

```json
{
  "judge": {
    "deployment": "YOUR_JUDGE_DEPLOYMENT",
    "models": {"gpt-4o-mini": "YOUR_IMMUTABLE_JUDGE_REVISION"},
    "default_model": null
  }
}
```

Read requested aliases from `taskcompendium.models.judge_spec(case.task.grader)`
while iterating `evaluation_cases(root)`; tasks without a judge return `None`.
`deployment` identifies the service; `models` maps every requested alias to an
immutable revision. `default_model` supplies the alias for source graders that
omit one. These fields record the operator's pin; they cannot verify the
provider's deployment. Endpoint URLs and credentials stay outside the persisted
run descriptor. Changing judge identity requires a new run.

Source grading programs and private tests are packaged with their pinned grader
environment. Source program builders prepare tests and apply the benchmark
execution timer. A completion receipt distinguishes finished tests from an early
process exit. Shellbox provides the sandbox and bounds the whole grader command. Verifyit remains the shared scoring and verdict layer.

## Trivial-reply floor

A benchmark's trivial-reply floor is the score its graders give to replies that
ignore the task. A grader can credit such a reply: one word satisfies
instruction constraints that only restrict the reply, and `0` matches numeric
answers of zero. `experiments.evaluation.trivial_replies` passes each reply to
`run_evaluation` in place of the model, so cohort selection, prompt variants,
response selection, grading, and grading retries are those of a model run.

| Reply | Text |
| --- | --- |
| `empty` | the empty string |
| `word` | `hello` |
| `zero` | `0` |
| `abstain` | `I don't know.` |
| `echo` | the request's last user message |
| `json_empty`, `json_word`, `json_abstain`, `json_echo` | the plain reply of that name as a JSON string |

```bash
uv run --package marin-core --group test python \
  -m experiments.evaluation.trivial_replies \
  --dataset "$CORPUS_ROOT" \
  --config run-config.json \
  --output scratch/trivial-replies
```

`--config` is the run configuration of the model run to compare with. Its
tokenizer, context window, token budgets, and source limit select the cohort
and prompts of that run. The command replaces the model identity with
`trivial-reply/<reply>` and drops the judge, and writes each reply's archive to
`<output>/<reply>`, which resumes like any result root. It runs on the host, as
`task_driver --local` does, so graders that need a machine need Shellbox's
bubblewrap backend. The driver refuses corpora scored by likelihood and corpora
graded by a judge.

`--reply` selects replies and repeats; the default is the five plain replies.
A JSON-value answer format parses the whole reply as one JSON value, so a plain
reply other than `0` is a malformed submission there, as it is for a model. The
JSON replies show what the grader gives the same text as a JSON string. A reply
is not cut at the output budget or at stop sequences, and its attempts record
zero tokens.

The command prints a Markdown table with each benchmark's primary metric per
reply, reduced by `benchmark_scores` in `evalrecords.rollout_results`, which
`score_curated_record` also uses. A pass/fail metric is followed by the trials
that passed over the trials scored, and any other metric by the trials scored.

## Published corpus and raw results

| Corpus file | Contract |
| --- | --- |
| `normalize/*.parquet` | Canonical tasks in `task_json`, with projected identities, tags and labels |
| `evaluation/*.parquet` | `EvaluationItem` rows keyed by task ID and original source position |
| `protocol.json` | Versioned benchmark execution and interpretation policy |
| `manifest.json` | Conversion provenance and row accounting |
| `evaluation_manifest.json` | Completion marker binding protocol, population, provenance, and shard hashes |

`EvaluationCorpus` in `taskcompendium.evaluation.corpus` verifies hashes and the
complete projected identity join once per read session. It decodes requested
tasks in bounded batches and skips unrelated Parquet row groups.
`evaluation_cases(root)` streams joined tasks; `evaluation_items(root)` streams
sidecars without decoding TaskSpecs. Duplicate rows at different source positions
remain distinct. Publication checks the full expected population independently
of run-time sampling; MRCR's pinned source population is 2,400 rows.

FineStore stores `samples`, `rollouts_v1`, `evaluation_attempts`, and
`evaluation_selection`, with `evaluation/run.json` and per-attempt evidence
blobs. The run descriptor binds model and driver identities to corpus/protocol
snapshots and execution settings. Raw evidence retains named metrics, weights,
extractions, token likelihoods, eligibility decisions, and each rollout's resolved limits.
Each finished `evaluation_attempts` row also records the rollout's `stop_reason`,
which is null for likelihood scoring and in result roots written before the
column existed.
Infrastructure failures remain unscored; they do not become synthetic zero scores.

An episode that reaches its turn, token, length, or agent deadline is graded on what it
completed. An attempt that fails before the harness starts, such as a failed machine
build, provider call, or setup command, is an infrastructure failure, as are an expired
attempt backstop, a terminated machine, and a deadline reached before the first model
response. An unexpected error after the harness starts, such as a harness bug, also fails
only its attempt, which the next pass retries, but a pass whose first eight attempts (or
all of its attempts, if it has two to seven) fail with the same exception type in the same
operation stops the run. A task that the harness reports it cannot run (`UnsupportedTask`)
is an `invalid_task` outcome and is not retried. A request the model server rejects with a
client error stops the run, and so do harness options the harness rejects, before any attempt
with those options starts. Every failure saves its evidence.

Repeat the same command and output root to resume. Request concurrency may change
without invalidating completed observations; model, source, selection and scoring
settings must remain identical. Completed logical attempts,
including zero grades, are skipped. Infrastructure failures retry with the same
row, trial, and seed and a new physical retry index. A completed model response
is reused if only grading failed; the retry records that response's token usage
and stop reason, and its evidence names the reused retry in
`reused_response_from_retry`. Model failures make a fresh request. The CLI
makes up to five passes; each pass processes all supplied corpora before reporting
retryable failures. It waits one minute before the next pass, or fifteen minutes when most
of the pass's attempts failed with errors their provider classifies as transient, such as
lost connections and server errors. Solver SDK retries are disabled. Verifyit handles
judge HTTP retries separately under the source's transport policy.

Resume rejects changed model, execution revision, corpus, protocol, or run settings.
The application-owned execution revision prevents terminal grades from different
execution semantics being mixed; it is independent of library release versions.
Consumers
must select the latest terminal physical attempt for each dataset snapshot,
source row, and trial to avoid counting retries twice. Terminal rows have
`phase="finished"`; choose the highest `retry` index. Rows left at
`phase="started"` have no terminal result. Exhausted infrastructure
failures preserve evidence and raise `EvaluationInfrastructureError`.

## Seed-task shards

A seed-task pool is one Parquet of task rows; a shard manifest assigns each source's tasks to a
teacher in groups of about 2,000. `marin.rollouts.shards` runs one manifest row through this same
rollout path and writes that shard's rollout Parquet. The plan that uses it is
`logbooks/155-seed-task-rollouts` in `marin-community/marin-logbooks`.

A shard manifest row names its source, teacher, region, harness and task ids, together with the
teacher's repository, revision and license and the pool it selects from; `ShardRow` in
`marin.rollouts.shards` is the authoritative field list. Each task's text, environment, harness and
license come from its pool row, so a shard cannot drift from the pool.

A pool's task id repeats across rows of one source, so a row also carries `task_keys`: the pool's
unique `POOL_TASK_KEY` of each task id, in the same order. The key is the shard's resume and coverage
identity, and the rollout table keeps both the pool's `task_id` and its `pool_task_key`. A shard's
`teacher_revision` must equal the run config's model revision; the config names the endpoint's served
model, which need not equal the serving config name in `teacher`.

```bash
uv run --package marin-core --group test python -m marin.rollouts.shards \
  --shard SHARD_ID --manifest MANIFEST.parquet \
  --corpus-root s3://BUCKET/corpora --archive-root s3://BUCKET/archives \
  --rollout-parquet s3://BUCKET/rollouts/SHARD_ID.parquet \
  --config run-config.json
```

The run needs an `EVALUATION_SOLVER_ENDPOINT` and `EVALUATION_SOLVER_API_KEY` in its Iris secrets.
`--dry-run` prints the shard's task, written and pending counts.

Each agentic task keeps the environment its row declares: a digest-pinned image, a tag image rebuilt
from its base, a Dockerfile and its setup files, or a canonical Atlas `task_spec` JSON document kept
verbatim with its native context, tools, environment, verifier resources, and inline grader. When a
row has no `task_spec`, the driver deserializes any serialized `TaskSpec` grader from `GRADER` and
falls back to `NoGrader` (recording the pool's grading terms in its contract) when none is present.
For these rows, set `ANSWER_TYPE` to `json` for a verifier that compares a complete JSON value.
`VERIFIER_RESOURCES` can hold an inline JSON array of task resources or the S3 path to the same
array. Use the array's SHA-256 digest as the object's filename, followed by `.json`, so a shard
can verify the bundle before staging it in the grader.
The driver runs any standard `AgentEpisode` harness (`pi`, `opencode`, `shell`, `terminus-2`,
`mini-swe-agent`).

The driver publishes the shard once as an immutable corpus under `--corpus-root`, named by a digest
of the shard's tasks, protocol, model and rollout settings, and a rerun reuses it. Each pass runs into
a FineStore archive under `--archive-root`, so a preempted pass resumes the attempts it finished;
once the pass is written, the driver keeps one packed `evidence.parquet` per shard under
`--archive-root/SHARD_ID` and removes the per-attempt archive, so the object count scales with shards
rather than rollouts. The packed evidence is keyed by `pool_task_key` and keeps each finished
attempt's raw evidence. The rollout parquet holds the plan's rollout columns plus `pool_task_key` and
`outcome`; task keys whose rows record `infra_error` or `unavailable` stay pending, so a later shard
retries them instead of scoring them zero, and each run replaces the parquet with its merged rows.

## Regrade stored model responses

A grader correction publishes a new corpus, which an existing result root
cannot resume. To grade the model responses that a run already stored on the
new corpus, pass the run's result root as `--responses-from`:

```bash
uv run --package marin-core --group test python \
  -m experiments.evaluation.task_driver --local \
  --responses-from scratch/eval-run \
  --dataset "$NEW_CORPUS_ROOT" \
  --config run-config.json --endpoint-file endpoint.txt \
  --output scratch/eval-run-regraded
```

A generation attempt then takes the latest completed model response that the
source run stored for the same benchmark, source row, and trial, provided the
attempt sends the identical request: the same messages and sampling options,
including the trial seed. The new corpus's response policy selects the graded
text from the stored channels. Every other attempt asks the endpoint, so the
command takes `--config` and an endpoint as any run does. The run
configuration must keep the source run's model identity. Judged tasks call the
judge again, so judge variation also changes grades.

Raw evidence names the source root, its run identity, and the evidence blob in
`reused_response_from_run`. A reused attempt records the stored response's token
usage and stop reason, as an attempt that reuses its own response after a
grading failure does. `evaluation/run.json`
lists each source in `response_sources` with its root and run identity, so a
regraded root differs from a fresh run on the same corpus without opening the
evidence. Reuse requires the source run's execution revision to match the
current one, so a root stored by an older driver fails the run instead of
regenerating its grading-failed attempts. The sources are not part of the
run identity. A resume keeps the sources already recorded and adds a new one.
Without `--local`, the run goes to Iris as usual, and the source root must be
shared object storage as well.

## Summary semantics

`EvaluationProtocol.summary` describes the consumer's reduction of raw
observations. The runtime does not compute these summaries. Evaldash must also
use the selection ledger and distinguish unscored failures from graded answers.

| `SummaryKind` | Reduction |
| --- | --- |
| `MEAN` (`mean`) | Arithmetic mean of each metric over its scored population |
| `WEIGHTED_MEAN` (`weighted_mean`) | Sum of weighted observations divided by the sum of explicit per-metric weights in grading detail |
| `CLASSIFICATION` (`classification`) | Correct, incorrect, and abstention counts; accuracy and class rates divide by their total, attempted accuracy divides correct by correct + incorrect |
| `PERPLEXITY` (`perplexity`) | `exp(-mean(log_likelihood))` over per-row continuation log-likelihood sums; accuracy remains an arithmetic mean |

Classification excludes judge failures from the judged total. Its F1 is the
harmonic mean of accuracy and attempted accuracy; attempted accuracy and F1 are
zero when their denominators are zero. LAMBADA likelihoods sum token log
probabilities for each continuation before the row mean; the perplexity summary
does not divide by the total number of continuation tokens.

Groups use the declared reduction independently. MRCR's headline is a row mean;
its cell means are separate summaries, with no equal weighting of cells in the
headline. NUPA uses ordinary means; task/bucket stratification constructs the
population and supplies group labels. FinanceBench uses means. EconEvals uses a
weighted mean of `win_rate` over judged games, so 0.5 is parity with the
baseline: the paper's o3-mini, or o3 for the `-o3` variants. SimpleQA and
SimpleQAMini use classification summaries.

Generation and agent benchmarks also report `length_stop_count` and
`length_stop_fraction` for scored attempts whose rollout stopped with reason
`length`, alongside `timeout_stop_count` and `timeout_stop_fraction` for scored
attempts whose rollout stopped with reason `total_turn_timeout`, for the
benchmark and for each group label. A population in which a scored attempt has
no recorded stop reason, as with likelihood scoring or a result root written
before attempts recorded stop reasons, reports none of these counters.

Stop reason `length` means the model reached a token limit: the request's
output limit or the context window. A prompt that leaves no room for any
response is recorded the same way; such an attempt is graded, and counted, only
when its answer is a file or machine state rather than the final message.

The shared evaluation CLI and checkpoint menus now select these curated corpora.
Corpus artifacts are explicit dependencies that finish before inference starts;
executors receive their resolved roots. Catalog publication remains in the curation
workflow. Native generation menus publish
raw and chat variants separately; no runtime task registry is loaded.

`score_curated_record` in `evalrecords.rollout_results` selects one latest
finished retry per logical trial and applies these reductions. Evaldash uses it to
import raw FineStore stores; `experiments.evaluation.cli scores` prints the same
result for a run. Its sample browser uses the same trial selection.
The PostgreSQL reconciler checks both the producer record and the raw store version.
It rescores each known root at its next check when `SUMMARY_REVISION` or
`SCORE_REVISION` changes. Curation identities and the summary revision participate
in dashboard protocol comparison when both records carry identities; bumping only
the score revision keeps earlier scores comparable. The canonical curation graph records
the source, compiler, grader build, protocol and input overrides as `curation_identity`
in the manifest. It excludes regional output paths, lock URLs and conversion timing.
Physical manifest hashes still identify raw attempts and protect resume. Callers of
`publish_evaluation_corpus` can supply the same semantic identity explicitly.
Historical results without corpus
identities can share a column with curated scores when canonical metric names,
statistical kinds and known shot counts agree. Saved historical scores and their
coverage remain unchanged; this compatibility rule requires no model rerun or
archive rewrite. The newest identified declaration governs known corpus differences;
a newer unidentified record cannot erase them. Producer records keep their metric maps empty.

Dashboard measurements use shared normalization rules for historical and native records:

| Source metric | Canonical metric | Scope |
| --- | --- | --- |
| `acc`, `em`, `exact_match`, `exact-match`, `accuracy_avg` | `accuracy` | All benchmarks |
| `acc_norm`, `acc_norm_nospace` | `normalized_accuracy` | All benchmarks |
| `pass@1`, `pass_at_1` | `accuracy` | HumanEval, HumanEvalPlus, MBPPPlus and CRUXEval |
| `pass@1` | `pass_at_1` | Other benchmarks |
| `mrcr_accuracy` | `accuracy` | MRCR |
| `mean_reward` | `reward` | All benchmarks |

The rules strip extraction-filter suffixes such as `,none` from the selected metric.
Selection still uses the recorded primary metric and existing filter priority.
Raw metric maps retain all source spellings and filter results. Unknown metric names
remain unchanged; F1, normalized accuracy and pass rates for larger values of k are
not converted to ordinary accuracy. Normalization changes names, never score values,
coverage or recorded uncertainty.

See [task curation](task-curation.md) for acquisition and publication,
[running evaluations](../tutorials/run-lm-evals.md) for the shared launcher, and
[task rollouts](task-rollouts.md) for single-task execution. Harbor policies passed with
`--harbor-config` run through Harbor; see [Harbor integration](../harbor-integration.md). Historical Evalchemy archives remain readable; reproducing their runs
requires the recorded checkout.
