# Evaluation overview

Marin separates evaluation data, execution and score computation. A curated eval
is an immutable TaskSpec population with a protocol and execution sidecars. The
launcher chooses corpora and serving hardware. The standard driver records raw
attempts. Evaldash reduces those observations into dashboard measurements.

```mermaid
flowchart LR
  Source["Pinned source and recipe"] --> Curation["TaskCompendium curation"]
  Curation --> Corpus["TaskSpec shards, protocol, sidecars, manifest"]
  Corpus --> Launcher["Named selection and model policy"]
  Launcher --> Driver["Marin evaluation driver"]
  Driver --> Model["Shared model endpoint"]
  Driver --> Grader["Verifyit and isolated Shellbox graders"]
  Driver --> Raw["FineStore raw attempts and samples"]
  Raw --> Dashboard["Evaldash summaries and comparisons"]
```

## Curation

Experiments own dataset pins, protocol variants, population declarations and
artifact graphs. TaskCompendium compiles prompts and private grader inputs, then
publishes complete evaluation populations. Shot counts and raw/chat transports
are separate corpus variants. Evaluation tags keep these sources out of default
training curation.

A completion manifest commits the TaskSpec shards, operation sidecars and protocol
hash. Source order and duplicate positions survive publication. Catalog and grader
changes alter corpus identities, which participate in launcher cache identity.
See [evaluation tasks](../references/evaluation-tasks.md).

## Execution

The shared CLI and checkpoint menus bind curation graphs before starting inference.
The model and tokenizer have recorded revisions. The launcher selects the intended
raw or chat corpus variant, and the driver applies protocol cohorts, context and
output budgets. Trials expand after source-row selection.

RolloutEngine performs one attempt through a chat, completion or likelihood
transport. Verifyit supplies shared grading; executable graders run through
Shellbox bubblewrap. Judge identities and connections are explicit, and credentials
stay outside persisted run metadata. An inference interruption cancels the active
evaluator before resuming the same archive.

Each attempt has a start and a finish. Terminal grades, including zeros, survive
resume. A verifier failure can reuse the completed model response; model transport
failures require another request. FineStore retains selection decisions, attempts,
samples, rollouts and raw evidence. The driver computes no benchmark summaries.

## Score computation

`evalrecords.rollout_results.score_curated_record` reduces each raw store
from a single committed snapshot; Evaldash ingestion and the evaluation CLI's
`scores` command share it. It chooses the latest finished attempt per dataset,
source row and trial, so retries do not inflate scores or sample counts. Unfinished attempts and infrastructure failures contribute
to missing coverage rather than incorrect answers.

Policy answer-equivalence runs also use these coverage counts at finalization.
They fail with `artifact_failed` when fewer than 90% of selected trials have valid
scores. The judge is served and recorded under its own model identity.

Protocols declare mean, weighted mean, classification or perplexity reductions.
Grouped observations use the same reduction. MMLU subjects share a benchmark name
and combine by item count, while subject summaries remain available. Semantic curation
identities and summary revisions distinguish dashboard protocols, including changes
to prompts or graders. Regional output paths, grader lock URLs and conversion timing
do not change these identities. Physical manifest hashes still bind archive integrity
and resume. PostgreSQL ingest also checks the raw store version, so a
resume can refresh scores without changing the producer record.

Producer `record.json` files retain execution identity and status. Derived summaries
live in Evaldash's catalog. Checkpoint report artifacts link the same records and
archives. Historical Evalchemy scores remain eligible alongside curated scores without
rerunning models. Comparison uses canonical metric names and statistical kinds;
recorded shot counts must agree when both are known. Missing historical corpus
identities do not exclude scores. Two runs with recorded, differing corpus identities
remain separate, even when an unidentified record is newer. Stored scores, uncertainty, coverage and cohort provenance are
preserved. Reproduction uses the recorded historical checkout and cohort.

## Other evaluation paths

Levanter's in-loop training evaluation remains independent. Catalog agentic
benchmarks lower Harbor task packages to curated corpora and run through RolloutEngine.
Harbor policies passed with `--harbor-config` still run through Harbor's own runtime,
using the shared inference lifecycle and record catalog. See
[Harbor integration](../harbor-integration.md).

Start with [running evaluations](../tutorials/run-lm-evals.md) for commands,
[task rollouts](../references/task-rollouts.md) for single-task execution, and
[eval policy](eval-policy.md) for commit-pinned policy matrices, release
manifests, and verified EvalDash cohorts.

### In-loop metrics

Levanter uses the pinned upstream EleutherAI harness with the `lm_eval` extra;
model inference remains in Levanter/JAX, including on TPU. Its Python task
extension supplies the core-task smooth metrics below. An explicit task
`metric_list` overrides these defaults. Missing or incompatible harness imports
raise before evaluation loads model weights.

Packed examples and background batches stay on CPU until dispatch transfers
each complete batch to the evaluation mesh.

Beyond task accuracy, the in-loop Levanter evaluator tracks these multiple-choice metrics:

1. **Bits per byte (`bpb`)**: `bpb = -log_prob / (byte_length * ln(2))`
2. **Log probability (`logprob`)**: raw log probability of the correct answer.
3. **Choice log probability (`choice_logprob`)**: `log_prob_correct - log(sum(exp(log_prob_i)))`
4. **Length-normalized choice probability (`choice_prob_norm`)**:
   `exp(log_prob_correct / (byte_length_correct * ln(2))) / sum(exp(log_prob_i / (byte_length_i * ln(2))))`
5. **Log normalized choice probability (`choice_logprob_norm`)**: `ln(choice_prob_norm + 1e-30)`.

Byte lengths count UTF-8 bytes, with a minimum length of one. For MMLU, group
accuracy is document-weighted; group smooth metrics average subjects equally.

## Table-9 accuracy companions for the Qwen3 scaling ladder

The frozen Table-9 objective has 51 BPB components. Accuracy coverage is tracked
separately: scoring a gold continuation does not establish choice accuracy or
math/code correctness. The ladder workflow currently targets 34 components:

| Evaluation | Components | Runner |
| --- | ---: | --- |
| Existing QA/MMLU overlap | 14 | `experiments.domain_phase_mix.evaluate_mariner_ladder_accuracy` |
| Basic Skills and gen2mc QA | 11 | `experiments.domain_phase_mix.evaluate_table9_accuracy --mode choices` |
| Seven Minerva subjects, HumanEval, Python MBPP | 9 | `experiments.domain_phase_mix.evaluate_table9_accuracy --mode generation` |
| Multilingual MBPP without execution tests | 17 | Deferred; not counted as scored |

The 20 backfill tasks preserve the frozen native BPB document identities,
contexts, and gold references. An east5 CPU parent verifies that parity before
releasing TPU work. The existing 14 overlap counterparts use their own pinned
lm-eval prompts, not exact native Table-9 prompts. Reports retain that distinction.

Inference uses each checkpoint's Qwen3 architecture and tokenizer on a
single-host v5p-8 in us-east5-a. Each mode requires a two-document-per-task canary
before full release. Task outputs are resumable and include every choice score
or generated completion. Canary outputs cannot satisfy full-run completion.

`experiments.domain_phase_mix.grade_table9_accuracy` grades saved generations
without rerunning inference. Minerva retains the harness's `exact_match` and
`math_verify`; the coverage report uses `math_verify` for correctness. HumanEval
and MBPP use greedy pass@1 in disposable, network-disabled Docker containers
without host mounts or credentials. Docker must be running; infrastructure
failures are errors, not incorrect answers. Run grading and reporting with
`uv run --no-sync --with math-verify==0.8.0 --with antlr4-python3-runtime==4.11.1`.

For a newly completed ladder checkpoint, use
`experiments.domain_phase_mix.prepare_table9_checkpoint --help`. It checks the
explicit permanent training step and regional HF export, pins object identities,
and creates both `overlap_plan.json` and `backfill_plan.json` from frozen protocol
templates. It does not submit jobs or attach an automatic training callback.
Submit the overlap suite and both backfill modes using those plans, with the
normal east5 placement validation and Fieldbook registration. Do not substitute
the preparation smoke-test plans for existing evaluations.

After grading, run `experiments.domain_phase_mix.report_table9_accuracy` with
`--plan`, `--overlap-plan`, and `--output`. It writes a per-component CSV and a
provenance-bearing JSON report. Ungraded generations remain missing accuracy;
deferred languages remain visible. It never calls 34/51 complete Table-9 coverage
or publishes a partial 51-component accuracy macro.
