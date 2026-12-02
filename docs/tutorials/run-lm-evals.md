# Run evaluations with Marin

The shared launcher evaluates served models against curated TaskSpec corpora and
Harbor datasets. It prepares complete evaluation corpora before starting inference,
shares one candidate server across the selected evals, and records each eval separately.
Evaldash computes scores from the raw results.

## Prerequisites

Use the repository environment and configure Iris access for the selected cluster.
Hugging Face credentials must permit any gated source datasets. Executable graders
run inside a privileged Iris CPU worker, isolated with Shellbox bubblewrap.

Keep source corpora, grader environments and result storage near the evaluation
cluster. The launcher uses that cluster's artifact prefix. See
[task curation](../references/task-curation.md) for source publication and
[Harbor integration](../harbor-integration.md) for Harbor policies. Catalog agentic
benchmarks run as curated corpora; see [evaluation tasks](../references/evaluation-tasks.md).

## Launch registered models and evaluations

Inspect a bounded launch without submitting jobs:

```bash
uv run --package marin-core --group test python -m experiments.evaluation.cli launch \
  --model qwen3-8b --evals smoke --platform gpu --accelerator H100x1 \
  --federated_cluster cw-us-east-02a --limit 2 --dry-run
```

Remove `--dry-run` to submit. The launcher resolves model and tokenizer revisions,
selects the named corpus variants, builds missing curation dependencies, starts
inference, and submits evaluation workers. It cancels an evaluator before resuming
its archive when inference is interrupted.

The catalog fixes prompts, graders, shots, sampling, trials and context policies.
Evalchemy protocols send no temperature, so the served model's generation settings
apply; set them per model in its serving config. Runs use seed 0 unless a seed is
given. TPU vLLM rejects seeded sampling, so runs there are unseeded by default.
Native likelihood tasks use completion logprobs. Generation protocols specify chat
or raw completion transport. Instruct-model menus choose separately published chat
variants where the original entrypoint used a chat template. HumanEval's standard
completion protocol stays raw. Checkpoint menus retain their explicit shot variants.

## Named suites

| Suite | Selection |
| --- | --- |
| `smoke` | Bounded MMLU and GSM8K |
| `standard` | Standard curated evaluations, including NUPA |
| `standard-local` | Standard evaluations whose protocol requires no external judge |
| `core`, `nlp`, `chat`, `math`, `code` | The corresponding task menus |
| `agentic` | Harbor benchmarks |

Use comma-separated keys for a custom selection, such as
`--evals math500,piqa,humaneval`. A source limit applies to source rows before trial
expansion. For MMLU it applies separately to each subject corpus. AIME24 retains its
ten trials per selected row. Context policies can exclude rows; a corpus with no
eligible rows fails rather than producing an empty score. GraphWalks requires a
reference-dependent output allowance of at least 8,192 tokens, so a blanket
512-token smoke budget cannot exercise it.

[PDBThink](../explanations/pdbthink.md) uses the published 88-question coordinate
panel with three completions per question. `--evals pdbthink` preserves each
prompt and fails before inference if any selected question exceeds the context.
Use the model's full context and output allowance; headline accuracy gives each
question family equal weight. It needs no LLM judge.

[LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2) asks 503
multiple-choice questions over contexts of 8,000 to 2 million words, with the
upstream [THUDM/LongBench](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e)
prompt and answer parser. Each item is published in full and middle-truncated to
token budgets from 8K to 894K, and a run sends the largest copy that fits the
served context. Serve a long context, such as `qwen3.5-35b-a3b-262k` or
`qwen3-32b-yarn-128k`. `longbench-v2` decodes greedily with thinking off and 4,096
output tokens; `longbench-v2-thinking` samples with thinking on and 32,768 output
tokens, which leaves less room for the prompt. A limit takes short, medium and
long items in turn.

## Launch file-backed evaluations

A selection document names benchmark protocols and experiment overrides:

```yaml
evaluations:
  bounded-math:
    benchmark: math500
    run:
      limit: 2
      max_tokens: 512
      seed: 0
  gsm8k-zero:
    benchmark: gsm8k
    num_fewshot: 0
```

Submit both with `--evaluation-config evaluations.yaml`. Add `--evals bounded-math`
to select one entry from that document. Repeat `--harbor-config` to add Harbor jobs.
Ordinary benchmark defaults are available through `--evals math500,gsm8k` without
a selection file. The repository's curated suite choices and run overrides live in
`experiments/evaluation/configs/evaluations.yaml`.

Exactly one of `--model <registry-key>` or `--model-config <path>` is required.
The latter accepts a model catalog YAML for a new export without adding it to the
registry. `record.json` stores the normalized model schema under `model.config`
for both forms, so the run record is self-contained. A dry run validates the
selection and model without submitting an Iris job:

```bash
uv run python -m experiments.evaluation.cli launch \
  --model-config /path/to/fresh-rl-checkpoint.yaml \
  --evals smoke \
  --dry-run
```

Shot count configures the benchmark's protocol builder. Curation compiles the
selected demonstrations before inference. `prompt_format: chat` or `completion`
selects a supported request format; otherwise planning resolves it for the model
and records the explicit choice. `protocol` selects a named benchmark-owned preset,
such as GSM8K's `cot` protocol. Unsupported combinations fail before launch.
MMLU owns its subject partitions; `partitions: [abstract_algebra]` selects one
without naming a separate smoke dataset. Likelihood evaluations score supplied
continuations and have no generation output budget.

Judge deployments belong under `run`: `judge` records a `JudgeIdentity`,
`judge_endpoint` is a credential-free endpoint, and `judge_api_key` contains ordered
secret references. The standard
FinanceBench, OlympiadBench, EconEvals and IMO-Bench definitions use Together and record its model alias
as provider-managed. IMO-Bench's published scores used Gemini 2.5 Pro as the judge, so IMO-AnswerBench and
IMO-ProofBench scores are comparable only between runs that share a judge. A provider alias does not establish the exact weights served.
Supply explicit judge deployment identities for reproducible private deployments.
The [September 25 publication campaign](https://github.com/marin-community/marin/tree/main/experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled)
supplies its separately pinned hosted judge through `--policy-finalization-config`.

EconEvals scores are not directly comparable with the
[EconEvals paper](https://arxiv.org/abs/2607.19375), which judged with gpt-4.1-mini. The `econevals`
suite uses the paper's o3-mini baseline; strong models beat it on most items, so compare them with
the `econevals-o3` suite, which judges against o3's released answers. The `econevals-sampled` and
`econevals-sampled-o3` suites keep six questions from each category, about a tenth of the items,
for development runs. The judge often prefers whichever answer it reads first, and such split items
score 0.5, so treat score differences under about 0.1 as noise.

Harbor files retain Harbor's `JobConfig` schema and `--harbor-config` option.
Harbor execution is independent of curated TaskSpec evaluation.

### Curated agent benchmarks

A curated benchmark whose protocol is an agent episode runs its declared harness,
such as `terminus-2`, on a task machine for each attempt. Its task machines run on
Daytona unless `run.task_machine` or `--task-machine-backend` selects `docker` or
`local`. `run.task_machine` also sets default `cpus`, `memory_mb` and `storage_mb`
for tasks that declare none, and `startup_timeout`, which covers online image builds:

```yaml
evaluations:
  terminal-bench-docker:
    benchmark: terminal-bench-2.0
    run:
      task_machine:
        backend: docker
        memory_mb: 8192
```

On Daytona, `image_build` selects how each machine gets its image. The default,
`snapshot`, builds each distinct environment once into a named snapshot that counts
against the eval account's snapshot quota. `declarative` builds the image for every
machine and creates no snapshot. Catalog entries for datasets with more distinct
environments than the quota, such as `tb2`, `swebench` and `aider`, select
`declarative`:

```yaml
    run:
      task_machine:
        image_build: declarative
```

Each attempt holds a task machine, and the agent's time budget includes the model's latency,
which grows with load. `run.concurrency` bounds the attempts that run at once; the model's
`evaluation_num_concurrent` also bounds them, and the default is 64. The catalog's agent
benchmarks run as many attempts at once as their Harbor jobs did:

```yaml
    run:
      concurrency: 32
```

The model must set `serve.max_model_len`, the agent's context window. Its
`generation.max_gen_toks` and `run.max_tokens` cap each reply, as in Harbor.
The protocol can cap the context window further and set its own reply limit. The dry run
prints the harness and its revision, the backend, and the resolved
`max_input_tokens` and `max_output_tokens`. `record.json` keeps them under
`eval.curated.agent` and `eval.curated.settings.task_machine`. The backend, task
machine resources, harness revision and budgets are part of the run identity;
request concurrency is not.

## Launch controls

- `--model-config`: a model catalog YAML instead of a registry model.
- `--limit`: override the source-row cap for each selected corpus.
- `--seed`: override the run seed; trial seeds advance from it.
- `--task-machine-backend`: run curated agent benchmarks on `daytona`, `docker` or `local` task machines.
- `--max-concurrent`: simultaneous evaluations sharing the candidate server.
- `--instances`: candidate serving instances behind the inference broker.
- `--run-id`: reuse an explicitly named launch when its resolved identities match.
- `--records-prefix`: override the run-record destination.
- `--no-wait`: return after submitting the orchestrator.

Model `generation.max_gen_toks` and each selection's `run.max_tokens` cap protocol
budgets. HumanEvalPlus, MBPPPlus, and IFBench have no fixed protocol output cap;
without an override, their allowance comes from the served context minus the
prompt. GSM8K retains both extraction metrics and uses `flexible-extract` for its
headline accuracy. Protocol context policies still determine eligibility. Model chat-template
arguments provide defaults; benchmark arguments take precedence. A benchmark that
turns thinking off can use the model's `thinking_off_template_kwargs` translation.

Historical verified Evalchemy cohort labels require their recorded historical
checkout. Curated runs need a new cohort label; they do not attest equivalence to a
historical evaluator.

## Daytona and verifier credentials

Configure Daytona and verifier credentials through the secret references declared
by the selected Harbor policy. `--judge-model` and `--judge-accelerator` configure
Harbor's hosted verifier. See [Harbor integration](../harbor-integration.md).

Curated agent benchmarks on Daytona use the same eval-org key as Harbor:
`DAYTONA_EVAL_API_KEY` from the launch environment, then the `DAYTONA_EVAL_API_KEY`
secret in the `hai-gcp-models` GCP project. The evaluation worker receives it as its
`DAYTONA_API_KEY` secret and may reach `app.daytona.io`. When the task machines are on
Daytona, package tests that grade in a separate verifier machine run on Daytona too, so
the agent's changes execute only on Daytona. Graders run on the task machines' backend
in general, and in the worker's local sandbox when a run has no task machines. Judged agent graders use the
curated `judge`, `judge_endpoint` and `judge_api_key` run settings; task machines
receive no judge credentials.

Task machines receive only the host variables named in `run.task_secrets`, each
resolved from ordered secret references. A benchmark whose tasks read an undeclared
variable fails before its first attempt. The agent can read every value it receives,
so supply keys scoped for that use. FinanceAgent's tools read four variables, and its
answers go to a GPT-5 judge. No catalog entry runs FinanceAgent, because these keys are
not provisioned; a run that supplies them uses:

```yaml
evaluations:
  financeagent-curated:
    benchmark: financeagent
    run:
      judge:
        deployment: openai
        models:
          gpt-5-2025-08-07: provider-managed:gpt-5-2025-08-07
        default_model: gpt-5-2025-08-07
      judge_endpoint: https://api.openai.com/v1
      judge_api_key: [env:OPENAI_API_KEY]
      task_secrets:
        SEC_EDGAR_API_KEY: [env:SEC_EDGAR_API_KEY]
        SERPAPI_API_KEY: [env:SERPAPI_API_KEY]
        MODEL_FOR_TOOLS: [env:MODEL_FOR_TOOLS]
        OPENAI_API_KEY: [env:FINANCEAGENT_TOOLS_OPENAI_API_KEY]
```

The package's image and `retrieve_information` tool use LiteLLM; Marin's FinanceAgent
dataset edits them to install and call the OpenAI SDK instead. The tool also reads
`MODEL_API_KEY`, which the package never passes to the agent's container, so that tool
fails under Harbor as well.

## Results

Each evaluation gets a `run_id` and writes `{records_prefix}/{run_id}/record.json`.
The selected evaluations share a `group_id`; `--run-id` sets that launch ID.
Curated producer records
contain launch identity, status, jobs and the raw FineStore location. Their metric
maps stay empty. Evaldash imports the raw archive and stores its derived scores in
its own catalog; it does not rewrite the producer's record. The launcher prints the
same derived coverage and scores when it waits for a launch. For a finished run:

```bash
uv run python -m experiments.evaluation.cli scores gs://marin-eval-metadata/evals/<run_id>
```

Raw stores contain protocol and manifest snapshots in `evaluation/run.json`, a
selection ledger, append-only start/finish attempts, samples, rollouts and grading
evidence. Evaldash selects the highest finished retry for each dataset, source row
and trial. It retains zero grades, reports infrastructure failures as missing
coverage, and exposes the same logical trials in the sample browser.

Means, instruction weights, classification rates, perplexity and grouped scores come
from protocol metadata. Dataset snapshot identities and the summary revision keep
different protocols distinct in dashboard comparisons. See
[evaluation tasks](../references/evaluation-tasks.md) for the raw contract.

### Review a launch in EvalDash

Open [EvalDash](https://marina.oa.dev/evaldash/) and paste the launch ID into
**Search runs**. **Launches** groups evaluations that share a launch ID.
Open a launch title to see its evaluations and their status. To find failures
across launches, open **All runs**, clear any launch or search filter, and set
**Filters → Status** to `failed`. Copy the URL to share that search.

![Recent evaluation launches with their completion counts](../images/evaldash-launches.png)

Open a run to see its score, interval, and any ungraded items. **Samples**
opens its recorded examples. Choose **Incorrect** and **Open viewer** to
inspect a prediction alongside the reference answer and the grader's evidence.

![A graded MMLU sample with the predicted and target choices marked](../images/evaldash-sample.png)

For a head-to-head review, open **Compare**, choose two to four models and
select a benchmark. **Shared only** lists settings scored by every model.
**All recorded** includes settings with partial coverage and shows the model count beside each. For
a review starting from one specific setting, find it in **Benchmarks**, then
check the models and choose **Compare**.

Follow one model’s symbol down the overview to scan its scores.
Choose a benchmark and **Fit to scores** to inspect small
differences and their intervals. **Full scale** restores the full percentage
axis for binary metrics. Open a source link to inspect the run behind an estimate.

## Use the shared launcher in a pipeline

```python
from evalrecords.records import EvaluationSelection
from experiments.evaluation.models import models
from experiments.evaluation.pipeline import eval_step

step = eval_step(models()["qwen3-8b"], (EvaluationSelection(benchmark="gsm8k", num_fewshot=0),),
                 version="dev", limit=2,
                 accelerator="H100x1", federated_cluster="cw-us-east-02a")
```

Run this graph where it can reach Iris. Its artifact contains run IDs and raw result
paths; the canonical run records remain under the evaluation records prefix.

## Compose evaluation steps from Levanter checkpoints

```python
from dataclasses import replace

from experiments.evals.evals import core_evals
from experiments.evals.evaluation import eval_report, eval_steps

groups = [replace(group, tokenizer="Qwen/Qwen3-8B", tokenizer_revision="<commit-sha>")
          for group in core_evals()]
results = eval_steps(checkpoint, groups, version="dev")
report = eval_report(results, name="checkpoint-core", version="dev")
```

Set the group's tokenizer and tokenizer revision when the checkpoint does not
contain tokenizer files. An object-store checkpoint can supply its own tokenizer.
Reports contain durable run references; Evaldash owns score computation.

## Audit a curated run before its record appears

Use Iris to inspect the orchestrator and its children. Inspect the corpus
dependencies and their recorded status in the artifact graph before investigating
serving: no GPU is acquired until those dependencies finish. Catalog publication
remains a separate curation operation. Once evaluation starts, inspect the raw
selection and attempt tables at the run's FineStore root. A started row without a
finished row is incomplete work.
Repeat the standalone [task driver](../references/evaluation-tasks.md#curate-and-run)
with the identical output and run configuration to resume raw attempts.

## Run the repository example scripts

`experiments.evals.run_key_evals` and `experiments.evals.run_base_model_evals` use
curated checkpoint menus. The reference training pipeline uses the same entrypoint.
Historical Evalchemy archive readers remain available for saved results. Reproducing
an old vendor-dependent campaign replay requires its recorded checkout.

## Serve an interactive model on Iris

`marin-serve iris` submits one TPU or GPU job and exposes a browser dashboard
and OpenAI-compatible endpoint through the controller proxy. The job stops after
`--timeout-hours`, releasing its allocation.

```bash
uv run marin-serve iris Qwen/Qwen3-0.6B --cluster marin --tpu v6e-8
uv run marin-serve iris Qwen/Qwen3-0.6B --cluster marin --tpu v6e-8 --backend levanter
uv run marin-serve iris gs://my-bucket/ckpt --tpu v5litepod-8 --chat-template delphi_v0.jinja2
uv run marin-serve iris Qwen/Qwen3-0.6B --cluster marin --gpu H100x8 --target-cluster cw-rno2a
```

`--gpu` and `--tpu` are mutually exclusive; the default is TPU `v6e-8`.
`--cluster` selects the controller; `--target-cluster` selects a federated peer.
Tensor parallelism and clamped-RoPE sequence limits are inferred; override them
with `--tensor-parallel-size` and `--max-model-len`. Once ready, the command
prints an endpoint-scoped capability URL.

The default `vllm` backend runs a subprocess. GPU launches provision an isolated
uv environment using stock vLLM at `--vllm-version`, or Marin's fork with
`--vllm-source marin-fork` for architectures such as `grug_moe`. TPU launches use
Marin's fork in an isolated environment; the worker needs the `tpu` extra for
JAX/libtpu. The `levanter` backend uses the worker's JAX directly. Both expose the
same API and dashboard.

For exported weights without tokenizer files, supply the tokenizer separately:

```bash
uv run marin-serve iris s3://my-bucket/export --gpu H100x8 \
  --tokenizer org/tokenizer --tokenizer-revision "$TOKENIZER_COMMIT_SHA"
```

The tokenizer source supplies the chat template unless `--chat-template` overrides
it. Pin its revision independently of the weights. Use an HF repo id, or a
repository-relative tokenizer directory included in the uploaded workspace.
Tokenizer files are resolved on the Iris worker; directories elsewhere on the
client are not uploaded by this option.

Native vLLM launches with `--model-loader-extra-config '{"distributed":true}'`
default the [RunAI streamer child environment](https://github.com/run-ai/runai-model-streamer/blob/0.16.1/docs/src/env-vars.md) to concurrency 4 and a 16 GiB
CPU read-buffer limit per loading process (rank). Budget container CPU memory
for the sum across local ranks, plus other allocations. [Distributed GPU broadcast
staging buffers](https://github.com/run-ai/runai-model-streamer/blob/0.16.1/docs/src/usage.md#distributed-streaming) are separate from this CPU limit.

These defaults apply to Iris serving, evaluation and RL launches that select
distributed loading. Explicit loader JSON settings take precedence; existing
`RUNAI_STREAMER_CONCURRENCY` and `RUNAI_STREAMER_MEMORY_LIMIT` environment values
are preserved. Non-distributed loading is unchanged. Defaults leave launcher
arguments intact, preserving the managed compilation-cache identity.
