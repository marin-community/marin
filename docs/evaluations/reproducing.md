---
code_anchors:
  - experiments.evaluation.policy.local:resolve_endpoint
  - experiments.evaluation.policy.local:plan_local_run
  - experiments.evaluation.policy.local:preflight_local_run
  - experiments.evaluation.policy.local:execute_local_run
  - marin.evaluation.dataset_evaluator:evaluation_run_config
  - marin.evaluation.task_worker:LocalPromptTokenizer
---
# Reproducing Policy Evaluations Externally

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

Marin's canonical `policy launch` command targets Marin's Iris cluster, object-store record prefixes, and Marin-managed vLLM servers. To reproduce a policy externally against your own OpenAI-compatible inference endpoint, use the standalone local runner:

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 \
  --model marin-snowball-67b-a2b-v0.1 \
  --endpoint http://localhost:8000/v1 \
  --exclude pdbthink \
  --limit 20 \
  --output-dir ./local-eval-smoke
```

The local runner reuses the policy's benchmark declarations, corpus preparation recipes, token budgets, agent harnesses, and `evalrecords` metric aggregation while running locally without Iris, CoreWeave S3, or Daytona. Results are written to local FineStore directories (`<output-dir>/<evaluation>/`) plus `<output-dir>/summary.json`; they are not uploaded to EvalDash or admitted to verified release cohorts.

## Prerequisites

1. **Linux host with `bubblewrap` (`bwrap`)**: Script-graded chat benchmarks execute graders inside `Shellbox`'s local bubblewrap sandbox. macOS is not supported for script-graded benchmarks.
2. **Docker (for agentic benchmarks)**: Policy declarations default to Daytona inside Marin's cluster. The local runner switches agent task machines to `--task-machine-backend docker` by default so agentic benchmarks run against a local Docker daemon. Pass `--task-machine-backend daytona` (with `DAYTONA_EVAL_API_KEY` set) if you prefer Daytona. First-run corpus preparation for benchmarks backed by large upstream Harbor GitHub archives streams several GB; leave sufficient disk/RAM and reuse `--cache-dir` across runs.
3. **Credentials**:
   - `HF_TOKEN`: Required for any gated Hugging Face datasets (such as GPQA) or gated model tokenizers.
   - Judge API key: Judged benchmarks default to the provider and secret variable declared by the policy (inspect them with `uv run python -m experiments.evaluation.policy.cli show --policy <version>`).
   - Solver API key (optional): Pass `--api-key-env MY_API_KEY` when your inference endpoint requires authentication, or pass `--endpoint-file FILE` for a URL carrying a scoped credential (only the scheme and host are echoed or written to `summary.json`).

## Running against an external endpoint

### 1. Preview the plan

`--dry-run` prints the resolved model, evaluation selection, token budgets, sandbox backends, and any `mirror://` source warnings without probing the endpoint, running credential preflight, or materializing corpora:

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 \
  --model-config experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml \
  --endpoint http://localhost:8000/v1 \
  --api-model open-athena/Marin-Mochi \
  --exclude pdbthink \
  --limit 20 \
  --output-dir ./local-eval-smoke \
  --dry-run
```

For an arbitrary model outside Marin's [baseline model catalog](models/index.md), pass `--tokenizer` and `--api-model` instead of `--model` / `--model-config`:

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 \
  --tokenizer Qwen/Qwen3-32B \
  --api-model Qwen/Qwen3-32B \
  --endpoint http://localhost:8000/v1 \
  --context-window 131072 \
  --thinking-format chat-template \
  --interleaved-thinking \
  --exclude pdbthink \
  --limit 20 \
  --output-dir ./local-eval-smoke
```

### 2. Stage with a smoke run, then run full evaluations in a separate output directory

Start with `--limit 20` and a dedicated smoke directory (`--output-dir ./local-eval-smoke --cache-dir ./local-eval-cache`) to verify serving, reasoning separation, and sandboxes. When scaling up to the full policy, keep the same `--cache-dir` (so downloaded sources, grader locks, and compiled corpora are reused) but use a fresh `--output-dir` (for example `./local-eval-full`), because changing `--limit` changes the archive's run identity. Re-running with the same `--output-dir` and unchanged settings resumes unfinished or failed attempts automatically.

### 3. Re-score finished outputs

```bash
uv run python -m experiments.evaluation.policy.local score \
  --policy marin-2026-12-10 \
  --output-dir ./local-eval-full
```

## Endpoint compatibility and serving notes

- **vLLM servers (recommended for exact parity)**: The runner probes `/v1/models` for `max_model_len` (rejecting mismatches if `--context-window` disagrees with the server) and uses the server's `/tokenize` route (`--tokenize server`, the default) for harnesses that count prompt tokens (`pi` and `mini-swe-agent`). Refer to each model's catalog YAML or [baseline model card](models/index.md) for its exact serving flags, parsers, and default chat-template settings.
- **Non-vLLM OpenAI-compatible endpoints**: Hosted APIs and proxies that omit `max_model_len` from `/v1/models` or do not serve vLLM's `/tokenize` route require `--context-window <N>` and `--tokenize local`, which counts prompt tokens with the pinned Hugging Face tokenizer. The chosen tokenization mode is persisted in the archive's run identity, so resuming cannot mix `server` and `local` attempts.
- **Chat template and reasoning controls**: Benchmarks that set `chat_template_kwargs` (`enable_thinking`), `top_k`, or `response_selection="final_only"` assume the server honors those fields and separates reasoning (`reasoning_content` / `reasoning`) from final `content`. See [Runtime & Error Semantics](runtime.md) for details.
- **Custom judge override**: Pass `--judge-endpoint`, `--judge-model`, and optionally `--judge-api-key-env` to evaluate judged benchmarks against a different judge endpoint. Switching to a different endpoint origin never reuses the policy's original provider key; scores on judged benchmarks are not directly comparable across different judge models or providers.

## Known differences from internal Marin policy runs

- **Internal `mirror://` sources**: Benchmarks whose sources point to Marin's internal `mirror://` cache (such as `pdbthink`; see [PDBThink evaluation](../explanations/pdbthink.md) and [pdbthink.py](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/pdbthink.py)) cannot be fetched anonymously. Either stage the rebuilt bundle under `<cache-dir>` or pass `--exclude <evaluation>`.
- **Local HF tokenizer required**: The worker loads a Hugging Face tokenizer locally (`--tokenizer` or the model config's `tokenizer`) for prompt-token budgeting and `--tokenize local` ([task_worker.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py)). Closed API-only models without a matching tokenizer cannot run unmodified.
- **No EvalDash record or compliance certificate**: Local runs apply the same warning thresholds as `policy verify` ([verify.py](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/verify.py)) and flag unfinished trials or undecided full-run rows, but do not produce signed `policy release` records or verify exact vLLM build pins ([local.py](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/local.py)).
