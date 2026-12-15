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

Marin's canonical `policy launch` command targets Marin's internal Iris cluster, object-store record prefixes, and Marin-managed vLLM servers. To reproduce policy evaluations externally against your own OpenAI-compatible inference endpoint, use the standalone local runner:

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 \
  --model marin-snowball-67b-a2b-v0.1 \
  --endpoint http://localhost:8000/v1 \
  --exclude pdbthink \
  --limit 20 \
  --output-dir ./local-eval-out
```

The local runner reuses the policy's benchmark declarations, prompt compilation, token budgets, agent harnesses, and `evalrecords` metric aggregation while running everything locally without Iris, CoreWeave S3, or Daytona. Results are written to local FineStore directories (`<output-dir>/<evaluation>/`) plus `<output-dir>/summary.json`; they are not uploaded to EvalDash or admitted to verified release cohorts.

## Prerequisites

1. **Linux host with `bubblewrap` (`bwrap`)**: Script-graded chat benchmarks (such as `livecodebench-sample`, `ifbench`, `arc-agi-2`, `genomeqa`, `mrcr`, `longbench-v2`, `supergpqa-2500`, and `gpqa-diamond`) execute graders inside `Shellbox`'s local bubblewrap sandbox. macOS is not supported for script-graded benchmarks.
2. **Docker (for the 6 agentic benchmarks)**: Policy evaluations default to Daytona inside Marin's cluster. The local runner switches agent task machines to `--task-machine-backend docker` by default so `tb2`, `ds-1000`, `ot-tblite`, `swebench-multilingual`, `swebench-pro-hard`, and `swebench-science` run against a local Docker daemon. Pass `--task-machine-backend daytona` (with `DAYTONA_EVAL_API_KEY` set) if you prefer Daytona. Note that first-run corpus preparation for `ds-1000` and `swebench-multilingual` streams a multi-GB upstream GitHub archive, so leave several GB of free disk/RAM and reuse `--cache-dir` across runs.
3. **Credentials**:
   - `HF_TOKEN`: Required to download `gpqa-diamond` (`Idavidrein/gpqa`, gated on Hugging Face) and any gated model tokenizers.
   - `OPENROUTER_API_KEY`: Required for the 8 LLM-judged benchmarks in `marin-2026-12-10` (`simpleqa-verified`, `facts-grounding-v2`, `imo-answerbench`, `imo-proofbench`, `physics-verified`, `frontierscience-olympiad`, `frontierscience-research`, `multichallenge`), which use OpenRouter `deepseek/deepseek-v4.1-flash-1017` (`deepinfra/fp8`, `reasoning_effort: low`).
   - Solver API key (optional): Pass `--api-key-env MY_API_KEY` when your inference endpoint requires authentication.

## Running against an external endpoint

### 1. Dry-run the plan first

Verify benchmark compatibility, resolved token budgets, sandbox backends, and any missing prerequisites before materializing corpora or calling your endpoint:

```bash
uv run python -m experiments.evaluation.policy.local run \
  --policy marin-2026-12-10 \
  --model-config experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml \
  --endpoint http://localhost:8000/v1 \
  --api-model open-athena/Marin-Mochi \
  --context-window 131072 \
  --exclude pdbthink \
  --limit 20 \
  --output-dir ./local-eval-out \
  --dry-run
```

For an arbitrary model that is not in Marin's model catalog, pass `--tokenizer` and `--api-model` instead of `--model` / `--model-config`:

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
  --output-dir ./local-eval-out
```

### 2. Stage with a smoke run, then scale up

Drop `--dry-run` with `--limit 20` first to confirm end-to-end serving, reasoning separation, and judge/sandbox behavior. Runs are resumable per evaluation directory: re-running with the same `--output-dir` and `--cache-dir` reuses materialized corpora and completed attempts.

### 3. Re-score finished outputs anytime

```bash
uv run python -m experiments.evaluation.policy.local score \
  --policy marin-2026-12-10 \
  --output-dir ./local-eval-out
```

## Endpoint compatibility and serving notes

- **vLLM servers (recommended for exact parity)**: The runner probes `/v1/models` for `max_model_len` and uses the server's `/tokenize` route (`--tokenize server`, the default) for `Pi` (`swebench-science`) and `mini-swe-agent` (`swebench-pro-hard`).
- **Non-vLLM OpenAI-compatible endpoints**: Hosted APIs and proxies (such as OpenRouter, Together, or SGLang deployments without `/tokenize`) often omit `max_model_len` from `/v1/models` and do not serve vLLM's `/tokenize` route. Pass `--context-window <N>` and `--tokenize local` so `Pi` and `mini-swe-agent` count prompt tokens with the pinned Hugging Face tokenizer instead of `/tokenize`.
- **Chat template and reasoning controls**: Several `marin-2026-12-10` benchmarks send `chat_template_kwargs` (`enable_thinking: true/false`) and `top_k`, and grade final answers only (`response_selection="final_only"`). Serve models with their reasoning parser enabled so reasoning stays in `reasoning_content` / `reasoning` rather than `content`. Endpoints that reject `chat_template_kwargs` or inline thinking tags inside `content` will either error or mis-score `final_only` answers.
- **Serving Mochi externally**: Serve with `max_model_len: 131072`, `tool_call_parser: hermes`, `reasoning_parser: grug` (splitting `<|start_think|>...<|end_think|>` from final answers), and default thinking enabled (`--default-chat-template-kwargs '{"enable_thinking": true}'`), and evaluate with `thinking_format: chat-template` and `interleaved_thinking: true` (inherited automatically when passing Mochi's model config).
- **Custom judge override**: If you do not use OpenRouter, pass `--judge-endpoint`, `--judge-model`, and optionally `--judge-api-key-env`. Scores on the 8 judged benchmarks are not directly comparable across different judge models or providers.

## Known differences from internal Marin policy runs

- **`pdbthink` internal mirror**: `pdbthink` reads its 1.4 MB bundle from Marin's internal `mirror://` data cache ([pdbthink.py](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/pdbthink.py)). External runs should either pass `--exclude pdbthink` or stage a rebuilt bundle at `<cache-dir>/evaluation/datasets/Open-Athena/pdbthink/<revision>/evaluation.json.gz` as described in [PDBThink evaluation](../explanations/pdbthink.md).
- **Local HF tokenizer required**: The worker loads a Hugging Face tokenizer locally (`--tokenizer` or the model config's `tokenizer`) for prompt-token budgeting and `--tokenize local` ([task_worker.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py)). Closed API-only models without a matching tokenizer cannot run unmodified.
- **No EvalDash record or compliance certificate**: Local runs apply the same warning thresholds (`length_stop_fraction`, `timeout_stop_fraction`, `min_scored_fraction`, residual `infra_error`) when printing scores, but do not produce signed `policy release` records or verify exact vLLM build pins ([local.py](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/local.py)).
