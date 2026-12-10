---
code_anchors:
- target: marin.evaluation.task_worker:MODEL_REQUEST_RETRIES
  sha256: da8b784155a48fc20c0d71fdc73e610f5eac8df1d72fffdcfd4935caea61f016
- target: marin.evaluation.task_worker:DEFAULT_MAX_ATTEMPTS
  sha256: 39eb42a6a227c7d596bab481849b64f903538d0cdf59447ee12d2bddcba2075f
- target: marin.evaluation.task_worker:RETRY_WAIT
  sha256: 25e9f23f147ab2a11df7a2c1a702d5f927a53bf318a9f5e3b5cfecf1db45a9a3
- target: marin.evaluation.task_worker:OUTAGE_WAIT
  sha256: 4b356af2b2a68e39fe66234527f4ea1601e6f47b310785a9871ddd0f15c671fd
- target: marin.evaluation.task_worker:EPISODE_HARNESS_REVISIONS
  sha256: 9d87bf6062a2b7884d921df9109d936fed67cf548fddc430aca3725bcf6896d6
- target: marin.rollouts.evaluation:RETRYABLE_ERRORS
  sha256: 7ef69bb167b0105fda5fe60e52962143ee4d2e357d4e33a1ab90837416459d21
- target: marin.rollouts.evaluation:REPEATED_ERROR_ATTEMPTS
  sha256: a282c55f2f34c662015d11149bf1617bfd455551b61bb2554ed38a73ffeb902a
- target: marin.rollouts.evaluation:_permanent_api_error
  sha256: db9ca2a2ca89da634388779af839c6e9b68d002e1e86fc7cc91112d6857d061b
- target: marin.rollouts.evaluation:_verifier_timed_out
  sha256: 39cff21b574f8dcd807d7b7cb1cb822f2f8dd3d397fcc6cd8d13af6b24a47cca
- target: marin.rollouts.evaluation:grading_limits
  sha256: 73a0722d513e0d2f8b5b766e9a175ac532b6302434d4d69a207ecf90a6c8dcd2
- target: marin.rollouts.evaluation:_score_rollout
  sha256: 9770d3bc5a7fc0350010ab57d8cafb355ace9765bbade2f5f98379a3c8701640
- target: experiments.evaluation.policy.verify:_record_problems
  sha256: 12473022dfb17d631b58d013ce3ec1dd5f7f11c6977ae7452c175d93cb9c6571
- target: experiments.evaluation.policy.plan:evaluation_context_window
  sha256: d76f5110fcb4e027cf3b35b7022e4b19b136c6a79a4c70cf2f5ba65a60c7afd7
---
# Runtime & Error Semantics

This page documents execution, retry, error-classification, harness, and compliance behavior shared across curated Marin evaluation policies. Every numeric constant and symbol table below is generated from code; human-authored explanations are anchored to the underlying implementations via `code_anchors` and verified in CI.

## Retries, Timeouts, and Error Classification

<!-- BEGIN GENERATED: runtime:retries-and-errors -->
| Setting | Value in code | Source |
| --- | --- | --- |
| Model request transport retries | `8` | [`task_worker.py#L53`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L53) |
| Worker resume attempts (default) | `5` | [`task_worker.py#L40`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L40) |
| Wait between retry passes (normal / outage) | 60 s (1 min) / 900 s (15 min) | [`task_worker.py#L42`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L42), [`task_worker.py#L45`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L45) |
| Iris worker lifetime | 129,600 s (36 h) | [`task_worker.py#L48`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L48) |
| Known retryable infrastructure errors | `APIError`, `ModelResponseError`, `ConnectionError`, `TimeoutError`, `MachineTerminated`, `AgentKilledBySignalError`, `TmuxBatchProtocolError`, `TmuxCommandError`, `TmuxSessionEndedError`, `ModelAuthenticationError` | [`evaluation.py#L157-L168`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L157-L168) |
| Repeated unexpected-error stop threshold | `8` consecutive first attempts in a pass (or all of a smaller pass) | [`evaluation.py#L173`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L173) |
| Permanent API status filter | HTTP 4xx except `408`, `409`, `429` | [`evaluation.py#L245-L246`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L245-L246) |
| Verifier timeout rule (agent episodes) | Scored as `SUBMISSION_FAILURE` (`0.0`) | [`evaluation.py#L253-L256`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L253-L256) |
| Judge grading timeout margin | 30 s | [`evaluation.py#L129-L139`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L129-L139) |
| Harbor default model-turn timeout | 600 s (10 min) | [`harbor.py#L73`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L73) |
| Harbor default attempt backstop | 14,400 s (4 h) | [`harbor.py#L74`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L74) |
| Harbor default reply cap (non-Pi / Pi) | 8,192 / 16,384 tokens | [`harbor.py#L76`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L76), [`harbor.py#L78`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L78) |
<!-- END GENERATED: runtime:retries-and-errors -->

### Infrastructure vs. Scoreable Model Errors

Marin classifies attempt outcomes into four categories:

- **Retryable infrastructure errors (`INFRA_ERROR`)** do not score `0.0`; they remain eligible for resume on a later worker pass against the same FineStore archive:
  - Any machine creation, setup, or backend failure before the harness starts (`RolloutOperation.START`).
  - Post-start errors listed in `RETRYABLE_ERRORS` (provided an `APIStatusError` is not a permanent 4xx rejection) and `MachineOperationFailed` errors marked `RetryDisposition.TRANSIENT`.
  - Reaching the outer `attempt_timeout` backstop (which is validated to exceed `agent_timeout + verifier_timeout`).
  - Losing the verifier machine during grading (other than a verifier timeout).
  - For single-turn generation, a grader or LLM-judge infrastructure failure keeps the saved model response and reuses it on resume instead of re-querying the model.
- **Unexpected post-start errors:** An unexpected exception outside `RETRYABLE_ERRORS` fails only its attempt and is retried on the next pass; the run stops only when the first `REPEATED_ERROR_ATTEMPTS` attempts of a pass (or all attempts of a smaller pass) repeat the same exception type in the same operation ([PR #12599](https://github.com/marin-community/marin/pull/12599)). A permanent API 4xx rejection (`_permanent_api_error`) on an episode's *first* request (or authentication/not-found errors) stops the run immediately as a configuration error.
- **Scoreable model / submission failures (`SUBMISSION_FAILURE`, `0.0`):**
  - `MachineDiskFull` or `CommandOutputLost` after an agent episode starts (e.g., an agent filling its sandbox disk or removing what its commands need).
  - An oversized or rejected output file (`DownloadRejected`, [PR #12759](https://github.com/marin-community/marin/pull/12759)).
  - An agent episode whose verifier times out (`_verifier_timed_out`, [PR #12639](https://github.com/marin-community/marin/pull/12639)), because the verifier runs what the agent left behind.
- **Preserved-work grading and unsupported tasks:**
  - Reaching `total_turn_timeout` (agent execution timeout) or a provider request-content rejection (`_rejected_request`) on a *later* turn of an agent episode stops the agent and runs the verifier on the work produced so far rather than forcing `0.0`.
  - A task the harness cannot run (`UnsupportedTask`) records `Outcome.INVALID_TASK` rather than retrying indefinitely.

### Judge Deadlines

For judged tasks with a `verifier_timeout`, `grading_limits` automatically extends `verifier_timeout` (and `attempt_timeout` by the same delta) to at least `max(judge.transport_budget, judge.request_timeout) + JUDGE_GRADING_MARGIN` so normal judge retries do not trip the verifier deadline.

## Agent Harnesses

<!-- BEGIN GENERATED: runtime:harnesses -->
| Harness | Pinned revision | Implementation |
| --- | --- | --- |
| `shell` | `2026.12.04.4` | [`shell.py#L181-L241`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/harness/shell.py#L181-L241) |
| `terminus-2` | `2026.12.04.2` | [`agent.py#L126-L135`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/terminus/agent.py#L126-L135) |
| `pi` | `2026.12.04.2` | [`agent.py#L417-L427`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/pi/agent.py#L417-L427) |
| `mini-swe-agent` | `2026.12.04.2` | [`agent.py#L121-L131`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/mini_swe/agent.py#L121-L131) |

Harness revisions are declared in [`task_worker.py#L64-L66`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L64-L66) and digest-pinned against source files by [`test_harness_revisions.py`](https://github.com/marin-community/marin/blob/main/tests/evaluation/test_harness_revisions.py). Pi episodes install `@earendil-works/pi-coding-agent` ([`harbor.py#L80`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L80)) on Node.js `22.23.5` ([`harbor.py#L81`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L81)).
<!-- END GENERATED: runtime:harnesses -->

- **Sampling and budgets:** `shell` and `terminus-2` apply the protocol's generation sampling merged with the model's `agent.agent_kwargs.extra_body`. `pi` and `mini-swe-agent` send their own model requests; the protocol's `max_tokens` (clamped by the run budget) sets their per-reply cap.
- **Token counting:** `pi` and `mini-swe-agent` count prompt tokens against the served model's `/tokenize` endpoint through the model relay.
- **Thinking switches:** `pi` reads the model's `agent.agent_kwargs.thinking_format`; `terminus-2` resends reasoning tokens across turns only when `agent.agent_kwargs.interleaved_thinking` is `"true"`; `mini-swe-agent` reads `agent.agent_kwargs.model_format` (`openai` by default or `k2_horizon`).

## Context Windows and Thinking Resolution

- **Model-owned serving window:** Each model catalog entry declares its own `serve.max_model_len` (or falls back to the checkpoint's native context length if unset).
- **Per-evaluation context (`evaluation_context_window`):**
  - If a benchmark protocol declares `context_window` (e.g., `mrcr-32k`), the run uses that exact window; a baseline served below it fails compatibility unless explicitly excluded in `Policy.exclusions`.
  - If an agent protocol declares `max_input_tokens`, the agent gets `min(max_input_tokens, model_window)`.
  - Otherwise, the evaluation runs at the model's served window.
- **Single-turn context fitting:** Chat protocols never silently truncate prompts at runtime. Benchmarks that support shorter windows either publish pre-truncated ranked prompt variants (`prompt_selection="fit_context"`, as in LongBench v2) or record explicit `ContextPolicy` exclusions (as in MRCR and GraphWalks).
- **Thinking-off translation:** When a benchmark sets `enable_thinking=false` in `chat_template_kwargs`, models whose templates cannot disable reasoning translate it via `generation.thinking_off_template_kwargs` (for example `reasoning_effort=minimal` or `low`). Reports label those rows with the setting actually run rather than as non-thinking.

## Scoring, Compliance, and Releases

<!-- BEGIN GENERATED: runtime:compliance -->
| Control | Rule | Source |
| --- | --- | --- |
| Execution revision | `2026.12.02` | [`evaluation.py#L122`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L122) |
| Default reply-cap warning threshold | `> 10%` of replies stopped at token limit | [`schema.py#L24-L34`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L34) |
| Default scored-attempt warning threshold | `< 95%` of task attempts scored | [`schema.py#L24-L34`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L34) |
| Compliance verifier | `policy verify` checks clean commit, archive window, coverage, and selection completeness | [`verify.py#L61-L99`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/verify.py#L61-L99) |
| Score aggregation | Latest finished attempt per `(dataset, source_row, trial)` | [`rollout_results.py#L365-L408`](https://github.com/marin-community/marin/blob/main/lib/evalrecords/src/evalrecords/rollout_results.py#L365-L408) |
| Release manifest & tag | Annotated git tag `eval-policy-<version>` embedding `PolicyRelease` JSON + manifest object | [`release.py#L292-L350`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/release.py#L292-L350) |
<!-- END GENERATED: runtime:compliance -->

- **Run identity:** Every policy run ID has the form `policy-<version>-<model>-<evaluation>-<inputs_digest>-<commit>[-dirty<tree>]-a<attempt>`. `inputs_digest` is independent of the policy version so patch releases (`base="<released-version>"`) can carry forward unchanged baseline runs. See [Eval policy](../explanations/eval-policy.md).
- **Compliance (`policy verify`):** A run complies only if it launched from a clean checkout, succeeded with its step cache marker, wrote its archive in its own directory, matches the policy's model, evaluation, runtime, and served window, finished every selected trial, and (for full runs) decided every item.
- **Release immutability:** `policy release` pushes the annotated tag `eval-policy-<version>` (embedding the manifest JSON and SHA-256) on a commit in `origin/main` before writing `policy-releases/<version>.json`. Future models evaluated against a released policy must run from that tag.
