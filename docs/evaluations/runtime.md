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
  sha256: 979b12adfed0f5b74eb978c15c9ce60c5c23960a4d21baddd720567594d5407e
- target: marin.evaluation.task_worker:episode_harnesses
  sha256: 492ab9800c083fc24c6cc6bf418fd4a9dc65595f4b65f3cacf8ef39fa061cbbd
- target: marin.rollouts.evaluation:RETRYABLE_ERRORS
  sha256: a2232a5838adf121879f51f19ab3271bede29f91bf4821d64d21f218ac87c251
- target: marin.rollouts.evaluation:REPEATED_ERROR_ATTEMPTS
  sha256: a282c55f2f34c662015d11149bf1617bfd455551b61bb2554ed38a73ffeb902a
- target: marin.rollouts.evaluation:JUDGE_GRADING_MARGIN
  sha256: 8a29bfa1724d04aa6474b6881b66a60570315db32a2ded291f130ad44ebe4495
- target: marin.rollouts.evaluation:grading_limits
  sha256: 2b912d21e4290752b20dab94ce2860dcf8226641737bf7b418f51c268d69c99a
- target: marin.rollouts.evaluation:run_evaluation
  sha256: 43461215c1561e1f5b38f4caa3eda0880191bf702fca0e37016daf9ecf2acfe5
- target: experiments.evaluation.policy.verify:check_record
  sha256: 3107ac636cf7ff55a3f0ba7d8e95bd43d83dbcfeaa852f0c46a6b16135e29bfd
- target: experiments.evaluation.policy.plan:evaluation_context_window
  sha256: d76f5110fcb4e027cf3b35b7022e4b19b136c6a79a4c70cf2f5ba65a60c7afd7
- target: verifyit.spec:JudgeSpec
  sha256: b9abc71bda0c310d89b116527792161b8038a3d9f283e6ff7e621257ea276f2e
- target: rolloutengine.agents.terminus.agent:TerminusOptions
  sha256: f8a4e67fa2262c6f185e565de04a012bded68250277db3891a978e8b62b37fed
- target: rolloutengine.agents.mini_swe.agent:COMMAND_TIMEOUT
  sha256: 8334e830e938896feb679776d42e61324beeb8a63beaf1a807413e4e2633a3f0
- target: rolloutengine.agents.pi.agent:RELAY_PORT
  sha256: 4c142e0d4d972c6bd238d65349eedb654967f593c06aacdcbabe63c2bb2b8e7b
- target: taskcompendium.evaluation.selection:select_cases
  sha256: 4837b94ff7390f80643072d752081468f2542d9d53c636c1f89ff9f29256f47f
---
# Runtime & Error Semantics

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

This page documents how Marin executes evaluations, classifies termination conditions into scores or retries, allocates judge deadlines, runs agent harnesses, resolves context windows and thinking switches, and checks run compliance. Numeric tables and entrypoint links are generated from code; human-authored explanations are anchored to their implementations via `code_anchors` and verified at policy release time.

## Attempt Termination and Scoring

Every finished evaluation attempt records a structured `Outcome` (`graded`, `submission_failure`, `infra_error`, `invalid_task`, or `unavailable`) alongside either a numeric reward or `None`. Only `graded` and `submission_failure` enter a benchmark's score numerator and denominator (`n_scored`). **No error condition is ever scored as an automatic success**—a trial earns positive credit only when its grader evaluates the model's output or workspace and awards credit.

| Termination condition | Outcome | Reward | Retried? | Why |
| --- | --- | --- | --- | --- |
| Normal completion (model stops or agent submits) | `GRADED` | Grader score (e.g., `0.0`–`1.0`) | No | Normal completed attempt evaluated by the task's verifier or judge. |
| Single-turn reply hit `max_tokens` (`stop_reason="length"`) | `GRADED` | Grader score on truncated reply (`0.0` if `final_only` with unclosed reasoning) | No | Exhausting the reply cap is model behavior, not an infrastructure fault; excessive length stops trigger a compliance warning. |
| Agent hit `total_turn_timeout`, `max_turns`, `max_total_tokens`, or ran out of context | `GRADED` | Grader score on work left in the workspace | No | Stops the agent and preserves completed edits so the verifier scores whatever the agent achieved; excessive `total_turn_timeout` stops trigger a compliance warning. |
| vLLM returned HTTP `400` with the known Pydantic `ValidatorIterator` serialization error during generation, including after a completed agent turn | `INFRA_ERROR` | `None` | Yes, from a fresh attempt | The endpoint failed to serialize the request. The attempt record preserves the provider error body. |
| Provider rejected a *later* agent turn's content (HTTP `400`, `413`, `422` after ≥1 completed turn, excluding the vLLM serialization error above) | `GRADED` | Grader score on completed turns / workspace so far | No | Avoids discarding partial work or retrying an overgrown/invalid conversation. |
| Model killed its own Terminus tmux session (`ModelInitiatedTmuxFailure`) or sent unencodable keystrokes (`MalformedModelResponseError`) | `GRADED` | Grader score on work left in the workspace | No | Model-caused termination; the engine grades whatever state remains rather than retrying. |
| Agent filled task machine disk (`MachineDiskFull`) or broke command capture (`CommandOutputLost`) after startup | `SUBMISSION_FAILURE` | `0.0` | No | The agent corrupted its own sandbox environment; scored as a failed submission. |
| Output file rejected during capture (`DownloadRejected`, e.g., oversized output) | `SUBMISSION_FAILURE` | `0.0` | No | The model produced an invalid or oversized submission artifact. |
| Malformed assistant message or duplicate tool-call ID in transcript | `SUBMISSION_FAILURE` | `0.0` | No | Invalid model output fails submission validation cleanly as a failed attempt. |
| Agent verifier timed out (`GRADER_TIMEOUT` or `VERIFIER_DEADLINE`) | `SUBMISSION_FAILURE` | `0.0` | No | The verifier runs code or services the agent left behind (such as an infinite loop or hung server), so a timeout is attributed to the agent. A grading-*step* timeout (e.g., unpacking the archive) stays `INFRA_ERROR`. |
| Sandbox creation, image setup, or backend failure before harness starts (`RolloutOperation.START`) | `INFRA_ERROR` | `None` | Yes | Infrastructure failed before the model ran; never penalizes the model. |
| Known post-start infra error (`RETRYABLE_ERRORS`: transient `APIError` `408`/`409`/`429`/`5xx`, `ModelResponseError`, `OverlappingModelRequest`, `ConnectionError`, `TimeoutError` incl. `model_turn_timeout`/`tool_turn_timeout`, `MachineTerminated`, `AgentKilledBySignalError`, Tmux protocol/command/session errors, `ModelAuthenticationError`, or transient `MachineOperationFailed`) | `INFRA_ERROR` | `None` | Yes | Serving, transport, sandbox, or host failure outside the model's control. |
| Outer `attempt_timeout` backstop expired | `INFRA_ERROR` | `None` | Yes | Validated to exceed `agent_timeout + verifier_timeout`, so hitting it indicates hung infrastructure rather than normal agent or verifier time. |
| Verifier/grader infrastructure failure (lost verifier machine, `GRADER_EXIT`, missing/empty/unparseable reward file, LLM judge outage/timeout/incomplete or malformed verdict, or `Outcome.UNAVAILABLE` such as no model response) | `INFRA_ERROR` | `None` | Yes | Grading failed rather than the model's answer; kept unscored and eligible for retry. |
| Likelihood scoring transport failure (`APIError`, `LikelihoodTransportError`, `TimeoutError`) | `INFRA_ERROR` | `None` | Yes | Transient serving or transport error during log-likelihood scoring. |
| Unexpected post-start exception (outside `RETRYABLE_ERRORS`) | `INFRA_ERROR` | `None` | Yes (aborts pass if first `8` attempts repeat it; tracks first tries only when non-zero infra tolerance is configured) | Isolated unexpected errors retry without losing the pass, while systemic bugs abort early (`RepeatedAttemptError`). |
| Permanent HTTP 4xx API rejection on a single-turn, likelihood, or agent *first* request (excludes `408`, `409`, `429`, and the vLLM generation error above) | `INFRA_ERROR` (pass aborted immediately) | `None` | No (fails fast) | Signals misconfigured serving, credentials, or request schema that every attempt would repeat. |
| Task unsupported by harness (`UnsupportedTask`) or invalid likelihood request (`InvalidLikelihoodRequest`) | `INVALID_TASK` | `None` | No | Task cannot execute under this harness or scorer; recorded once as unscored so retries do not loop. |

## Retry Budgets, Backoff, and Saved-Response Reuse

<!-- BEGIN GENERATED: runtime:retries-and-errors -->
| Setting | Value | Source |
| --- | --- | --- |
| Model request transport retries | `8` | [`task_worker.py#L56`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L56) |
| Worker resume attempts (default) | `5` | [`task_worker.py#L43`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L43) |
| Wait between retry passes (normal / outage) | 60 s (1 min) / 900 s (15 min) | [`task_worker.py#L45`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L45), [`task_worker.py#L48`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L48) |
| Iris worker lifetime | 129,600 s (36 h) | [`task_worker.py#L51`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L51) |
| Known retryable infrastructure errors | `APIError`, `ModelResponseError`, `OverlappingModelRequest`, `ConnectionError`, `TimeoutError`, `MachineTerminated`, `AgentKilledBySignalError`, `TmuxBatchProtocolError`, `TmuxCommandError`, `TmuxSessionEndedError`, `ModelAuthenticationError` | [`evaluation.py#L177-L189`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L177-L189) |
| Repeated unexpected-error stop threshold | `8` | [`evaluation.py#L194`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L194) |
| Judge grading timeout margin | 30 s | [`evaluation.py#L140`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L140) |
| Agent episode default model-turn timeout | 600 s (10 min) | [`harbor.py#L78`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L78) |
| Agent episode default attempt backstop | 14,400 s (4 h) | [`harbor.py#L79`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L79) |
| Agent episode default reply cap (non-Pi / Pi) | 8,192 / 16,384 tokens | [`harbor.py#L81`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L81), [`harbor.py#L83`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L83) |
<!-- END GENERATED: runtime:retries-and-errors -->

- **Two-layer retries:** Individual model requests retry transient HTTP `429`, `5xx`, and connection errors inside the OpenAI client up to `MODEL_REQUEST_RETRIES` (`8`) times (bounded by `model_turn_timeout`). For agent episodes, the 600 s protocol default acts as a floor (`max(600 s, request_timeout)`), so baseline models configured with `request_timeout: 7,200 s` run with a 2-hour per-turn cap. Any trial that still ends in `INFRA_ERROR` is resumed on a later worker pass against the same FineStore archive, up to `DEFAULT_MAX_ATTEMPTS` (`5`) passes. Between passes, the worker waits `RETRY_WAIT` (`60 s`) normally, or `OUTAGE_WAIT` (`15 min`) when more than half of the pass's attempts failed transiently (provider outage).
- **Saved-response reuse across grading retries:** On single-turn generation benchmarks, if the model produced a complete reply and only grading or LLM judging failed with `INFRA_ERROR`, the next retry pass reuses the saved model response instead of re-querying the model.
- **Cross-run regrading (`reuse_from`):** When regrading an existing archive with identical model identity, execution revision, and request payload, `run_evaluation` can reuse saved single-turn model responses and record their provenance in `response_sources`.

## Judge Deadlines

An LLM-judged evaluation runs under three nested timeouts: each individual call to the judge API, the judge's retry loop across transient network or rate-limit errors, and the evaluation runner's outer grading and attempt deadlines. If the outer grading deadline were shorter than the judge's retry loop, the runner would kill the grader mid-retry and drop the verdict.

| Clock | Default | What it covers |
| --- | --- | --- |
| **Single judge request** | `120 s` | One HTTP call to the external judge endpoint. |
| **Judge retry budget** | `180 s` (up to 3 attempts) | All retries for transient provider errors (HTTP `408`, `429`, `5xx`, or dropped connections), including backoff and `Retry-After` waits. |
| **Grading buffer** | `+30 s` | Overhead for local setup and parsing the judge's verdict. |

Before running any judged task, Marin checks that its grading timeout is at least the judge's full retry budget plus the 30-second buffer—**210 seconds** under defaults (`max(180 s, 120 s) + 30 s`). If the task's configured grading timeout is shorter, Marin raises it to that minimum and adds the exact same extra time to the overall attempt timeout. That way, judge retries get their full window without cutting into the model's generation time or triggering a spurious attempt timeout.

## Agent Harnesses

<!-- BEGIN GENERATED: runtime:harnesses -->
| Harness | Marin harness revision | Implementation |
| --- | --- | --- |
| `shell` | `2026.12.04.4` | [`shell.py#L187-L264`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/harness/shell.py#L187-L264) |
| `terminus-2` | `2026.12.17.1` | [`agent.py#L126-L135`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/terminus/agent.py#L126-L135) |
| `pi` | `2026.12.10.1` | [`agent.py#L472-L482`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/pi/agent.py#L472-L482) |
| `mini-swe-agent` | `2026.12.04.2` | [`agent.py#L121-L131`](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/mini_swe/agent.py#L121-L131) |

These are Marin's internal harness revision pins (declared in [`task_worker.py#L68-L70`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L68-L70), bumped when Marin's harness prompts, parsing, or options change to isolate run identities)—not upstream agent package versions. Pi episodes install `@earendil-works/pi-coding-agent` ([`harbor.py#L91`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L91)) on Node.js `22.23.5` ([`harbor.py#L92`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L92)), with the package version pinned per benchmark protocol.
<!-- END GENERATED: runtime:harnesses -->

| Methodological decision | `shell` | `terminus-2` | `pi` | `mini-swe-agent` |
| --- | --- | --- | --- | --- |
| **Execution interface** | Native function-calling shell tool on task machine plus registered host tools | Persistent tmux terminal; model emits JSON/XML keystroke batches | Installed `@earendil-works/pi-coding-agent` inside container via loopback model relay (`:8788`) + MCP extension | Single `bash` function tool; each command runs in a fresh `/bin/sh` subshell (30 s command timeout) |
| **Sampling & extra request body** | Applies protocol sampling merged with model `agent_extra_body` (`episode_turn`) | Applies protocol sampling merged with model `agent_extra_body` (`episode_turn`) | Sends its own model requests and sampling parameters | Sends its own model requests and sampling parameters |
| **Per-reply token cap (`max_tokens`)** | Clamped to `min(harness_request, run_cap)` in `episode_turn` | Clamped to `min(harness_request, run_cap)` in `episode_turn` | Receives effective cap as `max_output_tokens`; context-budget extension shrinks it per turn to fit remaining context | Receives effective cap as `max_output_tokens`; shrinks per turn to `min(max_output_tokens, remaining_context)` |
| **Prompt token counting** | None (relies on served model window) | Tracks server-reported token usage against `min(max_input_tokens, served_max_model_len - 8)` | Counts every prompt before sending via `/tokenize` through the model relay | Counts every prompt before sending via the served model's `/tokenize` endpoint |
| **Context overflow & compaction** | No compaction (`ContextRecovery.NEVER`) | Proactively summarizes history via subagents when `< 8,000` tokens remain and reactively on overflow; grades work if recovery fails | Context-budget extension truncates largest tool outputs to fit; Pi auto-compacts when free room drops below `compaction_reserve_tokens` | Ends episode cleanly when `< 1` output token fits or server returns `ContextWindowExceeded`, then grades workspace |
| **Reasoning / thinking controls** | Controlled by protocol + model `agent_extra_body` | Controlled by protocol + `agent_extra_body`; resends prior reasoning across turns only when `interleaved_thinking=true` | Uses model's `thinking_format` (`chat-template` or `qwen-chat-template`) and protocol's Pi `--thinking` level | Uses model's `model_format` (`openai` default, or `k2_horizon` which adds a `reasoning` field to assistant turns) |
| **Truncated reply (`stop_reason="length"`)** | Ends the rollout | Starts a new conversation (`LengthStopPolicy.NEW_CONVERSATION`) and salvages or asks the model to retry | Starts a new conversation (`LengthStopPolicy.NEW_CONVERSATION`); Pi decides next step | Starts a new conversation (`LengthStopPolicy.NEW_CONVERSATION`); parses reply normally |

## Context Windows and Thinking Resolution

### Effective Context Window

Each model catalog entry owns its serving window (`serve.max_model_len`, or the checkpoint's native context length if unset). Before launching an evaluation, `evaluation_context_window` resolves the window in this priority order:

| Priority | Condition | Effective context window | If model is served smaller |
| --- | --- | --- | --- |
| 1 | Benchmark protocol declares an explicit `context_window` (e.g., `mrcr-32k`) | Exact `protocol.context_window` | Baseline fails compatibility unless listed in `Policy.exclusions` (supplied models auto-exclude) |
| 2 | Agent protocol declares `max_input_tokens` | `min(max_input_tokens, model_served_window)` | Clamped down to the model's served window |
| 3 | Neither is declared | Model's served window (`serve.max_model_len`, else native) | Runs at the model's served window |

### Single-Turn Prompt Fitting

Chat protocols never silently truncate prompts at runtime. Instead, each benchmark's `ContextPolicy` selects how prompts and output budgets fit the context window:

| Fitting policy | Behavior | Examples |
| --- | --- | --- |
| **Default (`OutputFit.SHRINK`)** | Shrinks per-item `max_tokens` to `min(reply_cap, context_window - prompt_tokens - context_reserve)`; excludes (or errors when `overflow="error"`) only if fewer than 1 output token remains. | Standard chat benchmarks |
| **Full-budget fit (`OutputFit.REQUIRE`)** | Requires the full `reply_cap` (or dynamic `output_budget`) to fit alongside the prompt (`prompt_tokens <= context_window - required_output - context_reserve`), excluding items that leave less room. | GenomeQA, GraphWalks |
| **Pre-truncated variants (`prompt_selection="fit_context"`)** | Corpus ships ranked pre-truncated prompt variants and selects the longest variant that fits the run's window. | LongBench v2 |
| **Dynamic output budget (`ContextPolicy.output_budget`)** | Reserves `multiplier * max(minimum, reference_tokens + reserve)` output tokens per item before checking prompt fit. | GraphWalks |

### Thinking-Off Translation

When a benchmark protocol sets `enable_thinking=false` in `chat_template_kwargs`, Marin resolves the actual request sent to vLLM as follows:

| Model capability | Request sent to vLLM | How results are reported |
| --- | --- | --- |
| Model honors `enable_thinking=false` | `chat_template_kwargs={"enable_thinking": false}` | Reported as thinking-off |
| Model defines `generation.thinking_off_template_kwargs` (e.g., `reasoning_effort=minimal`/`low`/`none` or `reasoning_strength=low`) | Replaces `enable_thinking=false` with the model's override kwargs | Labeled with the exact setting actually run (never as non-thinking unless reasoning is truly disabled) |
| Model has no thinking toggle or ignores `/nothink` | Sends `enable_thinking=false` (or template default) | Labeled with actual behavior alongside mean output tokens ([Policy Governance](governance.md)) |

## Compliance, Run Identity, and Code Entrypoints

### Warning and Compliance Thresholds

<!-- BEGIN GENERATED: runtime:thresholds -->
| Threshold | Default | When it fires | Source |
| --- | --- | --- | --- |
| Reply-cap hit rate | `> 10%` | Flags compliant runs where more than 10% of scored attempts ended at `stop_reason="length"`. | [`schema.py#L24-L50`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L50) |
| Turn-timeout hit rate | `> 10%` | Flags compliant runs where more than 10% of scored attempts ended at `stop_reason="total_turn_timeout"`. | [`schema.py#L24-L50`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L50) |
| Scored-attempt coverage | `< 95%` | Flags compliant runs where fewer than 95% of selected attempts finished with a scored outcome. | [`schema.py#L24-L50`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L50) |
| Chat infra-error limit | `> 0%` | Fails non-agent compliance (and prevents partial sealing) when more than 0% of attempted trials remain in `infra_error` after final retries; any accepted partial run carries a coverage warning. | [`schema.py#L24-L50`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L50) |
| Agent infra-error limit | `> 0%` | Fails agent compliance (and prevents partial sealing) when more than 0% of attempted trials remain in `infra_error` after final retries; any accepted partial run carries a coverage warning. | [`schema.py#L24-L50`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/schema.py#L24-L50) |
| Repeated unexpected errors | `8` attempts | Stops a worker pass early when its first 8 attempts (or all attempts of a smaller pass of at least 2) repeat the same unexpected exception in the same operation. | [`evaluation.py#L194`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L194) |
<!-- END GENERATED: runtime:thresholds -->

The table above reports schema defaults; individual policies may declare stricter or looser overrides (for example, [`marin-2026-12-10`](policies/marin-2026-12-10.md) sets chat and agent infra-error limits to `<= 2%`).

- **Run identity:** Every policy run ID has the form `policy-<version>-<model>-<evaluation>-<inputs_digest>-<commit>[-dirty<tree>]-a<attempt>`. `inputs_digest` is independent of the policy version so patch releases (`base="<released-version>"`) can carry forward unchanged baseline runs. See [Eval policy](../explanations/eval-policy.md).
- **Compliance (`policy verify`):** A run complies only if it launched from a clean checkout, succeeded with its step cache marker, wrote its archive in its own directory, matches the policy's model, evaluation, runtime, and served window, finished every selected trial within the policy's chat/agent `infra_error` limits, and (for full runs) decided every item.
- **Release immutability:** `policy release` pushes the annotated tag `eval-policy-<version>` (embedding the manifest JSON and SHA-256) on a commit in `origin/main` before writing `policy-releases/<version>.json`. Future models evaluated against a released policy must run from that tag.

### Code Entrypoints

<!-- BEGIN GENERATED: runtime:entrypoints -->
| Component | Role | Code |
| --- | --- | --- |
| Evaluation runner | Streams corpora through `RolloutEngine`, enforces outcome/retry semantics, and persists FineStore attempts (execution revision `2026.12.14`). | [`evaluation.py#L1198-L1485`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L1198-L1485), [`evaluation.py#L136`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L136) |
| Worker retry loop | Runs resume passes over infrastructure failures with normal/outage backoff and builds agent harnesses. | [`task_worker.py#L235-L271`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/evaluation/task_worker.py#L235-L271) |
| Judge deadline allocation | Extends `verifier_timeout` and `attempt_timeout` to cover each judged task's transport budget plus margin. | [`evaluation.py#L143-L157`](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/rollouts/evaluation.py#L143-L157) |
| Context window resolution | Resolves the effective context window across model, benchmark protocol, and agent input limits. | [`plan.py#L147-L154`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/plan.py#L147-L154) |
| Compliance verifier | Scores a run archive and checks clean checkout, identity, served window, coverage, and warning thresholds. | [`verify.py#L46-L61`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/verify.py#L46-L61) |
| Score aggregation | Reduces declared metrics over the latest finished attempt per logical trial. | [`rollout_results.py#L468-L511`](https://github.com/marin-community/marin/blob/main/lib/evalrecords/src/evalrecords/rollout_results.py#L468-L511) |
| Release publisher | Pushes the annotated `eval-policy-<version>` git tag with embedded manifest SHA-256 and writes the immutable release manifest. | [`release.py#L318-L376`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/release.py#L318-L376) |
<!-- END GENERATED: runtime:entrypoints -->
