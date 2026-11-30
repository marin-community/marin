# taskforge

`taskforge` builds verified tasks from proposals through a single-arm pipeline:

1. **Author** writes `TaskSpec` and control candidates in a sandboxed session (`harness/role.py`).
2. **Validate** runs controls, a concurrent solver wave (`GenerateRollout` + `GradeRollout`), dual-brief adversaries (`false_accept`, `false_reject`), and a machine-less read-only **solve-review** over the recorded solver transcripts and task resources.
3. **Review** applies pure single-owner band, budget, and fallback rules (`stages/rules.py`).
4. **Confirm** runs additional confirmation solver trials (`solver.confirmation_k`, default 5 on top of `solver.k=3`) reusing cached base generations, followed by a final read-only review (`solve_review.final`) and optional final revision (`budget.final_revisions`).

Every paid effect (model call, solver generation, grade, judge call, decision-model read, stage visit) writes through to content-addressed `EffectCache` blobs (`<root>/cache/<kind>/<sha256>.json`), while write-only `TraceSink` chunks (`<root>/trace/<sha256>.jsonl`) record telemetry for `report`. Published progress lives in one CAS-fenced `state.json` (`format = 2`).

## Layout

| path | what |
|---|---|
| `src/taskforge/models.py` | frozen domain types: stages, LLM messages, controls, validation/review evidence, workpieces |
| `src/taskforge/policy/` | typed Pydantic `PolicySettings`, `defaults/policy.json`, and `defaults/prompts/<role>/*.md` |
| `src/taskforge/effects/` | `Context`, `EffectCache` + `TraceSink`, events, billing scopes, `Hold`/`Restart`/`Transient` |
| `src/taskforge/llm/` | direct `httpx` SSE `ModelClient`, `GlmProvider`, shared `EndpointResolver` & `AvailabilityRetrier` |
| `src/taskforge/resources/` | executors: environments (`ShellboxEnv`), inference, `JudgeEngine`, split rollouts, Clef `DecisionModel`, verifier, web |
| `src/taskforge/harness/` | unified `Role`/`sitting()`, agentic loop, and tools (`standard`, `grade`, `submit`/`RevisedSubmitTool`, `adversary`, `evidence`) |
| `src/taskforge/stages/` | `author`, `validate` + `confirm`, `adversary`, `solve_review`, `classify` (`CAUSE_META`), `rules` |
| `src/taskforge/lowering.py` | single-pass `TaskSpec` -> `TaskRolloutSpec` lowering & `authored_task_schema()` |
| `src/taskforge/coordinator.py` | single-arm transitions and fingerprinted `RunStage` loop |
| `src/taskforge/state.py` | CAS-fenced `state.json` (`format = 2`) writer/reader |
| `src/taskforge/driver.py` | CLI (`run`, `one`, `report`), SIGTERM/lifeline crash exits, Clef `OutagePark` |
| `src/taskforge/report.py` | format-2 + legacy journal summary report (`legacy_report.py`) |
| `src/taskforge/wiring.py` | live host composition (`build_config`, `build_resources`, `install`, `runtime`) |
| `src/taskforge/test_support.py` | unified fakes (`FakeEngine`, `FakeEnv`, `FakeInference`, `VirtualClock`, `DriverHarness`, Iris fakes) |

## Running locally

```bash
uv run --frozen --package marin-taskforge --group test pytest -c lib/taskforge/pyproject.toml lib/taskforge/tests -q -p no:cacheprovider
uv run --frozen --package marin-taskforge --group test pyrefly check --config lib/taskforge/pyproject.toml
```

## Cluster launch & reporting

Launch shards via `experiments/post_training/capability_driven_envs/launch.py` using explicit `--glm-relay-job` or `--glm-base-url` (plus `CW_KEY_ID`, `CW_KEY_SECRET`, `GLM_API_KEY`, and optional `PARALLEL_API_KEY` secrets).

Inspect a root with:

```bash
uv run --frozen python -m taskforge.driver report <output-root> [--since-hours N]
```

## Key policy sections (`defaults/policy.json`)

- **`band.*`**: `low` (0.25), `high` (0.75), `accept_too_easy` (true).
- **`budget.*`**: `max_modify_rounds` (2), `max_validation_retries` (2), `max_missing_trials` (0), `final_revisions` (1).
- **`solver.*`**: `k` (3), `confirmation_k` (5), `concurrency` (8), `time_limit`, `attempt_timeout`, `heartbeat_interval`.
- **`adversary.*`**: `roster` (`["false_accept", "false_reject"]`), `max_revisions` (1), `model`, `image`.
- **`solve_review.*`**: `model`, `context_tokens` (machine-less read-only reviewer over `Evidence` index).
- **`judge.*` & `decision_model.*`**: optional host `VerifyitGrader(mode="judge")` callback and Clef decision-model grading with `OutagePark`.
