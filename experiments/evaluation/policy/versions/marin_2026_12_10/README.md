# Eval policy `marin-2026-12-10`

The December 2026 post-training eval policy ([#12156](https://github.com/marin-community/marin/issues/12156)). It runs
full versions of the 23 benchmark families from [`configs/mini_2026_11_30/`](../../../configs/mini_2026_11_30/README.md)
(17 chat and 6 agentic benchmarks, complete item sets, full trial counts) across Marin's 14 comparison baselines, using
131,072 chat caps, full-context agent protocols, and OpenRouter `deepseek/deepseek-v4.1-flash-1017` as the single judge.

```bash
uv run python -m experiments.evaluation.cli policy show --policy marin-2026-12-10
```

## Server sharing

The launcher runs one agent benchmark at a time per server so another benchmark cannot consume
part of a timed trial’s inference budget. Terminal-Bench has its own server. The other agent
benchmarks reuse a server sequentially, each with its [configured task concurrency](evaluations.yaml).
Up to four chat benchmarks can run together on a separate server.

## Baselines

Each baseline is served at the settings declared in its [model catalog](../../../serve/models/README.md) entry rather
than a policy-wide window cap:

- `marin-snowball-67b-a2b-v0.1`
- `muse-glimmer-30b`
- `nvidia-nemotron-3.5-super-vl-120b-a12b-bf16`
- `qwen3.8-27b`
- `gemma-4-31b-it`
- `granite-4.2-30b`
- `k2-horizon-375b-a23b`
- `command-a-plus-05-2026-bf16`
- `mistral-large-4-1t-a52b`
- `trinity-large-thinking`
- `beam-1.0-501b-a23b-nvfp4`
- `inkling-2-small`
- `glm-5.3-flash`
- `deepseek-v4.1-flash-1017`

## Evaluations

- **Chat (17)**: GPQA Diamond (3 trials), ARC-AGI-2 (2 trials), SimpleQA Verified, FACTS Grounding v2, IMO-AnswerBench
  (4 trials), IMO-ProofBench (4 trials), GenomeQA, PHYSICS-Verified, PDBThink (3 trials), FrontierScience Olympiad,
  FrontierScience Research, IFBench, LiveCodeBench, MRCR, LongBench v2 (`thinking`), MultiChallenge,
  SuperGPQA-2500. Reasoning chat benchmarks without a smaller protocol cap use `max_tokens: 131072` (clamped per item to
  the served context window); GenomeQA uses `max_tokens: 65536` because its protocol requires room for both prompt and
  full output cap. GenomeQA scores are not directly comparable to earlier policies because
  [#13220](https://github.com/marin-community/marin/pull/13220) fixed case-insensitive `ANSWER:` label matching in
  `verifyit`'s MCQ grader (affecting ~10,148 of 14,027 prompts that instruct uppercase `ANSWER:`).
- **Agent (6)**: Terminal-Bench 2.1 (3 trials), DS-1000, OT-TBLite (3 trials), SWE-bench Multilingual
  (`mini-swe-agent-full-context`), SWE-bench Pro HARD, and SWE-bench Science, all with uncapped served context windows
  and 32,768-token per-turn reply caps. SWE-bench Multilingual scores are not directly comparable to earlier Terminus 2
  policies or `mini_2026_11_30` because this policy runs it on `mini-swe-agent` instead of `terminus-2`.
- **Judges**: OpenRouter `deepseek/deepseek-v4.1-flash-1017` (pinned to `deepinfra/fp8`, `reasoning_effort: low`,
  intentionally overriding FrontierScience's default `high` judge effort) across all 8 judged benchmarks (SimpleQA
  Verified, FACTS Grounding v2, IMO-AnswerBench, IMO-ProofBench, PHYSICS-Verified, FrontierScience Olympiad & Research,
  and MultiChallenge), authenticating with `secret:OPENROUTER_API_KEY`.
- **Infra-error cap**: Up to 2% residual `infra_error` attempts per benchmark (for both chat and agent evaluations)
  after all retry passes are admitted with a coverage warning.
