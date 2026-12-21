# Eval policy `marin-2026-12-10-together`

Identical to [`marin-2026-12-10`](../marin_2026_12_10/README.md) across all 23 benchmark families (17 chat, 6 agent),
baselines, item sets, trial counts, chat caps, agent protocols, and compliance thresholds, except that the 8 LLM-judged
benchmarks route to Together instead of OpenRouter.

```bash
uv run python -m experiments.evaluation.cli policy show --policy marin-2026-12-10-together
```

## Protocol difference from `marin-2026-12-10`

- **Reason**: OpenRouter hit its $500/month org member guardrail and key limit on 2026-12-21 (resets 2027-01-01).
- **Judge change**: Same judge model (`DeepSeek-V4.1-Flash-1017`) and same reasoning effort (`reasoning_effort: low`),
  moved from OpenRouter `deepseek/deepseek-v4.1-flash-1017` (pinned to `deepinfra/fp8`, `secret:OPENROUTER_API_KEY`) to
  Together `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`https://api.together.xyz/v1`, `deployment: together`,
  `secret:TOGETHER_API_KEY`).
- **Affected benchmarks (8)**: SimpleQA Verified, FACTS Grounding v2, IMO-AnswerBench, IMO-ProofBench,
  PHYSICS-Verified, FrontierScience Olympiad, FrontierScience Research, and MultiChallenge.
- **Identity**: Changing the judge provider/deployment produces a new `JudgeConfig` and `inputs_digest` hash under
  `marin-2026-12-10-together` so results remain cleanly distinguishable from OpenRouter-judged `marin-2026-12-10` runs.
