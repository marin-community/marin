# The `marin-2026-11-30` mini

A directional subset of Marin's evaluation suite for checking a checkpoint in under three hours. It runs 23 evaluations
on fixed item subsets with 65,536-token chat caps, `full-context` agent protocols, and OpenRouter `meta/muse-spark-open`
/ `z-ai/glm-5.3-flash` judges: [`chat.yaml`](chat.yaml) holds the 17 chat evaluations and [`agent.yaml`](agent.yaml) the
six agent evaluations.

Mini scores are not on the full policy's scale: items that every model or no model solved are left out. Compare a
checkpoint with a mini run of its base checkpoint, never with the full policy's scores on the same items, which the
item choice biases.

## Running a model

```bash
experiments/evaluation/configs/mini_2026_11_30/launch.sh batch --model mochi-sft-step400407
```

runs a [catalog model](../../serve/models/README.md). To run a checkpoint that is not in the catalog, copy a catalog
entry with the same architecture, such as
[`Mochi-SFT-step400407.yaml`](../../serve/models/open-athena/Mochi-SFT-step400407.yaml), change its `name` and
`location`, and pass the copy with `--model-config`:

```yaml
name: mochi-sft-step<N>
location: s3://marin-us-east-08a/marin/models/mochi-sft/<run>/step-<N>/<export>
# The rest as in Mochi-SFT-step400407.yaml: tokenizer, apply_chat_template, resource_hint, generation, serve, agent.
```

```bash
experiments/evaluation/configs/mini_2026_11_30/launch.sh batch --model-config mochi-sft-step<N>.yaml
```

The first argument is the Iris priority: `batch` for routine checks, `interactive` when someone is waiting. The rest
go to both launches, so `--dry-run` or `--limit 2` works too. `--evals` is refused, since each evaluation is in only
one document; to run a subset, launch `chat.yaml` or `agent.yaml` directly. The script checks both launches, then
submits two servers without waiting: one runs the chat evaluations and the other the agent evaluations, whose
episodes have time limits that chat load would eat into. The agent server runs all six evaluations at once, and the
chat server four at a time: each chat evaluation keeps up to 64 requests in flight, and a server on one machine queues
256, rejecting the rest. A server spanning several machines, such as Mochi's on GB200s, has no such queue; raise
`--chat-lanes` (up to 17) for it. On Mochi SFT step 400407, with every chat evaluation at once, the run took about
2 h 10 min from submission, with each server on 16 GB200s. A model is served at its
catalog window; the mini's reference runs served every model at 131,072 tokens.

The judges (`meta/muse-spark-open` pinned to Fireworks at `reasoning_effort: low`, intentionally overriding
FrontierScience's default `high` effort, and `z-ai/glm-5.3-flash` pinned to Together for IMO-ProofBench and
PHYSICS-Verified, both through OpenRouter) read `OPENROUTER_API_KEY` from the submitter's job secrets directory. Agent
task machines run on Daytona, and a CoreWeave checkpoint needs CoreWeave storage credentials. `--version
marin-2026-11-30-mini` groups the runs in EvalDash; they carry their item count as an item cap, so EvalDash marks them
as capped.

## Evaluations and items

| Evaluation | Items (of full) | Trials | Reply cap |
| --- | --- | --- | --- |
| GPQA Diamond | 30 of 198 | 1 | 65,536 |
| ARC-AGI-2 (test inputs) | 30 of 167 | 2 | 65,536 |
| SimpleQA Verified | 30 of 1,000 | 1 | protocol's |
| FACTS Grounding v2 | 30 of 856 | 1 | protocol's |
| IMO-AnswerBench | 30 of 399 | 1 | 65,536 |
| IMO-ProofBench | 30 of 60 | 1 | 65,536 |
| GenomeQA | 100 of 5,200 | 1 | 65,536 |
| PHYSICS-Verified | 30 of 602 | 1 | 65,536 |
| PDBThink | 30 of 88 | 1 | 65,536 |
| FrontierScience Olympiad | 30 of 100 | 1 | 65,536 |
| FrontierScience Research | 20 of 60 | 1 | 65,536 |
| IFBench | 100 of 300 | 1 | 65,536 |
| LiveCodeBench sample | 30 of 379 | 1 | 65,536 |
| MRCR | 30 of 1,196 | 1 | protocol's |
| LongBench v2 (thinking) | 100 of 503 | 1 | protocol's |
| MultiChallenge | 30 of 266 | 1 | 65,536 |
| SuperGPQA-2500 | 30 of 2,500 | 1 | 65,536 |
| Terminal-Bench 2.1 (Terminus 2, `full-context`) | 6 of 89 | 3 | 32,768 / turn |
| DS-1000 (Terminus 2, `full-context`) | 40 of 200 | 1 | 32,768 / turn |
| OT-TBLite (Terminus 2, `full-context`) | 6 of 99 | 3 | 32,768 / turn |
| SWE-bench Multilingual (Terminus 2, `full-context`) | 8 of 100 | 1 | 32,768 / turn |
| SWE-bench Pro HARD (mini-swe-agent, `full-context`) | 6 of 51 | 1 | 32,768 / turn |
| SWE-bench Science (Pi, `full-context`) | 8 of 118 | 1 | 32,768 / turn |

ARC-AGI-2, the IMO sets and FrontierScience let replies run to the window in the full policy, which takes hours; the
mini caps them at 65,536 tokens, so it does not show gains from reasoning past that. GPQA Diamond, PDBThink and the IMO
sets select `trials: 1`, one trial instead of the policy's three or four, from variants their benchmarks declare;
ARC-AGI-2 keeps two for pass@2. An item is a corpus source
row; ARC-AGI-2's are test inputs, so a task with several test inputs may be partly included. LiveCodeBench sample is
not decontaminated.

## How items were chosen

Items come from the full policy's per-item results on its 14 baselines and Mochi SFT step 400407. For each evaluation,
a seeded procedure (seed 20261130) drops items that every model scored alike, drops the fifth of chat items with the
longest replies, splits the rest into four difficulty strata, and draws from each in proportion to its size, for most evaluations preferring
items whose per-model scores rank models as their full scores do. Because the choice used each model's failures, a
model's full-policy score on these items is biased low. Mochi SFT step 400407's mini scores tracked its full-policy
scores (IFBench 0.42 against 0.45) rather than its full-policy scores on the same items (0.26).
