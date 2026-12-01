# Eval policy `marin-2026-11-30-mini`

A directional subset of [`marin-2026-11-30`](../marin_2026_11_30/README.md) for checking a new checkpoint, meant to
finish in under three hours. It runs 23 of the full policy's evaluations with the same baselines, serving window, protocols, judges
and harnesses, each on a fixed set of items listed in [`items.yaml`](items.yaml). ARC-AGI-2 and the IMO and FrontierScience
evaluations, whose replies run to the window in the full policy, get a 65,536-token reply cap, so the mini does not show
gains from reasoning past it, and GPQA Diamond, PDBThink and both IMO evaluations run one trial per item. Its scores rank models
as the full policy does on most evaluations but are not on the full policy's scale: items that every model or no
model solved are left out. Report mini scores as mini scores, never beside full-policy scores as if comparable.
[`policy.py`](policy.py) builds it from the full policy; print it with

```bash
uv run python -m experiments.evaluation.policy.cli show --policy marin-2026-11-30-mini
```

## Running a checkpoint

One command serves a checkpoint with a catalog model's serving settings under its own name, and launches every
mini evaluation on it:

```bash
uv run python -m experiments.evaluation.policy.cli launch --policy marin-2026-11-30-mini \
  --checkpoint s3://marin-us-east-08a/marin/models/mochi-sft/<run>/step-<N>/<export> \
  --serve-like mochi-sft-step400407 --name mochi-sft-step<N> --priority batch
```

`--checkpoint` is the object-store path of a Hugging Face-format export, such as the ones `mochi_assets.py` names.
`--serve-like mochi-sft-step400407` copies that catalog entry's settings: one vLLM server across four 4x GB200
tasks (TP1, DP16, EP16) on `cw-us-east-08a`, full decode CUDA graphs, the `grug_multi_think` reasoning parser,
stop tokens 128001 and 128009, thinking on by default, the Marin tokenizer at a pinned revision, a 7,200-second
request deadline, and interleaved thinking for Terminus. A checkpoint with a different architecture, tokenizer or
layout needs its own catalog entry or a `--model-config` YAML instead. `--name` must not be a catalog key; it names
the model in run records, so give each checkpoint its own.

Add `--dry-run` to print each server's launch without submitting, and `--limit 20` for a smoke run first. A full
launch must run from a clean checkout. The judges (Together `openai/gpt-oss-120b` and `zai-org/GLM-5.3-Flash`)
read `TOGETHER_API_KEY` from GCP Secret Manager, and agent task machines run on Daytona with the evaluation
organisation's key. Like every CoreWeave launch, the command needs CoreWeave storage credentials (`CW_KEY_ID`,
`CW_KEY_SECRET`) in its environment to read the checkpoint and write records. Use `--priority batch` for routine
checks and `interactive` when someone is waiting.

One launch starts one server per model and runs all 23 evaluations on it at once, the six agent evaluations
(Terminal-Bench 2.1, OT-TBLite, DS-1000 and the three SWE-bench sets) included: the launcher splits a model's
evaluations across servers only where their judges need different keys, and every judge here uses the same one.
The full policy's runs instead gave each time-limited agent evaluation its own server, by launching it separately
with `--evaluations`, so that its episodes' time limits did not run against a server busy with chat evaluations.
The mini does not, to keep one server per model. Running 23 evaluations at once on one server is untested: the
first timing run measures whether agent episodes still finish within their package limits and whether the
evaluation worker's memory holds. To separate the agent evaluations, launch them with
`--evaluations tb2,ot-tblite,ds-1000,swebench-multilingual,swebench-pro-hard,swebench-science` and the rest in a
second launch.

Read results with

```bash
uv run python -m experiments.evaluation.policy.cli status --policy marin-2026-11-30-mini \
  --checkpoint <same path> --serve-like mochi-sft-step400407 --name mochi-sft-step<N>
```

which lists each evaluation's run and score, or in EvalDash under version `marin-2026-11-30-mini`. Mini runs carry
their item count as an item cap, so EvalDash flags them as capped.

## Expected wall-clock

The policy runs all 23 evaluations on a model's server at once (`evaluations_per_server` is 23), because a small
evaluation's length is set by its slowest reply or agent episode, not by its item count; four at a time, as the
full policy runs, would take 3–10 hours. Estimated from the full
policy's run times and reply lengths, with server start and corpus fetch (about 25 minutes) included:

| Model class | Estimate |
| --- | --- |
| Mochi SFT on 16 GB200 | about 3 h |
| GB200 baselines (Beam, GLM, Mistral, K2, Command A+, Trinity, Inkling) | 2.0–2.9 h |
| H100 baselines (DeepSeek, Nemotron, Qwen, Granite, Gemma, Glimmer, Snowball) | 1.6–3.3 h |

The estimate takes each agent evaluation's slowest episode as twice its mean episode in the full run and each chat
evaluation's longest reply at the full run's per-request decode speed, so it errs long.

## Evaluations and items

| Evaluation | Items (of full) | Trials | Models the choice saw |
| --- | --- | --- | --- |
| GPQA Diamond | 30 of 198 | 3 | 12 |
| ARC-AGI-2 (test inputs) | 30 of 167 | 2 | 15 |
| SimpleQA Verified | 30 of 1,000 | 1 | 15 |
| FACTS Grounding v2 | 30 of 856 | 1 | 15 |
| IMO-AnswerBench | 30 of 399 | 4 | 12 |
| IMO-ProofBench | 30 of 60 | 4 | 14 |
| GenomeQA | 30 of 5,200 | 1 | 7 |
| PHYSICS-Verified | 30 of 602 | 1 | 9 |
| PDBThink | 30 of 88 | 3 | 6 |
| FrontierScience Olympiad | 30 of 100 | 1 | 11 |
| FrontierScience Research | 20 of 60 | 1 | 12 |
| IFBench | 30 of 300 | 1 | 9 |
| LiveCodeBench hero-clean | 30 of 379 | 1 | 7 |
| MRCR | 30 of 1,196 | 1 | 9 |
| LongBench v2 (thinking) | 30 of 503 | 1 | 7 |
| Terminal-Bench 2.1 (Terminus 2) | 6 of 89 | 3 | 10 |
| DS-1000 (Terminus 2) | 40 of 200 | 1 | 15 |
| OT-TBLite (Terminus 2) | 6 of 99 | 3 | 13 |
| SWE-bench Multilingual (Terminus 2) | 8 of 100 | 1 | 15 |
| SWE-bench Pro HARD (mini-swe-agent) | 6 of 51 | 1 | 13 |
| SWE-bench Science (Pi) | 8 of 118 | 1 | 14 |
| MultiChallenge | 30 of 266 | 1 | 12 |
| SuperGPQA-2500 | 30 of 2,500 | 1 | 12 |

"Models the choice saw" counts the models with a full run of the evaluation, whose per-item results chose the
items. MRCR's full count is its items that fit the 131,072-token window.

## How items were chosen

Items come from the full policy's completed per-item results on its 14 baselines and Mochi SFT step 400407
(OT-TBLite from runs that finished every attempt but failed as a step over its ungradable `sympy-bug-fix` task). For
each evaluation, a seeded procedure (seed 20261130):

1. drops items every model scored alike, solved by none or by all, which cannot separate models;
2. for chat evaluations, drops the fifth of items with the longest replies (longest over models), because a small
   run's wall-clock is set by its longest reply;
3. splits the rest into four strata by difficulty (mean score over models) and draws from each in proportion to its
   size;
4. within a stratum, draws at random from the 60% of items whose per-model scores rank-correlate best with the
   models' full scores.

Step 4 favours items that agree with the full ranking, which risks fitting the 15 models it saw. Leave-one-model-out
reselection measures that: each model's score is checked on a subset chosen without it.

Each item keeps the full policy's trials (three for GPQA, PDBThink and the Terminal-Bench sets, two for ARC-AGI-2,
four for the IMO sets, one elsewhere). An item is a corpus source row; ARC-AGI-2's are test inputs, so a task with
several test inputs may be partly included.
