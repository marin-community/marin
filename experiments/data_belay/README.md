# Data Belay

The Data Belay tests whether a Hugging Face dataset improves Marin's held-out evals. It gives the dataset a share
`p` of the training tokens of the fast-track dense model (`experiments/grug/fast_track/launch.py --dense`, at its
baseline budget of 20 tokens per parameter) and compares the result with a control that trains on the same number of
tokens, all from the base cache.

| Arm | Training tokens at rung budget `B` |
|---|---|
| control | `B` tokens of the base cache `hero_tok/v16384_shuf/train` |
| treatment | `(1 - p)·B` base tokens and `p·B` tokens of the candidate |

The control depends only on the rung and the seed, so every candidate reuses the same control runs.

## Commands

Candidate caches live under the `MARIN_PREFIX` that the training cluster (`cw-us-east-02a`) sets in its Iris config,
so they sit beside the base cache. Commands that load the tokenizer on your machine (`check`, and `prepare`
without `--submit`) also need `MARIN_PREFIX` set to that prefix.

```bash
# 1. Intake: pin the head commit, check the license, estimate the size and epochs at each rung.
uv run data-belay check --dataset HuggingFaceTB/finemath --config finemath-4plus --share 0.2

# 2. Tokenize a seeded sample of the dataset's files into a cache (an Iris CPU job). The job prints the cache path
#    and the candidate's label, for example finemath-4plus-p20-<hash>.
uv run data-belay prepare --dataset HuggingFaceTB/finemath --config finemath-4plus --share 0.2 --submit
#    Or one candidate from the normalized output of one or more Datakit registry sources:
uv run data-belay prepare-datakit --label dk-<name> --source <registry source> --share 0.2 --submit

# 3. Train each seed of the treatment. --mix-cache is the cache path that prepare printed, not the Hugging Face
#    dataset. The run id is dbelay-main-<rung>-<label>-s<seed>, and the share is the one the cache was prepared for.
#    The control (no --mix-cache) runs once per rung and seed, for the seeds in results.CONTROL_SEEDS.
uv run data-belay train --rung d512 --seed 0 \
    --mix-cache s3://marin-us-east-02a/marin/data_belay/caches/<...> --submit

# 4. Once the runs finish, score their final checkpoints' choice loss and alt-layout values (an Iris job on one H100).
uv run data-belay score --rung d512 --submit dbelay-main-d512-<label>-s0 dbelay-main-d512-<label>-s1 \
    dbelay-main-d512-<label>-s2

# 5. Verdict against the shared control, or against another candidate at the same seeds and share.
uv run data-belay report --rung d512 --candidate <label> --seeds 0,1,2
uv run data-belay report --rung d512 --candidate <filtered label> --against <unfiltered label> --seeds 0,1,2
```

`train` launches `experiments.grug.fast_track.launch --dense` at Iris priority `batch`: on one 8×H100 node of
`cw-us-east-02a`, or with `--accelerator GB200` on one 4×GB200 node of `cw-us-east-08a`. The two clusters share the
`MARIN_PREFIX`, and a run trains the same steps and batch on either. A GB200 run's label ends in `-gb200`, so
`report --candidate <label>-gb200` judges it as its own arm, against the GB200 control seeds and the GB200 runs of the
dilution references (`results.CONTROL_SEEDS`). Keep all arms of one comparison on one accelerator: `report` refuses
`--against` across accelerators. At d512 and d768 the two accelerators agree within seed noise, and Paloma and
Uncheatable within 0.1%, but at d1024 CRUXEval-O is 4.4% lower on GB200 (all 3 GB200 seeds below all 4 H100 runs).
New runs log to the W&B project
`marin-community/belay-data`; `report` also reads the Datakit sweep's runs in `marin_moe`. `train` refuses a run id
that W&B already has. Runs write under `tmp/ttl=30d/data_belay/runs/` in the cluster's
`MARIN_PREFIX`. `score` refuses a run that has not finished training, and must run before the 30-day TTL deletes the
checkpoints. It writes two JSONs per run, under `data_belay/choice/` and `data_belay/layout/` in the training cluster's
`MARIN_PREFIX` (`s3://marin-us-east-02a/marin/data_belay/`), outside the TTL root, and `report` reads them from there.

Under the verdict, `report` prints how much of each arm's data its runs read: the tokens, the epochs of its cache, and
the fraction of the dataset seen. It takes the share, the cache and the tokens trained from the runs' W&B config, and
the dataset's size from the cache's manifest, so it needs the manifest as well as the scores. The ladder line gives
the epochs at each rung, since a gain that falls off as the epochs pass 1 reads differently from one that falls off
below 1. The share is the runs' too: a candidate is judged against the dilution references whose runs trained at its
share, and `--against` refuses two arms at different shares. `--share` takes a whole percent, so that the label of the
cache it prepares (`p20`) names the share exactly.

`check` allows the licenses on the Blue Oak Council's [list of permissive licenses](https://blueoakcouncil.org/list)
(every rating, version 16), OpenMDW, and the data licenses CC BY, CC BY-SA and ODC-By/PDDL, which the list does not cover.
The canonical table and verdict are in
[`finestore.rl.licenses`](../../lib/finestore/src/finestore/rl/licenses.py), shared with Atlas stage-0 ingestion.
It rejects NC and ND licenses, and refuses any other license for a person to review: `other`, a missing license, or a
second license that is not allowed. It also refuses a share that reads the dataset more than 4 times at the
largest rung. It sizes the head commit only, because the row count comes from the datasets-server, which sizes the head.
`prepare` checks the epochs again on the cache it built, and writes the manifest that `train` reads only when they
pass. `prepare-datakit` records the licenses on the sources' Hugging Face cards and does not refuse one off the
allowlist, since the Datakit registry has already admitted the sources.

## Metrics

Every run logs, at its end:

| Group | W&B key |
|---|---|
| Paloma | `eval/paloma/macro_bpb` |
| Uncheatable | `eval/uncheatable_eval/macro_bpb` |
| Eval Policy knowledge (MMLU-Pro, TriviaQA, TruthfulQA) | `eval/eval_policy/knowledge/macro_bpb` |
| Eval Policy commonsense (BoolQ, PIQA, WinoGrande) | `eval/eval_policy/commonsense/macro_bpb` |
| Eval Policy math (GSM8K, MATH-500) | `eval/eval_policy/math/macro_bpb` |
| Eval Policy code (HumanEval+, MBPP+, CRUXEval-O) | `eval/eval_policy/code/macro_bpb` |

The Eval Policy groups are the BPB of the gold answer after the prompt, on the non-agentic benchmarks of the Marin
Eval Policy (marin#10197): small ladder models score near chance on the benchmarks themselves. The caches are
validation steps in [`experiments/datasets/eval_policy_answer_bpb.py`](../datasets/eval_policy_answer_bpb.py), which
the launcher adds with `--eval-policy-answer-bpb` and builds on first use. GPQA is left out because its dataset is
gated. The verdict averages each Eval Policy group's
task BPBs (`eval/eval_policy/<group>/<task>/bpb`) and leaves out BoolQ, which is logged: its one-token yes/no answer
varied 10.7% between control seeds.

For the multiple-choice knowledge tasks, MMLU-Pro and TruthfulQA (MC1), the verdict uses choice loss instead: the gold
option's loss relative to the alternatives, `−log2 softmax(ll)[gold]`, where `ll` is each option's log-likelihood
summed over its tokens, averaged over questions. Answer BPB scores only the gold answer, so it misses a gain in the
gold answer's margin over the distractors (see the [accuracy check](validation.md#accuracy-check)). TriviaQA, a generative task, keeps answer BPB.
Knowledge averages each of its three tasks relative to the control's mean at the rung, since the units differ.
PIQA and WinoGrande keep answer BPB: in the pilot, which scored them with the Eval Policy prompts, their choice loss
varied about 4 times as much between control seeds.

## Verdict

For each group, `Δ` is the treatment's mean over a baseline's, minus 1, with a Welch t interval. The gain is `Δ`
against the control. The harm is `Δ` against the dilution references at the share that the candidate's runs trained
at (`results.DILUTION_REFERENCES`): four Datakit sources at 20% whose text no eval measures, in scripts the English
evals do not share (ClimbLab Japanese, and FinePDFs Chinese, Thai and Arabic). Giving up 20% of the base mix costs
every group 1.3% to 3.6% on its own at d512 and d768, past every group's harm limit, so the harm is what a candidate
costs beyond that. The reference arm holds one value per reference, the mean of its seeds, because the references
differ from each other by more than their seeds do. Only 20% has references so far. `report` refuses a candidate at
another share, unless `--against` is given, because its harm against the control would include what giving up the
share costs. The refusal prints the commands that build the references at that share.

Use `--against` when the question is A instead of B at one share: a filtered dataset against its source, or two
candidates for one place in the mix. Both the gain and the harm are then against B's runs, since both arms give up
the same share: `better` means A beats B, and `worse` means A costs more than B past the harm limit. Use the
default, against the control, for a dataset that has no B: the gain is what it adds over the base mix despite giving
up the share, and the harm is what it costs beyond the dilution references.

A group is `better` (gain interval below 0, and a gain of at least 1%), `worse` (harm interval above its harm limit),
`neutral` (harm interval below the limit) or `unresolved`. The harm limit is 1%, or 2.5 seed SDs of the d512 control
where the seeds vary more. `report` computes the limits from the current d512 control seeds, so they follow a change
of model or base mix, and `noise --rung d512 --accelerator H100` prints them. The 1% floor holds for gains too. With the
interval alone, a null arm's d512 rung reads yes 13.8% of the time whatever the seeds' spread (4,000 simulated arms);
with the floor, 1.2% at this model's seed spread and 5.7% at the vanilla Track's. This model's null arm had math at
−0.56% [−1.09%, −0.03%] at d512, `helps` without the floor. On the vanilla Track the floor changed one of the Datakit
sweep's 183 answers (Nemotron's wiki rewrite, from mixed to stop) and none of the validation arms' verdicts.

A better Eval Policy group must also be better when its items are asked in a second prompt layout
(`PromptFormat.ALT`): the same question and answer in other words, for example `Trivia question: ...` and `Reply:`
instead of `Question: ...` and `Answer:`. The group stays `better` only if that layout keeps at least half of the gain
(`LAYOUT_KEEP`), and at least 1%. Otherwise it is `layout only`, and the verdict counts it as neutral. Text in the eval's
own layout lowers the main layout's loss more than the skill. 0.6M tokens of the eval items' prompts and answers
gave the items that were not copied math −9.5% and code −7.5% at d512, but −4.7% and −1.3% in the alt layout (0.49 and
0.18 of the gain kept). FineMath, Nemotron SFT general and Data Provenance kept 0.73 to 1.03 of their math gains at d512
and d768. The guard compares the two layouts with each task over its control mean, so each task of a group counts the
same. With the BPB mean that the gain uses, CRUXEval-O is half of the code group in the main layout and 58% in the alt
one, and its two layouts disagree in the two directions: StackExchange is −3% and −15% on it, agent traces −11% and
+2%. HumanEval+ and MBPP+ agree within 1% between the layouts on every sweep source with a code gain. `report` prints
the guard's main and alt `Δ` of each group. When a run has no alt-layout values, the guard is off and `report` says
so. On the Datakit sweep (#11582), the guard changes 5 of 141 answers: 1 yes becomes mixed, and 4 mixed become stop.

| Verdict | Rule |
|---|---|
| `helps` | a group is better, and every other group is better, neutral or layout only |
| `trade-off` | a group is better, and another group may be past its harm limit |
| `hurts` | a group is worse |
| `no gain` | no group is better and none is worse |

`uv run data-belay noise --rung d512 --accelerator H100` prints the control's seed spread. See [`judge.py`](judge.py).

## Ladder

A candidate climbs d512, d768, d1024, up to the largest rung its cache supplies within 4 epochs:

| Verdicts so far | Next step |
|---|---|
| any one rung | run the next rung |
| no at two consecutive rungs | stop: the answer is no |
| no at two consecutive rungs below the top, with some group's `Δ` against the control below 0 at the second | run the next rung |
| a yes at either of the last two rungs, below the top | run the next rung |
| yes at d768 and d1024 | the answer is yes |
| d768 and d1024 disagree | mixed: report both |

A yes is `helps` or `trade-off`, a gain on one of the evals; a no is `hurts` or `no gain`. `report` prints the step
when the candidate's runs at the rungs below share its label, and `train` refuses a rung that reads its cache more
than 4 times. One rung is not enough either way: at 20%, OpenCoder's web code was `helps` at d512 (Paloma −1.1%) and
`no gain` at d768 and d1024, while FineMath's math gain grew from −12.2% at d512 to −16.7% at d1024. A gain inside
its interval at one rung can clear it at the next: of 49 Datakit sources stopped at d768 that ran on to d1024, 6 were
trade-offs there, and each had its gaining group below 0 at d768. Running on costs runs only, since a yes still
needs both top rungs. A null arm, which gives up no share, has some group below 0 at d768 most of the time, so
it usually runs on. In 4,000 simulated null arms none ended yes at this model's seed spread, and 0.3% at the
vanilla Track's (1.1% at either without the 1% floor on a gain).

## Model and validation

Runs train the fast-track dense model. The d1024 rung does not yet have fast-track
controls or dilution references; the first candidate to reach it needs three control
seeds and three seeds of each reference. Earlier runs used the vanilla Track; the
[validation record](validation.md) contains the model comparison, historical results
and accuracy checks behind the metric choices.

## Limits

- No contamination scan: a gain on one eval set alone needs a check for leakage. The layout guard catches a gain in
  the eval's layout, not copies of its answers in other text.
- The alt layout is noisier than the main one on CRUXEval-O, so the guard compares the alt gain's size, not its
  interval.
- A verdict says whether a candidate helps at one share, not how much compute it saves. For a source under serious
  consideration, run a second share (as FineMath's dose response did) and read the compute saved at equal loss off the
  control's loss curve, by hand for now.
- Commonsense keeps answer BPB, which misses a gain in telling the gold answer from the distractors. `score` also
  writes accuracy on seven more multiple-choice tasks as a check; at d768 the control is above chance on SciQ,
  ARC-Easy and PIQA.
- The sample is whole files, so a dataset with few large files is sampled coarsely, and one file tokenizes on one
  worker.
- A seed sets both the model init and the data order. On the vanilla Track, FineWeb-Edu runs varied 1.0% between seeds
  on Paloma, almost three times as much as the control (0.38%).
- Runs train on `cw-us-east-02a` (H100) or `cw-us-east-08a` (GB200), and score on `cw-us-east-02a`; both clusters
  read the base cache from its bucket in US-EAST-02A.
- Text datasets only: the text field must be a string.
