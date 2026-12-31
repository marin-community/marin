# Two-stage decontamination with an encoder classifier

This directory holds the research behind the decontamination stages of the reference pipeline
(`marin.datakit.decon`, wired in `experiments/datakit/reference_pipeline.py`): the label sets, the
classifier training, and the measurements that chose each setting. The method uses one rule for all evals,
with no values set per eval:

1. **Stage 1, the wide net.** Each eval item gets up to three key streams: its question; for a
   question shorter than a key, the question and its choices without letters; and its passage, when
   it has one. Each stream's key is its rarest 20-character window, where rarity is the count of
   records that hold the window in a reference sample. Windows come from outside the prefix and suffix
   that all of an eval's streams share (its prompt template, such as "Question: ... Answer:"), and among
   equally rare windows the one that the fewest other items hold wins. A stream other than the question keeps its key
   only when no reference record holds that window, so a generic stem adds no load. A record that
   holds an item's key is a candidate for that item.
2. **Stage 2, the classifier.** A fine-tuned multilingual encoder reads the pair `(left, right)`,
   where `left` is the item (passage, question, choices, answer) and `right` is the record text
   around the key. It gives two probabilities: that `right` holds the item (`label_q`), and that
   `right` holds it with its answer (`label_qa`). A record is removed when one of its pairs scores at
   or above the cutoff that the [cutoff rule](#cutoff-rule) chooses.

The text stream of a text is its lowercase letters and digits, after NFKC folding and with LaTeX
commands removed. Spacing, punctuation, Markdown and markup do not change it. Stage 1 reads each record
three ways: as it is, and with its JSON string escapes read once and twice. Without this, a copy stored in a
JSON dump loses about a third of its windows, because `\n` before a word reads as a LaTeX command.

## What counts as a copy

`RUBRIC.md` is the labeling rule for judges and for the label sets. In short:

- The item is its question with its choices. The same question with changed, removed or added
  choices is a copy (`EDITED`, note "choices changed"); the order of the choices does not matter.
- A changed number, name, condition or asked quantity makes a `VARIANT`, not a copy.
- A short generic stem ("Which of the following is true?") is the item only together with its
  choices; the stem alone is `GENERIC`.
- An item with a passage is the passage and the question together. The passage alone, or the
  question alone, is `GENERIC`; the passage with another question is a `VARIANT`.

## Pipeline

The item table is built once and copied to each region (`python -m experiments.datakit.decontam.items`); the
other production stages are pipeline steps (see the `reference_pipeline.py` docstring):

| Stage | Code | Output |
|---|---|---|
| Item table: one row per required eval record (question, choices, answer, passage) | `experiments/datakit/decontam/items.py` | `items/<eval>.parquet`, `report.json` |
| Keys: count candidate windows in two reference shards per source, keep the rarest | `marin.datakit.decon.build_keys`, `decon_keys` | `keys.parquet`, `locators.parquet` |
| Scan, per source: the candidate pairs | `marin.datakit.decon.scan_source` | `pairs/`, `stats/` |
| Score, per source: the models' mean per pair | `marin.datakit.decon.score_pairs`, `../encoder_models.py`, `../pair_text.py` | `scores/` |
| Mark, per source: records whose best pair reaches the cutoff | `marin.datakit.decon.mark_source` | `outputs/main/`, `outputs/flagged_sample/` |

The research steps in this directory:

| Step | Module | Output |
|---|---|---|
| Candidate volume, and a sample of key-1 candidates, on measure shards | `measure_keys.py` | `measure/*.json`, `sample/*.parquet` |
| Candidate pairs: the record text around each sampled key hit | `pairs.py items, extract` | `pairs/*.parquet` |
| Synthetic pairs with exact labels | `synthetic.py generic, context` | one parquet |
| Label sets from real candidates | `labels.py sample`, `judge.py`, `RUBRIC.md` | batches, `<model>/batch_*.jsonl` |
| Silver negatives: real candidates with low word overlap | `labels.py silver` | one parquet |
| Fine-tuning (one H100) | `train.py` | `model/`, `results.json`, `test_scores.parquet` |
| Scoring pairs with one saved model | `score.py` | one parquet |
| Planted copies in 14 layouts and 5 edits, stage 1 and stage 2 (gate G2) | `planted.py` | `stats/*.json`, `pairs/*.parquet` |

Pairs and label rows store an item id. Training, scoring and context synthesis read the item's texts
from the item table (`pair_text.item_texts`), so a fix of the table reaches every stored label.
`sources.json` lists the 160 normalized sources of the sample. `measure_keys.py` draws one measure shard per
source (seed 7) from the shards that are not reference shards of the keys.

## Commands

The research steps run on Iris (`cw-us-east-02a`), at interactive priority. `$T` is a scratch prefix, for
example `s3://marin-us-east-08a/tmp/ttl=7d/$USER`; `$ITEMS` and `$KEYS` are the output directories of the
item table and of the `decon-keys` step. GPU jobs need `--disk 100GB`: the default 5 GB disk is too small for
the model and the pairs. The inputs and outputs of the measured runs (label sets, training data with
`judged_pairs_v3.parquet` in `data16/`, models, stage-1 runs, catalog scores and removal lists) are kept at
`s3://marin-us-east-02a/user/rav/projects/decon-encoder-poc/decon-poc/`.

```bash
# Candidate volume and the stage-1 sample (one Zephyr worker per measure shard).
iris --cluster=cw-us-east-02a job run --extra=cpu --job-name decon-measure -- \
  python -m experiments.datakit.decontam.encoder.measure_keys --keys $KEYS \
  --sources experiments/datakit/decontam/encoder/sources.json --input-root s3://marin-us-east-02a/marin/normalized \
  --output $T/stage1 --ram 24g

# Candidate pairs (items: one job; extract: one Zephyr worker per sample file), then scores.
PAIRS=(--stage1 $T/stage1 --items $ITEMS/items --output $T/pairs)
iris --cluster=cw-us-east-02a job run --extra=cpu --memory 32GB --cpu 4 --disk 50GB --enable-extra-resources \
  --job-name decon-pairs-items -- python -m experiments.datakit.decontam.encoder.pairs items $PAIRS
iris --cluster=cw-us-east-02a job run --extra=cpu --job-name decon-pairs-extract -- \
  python -m experiments.datakit.decontam.encoder.pairs extract $PAIRS
GPU=(--extra=gpu --gpu H100x1 --enable-extra-resources --memory 64GB --cpu 8 --disk 100GB -e TOKENIZERS_PARALLELISM false)
iris --cluster=cw-us-east-02a job run $GPU --job-name decon-score -- python -m experiments.datakit.decontam.encoder.score \
  --model $T/train/<tag>/model --items $ITEMS/items --pairs $T/pairs --output $T/pairs/scored_<tag>.parquet

# Label set: sample pairs, judge them with GLM and DeepSeek (GLM_BULK_TOKEN from Secret Manager,
# project hai-gcp-models), and keep the pairs both judges agree on. Copy the batches to $T/labels/<set>.
python -m experiments.datakit.decontam.encoder.labels sample --set label/<set> --scored $T/pairs/scored_<tag>.parquet \
  --exclude-items $EXCLUDE
# Store GLM_BULK_TOKEN in OpenBao once: `iris --cluster=cw-us-east-02a secret put glm --from-file GLM_BULK_TOKEN=/path/to/glm-key`
iris --cluster=cw-us-east-02a job run --extra=cpu --secret-behavior isolate --secret-ref secret/tasks/users/me/glm \
  --job-name decon-judge -- \
  python -m experiments.datakit.decontam.encoder.judge --tasks $T/labels/<set> --output $T/labels/<set> \
  --relay /muchanem/glm53-relay-h
python -m experiments.datakit.decontam.encoder.labels merge --set label/<set> --labels $T/labels/<set> \
  --output $T/data/<set>.parquet

# Training data (CPU jobs). EXCLUDE lists the item files of every label set, so that no test item
# is seen in training through synthetic or silver pairs.
CPU=(--extra=cpu --memory 16GB --cpu 2 --disk 20GB --enable-extra-resources)
iris --cluster=cw-us-east-02a job run $CPU --job-name decon-synth-generic -- \
  python -m experiments.datakit.decontam.encoder.synthetic generic --items $ITEMS/items \
  --hosts "s3://marin-us-east-02a/marin/normalized/*/outputs/main/part-00000-*.parquet" \
  --exclude-items $EXCLUDE --output $T/data/synthetic_generic.parquet
iris --cluster=cw-us-east-02a job run $CPU --job-name decon-synth-context -- \
  python -m experiments.datakit.decontam.encoder.synthetic context --items $ITEMS/items \
  --candidates $T/pairs/scored_<tag>.parquet --exclude-items $EXCLUDE --output $T/data/synthetic_ctx.parquet
iris --cluster=cw-us-east-02a job run $CPU --job-name decon-silver -- \
  python -m experiments.datakit.decontam.encoder.labels silver --scored $T/pairs/scored_<tag>.parquet \
  --exclude-items $EXCLUDE --output $T/data/silver.parquet

# Training, two seeds (about 25 minutes each on one H100). --data also holds judged_pairs_v3.parquet,
# the judged pairs of the earlier block-rule candidates.
for seed in 0 1; do
  iris --cluster=cw-us-east-02a job run $GPU -e OMP_NUM_THREADS 8 --job-name decon-train-s$seed -- \
    python -m experiments.datakit.decontam.encoder.train --tag <tag>-s$seed --seed $seed --model jhu-clsp/mmBERT-base \
    --data $T/data --synthetic synthetic_generic.parquet --items $ITEMS/items --extra $T/data/<set>.parquet \
    --extra $T/data/silver.parquet --extra $T/data/synthetic_ctx.parquet --output $T/train
done
```

A new model goes to production as a copy of `<run>/model/` under
`<MARIN_PREFIX>/datakit/decontam/models/<name>` in each region, with `MODEL_NAMES` and `MODELS_VERSION` in
`experiments/datakit/decontam/config.py` updated.

## Settings and their evidence

Each production setting, with the check that chose it. The checks and their labeled sets are described under
[Measured results](#measured-results).

| Setting | Value | Evidence |
|---|---|---|
| Precision floor | weighted precision >= 0.75, item-clustered bootstrap 5% bound >= 0.65 | Set by the user for recall-first removal, in place of a 5% bound of 0.95, which the models met only near cutoff 0.99, with recall about 0.62 (set 14) |
| Key width (`WINDOW`) | 20 characters | Width comparison on the same 41,350 planted items: planted recall 0.985 / 0.966 / 0.952 / 0.944 at widths 10 / 13 / 16 / 20, for 6.1e9 / 1.5e9 / 1.3e8 / 4.2e7 catalog candidates (about 3,900 / 970 / 83 / 27 H100-hours). No width reached full planted recall; the misses are the same kinds at every width (mostly ZhoBLiMP sentence pairs laid out numbered or as JSON, accepted as a limit), so the cheapest width is used |
| Key streams | question; unlettered question with choices for a short question; passage, each kept only when no reference record holds it | Planted recall 0.944 -> 0.960 (Markdown 0.858 -> 0.999) |
| Matched keys | key 1 of each stream | Key 1 or key 2 (key 2 only where no reference record holds it): planted recall 0.960 -> 0.962, edited copies +0.05 to +0.13 (below); on 209 real copies that key 1 misses it catches 25, since both keys come from the same 16 sampled windows; key 2 without that guard gives about 73 times the pairs on a 61,882-record sample ([logbook](https://github.com/marin-community/marin-logbooks/issues/81)) |
| Readings | as is, JSON escapes read once and twice | Planted copies escaped once and twice: stage-1 recall 1.000 |
| Template-free windows, shared tie order | windows outside each eval's shared prefix and suffix; ties to the window that the fewest items hold | Clear copies of the block rule with a candidate: 99.0% (GSM8K 100%) against 79.8% (GSM8K 46%), at 1.44 times the pairs; planted recall 95.98% |
| Reference sample (`REFERENCE_SHARDS_PER_SOURCE`, `REFERENCE_SEED`) | 2 shards per source, seed 11 | The reference sample of every measured key build; not varied |
| Long records (`MAX_DOC_CHARS`, `PIECE_OVERLAP`) | pieces of 5,000,000 characters overlapping by 9,000 | 293,105 catalog records over 5,000,000 characters read with no failed shard; their removals: 0.803 [0.743] (set 25) |
| Models | iteration 16, seeds 0 and 1, mean of their question scores | Catalog-drawn set 23: 0.818 [0.777] at 0.5, against 0.495 [0.459] for iteration 15 |
| Cutoff (`CUTOFF`) | 0.6 | Removal check set 26: 0.5 fails (0.731 [0.666]), 0.6 is the lowest that passes (0.783 [0.714]); fresh set 27: 0.852 [0.818] |
| Second model only above `LATER_MODELS_FLOOR` | 0.01 | On 1,673,046 scored pairs, 96.7% score below it; 6 of 14,075 pairs with a mean of at least 0.5 had a first score below it |
| Removal budget | at most 0.5% of characters overall, 2% per source | Final list: 0.110% of characters; stack-v3 loses the most, 0.94% |

## Model

- Base model: `jhu-clsp/mmBERT-base` (ModernBERT architecture, multilingual), with two sigmoid
  outputs and a binary cross-entropy loss. Inputs are cut to 1,024 tokens; `right` is cut to 6,000
  characters.
- `left` has marked sections: `[passage]` (cut to 700 characters), `[question]`, `[choices]` and
  `[answer]`, then hints: the passage words that `right` lacks (`[passage missing]`), the question
  and choice words that `right` lacks (`[missing]`, up to 32 words), and the answer words that
  `right` lacks (`[answer missing]`).
- Training data: the judged label sets (including catalog candidates of the families that the first
  models flagged wrongly), generic synthetic pairs (copies in 14 layouts, edits, variants, sibling
  negatives: another instance of the same eval template, and for items with a passage: the passage
  alone, the passage with another question, the question and choices without the passage), context
  synthetic pairs (items placed in real candidate text), and silver negatives. Training rows on test
  or validation items are removed.

### Cutoff rule

The rule was fixed with a peer review before the iteration-15 results existed: score each pair with
the mean of two seeds' scores, and take the lowest cutoff in {0.05, 0.1, 0.2, ..., 0.9, 0.95, 0.99}
where the stratum-weighted precision on a validation set is at least 0.75 and its item-clustered
stratified bootstrap 5% bound is at least 0.65. The floor follows the policy of removing every copy at
a reasonable cost. The validation set that applies the rule must be drawn per eval family from catalog
candidates: draws from the measure shards held few flags of the families that fail in the catalog
(below). The removal check (set 20) then applies the same rule to the removed records themselves, at
the chosen cutoff and at 0.5, and the run keeps the lower one that passes. Set 23 chose 0.3; set 20
failed at 0.3 and passed at 0.5, so the run removes at 0.5.

## Measured results

All numbers come from cluster runs of these modules. A *candidate* is a (record, item) pair that stage 1
sends to stage 2. A *flag* is a candidate whose mean score reaches the cutoff. Labels come from two LLM
judges (GLM-5.3 and DeepSeek-v4.1) with `RUBRIC.md`; a pair is labeled only when both agree. On pairs
that the earlier Codex and Claude judges both labeled, the two LLM judges agree with them on 99.7%.

**Stage 1 (calibration shards, size-weighted to the catalog of 1.9e10 records).**

| Keys | Records with a candidate | Key-1 candidates in the catalog | Stage 2 per model |
|---|---|---|---|
| Question only | 0.092% | 4.2e7 | 27 H100-hours |
| Question, letter-free short question, passage (with the guard) | 0.108% | 5.5e7 | 34 H100-hours |

The scan costs about 4,100 CPU worker-hours for the catalog (160 shards: 4.8 worker-hours, the same
1,005,362 pairs as the measure step). A key-table pre-filter and one hash pass per record made it 6.9
times faster than the measure step.

**Planted copies (gate G2).** `planted.py` plants up to 50 items per eval (41,151 items over 827 evals)
into real record text in 14 forms. Stage 1 finds 96.0% of the planted copies: every planted copy in the
plain, parenthesized, extra-option, no-line-break and JSON-escaped (once and twice) forms, and 99.85% in
Markdown. Almost all misses are ZhoBLiMP: its items are two short Chinese sentences (97% shorter than a
key), so a separator between them (a number, a JSON field name) breaks every window. In the planted
stage-2 check (iteration 13, cutoff 0.9) no planted passage without its question was flagged; real
records are less clean (see the limits). With the production keys (windows outside the eval template, ties to the window that the fewest items
share), stage 1 finds 95.98% (96.02% with the earlier keys on the same item table).

**Edited copies (stage 1).** `planted.py` also plants each of the 41,151 items in the plain layout with small
edits. An edit inside the key's window hides the copy from stage 2; the 64% recall on edited copies under
Validation counts only copies that got a candidate.

| Edit | Key 1 | Key 1 or key 2 |
|---|---|---|
| Typo (two letters swapped) in 1 word | 0.869 | 0.924 |
| Typos in 3 words | 0.701 | 0.785 |
| 1 word changed | 0.845 | 0.899 |
| 3 words changed | 0.685 | 0.769 |
| 10% of words deleted | 0.740 | 0.873 |

Paraphrased and translated copies are not planted.

**Validation.** Two sets, weighted to their pools, with an item-clustered stratified bootstrap 5% bound.
Set 19: 1,239 pairs from 114 measure shards that no earlier step used (every flag of iteration 15, a
spread of lower scores). Set 23: 2,679 pairs from 2,000 catalog pair files that hold no labeled pair,
drawn per family (every flag of either model up to 60 per family, 40 per family below the cutoff, 400
low-score pairs). Iteration 15 is the earlier recipe; iteration 16 adds 2,035 judged catalog candidates
of the weak families, sibling negatives and the current rubric's relabels.

| Model, cutoff | Set 19: precision [bound] / recall | Set 23: precision [bound] / recall |
|---|---|---|
| Iteration 15, 0.5 | 0.810 [0.781] / 0.814 | 0.495 [0.459] / 0.761 |
| Iteration 15, 0.95 (lowest passing on set 23) | - | 0.795 [0.722] / 0.513 |
| Iteration 16, 0.3 (lowest passing on set 23) | 0.799 [0.765] / 0.879 | 0.757 [0.716] / 0.815 |
| Iteration 16, 0.5 | 0.862 [0.829] / 0.818 | 0.818 [0.777] / 0.750 |

Set 19 held few flags of the families that fail in the catalog; set 23 chose iteration 16 at 0.3.
Recall counts edited copies: on set 23 at 0.5, iteration 16 removes 97% of the copies that both judges
call exact and 64% of edited ones (changed choices, a reworded question, OCR errors), which carry about
two thirds of the weight; most misses are in BBQ, SQuAD, MMLU, RACE and MMLU-Pro. On
labeled flags of iteration 16 at 0.3 (sets 19 and 23), precision is 0.84-1.00 for MMLU, MMLU-Pro,
Minerva, Hendrycks math, ASDiv, GSM8K, HumanEval, ARC and RTE (54-125 flags each), and low for SQuAD
(0.26), DROP (0.13), QQP (0.08), QNLI (0.21), RACE (0.45), BBH (0.38), AGIEval (0.54), CareQA and
Uncheatable (0.60) and FDA (0.00). Iteration 15 at 0.5 had BBQ at 0.15, BBH at 0.30 and CoLA at 0.

**Whole catalog (iteration 16).** The scan read every one of the 167,533 shards with no failure:
18,974,236,438 records and 9.84e13 characters. Stage 1 gave 21,044,008 records a candidate (0.111%) and
65,011,108 candidate pairs, all scored. The 293,105 records over 5,000,000 characters (6.2e12 characters,
6% of the catalog; stack-v3 5.1e12 in 162,501 records) were read in a second pass, in pieces (`scan
--records oversized`): 1,058,329 pairs, all scored.

Set 20 checks the removals: 1,926 removed records, 20 per family and score band (below 0.5, 0.5 or
more) and 199 drawn uniformly. The judges split on 221 (11.5%), which are left out. The planned estimate
weights each family-band stratum by its removed records; but within a stratum the draw goes round robin
over the family's evals, not in proportion to their removals, so the corrected estimate weights cells of
(eval, band) instead.

| Removed records | Records | Characters | Planned [5% bound] | Corrected [5% bound] | Uniform [5% bound] |
|---|---|---|---|---|---|
| Best score 0.3 or more | 321,339 (0.0017%) | 1.27e10 (0.013%) | 0.677 [0.620] | 0.699 [0.678] | 0.756 [0.705] (176) |
| Best score 0.5 or more | 263,774 (0.0014%) | 9.75e9 (0.0099%) | 0.760 [0.692] | 0.789 [0.758] | 0.841 [0.795] (151) |

0.3 fails the 0.75 floor under both weightings, so the run removes at 0.5. With the second pass, which
removes 928 long records (8.8e10 characters; HumanEval 121, SQuAD 88, GSM8K 53, Uncheatable code 88; precision 0.803 [0.743] on 200 drawn uniformly (set 25)),
the run removes 264,702 records (0.0014%) and 9.76e10 characters (0.093%; `removed-final-05.parquet`).
Stack-v3 loses the most, 0.80% of its characters; no source loses more than 2%. Set 23 and set 20 disagree at 0.3 because removals concentrate in MMLU and ARC, whose
precision in the 0.3-0.5 band is 0.20 and 0.30, while set 23 drew at most 60 flags per family. At 0.5,
precision is 0.84-1.00 for the leaderboard evals (mostly MMLU-Pro), Hendrycks math, AGIEval, Minerva,
ASDiv, HumanEval, PIQA, GSM8K, MRPC, HellaSwag, MedQA, CoLA, BBQ and FDA (12-20 labeled records each),
0.68-0.71 for MMLU (81,303 removals), ARC (44,463), Uncheatable and CareQA, and below 0.6 for 16 families
that hold 22,362 removals, among them SQuAD 0.54, RACE 0.58, SST-2 0.59, DROP 0.35, TurBLiMP 0.35, HLE
0.33, QNLI 0.32, simple co-occurrence bias 0.11, SciCode 0.06 and QQP 0.05.

**Whole catalog with the template-free keys.** A second run read every shard with the production
keys (oversized records in pieces, in the same pass): 0.256% of records
got a candidate, 76.5 million pairs, all scored by iteration 16. Its removal check (set 26) drew 20 removed
records per family and band uniformly within each, so it measures every cutoff from 0.5 up: 0.5 reaches
0.731 [0.666] and fails the floor; 0.6, the lowest passing cutoff, reaches 0.783 [0.714]. A fresh check of
0.6 (set 27: 1,544 removed records sharing no record or item with set 26) gives 0.852 [0.818].

| Removal list | Records | Characters | Precision [5% bound] | Clear copies removed |
|---|---|---|---|---|
| Earlier keys, 0.5, both passes | 264,702 | 0.093% | 0.789 [0.758] (set 20, corrected) | 78.7% |
| Template-free keys, 0.6 | 315,887 | 0.096% | 0.852 [0.818] (set 27) | 98.1% (GSM8K 99.7%) |

"Clear copies" are the 3,020 records of 2,000 sampled shards that the block rule of PR #10836 marks. The
two lists share 204,465 records; 60,237 are only on the earlier list, and in set 20 about 0.64 of such
records were copies (mostly MedConceptsQA, FDA, ARC and MMLU items that share a real question opening). Sets 26
and 27 give 17 of 55 families at least 50 labeled removals at 0.6, holding 87% of the removals; QQP (0.02),
Toxigen (0.05), QNLI (0.31), MedConceptsQA (0.36), SQuAD (0.41) and FDA (0.43) are the low ones.

**Final removal list.** The list from the template-free keys at 0.6 plus the 60,237 records that only the
earlier list removes: their precision is 0.619 [0.520] (set 28, a random half of a 1,046-record draw judged),
and the union reaches 0.815 [0.782], above the floor. 376,124 records (0.002%), 1.15e11 characters (0.110%);
stack-v3 loses the most, 0.94% of its characters. `removed-final.parquet` marks which run each record comes from.

**Exact rules on the same pairs.** On the real test pairs and on the earlier validation set, the block
rule (`marin.datakit.item_match` in PR #10836: question, then every choice) finds 45% and 68% of the
copies, and the exact question rule 52% and 69%, both at lower precision than the classifier at 0.9.
These numbers use the labels of the earlier rubric, before a question with changed choices counted as
a copy.

## Limits

- **The earlier keys miss about a fifth of clear catalog copies.** On 3,020 records in 2,000 sampled
  catalog shards that the block rule of PR #10836 marks (an eval question with all its choices), stage 1
  with the earlier keys (windows over the whole stream, ties to the earliest window) gives a candidate for 79.8% (MMLU 93%, HumanEval
  100%, GSM8K 46%), and the first run removes 78.7% of these records. A rendered GSM8K question starts with
  "Question:", and the bare question's windows occur in the reference shards (GSM8K copies are common), so
  the rarest window spans the prompt and a record with the bare question lacks it. Planted copies (G2)
  include the prompt text, so they did not show this. The default keys reach 99.0% at 1.44 times the
  candidate pairs, and the second run removes 98.1% at 0.6. Copies of items whose evals share a real
  question opening (MedConceptsQA, FDA) are found by the earlier keys and missed by the default ones more
  often; see the overlap of the two lists above.
- **The measured catalog runs cut excerpts around the question as stored, with its prompt text.** When a
  record lacks the prompt text, its excerpt was cut at the key's first match; in a LangChain test file that
  tells a GSM8K story about 20 times, mostly changed, that match was a changed version and the copy was kept
  (1 of 942 GSM8K clear copies). The scan locates the question without its eval's shared prompt text, so the
  excerpt lands on the exact copy (the models score it 0.986); the measured numbers do not include this.
- **Candidate load concentrates on shared question stems.** One Nemotron formal-logic shard holds 886,186
  candidate pairs: 260 MMLU formal-logic and MMLU-Pro items keyed on one question stem ("which of the
  following propositions is an immediate (one-step) consequence"), which 48,133 of its records hold.
  Stage 2 flags 373 of its records at 0.3 (11 at 0.5); the 5 checked by hand are other instances of the
  template. With the shared tie order the shard has 89,043 pairs.
- **1,052 items (0.07%) have no key:** every key stream is shorter than a window once reduced to letters
  and digits (BBH 552: multi-step arithmetic and boolean expressions such as "not ( True ) and ( True )
  is"; ZhoBLiMP 477; AGIEval 15, Gaokao math cloze items that are mostly LaTeX).
- **ZhoBLiMP copies in a numbered or JSON layout are not found** (see the planted copies above).
- **Key 1 can sit on a join that the eval built, which natural copies lack.** A survey of 24.6 million
  records (160 sampled shards) compared key 1 with a rule that needs half of an item's question windows.
  Stage 2 at 0.6 removes 157 records that key 1 never sent it: mostly ASDiv (the "Question:" label inside
  the item), MMLU high-school math and MMLU-Pro (the question joined to its rendered choices), SQuAD
  completion (the cloze stem after the passage), HumanEval (a signature without type hints) and HellaSwag (the
  category label joined to the title). Scaled to the catalog this is at most about 120,000 records; the
  sample over-weights small sources. A key set spread over the question caught 78 of 79 such misses on 80
  shards at 0.44 times the pairs; it is measured in the
  [logbook](https://github.com/marin-community/marin-logbooks/issues/81), not in production.
- **Encoded copies are not read.** URL percent-encoding, HTML tags or `&nbsp;` between words, base64 and
  `\xNN` escapes change every window across them (planted recall 0.000-0.002). Decoding them in 42.8 million
  surveyed records found 12 copies in 5 records (SQuAD passages URL-encoded in model-card widget links, DROP
  questions split by HTML tags, an MMLU question with HTML entities), about 2,000 catalog records.
- **Paraphrased and translated copies are not measured.** No planted form or survey covers them.
- **Records with a passage but not its question are removed** for SQuAD, DROP, QQP, QNLI and RACE: at
  0.5 their removals have precision 0.05-0.58 (set 20), and they hold most of the 22,362 removals of the
  16 families below 0.6.
- **Validation is small per family.** Set 20 labels 12-20 removals per family and band, and sets 19 and
  23 give 10 families at least 50 labeled flags; per-family precision is a rough estimate.
- **Flags concentrate in dump records.** A record holding a whole eval can carry thousands of flagged
  pairs, so pair-weighted precision leans on a few records; the removal check measures records.
- **One-sentence evals.** CoLA and SST-2 sentences found without their fixed prompt ("Does this sentence
  make sense?") are labeled not a copy; whether a sentence alone counts is a policy question.
- **One key covers one place in a long item.** A record that copies only part of a long item (an
  Uncheatable document, a long code file) holds the item's key only if the copied part contains it.
- **GPQA choice order is random.** lm-eval shuffles GPQA choices without a seed, so the question text,
  which shows the choices, changes between builds of the item table.
- **Records over 5,000,000 characters are read in pieces** of that size that overlap by 9,000 characters,
  so a hit and its excerpt lie in one piece; each shard's scan stats count them (`long_records`). An item
  whose excerpt context is longer than the overlap (a long passage) can get a cut excerpt at a piece edge.
- **Cutting an excerpt is linear per record except in one rare case:** a stretch of more than 16,384
  characters with no whitespace, digit, punctuation or non-Latin letter whose body is not plain ASCII
  (fullwidth letters, combining marks, or LaTeX commands with nothing between them). There, H hits cost
  O(H * L * log L) for a stretch of length L (`marin.datakit.decon_keys.Reading`).

## Targeted semantic pass (`semantic.py`)

Text-overlap keys cannot catch paraphrased or translated copies. In the set-30 embedding audit
([logbook #81](https://github.com/marin-community/marin-logbooks/issues/81)), `BAAI/bge-m3` retrieval over
2M records found that stage-1 misses concentrate in SFT and synthetic data (led by `stem_sft` with 6/25
confirmed copies). Embedding all 19B catalog records would cost ~60,000 H100-hours, so `semantic.py` runs
as a targeted pass over selected SFT and synthetic sources:

| Source tier | Records | Est. H100-hr (`bge-m3`, 60 chunks/rec) | Est. H100-hr (`--chunk-strategy prefix --max-chunks 8`, measured 482k rec/hr) |
|---|---:|---:|---:|
| Post-training SFT (`sft/*`, `numinamath*`, `superior-reasoning`) | ~5.7M | ~17 | ~12 |
| `nemotron_pretraining_specialized_v1/stem_sft` (#1 set-30 copy source) | 20.9M | ~64 | ~43 |
| All 4 Nemotron pretraining SFT splits (`sft_math`, `sft_code`, `sft_general`, `stem_sft`) | 320.2M | ~974 | ~664 |
| Nemotron-CC synthetic web splits (`nemotron_cc_v2*/synthetic*`, `diverse_qa`) | 9.16B | ~27,856 | infeasible at full scale |

End-to-end 1-H100 smoke check (`/rav/iris-run-job-20261210-115549`, `/rav/iris-run-job-20261210-121300`):
embedding all 1,557,701 production eval items took 814s (1,913 items/s); retrieving 5,000 `stem_sft` records
(39,846 chunks, `--chunk-strategy prefix --max-chunks 8`) took 37.3s (134 rec/s = 482k rec/H100-hr) and
yielded 958 candidate pairs across 467 records; `score-and-gate` with production `encoder-it16-s{0,1}` took
64.4s and gated 24 records (0.48%) for judging (`17` `sim_high`, `7` `model`).

Workflow (four resumable subcommands):

1. `embed-items`: embed the item table (question + up to 10 lettered choices, no passage) with `BAAI/bge-m3`
   (CLS pooling, L2-normalized fp16) into `items.npy` and `items.parquet`.
2. `retrieve`: chunk records (`1000` chars, stride `500`, capped at `--max-chunks`; use `--chunk-strategy prefix`
   on SFT conversations to focus on prompts), retrieve top-5 unseen items per record with cosine similarity
   `>= 0.78` (skipping pairs already emitted by stage 1 when `--stage1-pairs-dir` is given).
3. `score-and-gate`: score retrieved candidates with production `decon_models()` (iteration-16 seeds 0 and 1),
   gate the best pair per `(shard, record)` entering either `model` (`score >= 0.6`, set-30 copy share 0.110 —
   too low for direct removal) or `sim_high` (`score < 0.6` and `sim >= 0.85`, catching paraphrases and
   translations that stage 2 misses), and write judge task batches for `judge.py`.
4. `merge-judged`: join dual-judge outputs (`glm-5.3` and `deepseek-v4.1-flash`) and emit confirmed removals
   where both judges agree on `COPY` or `EDITED`.

```bash
GPU=(--extra=gpu --gpu H100x1 --enable-extra-resources --memory 64GB --cpu 8 --disk 100GB -e TOKENIZERS_PARALLELISM false)
iris --cluster=marin job run --region US-EAST-02A $GPU -- \
  python -m experiments.datakit.decontam.encoder.semantic embed-items \
    --items $ITEMS/items --output $T/semantic/item-emb

iris --cluster=marin job run --region US-EAST-02A $GPU -- \
  python -m experiments.datakit.decontam.encoder.semantic retrieve \
    --input-dir s3://marin-us-east-02a/marin/normalized/sft/numinamath-1.5_a4842451/outputs/main \
    --item-embeddings $T/semantic/item-emb --output $T/semantic/numinamath \
    --chunk-strategy prefix --max-chunks 8 --part 0 --parts 1

iris --cluster=marin job run --region US-EAST-02A $GPU -- \
  python -m experiments.datakit.decontam.encoder.semantic score-and-gate \
    --candidates $T/semantic/numinamath --items $ITEMS/items --output $T/semantic/numinamath

# Judge with judge.py on $T/semantic/numinamath/judge_tasks, then merge confirmed removals:
python -m experiments.datakit.decontam.encoder.semantic merge-judged \
  --pairs $T/semantic/numinamath/judge_tasks/pairs.parquet \
  --labels $T/semantic/numinamath/judge_out --output $T/semantic/numinamath/final
```
