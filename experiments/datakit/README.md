# Datakit reference pipeline

End-to-end DAG from normalized Datakit sources to the per-(cluster, quality)
Levanter store. [`reference_pipeline.py`](reference_pipeline.py) builds the
StepSpec graph and runs it as a single iris job, in one of two modes:

- `--mode full`: sources from `marin.datakit.sources.all_sources`, K=5000.
- `--mode sample`: a pre-built testbed sample registered as already-normalized
  sources (`--sample-prefix`), K=64 — a true end-to-end run on real data.

All worker CPU/RAM is one `PoolConfig` (`n_workers` x `worker`, overridable with
`--pool-workers/--pool-cpu/--pool-ram`) shared across the stages. Each stage runs
its pipeline on its own dedicated Zephyr coordinator + worker fleet (vanilla
`ZephyrContext`), sized by that config; `--max-concurrent` bounds how many stages
the StepRunner walks at once.

Most stages keep one step per source with its own output dir
(`datakit/<stage>/<source>_<hash>/`). Global exact dedup, fuzzy candidate
search, full-text verification, the decontamination item table and keys, and the
store combine sources. Steps write their
main output under `outputs/main/` plus, where it makes sense, a small site/sample side output
(`outputs/samples/`, `outputs/flagged_sample/`, …) that the per-stage HTML
reports ([`reports/`](reports/)) read.

Materialized source identities are paths relative to `MARIN_PREFIX`, such as
`datakit/normalize/foo_<hash>/outputs/main`. Datakit models use absolute data
paths at runtime. Artifact result payloads store paths relative to the active
`MARIN_PREFIX`. `read_artifact` restores the active prefix for consumers. The
target prefix must contain the same materialized data after a region change.
Paths outside the active prefix stay absolute. Existing payloads with absolute
paths load without data recomputation. The framework lineage fields
`output_path` and `dep_paths` stay absolute.

Datakit attribute Parquet files use a flat schema. The top-level `id` column
is the join key. Each attribute is another top-level column, such as
`contaminated` or `dup_doc`. Attribute files do not
use a nested `attributes` struct.

Global exact deduplication is one shared step. It selects one canonical record
for each record ID, with source names as the canonical order. The step writes
sparse co-partitioned attributes with `dup_doc=true` for the other
records. Only source shards with duplicates get an attribute file; a missing
file means that the source shard has no exact duplicates. The step does not copy
normalized text.

Fuzzy dedup first writes every member of each non-singleton candidate cluster.
The next three steps follow the `v11-c075-restored` run from
[PR #8405](https://github.com/marin-community/marin/pull/8405):

1. `large_fuzzy_clusters` samples every 256th candidate row within each shard.
   It estimates component sizes and records components with at least 100,000 members.
2. `fuzzy_cluster_text` joins candidates to normalized text. Components estimated
   above 100,000 members use MinHash over 5-word shingles, then an ID-hash split
   into 16 subdivisions. Each document retains at most 64 Mi characters.
   The 8192 reduce tasks write up to 8 groups each, sorted by cluster key and ID.
3. `verify_fuzzy_clusters` processes longer documents first. It removes a member
   when a retained representative contains at least 75% of the member's distinct
   word 3-grams. Groups of at most 256 members use an exact scan. Larger groups
   use 32 probes, a posting threshold of 512, and at most 32 candidates.
   The output records the representative, containment, Jaccard similarity,
   distinct novel words, and comparison count.

Verification retains at most 8 Mi characters per document and uses a 256 Mi-character
cluster buffer. These limits, the split policy, and the indexed search can change
removal decisions. Equal-length processing ties follow input order. Indexed
candidate ties follow NumPy's selection order, as in the reference run.

`FuzzyClusterConfig` exposes the content parameters and task resources. All content
parameters enter the StepSpec identities. The source inputs and candidate plan
are explicit dependencies. The CLI wrappers call the same library functions.

The final store removes exact and verified fuzzy duplicates. Its default
`StoreConfig.fuzzy_exempt_sources` preserves fuzzy matches for the 16 registry
sources listed in #8405, including DNA and selected synthetic corpora. Exact
deduplication and decontamination still apply to those sources. The exemption
list is recorded in the store artifact and included in its identity.

`StoreConfig.exclude_sources` leaves registry sources, such as license-restricted
ones, out of the final store. Every upstream step, including global exact and
fuzzy deduplication, still covers the full source set, so only the store
identity changes. Deduplication keeps one copy of each duplicate group
regardless of source. When that copy is in an excluded source, the store holds
no copy of the document. To keep those documents, remove the source from the
run's source set, which reruns global deduplication.

Global exact, fuzzy candidate, and fuzzy verification outputs write
`.source_manifest.json` at the output root. The file maps each `source_NNN`
tag to its source key and its relative `outputs/source_NNN` attribute
directory.

A source-set change gives a new global exact-dedup output and a new store
identity. It does not change the identity of tokenization, embedding, quality,
decontamination, or MinHash steps.

Each `datakit/report/<stage>` step depends only on that stage's steps, so it
runs as soon as the stage finishes — reports are not deferred to the end of the
run, and only `report/store` waits on the store. They are separate steps (not
folded into the data steps) so a report can be regenerated without recomputing
the stage. Global exact dedup, embed, and minhash have no standalone report.

```mermaid
flowchart TD
    subgraph inputs["external inputs"]
        SRC[("normalized sources<br/>NormalizedData, per source")]
        MODEL[("quality model dir, marin-tokenizer vocabulary<br/>*.eqx + remap + meta + calib_bme.json")]
        EVALS[("eval corpus + pinned references<br/>&lt;prefix&gt;/datakit/decontam/evals")]
        DMODELS[("decontamination models<br/>&lt;prefix&gt;/datakit/decontam/models")]
    end

    subgraph per_source["per source"]
        TOK["tokenize<br/>datakit/tokenize/&lt;src&gt;"]
        EMB["embed luxical-one<br/>datakit/embed/&lt;src&gt;"]
        ASG["domain assign<br/>datakit/cluster_assign/&lt;src&gt;"]
        QUAL["quality: pooled fast-transformer<br/>datakit/quality/&lt;src&gt;"]
        DECON["decontam<br/>datakit/decontam/&lt;src&gt;"]
        MH["minhash<br/>datakit/minhash/&lt;src&gt;"]
    end

    subgraph domain_model["domain centroids (inline unless pre-staged)"]
        SAMP["sample centroid inputs<br/>datakit/cluster/sample_centroids"]
        KM["train K-means + K views<br/>datakit/cluster/train_centroids"]
    end

    ITEMS["eval item table (prepared per region)<br/>datakit/decontam/items/&lt;version&gt;"]
    KEYS["rarest 20-char key per item (cross-source counts)<br/>datakit/decontam/_keys"]
    EXACT["global exact dedup by record ID<br/>datakit/global_exact_dedup"]
    DEDUP["fuzzy candidate clusters (cross-source)<br/>datakit/dedup"]
    PLAN["sample component sizes<br/>datakit/large_fuzzy_clusters"]
    TEXT["group candidate text<br/>datakit/fuzzy_cluster_text"]
    VERIFY["cluster containment verification<br/>datakit/verify_fuzzy_clusters"]
    STORE["store: shuffle attribute join, apply filters,<br/>group by (cluster_&lt;view&gt;, quality_bucket, subshard)<br/>datakit/store → cluster=C/quality=Q Levanter caches"]

    SRC --> EXACT
    SRC --> TOK
    SRC --> EMB
    SRC --> QUAL
    TOK --> QUAL
    SRC --> DECON
    SRC --> MH
    MODEL --> QUAL
    EVALS --> ITEMS --> KEYS --> DECON
    SRC --> KEYS
    DMODELS --> DECON
    EMB --> SAMP --> KM --> ASG
    EMB --> ASG
    MH --> DEDUP
    DEDUP --> PLAN --> TEXT
    SRC --> TEXT
    DEDUP --> TEXT
    TEXT --> VERIFY
    TOK --> STORE
    ASG --> STORE
    QUAL --> STORE
    DECON --> STORE
    EXACT --> STORE
    VERIFY --> STORE

    subgraph reports["stage reports — one HTML page each, run when the stage finishes (dashed = reads counters + site/sample outputs)"]
        RN["datakit/report/normalize"]
        RT["datakit/report/tokenize"]
        RQ["datakit/report/quality"]
        RD["datakit/report/domain"]
        RC["datakit/report/decontam"]
        RU["datakit/report/dedup"]
        RS["datakit/report/store"]
    end

    SRC -.-> RN
    TOK -.-> RT
    QUAL -.-> RQ
    ASG -.-> RD
    DECON -.-> RC
    DEDUP -.-> RU
    VERIFY -.-> RU
    STORE -.-> RS
```

## Decontamination

The decontamination stages (`marin.datakit.decon`) mark the records that hold a copy of an eval item:

1. The item table holds one row per eval record of the sealed AA, Uncheatable, LMH and pinned-reference
   corpora, with its question, choices, answer and passage. It is built once with
   `python -m experiments.datakit.decontam.items` (cpu and lm_eval extras, `HF_TOKEN`) at
   `datakit/decontam/items/<ITEMS_VERSION>`, and the directory is copied to the same path in each region. A
   required eval that fails to load, or that has another record count than its manifest, fails the build.
2. `datakit/decontam/_keys` chooses each item's key: the 20-character window of its normalized letters and
   digits that the fewest records of a reference sample hold (two shards per source).
3. Per source, three steps. `datakit/decontam/scan/<source>` scans every record for keys (stage 1); records
   over 5,000,000 characters are read in overlapping pieces. `datakit/decontam/score/<source>` scores each
   record–item pair with two fine-tuned mmBERT-base encoders (stage 2, on H100 workers in production).
   `datakit/decontam/<source>` marks a record when its best pair scores at least `CUTOFF` (0.6); a cutoff
   change re-runs only this step.

The attributes have the input's shard names and row order: `id`, `partition_id`, `contaminated`,
`max_score`, and `matched_items`. A sample of flagged records with their excerpts goes to
`outputs/flagged_sample/`. The measurements behind the method are in
[`decontam/encoder/README.md`](decontam/encoder/README.md).

Each region that runs the stages needs the item table and the models under its `MARIN_PREFIX`; a run fails
before its first step when the item table is missing. Score workers sync the `gpu` extra for the CUDA build
of torch. Every `PipelineScale` names its score workers: `GPU_SCORE_WORKERS`, or `CPU_SCORE_WORKERS` on the
GCP cluster, which has no GPUs.

## Evaluation references

The item table requires the nine AA benchmarks and the
`atlas-benchmark-references-v1` supplement: all 210 selected Micro210 tasks,
SWE-bench full/Verified/Lite test splits (2,294/500/300), and 120 long-loop
holdouts. Micro210 protects its selected instances at revision `4564ed08`;
it does not provide full coverage of each upstream benchmark. TaskSpec
references use supplied system/user text; SWE references use problem statements.
Grader code, solutions and image bytes are excluded.

GCS runs read the supplement through `mirror://`. The first item-table build in
a region with missing files fetches them from a Marin bucket with the release
and caches them in the region. The GCS release is available in
`gs://marin-us-west4`. CoreWeave runs read the release from the shared
`s3://marin-us-east-02a/marin` prefix. The item table checks the source pins,
artifact hashes, and record counts before reading the references.

To publish a new supplement version, run
`python -m experiments.datakit.decontam.pinned_references` on a CPU worker with
the `cpu` and `datakit` extras and the publication bucket as `MARIN_PREFIX`.
Use one Marin data bucket for GCS readers and the shared prefix for CoreWeave
readers. Preparation reads the long-loop holdout source using CoreWeave storage
credentials and writes the manifest after all reference files. Then prepare a
new item table (bump `ITEM_BUILDER_REVISION` or the reference version). Existing
marks require an explicit rebuild to use it.

## Testbed samples

Each testbed sample is a tree of already-normalized sources named
`sample_<tokens>_<hash>`. Pass its full root as `--sample-prefix`; the bucket
prefix is not prepended.

`zephyr_benchmark.py` defaults to the Europe sample. The us-central1 copy is
also available for benchmarks that run in us-central1:

| `--sample-prefix` | Approx. size | Region |
| --- | --- | --- |
| `gs://marin-eu-west4/datakit/sample_100b_8ae7a94f` | ~100B tokens | GCP `europe-west4` (default) |
| `gs://marin-us-central1/datakit/sample_100b_8ae7a94f` | ~100B tokens | GCP `us-central1` |

### Create a regional sample

`experiments.datakit.materialize_zephyr_benchmark_sample` creates a benchmark
sample in the region where it will run. It either copies an existing normalized
sample or rebuilds it from the source Hugging Face datasets. Neither mode is
part of the A/B benchmark workflow.

Copying preserves the normalized Parquet payloads and writes destination-local
`NormalizedData` artifacts. Run the job in the destination region, keep
concurrency bounded, and confirm transfer charges before a cross-region copy.
Use a 24 GiB memory request with `--enable-extra-resources`. For a GCS-to-GCS
copy, use GCP credentials that can read the source bucket. Do not use Storage
Transfer Service.

```bash
uv run iris --cluster=marin job run --no-wait \
  --region europe-west4 --memory=24G --disk=5G --cpu=4 --extra=cpu --enable-extra-resources \
  --priority batch \
  -- python -m experiments.datakit.materialize_zephyr_benchmark_sample \
    --mode copy \
    --source-prefix gs://marin-us-central1/datakit/sample_100b_8ae7a94f \
    --destination-prefix gs://marin-eu-west4/datakit/sample_100b_8ae7a94f \
    --max-concurrent 4
```

To copy from the legacy CoreWeave S3 sample instead, replace `--source-prefix`
with `s3://marin-us-east-02a/marin/datakit/sample_100b_8ae7a94f` and submit through the Marin hub for temporary S3 credentials.

Regeneration reads the source names from `--source-prefix`, then runs the source
registry's Hugging Face download and normalization steps before sampling 100B
tokens into the destination. It reads no source Parquet payloads. `--data-prefix`
is the region-local root for raw and normalized intermediate artifacts. The
source prefix must be readable for its artifact metadata; the hub supplies temporary S3 credentials for the legacy sample. Regeneration can produce different
bytes as source revisions or normalization code change.

```bash
uv run iris --cluster=marin job run --no-wait \
  --region europe-west4 --memory=24G --disk=5G --cpu=4 --extra=cpu --enable-extra-resources \
  --priority batch \
  -- python -m experiments.datakit.materialize_zephyr_benchmark_sample \
    --mode regenerate \
    --source-prefix s3://marin-us-east-02a/marin/datakit/sample_100b_8ae7a94f \
    --data-prefix gs://marin-eu-west4 \
    --destination-prefix gs://marin-eu-west4/datakit/sample_100b_8ae7a94f \
    --target-total-tokens-b 100 \
    --max-concurrent 4
```

The original samples remain available under
`s3://marin-us-east-02a/marin/datakit/` in CoreWeave `us-east-02a`:

| `--sample-prefix` | Approx. size |
| --- | --- |
| `s3://marin-us-east-02a/marin/datakit/sample_0.1b_7d7d8fd7` | ~0.1B tokens (default `SAMPLE_PREFIX`) |
| `s3://marin-us-east-02a/marin/datakit/sample_100b_8ae7a94f` | ~100B tokens |
| `s3://marin-us-east-02a/marin/datakit/sample_100b_e273e96d` | ~100B tokens |
| `s3://marin-us-east-02a/marin/datakit/sample_500b_32c52319` | ~500B tokens |
| `s3://marin-us-east-02a/marin/datakit/sample_1t_733c8c5c` | ~1T tokens |

List them with:

```bash
uv run fsutil ls s3://marin-us-east-02a/marin/datakit/
```

## Layout

| Path | What it is |
| --- | --- |
| `reference_pipeline.py` | The DAG builder + CLI (`--mode full\|sample`, `--pool-*`, `--sources`, `--quality-model`) |
| `zephyr_benchmark.py` | GCP-default A/B benchmark over a pre-normalized sample |
| `materialize_zephyr_benchmark_sample.py` | One-time benchmark sample copy or regeneration tool |
| `global_exact_dedup.py` | Sparse co-partitioned exact-duplicate attributes by normalized record ID |
| `cluster/quality/fast_transformer/` | Quality classifier: per-source scoring step + training/calibration |
| `cluster/domain/v0/` | Domain clustering: centroid sampling/training + per-source assignment |
| `embeddings/luxical/` | Luxical-one document embeddings feeding the domain stage |
| `decontam/` | Eval corpus, item table and decontamination policy (the stages live in `marin.datakit.decon`); `encoder/` holds the research that chose the method |
| `store/datakit_store.py` | Shuffle attribute join → compact per-(cluster, quality) Levanter caches |
| `reports/` | Per-stage single-page HTML reports (`common.py` + one module/template per stage) |
| `scripts/` | Manual source triggering and synchronization, tier-2 dataset reproduction, and tier-1 output validation |
| `testbed/` | Sampled-corpus testbed used by the smoke and decon experiments |

## SFT registration receipt

Chat sources use the [chat registration workflow](../../docs/tutorials/add-chat-dataset.md)
and `marin.datakit.sft_sources.all_sft_sources`. Prepare the required eval corpus,
the eval item table (`python -m experiments.datakit.decontam.items`), and the
decontamination models first. The final SFT workflow runs the two-stage key-scan
and encoder-scorer decontamination against the same required Artificial Analysis,
lm-eval, Uncheatable and Atlas-reference item table used by Datakit preparation.
It then removes contaminated conversations and exact token-and-mask duplicates,
and writes the prepared training Parquet.

```bash
uv run python -m experiments.datakit.register_sft --request registration-request.json
uv run python -m experiments.datakit.register_sft --request registration-request.json --run
```

Pass `--score-workers cpu` on clusters without GPUs, and `--keys-path <dir>` to
reuse a pre-built `DeconKeys` directory instead of referencing the full PT
reference corpus.

`SftRegistrationRequest` names the registered source and the exact source ID,
variant ID, repository and revision. It pins the tokenizer-file manifest and
chat template with URI/SHA-256 references. Without `--run`, the command prints
the planned output path. With `--run`, StepRunner builds missing dependencies
and runs the final check. Run beside the bucket holding the source and training
data; a full source registration can read the whole corpus.

The producer writes complete input, chat, text, mark and training file manifests.
The check verifies their file digests and measured row counts. JSONL downloads
are counted as JSON records; Parquet downloads use footer row counts.
The receipt separates downloaded `input_rows` from normalized `chat_rows` and
preserves the producer's `normalization_counters`. Converters can create several
conversations from one source row; these units are not subtracted from each other.
Every conversation removed after chat normalization must be eval-contaminated or
have the same tokens and masks as a retained conversation. The check compares
retained chats with the original messages and compares their tokens and
assistant masks with the pinned tokenizer/template.

Success writes `<printed output>/receipt.json` as
`finestore.sft.SftPreparationReceipt`. A failed check writes no receipt; an
identical retry preserves the original completion time. The receipt pins the
variant's observed content, prepared output, all completed stages, file
manifests and decontamination policy. `training_tokens` and `supervised_tokens`
count only the retained training population.

`decontaminated_against` records `eval_corpus_version`, `items_version`,
`key_width`, `scorer_version`, `cutoff`, `eval_keys_uri`, and the benchmark
names in `aa`, `lm_eval`, `uncheatable`, and `atlas_references`. The lm-eval
list includes every required leaf task covered by the item table. `matched_evals`
counts contaminated conversations once per matching benchmark by mapping each
row's `matched_items` through the key locator table. One conversation can match
several benchmarks. Registration checks coverage against the prepared item table,
the keys/scan/score/mark stage lineage, and the pinned manifests. `eval_manifests`
and `eval_policy_sha256` retain the SHA-256 evidence for the manifests and
matching policy.

The receipt has `status` `clean` when there are zero contaminated drops and
`remediated` when registration removed contaminated conversations. The sum
of `training_rows`, contaminated `dropped_rows`, and `duplicate_dropped_rows`
equals `chat_rows`. A retried registration reuses an existing `receipt.json`
only after `finestore.sft.require_decontamination` re-binds it to the same
dataset variant, revision, and content digest; a changed pin writes no receipt.

Prepare RL-to-SFT conversion as a separate workflow that emits a new dataset
variant and its lineage receipt. Registration consumes that variant; it does
not generate teacher responses or change the parent dataset.

## Running

Submission commands (full and sample mode) live in the `reference_pipeline.py`
module docstring.
