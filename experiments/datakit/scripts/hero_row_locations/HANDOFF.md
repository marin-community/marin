# Hero provider row locations, January 2, 2027

[Issue #11999](https://github.com/marin-community/marin/issues/11999) tracks the
metadata release. This checkpoint measures how many selected document occurrences
have verified provider locations. Repeated selections count separately. It covers
16,375,537,909 of 16,378,072,942 occurrences (99.9845%). The text reconstruction
of [cluster 22](../../../../docs/reproducibility/hero-cluster22-handoff.md)
is a separate milestone. Harrier joins and public release remain outstanding.

## What the team can check

Start with the [draft Hugging Face dataset card](dataset/README.md). This
branch contains the code, instructions and receipt pins. The generated
companion files are private and have not been uploaded. The coverage replay
below works with Marin storage access. The single-document check needs only
the pinned code and upstream access.

The campaign workspace holds the draft package in
`scratch/hero-consumer-audit/dataset/`. It contains 359,974 file or archive
member entries across 292 sources, 283 digest-checked recipes, nine adapter
descriptions, 920 examples, the coverage report and the Focus claim table.
Run `shasum -a 256 -c SHA256SUMS` there before transferring it. The SHA-256
of the checksum file is `b2033afedfc072bdaaf3fbcc33376a8acf64ce747fc954a02e7955bfdbb8485a`.

### Verification so far

| Check | Result | Scope |
| --- | --- | --- |
| Frozen selection | 162,535 shard entries agreed with 256 task reports | All 292 source indexes |
| Ledger sample | 25,112,569 positions passed ordering, bounds and bucket checks | One nonempty shard per source |
| Independent clean checkout | 108/108 text IDs matched | Nemotron CC, Regulations and FinePDFs. The reader had to infer file ordering and recipes |
| Direct text | 2,000/2,000 matched | Nemotron Scientific Coding and Generative |
| Structured rendering | 786/786 matched | NuminaMath-1.5, Superior Reasoning, GPT-OSS and SYNTHETIC-1 |
| Bilingual folding | 100/100 matched | FineTranslations, 12 files and 17 clusters |
| Original WARC responses | 6/6 matched | Six small ranges across six clusters |
| Multirow books | 28/28 matched on repeat | 1,904 Biodiversity pages found by candidate search. Cross-file completeness remains open |

The [Cluster 22 handoff](../../../../docs/reproducibility/hero-cluster22-handoff.md)
documents the full 151,474,843-occurrence text replay. The other clusters
have location audits and targeted text checks. The sample choices do not
support an estimate of the corpus-wide text error rate.

### Try a document without private storage

Use the November checkout and environment from the dataset card. Run this
block with its Python interpreter from the repository root. It reads one
35 MB upstream file and prints the expected ID
`000b54ec3dfb2c1494ea693795612bde`.

```python
import hashlib

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import reconstruct_selected_document

path = (
    "datasets/HuggingFaceFW/finetranslations@af3f4ca895450216d4771cdbf3e3b95c5bacaa2a/"
    "data/abk_Cyrl/000_00000.parquet"
)
with HfFileSystem().open(path, "rb") as stream:
    body = stream.read(35_476_828)
if hashlib.sha256(body).hexdigest() != "c3ef86eb6c306c47e08d558d5349a478416164e024a187954b0b1143beb96de9":
    raise ValueError("Upstream file changed")
recipe = _recipe({
    'bare': False,
    'drop_fields': [],
    'id_field': 'id',
    'max_whitespace_run_chars': 128,
    'normalization_sha256': 'f1cb9e48b4b9dd60c66d7a1bb520bf1060124f94c844848eb0c95827aafdc5c4',
    'text_field': 'text',
    'transform': 'finetranslations',
    'transform_sha256': 'aa4f595bdd3d6fe064fa3cec3fe4c59e085cb5445384133fa06e95357c000562',
})
rows = pq.read_table(pa.BufferReader(body)).slice(1157, 1).to_pylist()
print(reconstruct_selected_document(recipe, rows, "000b54ec3dfb2c1494ea693795612bde")["id"])
```

### Before release

1. Decide how to distribute the selection ledgers and locators. A public
   consumer needs an alternative to the private storage references. Review
   upstream terms and the URLs in Focus metadata before sharing.
2. Confirm file order for historical and provider-tree inventories. Exercise
   duplicate bindings across partitions, gated sources and multi-file books.
3. Repeat the clean-checkout audit with the packaged files. Keep denied
   access, unavailable objects, ambiguous origins and text mismatches separate.
   Harrier embeddings remain outside this checkpoint.

## Recompute coverage

From the repository root with Marin dependencies and CoreWeave East read access,
run the [pinned replay](replay_20261214.sh). It reads the frozen selection,
161 locator receipts and the earlier cluster 6, 13 and 22 evidence. It writes
the report to stdout. It does not launch workers or read raw provider corpora.

```bash
bash experiments/datakit/scripts/hero_row_locations/replay_20261214.sh > /tmp/hero-coverage.json
jq '.clusters | to_entries[] | select(.value.target_reached == false)' /tmp/hero-coverage.json
jq '[.clusters[].remaining_by_source | to_entries[]] | group_by(.key) |
    map({source: .[0].key, missing: map(.value) | add}) | sort_by(-.missing)' /tmp/hero-coverage.json
```

[The rollup](all_cluster_coverage.py) checks cluster, source and quality bucket
totals. It takes the larger of overlapping legacy and current counts for each
source in a cluster to avoid double counting. The 99.5% threshold applies
separately to each cluster. All 40 clusters pass. Cluster 13 has the
lowest coverage at 99.9289%. There are 2,535,033 occurrences without verified
locations. See the [dataset README](dataset/README.md) for the difference
between location coverage and sampled text reconstruction.

## HPLT evidence

All 366,134,320 selected HPLT occurrences matched. The join combined 144
original files and 159 files with current coordinates. The final checks on
shards 226 and 642 verified UUID order and exact text across 11,328,436
eligible rows. Current coordinates do not establish historical byte offsets.
See [text verification](hplt_current_text_witness.py),
[coordinate recovery](hplt_current_coordinates.py) and
[partition audit](compact_source_replay.py). Both the join and the independent
audit finished on all 64 workers. The replay includes the sealed receipt
with SHA-256 `4ac341682b7523311ba1eb8e5d298a47efe8c27e7fb56d5cd115fe3f69fd8d73`.

## Completed Common Crawl Focus audit

All 4,573 WAT/CDX pairs passed the metadata audit. The final receipt with
SHA-256 `6ae838e9ddc8e3a99970f51ef5adca538b173ae4e9e2e075566d26c2103133fb`
covers 16,037,273 main occurrences and 7,746,943 alternate claims. The earlier
503s are historical. Six sampled original WARC ranges also passed normalized
text verification. The full text was never downloaded for this audit.
