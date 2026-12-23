# OpenResearcher offline BM25 environment

The `openresearcher-bm25:v1` provider gives a research task offline `search` and `get_document`
tools over the licensed `OpenResearcher/OpenResearcher-Corpus` release. The actor image carries the
frozen Lucene index and this directory's runtime, so retrieval never leaves the task machine and no
search credential exists at train or eval time.

| Input | Revision | License |
| --- | --- | --- |
| `OpenResearcher/OpenResearcher-Corpus` | `8367703babe6e080899a48782f365c284c32b668` | ODC-By |
| `OpenResearcher/OpenResearcher-Dataset` | `1edca18c5d7c9c105762da4f3c5c2b83855b3c6e` | MIT |

The contract, its state and its two tool definitions live in
[`taskcompendium.openresearcher`](../../../../../lib/taskcompendium/src/taskcompendium/openresearcher.py);
the actor image and retrieval state every source that searches this corpus pins live in
[`environment.py`](environment.py); and the rollout-side provider that runs this directory's `tool`
module inside the actor machine lives in
[`rolloutengine.harness.openresearcher`](../../../../../lib/rolloutengine/src/rolloutengine/harness/openresearcher.py).

## Pinned artifacts

| Artifact | Location | Digest |
| --- | --- | --- |
| Corpus (staged parquet) | `s3://marin-us-east-02a/marin/task-curation/download/c24918a0eb6d5916/2026.10.07.1` | `8367703b…` |
| BM25 index (61.5 GB, 14,878,084 documents) | `s3://marin-us-east-02a/marin/rl-data/openresearcher/bm25-index/2026.11.15.1` | manifest `3203f0e6…` |
| Actor image (index at `/opt/openresearcher`, state at `/opt/openresearcher/state.json`) | `ghcr.io/marin-community/rl-data-openresearcher` | `sha256:ff448d3a683247068454eaa67ee7e25e75b5357ee74e80696b5df18d15e016fa` |
| Grader image (runtime without the index) | `ghcr.io/marin-community/rl-data-openresearcher` | `sha256:6ccb79c34d3c1da34c6bd947b9a0206e852b2e00d79b671efade9af1f853e9cb` |

The index build recorded `documents=14878084`, `content_mismatches=0` over the whole corpus, and its
file manifest is `index-manifest.json` beside the `bm25/` directory. The image was built from
repository commit `036cceab…`; the image digest, not the commit, is what a task pins, so the pinned
corpus stays byte-identical while this code is maintained, and the runtime here has since changed how
a snippet is chosen (see [Rebuilding](#rebuilding)).
The image's state file repeats the pin every task declares:

```json
{"implementation_revision": "036cceab31e06844720488fd29e504d479777f05",
 "corpus_revision": "8367703babe6e080899a48782f365c284c32b668",
 "index_manifest_sha256": "3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
 "tokenizer_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
 "top_k": 5, "snippet_max_tokens": 512, "include_get_document": true}
```

## Serving

`tool` reads one request from stdin and writes one observation to stdout:

```json
{"name": "search", "arguments": {"query": "intimal hyperplasia"}, "state": {…}}
```

`search` answers with five hits of `{"docid", "score", "snippet"}`, where a snippet is the passage of
the document that names the most query words within the state's 512-token budget, or the whole body
when it fits; `get_document` answers with `{"docid", "text"}` or `null`. A request whose state differs
from the image's `state.json` fails instead of reading the wrong index.

## Corpus

The served image carries the general web crawl above. A task population that names scientific fields,
medical facts and textbook derivations is better served by a corpus built from releases that cover
those fields, and [`corpus.py`](corpus.py) stages one: each source is pinned by revision, its license
is checked against the repository's license registry before a row is written, and the staged parquet
plus `corpus-manifest.json` and `ATTRIBUTION.txt` carry the whole provenance.

| Source | Revision | License | Documents |
| --- | --- | --- | --- |
| `wikimedia/wikipedia` (`20231101.en`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC-BY-SA-4.0 | 6,407,814 |
| `gfissore/arxiv-abstracts-2021` (title and abstract) | `e4c5fbd4dec8e46a5dc869216fe1c94cc585757a` | CC0-1.0 | 1,999,486 |

The staged corpus is `s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/nemotron-web-search-mcqa/corpus/2026.12.23.2`
(`documents=8407300`, `corpus_sha256=0573db0c…`), and its index is
`s3://…/nemotron-web-search-mcqa/bm25-index/2026.12.23.1` (29.4 GB). It is not yet the corpus an actor
image serves; switching the image is a separate build that must publish a new digest and a new
`index_manifest_sha256`, which every task then pins.

Measured over the web-search MCQA population with this module's own coverage job, the staged corpus
raises keyed distinctive-term support from 1215 of 2929 tasks (41.5%) to 1712 (58.4%) and mean keyed
support from 0.4968 to 0.5976, in a 29.4 GB index instead of 61.5 GB. It does not move discrimination:
the keyed option is the best-supported option in 440 tasks instead of 429, because half of a keyed
option's distinctive terms also occur in its own distractors, so a corpus that carries the key's
vocabulary carries a distractor's too. The same job records which tasks the corpus cannot support, with
a reason per task, in `evidence/unsupported.jsonl`; a converted task carries that bucket as a
`retrieval_support` label so abstention on its final option can be read per bucket.

## Rebuilding

`corpus --output <root>` stages every declared source into `data/*.parquet`, which is the layout
`index build` reads:

```bash
python -m experiments.post_training.task_curation.datasets.openresearcher.corpus \
  --output s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/nemotron-web-search-mcqa/corpus/<VERSION>
```

`index build` writes a Pyserini `JsonCollection` from the corpus parquet shards, indexes it, checks
the document count, and publishes `bm25/`, `index-manifest.json` and `verification.json`. `index
verify` re-checks a downloaded copy against the sealed manifest and the recorded document count. Run
either inside the retrieval image, which provides Pyserini and the JVM, or pass `--runtime` so a
regional Iris CPU job builds the same pinned venv and JVM in its own scratch directory. Either way run
in a regional Iris CPU job: the corpus and index must stay in the region that holds them.

```bash
python -m experiments.post_training.task_curation.datasets.openresearcher.index build \
  --corpus <corpus root> --output <index root> --workdir /scratch/build \
  --documents <count> --threads 32 --runtime /scratch/runtime
```

The snippets `search` returns follow the query into the document: the served state truncates a
document to its first 512 tokens, and a document's opening paragraph is its subject rather than the
fact a question asks about, so a snippet is the passage that names the most query words within the
same budget.

## Sandbox constraints

These tasks pin the full-index image, so they need a backend that accepts it as a snapshot and can
serve a tool call from inside the actor machine.
