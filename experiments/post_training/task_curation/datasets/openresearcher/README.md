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
file manifest is `index-manifest.json` beside the `bm25/` directory. The full-index actor image is
built from this directory's recipe: [`runtime.py`](runtime.py) builds the runtime base through the
maintained environment builder from [`RuntimeDockerfile`](RuntimeDockerfile), fetching the runtime
modules from `marin-community/marin` commit
`036cceab31e06844720488fd29e504d479777f05` (archive SHA-256
`461b10db82d9d021123c9f5da4c8790a5e89a1dd55166cc9aff87041289df236`) and the Qwen3-0.6B tokenizer at
`c1899de289a04d12100db370d81485cdf75e47ca`; [`image_context.py`](image_context.py) verifies the index
against the sealed manifest, writes the state below, and layers the index in bounded COPY steps over
the runtime image digest `ghcr.io/marin-community/rl-data-openresearcher@sha256:6ccb79c34d3c1da34c6bd947b9a0206e852b2e00d79b671efade9af1f853e9cb`.
The pinned actor digest is what a task names, so the corpus stays byte-identical while this code is
maintained. The image's state file repeats the pin every task declares:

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

`search` answers with five hits of `{"docid", "score", "snippet"}`, where a snippet is the document
body truncated to 512 tokens; `get_document` answers with `{"docid", "text"}` or `null`. A request
whose state differs from the image's `state.json` fails instead of reading the wrong index.

## Rebuilding

Build the runtime base image from this directory's checked-in recipe (with the environment builder's
`MARIN_PREFIX` and registry login):

```bash
uv run python -m experiments.post_training.task_curation.datasets.openresearcher.runtime \
  --output runtime-artifact.json
```

Download and verify the pinned index, then prepare the indexed actor context over the built runtime
image digest and build/push the final image from its reproducible archive:

```bash
uv run python -m experiments.post_training.task_curation.datasets.openresearcher.image_context \
  --base-image ghcr.io/marin-community/rl-data-openresearcher@sha256:6ccb79c34d3c1da34c6bd947b9a0206e852b2e00d79b671efade9af1f853e9cb \
  --index /scratch/openresearcher/bm25 \
  --manifest /scratch/openresearcher/index-manifest.json \
  --workdir /scratch/openresearcher-image
docker buildx build --platform linux/amd64 --provenance=false --push \
  --tag ghcr.io/marin-community/rl-data-openresearcher:openresearcher-index \
  - < /scratch/openresearcher-image/context.tar.gz
```

`index build` writes a Pyserini `JsonCollection` from the corpus parquet shards, indexes it, checks
the document count, and publishes `bm25/`, `index-manifest.json` and `verification.json`. `index
verify` re-checks a downloaded copy against the sealed manifest and the recorded document count. Run
either inside the retrieval image, which provides Pyserini and the JVM, in a regional Iris CPU job:
the corpus and index must stay in the region that holds them.

## Sandbox constraints

These tasks pin the full-index image, so they need a backend that accepts it as a snapshot and can
serve a tool call from inside the actor machine.
