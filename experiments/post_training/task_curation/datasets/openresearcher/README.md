# OpenResearcher offline BM25 environment

The retained research tasks declare the general `machine-tool:v1` provider, which gives them offline
`search` and `get_document` tools over the licensed `OpenResearcher/OpenResearcher-Corpus` release. The
actor image carries the frozen Lucene index and this directory's runtime, so retrieval never leaves the
task machine and no search credential exists at train or eval time.

| Input | Revision | License |
| --- | --- | --- |
| `OpenResearcher/OpenResearcher-Corpus` | `8367703babe6e080899a48782f365c284c32b668` | ODC-By |
| `OpenResearcher/OpenResearcher-Dataset` | `1edca18c5d7c9c105762da4f3c5c2b83855b3c6e` | MIT |

The pin, its two tool definitions and the requirement that serves them live in
[`contract`](contract.py); the general provider that runs this directory's `tool` module inside the
actor machine lives in
[`rolloutengine.harness.machine_tools`](../../../../../lib/rolloutengine/src/rolloutengine/harness/machine_tools.py).
`get_document` is a file-output tool, because one document can exceed the machine's stdout capture limit.

## Served index

The actor image holds the frozen index at `/opt/openresearcher`; its `state.json` repeats the pin
every task declares: the implementation and corpus revisions, the index manifest digest, the
tokenizer revision, and the retrieval budget. A request whose state differs from that file fails
instead of reading the wrong index, and the image digest, not a commit, is what a task pins.

## Serving

`tool` reads one request from stdin and writes one observation to stdout:

```json
{"name": "search", "arguments": {"query": "intimal hyperplasia"}, "state": {…}}
```

`search` answers with five hits of `{"docid", "score", "snippet"}`, where a snippet is the document
body truncated to 512 tokens; `get_document` answers with `{"docid", "text"}` or `null`.

## Rebuilding

`index build` writes a Pyserini `JsonCollection` from the corpus parquet shards, indexes it, checks
the document count, and publishes `bm25/`, `index-manifest.json` and `verification.json`. `index
verify` re-checks a downloaded copy against the sealed manifest and the recorded document count. Run
either inside the retrieval image, which provides Pyserini and the JVM, in a regional Iris CPU job:
the corpus and index must stay in the region that holds them.

## Sandbox constraints

These tasks pin the full-index image, so they need a backend that accepts it as a snapshot and can
serve a tool call from inside the actor machine.
