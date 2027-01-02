---
pretty_name: Hero pre-training corpus reconstruction metadata
tags:
- reproducibility
- metadata
configs:
- config_name: provider_files
  default: true
  data_files: files.parquet
- config_name: focus_claims
  data_files: focus.parquet
---

# Reconstructing the Hero pre-training corpus

Hero selected **16,378,072,942 document occurrences** across 292 sources and 40 topic clusters in `store_4d2e363d`. This metadata lets you retrieve upstream records and verify the resulting text without rerunning deduplication, classifiers or clustering. Each selected occurrence retains its cluster and quality bucket. Reproducing a training run's sample order also requires its mixture schedule, tokenizer and training configuration.

**Private release candidate.** You can try the example below with the companion files and upstream access. Full replay also requires access to Marin's private selection and locator objects. The companion files alone do not contain the full selection. Upstream access rules and licenses still apply. The Focus table contains original URLs.

| File | Purpose |
| --- | --- |
| `sources.json` | Source names, code revisions, rendering parameters, file order evidence, selection indexes and locator receipts |
| `files.parquet` | Map a source and file index to a pinned provider object or archive member |
| `examples.jsonl` | 920 small replay cases, including page groups and WARC ranges |
| `focus.parquet` | Focus claims with byte ranges, record IDs, URLs, dates and expected content IDs |
| `coverage.json` | Frozen selection pin, current and legacy receipt references, per-cluster counts and gaps |
| `SHA256SUMS` | Checksums of the companion data files |

## Reproduce one document

Download the dataset snapshot at a fixed revision. Set `HERO` to its absolute directory. For this example you need only `sources.json`, `files.parquet` and `examples.jsonl`. Use Python 3.12, Git and uv. The first example uses a 35 MB FineTranslations file. It tests a bilingual fold, physical row lookup and the final text hash.

```bash
git clone --single-branch --branch codex/hero-cluster22-reconstruction https://github.com/marin-community/marin.git hero-text
cd hero-text
git checkout --detach e0856a8720c1be07cb254440730ad88e8fa52812
uv sync --frozen
export PYTHONPATH=.
```

Run this Python block from that checkout with its virtual environment. It prints only the matching ID.

```python
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import reconstruct_selected_document

root = Path(os.environ["HERO"])
with (root / "examples.jsonl").open() as stream:
    case = json.loads(next(stream))
source = case["source"]
spec = json.loads((root / "sources.json").read_text())[source]
file, = pq.read_table(
    root / "files.parquet",
    filters=[("source", "=", source), ("file_index", "=", case["file_index"])],
).to_pylist()
with HfFileSystem().open(file["uri"].removeprefix("hf://"), "rb") as stream:
    body = stream.read(file["size"] + 1)
if len(body) != file["size"] or hashlib.sha256(body).hexdigest() != file["sha256"]:
    raise ValueError("Provider file changed")
table = pq.read_table(pa.BufferReader(body))
if len(table) != file["rows"]:
    raise ValueError("Provider row count changed")
rows = table.take(pa.array(case["file_rows"])).to_pylist()
doc = reconstruct_selected_document(_recipe(spec["recipe"]), rows, case["id"])
print(doc["id"])
```

Expected output is `000b54ec3dfb2c1494ea693795612bde`. The reconstructed document is in `doc["text"]`. For larger files, group requests by file and Parquet row group. Preserve the physical order of rows within each input group.

## Reconstruct a cluster or the full selection

Use two separate Marin checkouts. The [November text code](https://github.com/marin-community/marin/tree/e0856a8720c1be07cb254440730ad88e8fa52812) supplies the recipes. The [December locator code](https://github.com/marin-community/marin/tree/fb6175e694bf9c74c12c5b976597789ab2035509/experiments/datakit/scripts/hero_row_locations) reads receipts and selection ledgers. Fetch the second from branch `codex/hero-all-cluster-locators-20261214` and detach at `fb6175e694bf9c74c12c5b976597789ab2035509`. The December tree rejects 53 of the 150 historical Cluster 22 recipes. Keep the digest checks enabled.

1. **Freeze the requested rows.** Read the `selection_seal` pair in `coverage.json`. For each source, verify the size and SHA-256 of `selection.index.path` against `selection.index` before decompressing the gzip JSON. In the December checkout, use `compact_selection_keys.load_source_index(uri, sha256, source)` and `read_ledger(shard)` from the locator package. Read the ledger at each shard's `output`. Verify the marker and counts before filtering by `cluster_id` or `quality_bucket`. For a full replay, include all buckets in clusters 0 through 39.
2. **Keep an occurrence key.** Enumerate the source index's `shards` array from zero. Its position is `ledger_index`. The shard's own `index` is a different, global number. Use the tuple `(source, ledger_index, normalized_row)` as the key and retain the 16-byte `id`, cluster and bucket. The normalized row is a position in the original normalized shard, so look it up by value in the filtered ledger. Never index the ledger array by that number.
3. **Find candidate coordinates.** For every `receipts` entry, download `uri` and check the exact JSON bytes against `sha256`. Verify the selection seal, source and source index in `binding`. For compact receipts read each `partitions[].locators` Parquet using its path, size and hash. Match the occurrence key, ID, cluster and bucket. Keep `provider_uuid`, `is_main`, `file_index` and `file_row`. Some sources use custom evidence, including Focus below. Inspect the receipt schema before assuming it has compact partitions.
4. **Resolve the input.** Look up `(source, file_index)` in `files.parquet`. Use the exact URI, revision and member. Check available byte sizes, SHA-256, ETags and physical row counts. A null field means that check is unavailable. Never sort a fresh provider listing to assign ordinals. FinePDFs English includes the test split at index zero. Read zero-based physical rows before filtering, rendering, batching or deduplication. For JSONL, count records in the decompressed stream. For archive members, use the member's coordinate system. Preserve the exact grouping required by the source.
5. **Render and verify.** For the 283 entries with `recipe`, pass the complete recipe to the November code as in the example. The nine `adapter` entries specify a code path, file digest, entry point, instructions and frozen parameters. Verify the source file at `commit`, apply its transformation, discard empty text and use `marin.datakit.normalize._make_normalize_fn` followed by `_make_whitespace_compactor` with the recorded parameters. Check the normalizer file digest too. A provider row can emit zero or many documents. Require exactly one matching output for an input group.
6. **Reconcile across partitions.** Combine all candidate partitions for an occurrence before deciding it is missing. A main binding and its alternates can land in different partitions. Repeated receipts can describe the same match. Record all verified origins separately. If several produce identical text, emit it once for the occurrence and preserve the ambiguity. Quarantine conflicting text, orphan alternates and unresolved rows. If two selected occurrences share an ID, emit both. Count occurrences from the ledger, never from the number of physical witnesses.
7. **Check the result.** Recompute each ID as the 32-character lowercase hexadecimal XXH3-128 of the final UTF-8 text. Use `bytes.hex()` for binary ledger IDs. Keep `source_id` and provider UUIDs separate. For each source, cluster and quality bucket, require that verified plus unresolved occurrences equal `selection.quality_counts_by_cluster`. Require no extra or repeated occurrence keys. For an audit, retain only keys, digests, provenance and errors. Discard text after comparison.

### File order and fallback

The `order` field describes the evidence behind each list. `receipt` uses a matching carrier or projection inventory digest. `signed_inventory`, `projection_plan`, `carrier` and `replacement` identify separate inventories or a later snapshot. Check those against the relevant projection and file pins. `warc`, `member`, `archive` and `document_list` use source-specific coordinates. `private_carrier` requires Marin's restricted cache.

Treat `historical` and `provider_tree` as search inventories. Their file indices alone do not certify the order of a later projection. Check file identity before using a row directly. Where that fails, search by stable provider ID or recompute normalized hashes against the requested ledger IDs. For a scan, import `normalized_provider_documents` from the same module as `reconstruct_selected_document`. Iterate over `normalized_provider_documents(_recipe(spec["recipe"]), provider_rows)` for each complete input group and join the emitted IDs to the requested ledger rows. The single-document helper raises on a nonmatch, which is normal during a scan. Scan each file once for all requested clusters. Preserve all matching coordinates and record any replacement revision separately. If inputs are unavailable, report the gap.

Only 117 sources have all-cluster receipt entries. For the others, consult `legacy_coverage` for clusters 6 and 13 and `legacy_catalogues` for cluster 22. Verify the older selection and remap by normalized shard path, row and ID before reuse. The December module `all_cluster_coverage.py` checks counts and selection scope. Aggregate counts cannot supply row addresses. Use the search procedure when only totals survive.

### Source-specific cases

- **FineTranslations** folds both sides of a single row before normalization. **Institutional Books** uses the ordered page list within a row. **Biodiversity** needs all pages of one `item_id`, potentially across files. Sort by the provider's padded `page_num`, reject ties and pass the complete group to the stitcher. The examples contain only sampled page groups.
- **Penfever and chat data** require the pinned teacher, cohort, task and message renderer. Preserve the complete `penfever_dataset` object. Some inputs are filtered. Plain concatenation changes the ID.
- **Stack v3** uses a replacement snapshot. A matching hash verifies content without establishing the historical row. **HPLT** uses a mixture of original and recovered coordinates. For changed files verify eligible UUID order and normalized text at the current line. A shared advertised MD5 alone cannot identify the bytes.
- **Software Heritage** file indices refer to the pinned private Nemotron Code carriers. Verify both Git blob and plain SHA-1 identities before rendering. A match cannot uniquely identify the original repository occurrence. **MASSIVE** uses named tar members. **GHALogs** needs the nested archive, log member and chunk identity. **DOCX** needs the provider's extracted text associated with the listed document.
- **Focus Crawl** uses `focus.parquet` directly. Use `("common-crawl-focus-2026-22", selector_shard, normalized_row)` as the occurrence key. Here `selector_shard` is the source ledger position, `canonical_id` is the content ID and `witness_row` describes the physical candidate. Join `warc_index` to the Focus file index. The table has 16,037,273 main claims and 7,746,943 alternate claims. Group before counting.

For Focus, request exactly the inclusive range `offset_bytes` through `offset_bytes + length_bytes - 1` with identity encoding and the recorded ETag in `If-Match`. Require HTTP 206, exact Content-Range including archive size, ETag and body length. Stop if the server sends the full archive. Decode the gzip member with warcio and compare its WARC-Date header to `warc_date` yourself. The extractor checks the UUID, URL and normalized ID. Use the December module `experiments.datakit.store.focus_provider_replay` with `FocusTarget(record_id, url, canonical_id.hex())` and `extract_focus_warc_record`. Pass the archive path without the host or leading slash. Use `focus_html_extractor(justext_revision=JUSTEXT_REVISION)` with `JUSTEXT_REVISION` from `experiments.datakit.scripts.metadata_focus_provider`. Pass the original compressed bytes as the first argument and the extractor as `extract_html`. Use the returned text directly.

Use an isolated environment for the Focus dependencies. The model was serialized under scikit-learn 1.5.1 and the replay used 1.8.0. The six sample hashes matched despite the version warning.

```bash
uv pip install --python .venv/bin/python warcio==1.7.5 scikit-learn==1.8.0 numpy==2.3.5 lxml==6.1.3 scipy==1.18.1 joblib==1.6.0 threadpoolctl==3.7.0 rapidfuzz==3.14.6 lxml_html_clean==0.4.6 cloudpickle==3.1.2 resiliparse==0.17.2 'jusText @ git+https://github.com/XenonMolecule/jusText.git@20d27c00ebfbe927f86281933da687d3e636cba3'
export JUSTEXT_MODEL=sklearn JUSTEXT_NO_DOWNLOAD=1 PYTHONPATH=.
```

## What has been verified

The frozen selection contains 16,378,072,942 occurrences. The audited location count is **16,375,537,909 (99.9845%)**, leaving **2,535,033** unresolved. All 40 clusters exceed 99.5% location coverage. The rollup takes the strongest compatible count where evidence overlaps. It does not establish that every upstream byte remains available.

The examples cover 786 selected coordinates from NuminaMath-1.5, Superior Reasoning, GPT-OSS rollouts and SYNTHETIC-1, 100 bilingual FineTranslations rows, and six Focus ranges. All 892 matched. Another 28 Biodiversity groups matched on replay after a candidate search covering 1,904 pages in those groups. That search does not prove cross-file completeness. These deliberately bounded samples do not estimate the corpus-wide error rate.

Access can change. The audit encountered a gated daVinci env-native file and could not resolve the Penfever llm-verifier-freelancer repository live. Its recorded commit and file pin remain in the inventory. Track denied access separately from missing data and hash mismatches.
