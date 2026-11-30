# SFT replay mappers

Row-provenance release tooling for
`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05-sft-replay`, rebuilt from
the snowball-replay method spec (`open-athena/snowball-replay` @ `253c2775`,
REFERENCE.md).

The SFT lineage per source is:

```text
download_hf_step (pinned revision)      raw/<name>_<hash>
  → processed-chat transform             processed-chat/<name>_<hash>
  → normalize_chat_step                  normalized-chat/<name>_<hash>
  → render_chat_step                     rendered/sft/<name>_<hash>
  → normalize_step                       normalized/sft/<name>_<hash>
  → tokenize_attributes_step             datakit/tokenize/sft/<name>_<hash>
  → build_levanter_store_step            datakit/levanter-store/sft/<name>_<hash>
```

All steps hash-address their outputs, so every artifact path is recoverable
from the step `name` + `hash_attrs` + dependency hashes, exactly as the
launcher pinned them (launcher commit `ce7c77abcb0ada792cd6d76ba3d80db74c33a859`).

Join backbone: `normalized-chat` shards carry `id` (xxh3-128 of the normalized
messages + chat-template kwargs) and `source_id` (the upstream identifier when
the adapter preserved one; otherwise the processed-chat document id, which is
the SHA-256 of the serialized source messages). Tokenize shards carry the same
`id` and are co-partitioned with them, which ties store rows back to source
rows without reading tokens.

## Modules

- `sft_replay_sources.py` + `sft_replay_inventory.json` — stage 1: every
  allocation key of the 2026.10.05 SFT mix resolved to its download origin
  (HF repo, revision, files glob, upstream id field, transform) and
  classified. 216 sources: 77 direct, 7 owned_derivative,
  132 transform_mapper_needed, 0 private_origin, 0 no_hf_origin.
- `selection_index.py` — stage 2: per-source selection index from the
  tokenized stores (one row per packed example), plus the replayed
  deterministic one-epoch block sampler.
- `hf_row_spans.py` — stage 3: exact DuckDB join from selection IDs to
  upstream `(data_file, row_index)` at the pinned revision.
- `hf_row_partition.py` — stage 3 for oversized sources: hash-partitioned,
  resumable three-stage join.

Private inventories and join intermediates stay in the source region and are
deleted after release.
