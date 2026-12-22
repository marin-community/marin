# `experiments.lce_synth` — synthetic long-context instruction generators

Component C of the long-context-extension (LCE) mix: procedurally generated 32k–1M-token
conversations whose answers are short, exactly derivable, and verified at build time. Nothing here
reads eval data at generation time; the eval corpora are touched only to freeze decontamination
manifests.

## Families

| Family | Skill | Sub-families |
| --- | --- | --- |
| `instance_recall` | multi-turn instance recall (MRCR-shaped) | ordinal recall, near-duplicate, ordering, ignore-instruction, subsequence |
| `state_tracking` | multi-hop variable and state tracking | final value, value at revision, derived at revision, threshold state |
| `aggregation` | counting/summing/extremum across a document | count above, sum, max record |
| `doc_qa` | long-document QA with short answers | field lookup, max entry, count above |
| `structure_queries` | latent structure queries over relations | reachability, closure size, set intersection, set difference |

The component-C weights and band budgets are policy in `build.py` (`FAMILY_WEIGHTS`, `BAND_TOKENS`)
and mirror the LCE mix proposal (marin-logbooks#162). Counting, ordering and structure answers are integers, booleans
or short id lists; every answer stops.

## Guarantees

- **Deterministic.** Every sample is a pure function of `(seed, family, bucket, split, index)`;
  the sample id is a hash of its manifest. Cells are built in chunks, but the seed depends on the
  cell-wide index, so a chunk boundary never changes a sample.
- **Mechanically verifiable.** The answer is recomputed from the sample's derivation record and
  compared; quoted answers must be generator-authored needle spans; the anti-hallucination prefix
  must not appear in the haystack; questions may not leak positions; answers are capped (512 tokens
  for quoted or referenced spans, 96 for counts, booleans and id lists); a style gate bans MRCR's
  creative-writing registers.
- **Decontaminated.** Frozen token-level 13-gram manifests for MRCR, LongBench v2, AA-LCR and the
  RULER template set; any surviving hit in generator text fails the build. A production run reuses
  the frozen manifests and records their prefix in its manifest.
- **Regions.** Generation, tokenization and the manifests run in region; nothing large crosses a
  workstation.

## Usage

```bash
# 1. freeze eval decontamination manifests once (in region)
python -m experiments.lce_synth decon --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version>

# 2. one component-C job per length band; every chunk is written and stats-marked independently,
#    so a retried job resumes the chunks a previous attempt finished
python -m experiments.lce_synth generate --plan component-c \
    --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-<date> \
    --buckets 32768 --decon-prefix <frozen decon prefix> --git-sha <commit> --resume

# 3. assemble the run manifest from every cell and check parity
python -m experiments.lce_synth aggregate --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-<date>

# 4. reprint the stored run manifest from the job log
python -m experiments.lce_synth report --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-<date>
```

The `smoke` plan (the default) builds a small ad-hoc sample: `--samples-per-family`, `--scale`,
`--buckets` and `--families` select it. `--no-natural` uses generated haystacks, `--no-decon` skips
the shingle check (local experiments only), `--chunk-tokens` sets the size of a written chunk.

Production haystacks: the 256k band reads `dolma3_longmino_marin/256k-512k` and `512k-1M` (Longmino,
`odc-by`); shorter bands read the ranked per-source caches (`institutional_books` first). Only
`doc_qa` uses natural text; every other family renders generated operational records as filler.

Outputs under `<prefix>`:

- `data/<family>/<bucket>/<split>-<family>-<bucket>-<chunk>.parquet` — one row per sample:
  `messages` (chat turns), `answer`, `question`, and the per-sample JSON `manifest`.
- `data/<family>/<bucket>/<split>-<family>-<bucket>-<chunk>.stats.json` — chunk stats and the
  parquet path; this sidecar is the commit marker `--resume` looks for.
- `cells/<family>/<bucket>/manifest.json` — the durable per-family, per-band manifest: planned
  versus written tokens, samples, sub-families, chunk list with index offsets, decontamination
  result, haystack sources, generator commit.
- `runs/<run name>/{summary.json,SUMMARY.md,PREVIEWS.md}` — one job's own record.
- `SUMMARY.json` and `SUMMARY.md` at the prefix root, written by `aggregate`: exact token and answer
  distributions per cell, token parity against the plan, duplicate counts, and the decon manifest set.
  The mix lane polls `SUMMARY.json` as the completion marker.

## Tests

```bash
uv run pytest experiments/lce_synth
```

They cover every family and sub-family, determinism, derivation from the serialized manifest, tamper
and needle-span rejection, band placement independent of instance ordinal, template ids, split
disjointness, the style gate, the decontamination hashing, the component plan and chunk tiling, and
the Longmino haystack switch.
