# `experiments.lce_synth` — synthetic long-context instruction generators

Component C of the long-context-extension (LCE) mix: procedurally generated 32k–1M-token
conversations whose answers are short, exactly derivable, and verified at build time. Design:
`research/generator-design.md`; contamination rules: `research/contamination-policy.md`; the
codebase survey behind the design: `research/generator-survey.md` (lane directory
`~/Documents/experiments/active/longctx-synth-gen`).

## Families

| Family | Skill | Sub-families |
| --- | --- | --- |
| `instance_recall` | multi-turn instance recall (MRCR-shaped) | ordinal recall, near-duplicate, ordering, ignore-instruction, subsequence |
| `state_tracking` | multi-hop variable and state tracking | final value, value at revision, derived at revision, threshold state |
| `aggregation` | counting/summing/extremum across a document | count above, sum, max record |
| `doc_qa` | long-document QA with short answers | field lookup, max entry, count above |
| `structure_queries` | latent structure queries over relations | reachability, closure size, set intersection, set difference |

## Guarantees

- **Deterministic.** Every sample is a pure function of `(seed, family, bucket, split, index)`;
  the sample id is a hash of its manifest.
- **Mechanically verifiable.** The answer is recomputed from the sample's derivation record and
  compared; quoted answers must be generator-authored needle spans; the anti-hallucination prefix
  must not appear in the haystack; questions may not leak positions; answers are capped (512 tokens,
  or 96 for non-quote families); a style gate bans MRCR's creative-writing registers.
- **Decontaminated.** Frozen token-level 13-gram manifests for MRCR, LongBench v2, AA-LCR and the
  RULER template set; any surviving hit in generator text fails the build.
- **Regions.** Generation, tokenization and the manifests run in region; nothing large crosses a
  workstation.

## Usage

```bash
# 1. freeze eval decontamination manifests (in region)
python -m experiments.lce_synth decon --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version>

# 2. build the shards (~1000 samples per family across 32k/64k/128k/256k/1M)
python -m experiments.lce_synth generate --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version> \
    --samples-per-family 1000 --workers 24

# 3. reprint a stored run from the job log
python -m experiments.lce_synth report --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version>
```

Useful flags: `--families`, `--buckets`, `--scale`, `--split`, `--no-natural` (generated haystack),
`--no-decon` (local experiments only).

Outputs under `<prefix>`: `data/<family>/<bucket>/<split>-<shard>.parquet` (messages, answer, and a
JSON manifest per row), `summary.json`, `SUMMARY.md`, `PREVIEWS.md`.

## Tests

```bash
uv run pytest experiments/lce_synth
```

They cover every family and sub-family, determinism, tamper rejection, band placement independent of
instance ordinal, split disjointness, the style gate, namespace protection and the decontamination
hashing.
