# SFT new mix

Tracking: [#10788](https://github.com/marin-community/marin/issues/10788).

## Candidate v1 and control

`sources.candidate_sft_sources_v1()` defines the candidate input map for future
materialization. It starts with `all_sft_sources()` and replaces only the four
`nemotron_sft_v3/science_v2/{rqa,so,syn_mcq,vendor}` components. The shared registry
remains the unchanged control. Other source objects, keys, and rough token
weights are preserved. Historical caches and existing training launches are
unchanged.

The v1 science subset is frozen at Hugging Face revision
`1583049c1df02b418e07d14047eb37db9df46eba` in
[open-athena/Nemotron-SFT-Science-v2-GLM-Accepted-2026.11.05](https://huggingface.co/datasets/open-athena/Nemotron-SFT-Science-v2-GLM-Accepted-2026.11.05/tree/1583049c1df02b418e07d14047eb37db9df46eba).
Keep this pin and v1 selection unchanged; future candidate changes get a new
versioned factory. The base registry follows the checkout, so comparisons must
record and use the same code revision for candidate and control.

The dataset is private. Materialization requires Hugging Face credentials with
access to it. Exact serialized text and duplicate rows are retained without
Harmony rendering. The source map normalizes text; it does not consume the
archived token IDs or loss masks directly.

## Selection and provenance

Of 268,164 science rows, 99,453 were accepted: 70,387 unchanged passes and 29,066
approved repairs. The 168,711 excluded rows include holds, failures, reserved
rows, and unprocessed rows; exclusion is not a scientific-error verdict.

The accepted set includes 31,984 model-only audits and 67,469 optional-web audits.
Acceptance does not guarantee factual correctness. The dataset contains the
original records, review evidence, request receipts, and manifest hashes.
It retains NVIDIA attribution and the source's
[CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/) terms;
see the dataset card for attribution and provenance details.

## Later training comparison

This directory defines sources for a future matched-token control and candidate
comparison using the Snowball SFT launcher.

## Decontaminating 10/05-format stores

`decontaminate_1005.py` copies each store of a 10/05-format manifest that has rows
in the drop list of the store scan
([#12820](https://github.com/marin-community/marin/issues/12820)) into a new store
without those conversations, and writes a manifest with the same layout. Every
store must have the same `cache_path` as in the scanned manifest; scan a rebuilt
or added store first.

Print the plan; this reads only the two manifests and the drop list:

```bash
uv run python experiments/sft_new_mix/decontaminate_1005.py --dry-run
```

Copy the stores on Iris and write the manifest:

```bash
uv run iris --cluster=marin job run --no-wait --job-name sft-1005-decontaminate \
  --target-cluster cw-us-east-02a --region US-EAST-02A \
  --cpu 4 --memory 16G --disk 10G --extra cpu --priority interactive \
  -- python experiments/sft_new_mix/decontaminate_1005.py \
  --manifest-output s3://marin-us-east-02a/marin/grug_sft/stores/1005-decontaminated-2026.12.08.json
```

Pass `--manifest` to decontaminate another manifest in this layout, and
`--scanned-manifest` and `--drop-list` when the drop list comes from another scan.

## Updated 10/05 recipe

`mochi_1005_update.py` defines the updated recipe for the 10/05 mix, the 216 stores that
both Snowball and Mochi trained on
([manifest](../grug/moe_hero_ep/hero_sft_stores_2026_09_29.json)). It keeps the 10/05
recipe and changes only the leaves below. Every other leaf is the 10/05 store itself.

| Change | Leaves | Share of 10/05 packed sequences | Source |
| --- | ---: | ---: | --- |
| Drop `nemotron_sft_v3/multilingual_v1` | 17 | 10.26% | [#12674](https://github.com/marin-community/marin/issues/12674) |
| Drop failed Lean proof attempts | 1 | 4.03% | [#13018](https://github.com/marin-community/marin/pull/13018) |
| Drop audited competitive-programming rows | 3 | 11.81% | [#13017](https://github.com/marin-community/marin/pull/13017) |
| Unquote OpenCode prompts, drop empty system turns | 9 | 8.19% | [#11193](https://github.com/marin-community/marin/pull/11193) |
| Drop translation damage in `multilingual_v2` math | 4 | 0.66% | [#12810](https://github.com/marin-community/marin/pull/12810) |
| Add long-context rows (4,049 rows, 519 packed sequences, two passes) | 2 | 0.11% | [#12772](https://github.com/marin-community/marin/issues/12772) |

A fix changes the identity of its leaves' store steps, and the build makes a new store
for each leaf whose identity changed. A fix that is not in the checkout leaves the
identity as it was, so the plan keeps the 10/05 store and reports `fix-absent`. Once
#11193 or #12810 is in the checkout, the same command builds their leaves too.

The plan stops if any other leaf no longer reproduces the identity of its 10/05 store.
Eight 10/05 stores cannot be reproduced from the registry today and are kept as they
are; `KEPT_WITHOUT_IDENTITY` lists them.

The two long-context caches were built outside Datakit and are added as they are. They
hold packed rows with their own loss weights, so the Mochi SFT launcher needs a change
to read them. They sit under a 30-day prefix; copy them to a durable prefix before
training.

Print the plan without storage access:

```bash
uv run python experiments/sft_new_mix/mochi_1005_update.py --dry-run
```

Build the changed leaves with a CPU coordinator on the cluster that holds the 10/05
stores. The job reads private Hugging Face datasets, so it needs `HF_TOKEN`:

```bash
uv run iris --cluster=marin job run --no-wait --job-name sft-1005-update-stores \
  --target-cluster cw-us-east-02a --region US-EAST-02A \
  --cpu 4 --memory 16G --disk 10G --extra cpu --priority interactive \
  -e HF_TOKEN "$HF_TOKEN" \
  -- python experiments/sft_new_mix/mochi_1005_update.py \
    --manifest-output s3://marin-us-east-02a/marin/grug_sft/stores/1005-update-2026.12.08.json
```

The manifest lists every store in the layout of the 10/05 manifest and the two added
caches under `adopted_caches`.
