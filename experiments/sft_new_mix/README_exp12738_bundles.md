# Bundle 1 SFT stores (experiment 12738)

**This is not the production Mochi SFT recipe.** The Mochi SFT presets are in
`experiments/post_training/mochi_sft.py`. Use the stores described here only in a run whose config names
their manifest.

Tracking: [#12738](https://github.com/marin-community/marin/issues/12738) (SFT data pathologies) and
[#13158](https://github.com/marin-community/marin/issues/13158) (Mochi SFT bundles and their evals).

## What it is

`exp12738_mochi_sft_stores.py` builds the SFT stores of **Bundle 1**. It starts from the 10/05 mix, the 216
Levanter stores that Snowball and Mochi trained on
([manifest](../grug/moe_hero_ep/hero_sft_stores_2026_09_29.json)), and:

- drops the 17 `nemotron_sft_v3/multilingual_v1` leaves
  ([#12674](https://github.com/marin-community/marin/issues/12674));
- rebuilds the leaves whose sources carry a data fix:
  - failed Lean proof attempts dropped ([#13018](https://github.com/marin-community/marin/pull/13018));
  - failing competitive-programming rows dropped ([#13017](https://github.com/marin-community/marin/pull/13017));
  - OpenCode prompts unquoted and empty system turns dropped
    ([#11193](https://github.com/marin-community/marin/pull/11193));
  - Open-SWE v1.2 trace fixes ([#10881](https://github.com/marin-community/marin/pull/10881));
  - translation damage dropped from `multilingual_v2` math
    ([#12810](https://github.com/marin-community/marin/pull/12810));
- keeps every other 10/05 store as it is.

The result is 199 stores. The module docstring explains how it chooses each leaf.

## Bundles

[#13158](https://github.com/marin-community/marin/issues/13158) names the Mochi SFT runs that use these stores:

- **Bundle 1:** the 199 stores built here, with unfiltered Harrier replay and 10× bank-only Muon-H.
- **Bundle 2:** Bundle 1's stores without `nemotron_sft_v3/science_v2/vendor`
  ([#12846](https://github.com/marin-community/marin/issues/12846)), decontaminated
  ([#12820](https://github.com/marin-community/marin/issues/12820)), with filtered Harrier replay
  ([#12673](https://github.com/marin-community/marin/issues/12673)).

This script builds only Bundle 1's stores. Bundle 2's changes, and the MRCR data added in later runs
([#12772](https://github.com/marin-community/marin/issues/12772)), are built elsewhere.

## Run

Print the plan. This needs no storage access:

```bash
uv run python experiments/sft_new_mix/exp12738_mochi_sft_stores.py --dry-run
```

Build the changed leaves and write the store manifest. Use a CPU coordinator on the cluster that holds the
10/05 stores. The job reads private Hugging Face datasets. Iris sends the submitter's `HF_TOKEN` to the
job as a secret file. The build stops if a fix in the recipe is missing from the checkout. Write the
manifest to a new path; do not overwrite an existing manifest.

```bash
uv run iris --cluster=marin job run --no-wait --job-name sft-1005-update-stores \
  --target-cluster cw-us-east-02a --region US-EAST-02A \
  --cpu 4 --memory 16G --disk 10G --enable-extra-resources --extra cpu --priority interactive \
  -e MARIN_PREFIX s3://marin-us-east-02a/marin \
  -- python experiments/sft_new_mix/exp12738_mochi_sft_stores.py \
    --manifest-output s3://marin-us-east-02a/marin/grug_sft/stores/1005-update-2026.12.08.json
```

## Notes

- Six 10/05 stores cannot be rebuilt from the current registry under their 10/05 identity, so the script
  keeps them as they are.
- New stores use the CoreWeave copy of the tokenizer. The 10/05 stores used the GCS copy.
- The MRCR long-context rows are not in these stores.
