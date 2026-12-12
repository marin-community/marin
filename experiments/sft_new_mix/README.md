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

### Scanning rebuilt stores

`scan_sft_stores.py` is the store scan. After a manifest update, it scans only
the stores whose `cache_path` changed and joins the result with the earlier drop
list. `$SCAN` is a directory for the scan output; `$REFERENCE` is the parquet
file of evaluation records that the earlier scan used.

```bash
OLD=experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json
SCRIPT=experiments/sft_new_mix/scan_sft_stores.py
python $SCRIPT index --reference $REFERENCE --index $SCAN/index.npz
python $SCRIPT scan --manifest $NEW --rebuilt-since $OLD --index $SCAN/index.npz \
  --output-dir $SCAN/chunks --workers 128
python $SCRIPT collect --manifest $NEW --rebuilt-since $OLD --output-dir $SCAN/chunks \
  --destination $SCAN/collected
python $SCRIPT drop-list --manifest $NEW --scan $SCAN/collected --reference $REFERENCE \
  --earlier-manifest $OLD --earlier-drop-list <earlier drop list> --output $SCAN/drop_list.parquet
```

Run the commands in one Iris job on the cluster that holds the stores. Then run
`decontaminate_1005.py` with `--manifest $NEW --scanned-manifest $NEW
--drop-list $SCAN/drop_list.parquet`.
