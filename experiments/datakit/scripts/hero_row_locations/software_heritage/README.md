# Software Heritage row locations

The replay resolves frozen Nemotron Code v1 and v2 content occurrences to the pinned Marin cache of original Software Heritage bytes. An ordinal identifies a row in a cached carrier Parquet file. The Git blob SHA-1 and plain SHA-1 identify the original bytes, while the historical repository occurrence remains unknown.

Use the frozen cluster selection directory with its seal, summary, selection inputs, and inventory. Supply a digest-verified historical run config with complete original-byte audits for every carrier file. For v1, the audit also supplies the exact present-but-empty exclusions. The historical Cluster 22 selected rows are independent of the new run's target selection.

```bash
module=experiments.datakit.scripts.hero_row_locations.software_heritage.replay
uv run --no-sync python -m "$module" plan \
  --selection-dir "$selection_dir" --selection-seal "$selection_seal_uri" \
  --selection-sha256 "$selection_digest" \
  --history "$carrier_history_config" --history-sha256 "$carrier_history_digest" \
  --output "$private_us_east_02a_output" --key-tasks "$key_tasks" --scan-tasks "$scan_tasks" \
  --plan "$plan_path"
```

Use the same plan bytes, plan digest, and replay code for all stages. Run the stages in order and verify that each preceding Iris job succeeded before advancing. The two parallel stages require the exact number of replicas recorded in the plan.

| Stage | Replicas | Verified output |
| --- | --- | --- |
| `keys` | `key_tasks` | One occurrence-to-blob binding per selected normalized row |
| `seal-keys` | 1 | Full selection and quality reconciliation, distinct blob filter |
| `scan` | `scan_tasks` | One digest-bound witness table per original carrier file |
| `audit` | 1 | Full-index or partial receipt and all referenced Parquet readbacks |

```bash
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --no-wait \
  --job-name "$job_name" --priority batch --replicas "$replicas" \
  --cpu "$cpus_per_replica" --memory "$memory_per_replica" --disk 16GB \
  --enable-extra-resources --timeout 7200 --max-retries 0 \
  --sync-package marin-core --sync-package marin-dupekit --extra cpu \
  --secret-behavior isolate --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET \
  -- env PYTHONPATH=. python -m "$module" "$stage" --plan "$plan_path" --plan-sha256 "$plan_digest"
```

Include the plan in the workspace bundle and pass its bundle-relative path. The commands above expect CoreWeave storage credentials in the submitter environment. The Cluster 13 run used 2 CPUs and 8 GB per parallel replica and 4 CPUs and 24 GB for each single-replica stage.

The `selection/task=*/selection.parquet` payloads referenced by the task markers carry the ledger index, normalized row, quality bucket, canonical ID and Git blob SHA-1. Join against the final receipt's `carrier_index` by Git blob SHA-1. Use `provider_files[file_index].path` in the plan and the zero-based `file_row` for the physical lookup. Every matching row is retained, including alternate copies of a blob. The audit counts each frozen occurrence once regardless of the number of physical witnesses. A partial receipt names a digest-bound table of unresolved occurrences. A full receipt can be passed to the shared coverage command.
