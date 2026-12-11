# Retained rollout behavior rewards

Each `part-*.jsonl.gz` contains one JSON object per selected rollout. These are
post-hoc behavior judgments, not task-correctness rewards. `summary.json` reports
distributions by series, run and arm, with length bins and coverage. Each run's
`coverage.json` records its frozen source inventory and denominator. Shared
#105/#115 controls are stored once and counted in both series through
`series_memberships`; do not sum the series totals to count distinct records.

The new judge is `zai-org/GLM-5.3-Flash` at revision
`46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, served by vLLM 0.34.0 with upstream
JIT kernel warmup and CUDA-graph defaults, FP8 weights/KV, tensor parallelism 8,
and context 262144. Upstream enables breakable FULL_AND_PIECEWISE CUDA graphs
and selects torch compilation mode NONE in that mode. No eager, compile-disable
or graph opt-out flags are added.
The VerifyIt request uses low reasoning effort and an 8192-token completion
budget. `judge_model` and `judge_model_revision` identify the new judgments;
archived criteria retain their original per-row source provenance.

## Reward and missing scores

The frozen #105 criteria are `looping`, `rambling` and `off_policy`. Added
criteria are `repeated_tools` and `long_stall`. Any flagged criterion gives
`reward = -1`. Otherwise:

`reward = 0.1 + 0.9 * min(generated_tokens / 32768, 1)`.

`generated_tokens` counts sampled assistant tokens, including reasoning and tool
calls, excluding prompt and tool-result tokens. Length is a preference among
clean traces, not evidence of degeneration. The rubric explicitly permits long
productive reasoning and meaningful tool verification.

Missing/malformed verdicts, transport failures, incomplete reconstruction and
inputs beyond 245760 judge tokens or 2000000 characters have `reward = null`
and an `error`. Traces are never shortened to fit. A recorded episode ending at
its generation cap is still a complete observable trace; that ending alone is
not a negative verdict. Filter `reward is not null` for supervised RM examples;
never replace null with a positive label.

## Identity, provenance and reconstruction

- `key`: SHA256 of the sorted JSON encoding of `series`, `run`, `arm`,
  `rollout_id`, `attempt_id`. Use both rollout and attempt identifiers when
  joining native tables. `attempt_id` alone is not unique.
- `source`: exact native FineStore root, commit, conversation indices and HF
  manifest/revision; or retained schema-v7 object URI, ZIP member and record ID.
- `input_sha256`: SHA256 of the complete rendered trace. `decoder_revision`
  pins `marin-community/marin-tokenizer-tools`; `renderer_sha256` identifies
  `trace_input.py` in the pushed code branch. Retain that code revision.
- `categories`: criterion flag, confidence, signal source, evidence hash and
  offset. `evidence_start = -1` means the judge paraphrased its evidence rather
  than quoting a literal substring. Raw task text and judge replies are omitted.
- `archived_105_source`: exact archived judge-row provenance when all three
  original criteria were reused. An archive match also requires exact sampled
  assistant text agreement. Only the two added criteria are then newly judged.
  Invalid or context-elided archived verdicts are excluded. Agreement on reused
  criteria is by construction, not an independent accuracy estimate.
- `base_rubric_sha256`, `rubric_sha256`: frozen prompt and effective reference
  rubric hashes; `judge_input_tokens` includes the estimated request overhead.

Use `sources.reconstruct_trace(row, decoder)` from the recorded renderer code
revision inside an Iris CPU job. It reads the exact source snapshot and checks
the resulting input hash. `judge.judge_spec(scope)` rebuilds the system prompt
and reference; scope is supplement when `archived_105_source` is present.
Original source objects must remain available: the judgments do not duplicate
the traces. No new traces were uploaded to Hugging Face.

Training eligibility can erase a legacy loss mask even when the complete sampled
output survives. A single assistant turn with a matching full prompt/response
boundary is reconstructed from its exact response tokens; a synthetic empty
response placeholder remains incomplete. Fully masked multi-turn traces without
recoverable assistant boundaries remain unscored. `recover_filtered` can replace
previously withheld zero-token rows after a run's source scan completes. It
preserves scored judgments and backs up every superseded shard outside the
canonical result root. The replacement records its actual input and renderer
hashes; the run's coverage receipt is recomputed from the canonical shards.

Run recovery inside the serving cluster after the targeted source scan finishes:

```bash
python -m experiments.post_training.loop_rubric_judge.recover_filtered \
  --input RESULTS --backup AUDIT-ROOT --endpoint ENDPOINT-NAMES \
  --concurrency 64 --run-contains RUN-NAME
```

Keep `AUDIT-ROOT` outside `RESULTS` so canonical readers never ingest the
superseded rows. Repeating recovery skips rows whose sampled tokens have
already been restored.

## Selection, coverage and RM split

Native selection uses the first 16 hex digits of `key` modulo 10, accepting
values below 8. Retained selection uses the first 16 hex digits of `record_id`
under the same rule, frozen in its inventory plan. Smoke runs bypass selection.

Native coverage reports raw attempts separately from rollouts that have
conversations and those with generated assistant tokens. Infrastructure-only
attempts without generated content are not existing generated traces. Retained
coverage uses the deduplicated canonical record inventory, including surviving
ZIP members and standalone records. Empty runs have a null coverage fraction.
Coverage is complete only after the entire frozen run has been scanned.
The summary also reports score fractions against all conversation-bearing native
rollouts and raw attempts. Original raw-attempt counts are unknown for the legacy
retention population and remain null; its denominator is retained canonical records.

`split` is assigned by run: first 16 hex digits of SHA256(run) modulo 5 equals
zero for validation, otherwise train. All traces of a run share the split,
including shared-series rows. Keep this split for RM evaluation. Data is ready
for source reconstruction and scalar regression after filtering null rewards;
no reward model has been trained or evaluated here.
