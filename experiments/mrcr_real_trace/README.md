# MRCR real-trace retrospective and interleaved SFT rows (#643, #12772)

Builds long-context recall rows from **real** SFT conversations. Every new string in a kept row comes from
`glm-5.3` or `deepseek-v4.1-flash` on the six pinned cw-rno2a relays; no other model writes training text.

## Modes

- **A, retrospective.** One real IF-chat v3 conversation of 8k-60k tokens (after old think spans are stripped);
  SWE/terminal and opencode traces were dropped after the blinded smoke reviews. The proposer
  writes one natural user follow-up about the early 40% of the conversation. The query must be at least 4k
  tokens after the source turn.
- **B, interleaved.** A real thread A (its first 2-3 exchanges), then unrelated real conversations as fillers
  (10k-60k tokens, total under 65k), then a proposed follow-up about thread A. Fillers are used once.

## Per item (worker.py)

1. Proposer (GLM or DeepSeek, alternating) writes the follow-up and cites the source turn. Each item gets a
   sampled style hint, and stock openers ("Quick one", "Going back to", ...) are banned.
2. Solver (the other model) sees only the conversation plus the follow-up. Its native reasoning field is stored
   as `reasoning_content` and its reply as `content`. No think tags are written into text; Marin's chat
   template renders `reasoning_content` as `<|start_think|>...<|end_think|>` (tested).
3. Judge (the proposer's model) requires all of: no_leak, requires_early, unambiguous, faithful (no invented
   rationale), complete, natural.
4. Tail check: the solver answers again from only the last third; the judge drops the row if that answer is
   just as good.
5. MRCR 13-word and template decontamination over every message, including reasoning.

Deterministic code only selects rows, stitches Mode B, checks that the source turn is early and non-system,
and measures token distances. The relays reject role `tool` without a structured `tool_call_id`, so the
solver sees tool output as a `[Tool output]` user turn; stored rows keep the real `tool` role.

## Training note

Only the final assistant turn is new. Rows carry `supervised_message_index`, `loss_mode: final_assistant_only` and
`chat_template_kwargs`; `sft_rows.render_final_only` builds a prebuilt cache row (`PrebuiltLmDatasetFormat` with
`loss_weights`). The default chat format would train every assistant turn and must not be used.

## Files

- `pool.py`: local, read-only sampler from the pinned V10.2 release catalog (length-prefiltered random rows).
- `screen_pool.py`: drops pool rows (all buckets) that the decontamination guard vetoes, before packing.
- `sft_rows.py`: final-assistant-only prebuilt rendering (`input_ids`, `loss_weights`), V10.2 row layout.
- `build_cache.py`: kept rows to a Levanter document cache plus receipt; (the V10.3 IF filter runs on raw rows in pool.select_row).
- `worker.py`: generation and checks. `job.py`: resumable entry (per-item `xb` writes, `DONE.json`).
- `transport.py`: downloads and hash-verifies the base packet (tokenizer, decontamination index) and the trace packet.
- `pack.py`, `submit.py`: packet assembly; plan, preflight, staging and one-time submit behind receipts.
- `test_real_trace.py`: template rendering, drop paths, Mode B layout, staged layout up to the first relay call,
  resume and DONE.

## Prototype yields (local, 2026-12-02)

v2 on polecat's candidates: A 10/15, B-proposed 8/12 (B with the real next turn kept 2/12 and is dropped).
