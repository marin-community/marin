# Mochi loop-judge lane notebook (final state, 2026-12-02)

This is the complete working notebook of the `mochi-loop-detector-replay`
lane (marin-logbooks#103, tracking issue marin#12586), enshrined per the
program close-out directive. Sections §1–§13 closed; the selected judge
(rubric R9+G1, sha256 `23bdcf6ee4f715b9`, GLM-5.3-Flash endpoint-default
sampling, reasoning effort low) passed all four pre-registered bars on the
fresh held-out TEST: recall 0.808 [0.722, 0.872], precision 0.988
[0.936, 0.998], confirmed pass false-flags 0.009 [0.003, 0.026], retest κ
0.777.

The rubric/selection code referenced by the writeup lives one level up, in
`experiments/post_training/loop_judge_sae/` (extraction, SAE training,
post-filter, tests).

## Layout

- `BRIEF.md`, `REPORT.md`, `DESIGN-s1-extension.md`, `STATUS.md` — the
  lane's record documents, in reading order.
- `replay/` — the phase-1 static replay and the §11/§12/§13 machinery:
  - `s11/` — §11 labeler/judge protocol and artifacts (minus raw eval
    dumps).
  - `s12/` — rubric arms, model sweeps, GEPA loops, the §13 test fire and
    its scoring: rubric files (`RUBRIC-*.md` incl. the selected
    `RUBRIC-G1.md`), splits (`split.jsonl`, `gepa_split.jsonl`,
    `test13_rows.jsonl`), labels and adjudications (`labels_v2.jsonl`,
    `adjudicated_v2.jsonl`, `test13_labels.jsonl`,
    `test13_adjudicated.jsonl`, `micro210_labels.jsonl`,
    `micro210_adjudicated.jsonl`), every judge-run output (`arm_*`,
    `defaults_*`, `sweep_*`, `modelarm_*`, `retest_*`, `gepa13_*`,
    `test13_fire_*`), metrics (`*_metrics.json`,
    `rescore_confirmed_ff.json`, `grown_post_filter_*.json`), and the spend
    ledger (`spend_ledger.json`, 447,864,127 prompt tokens cumulative).
  - `s86/` — §6 recall measurement against #86's labeled loops (code and
    labels; the 823 trace zips, retention manifest/ledger and the raw
    trial dump stay out of git).
  - `pkg/`, `pkg86/`, `extensions.py`, `replay.py`, `final_tables.py` —
    the frozen replay package and detector-family code.
- `logbook/site/` — the released public writeup (Marina app
  `e73a564d-39cb-4e9c-8c61-5c6edc49a949`,
  https://public.applets.marina.oa.dev/a/e73a564d-39cb-4e9c-8c61-5c6edc49a949/):
  `applet.toml` plus the built `dist/` (v2, all numbers verified against
  lane records).

## Excluded from git (published to private HF / S3 instead)

Raw trace corpora are not committed: `opencode.log`, `replay/data/`
(the 970-row validation archive — `open-athena/mochi-lr-study-val-traces-20261130`),
`replay/data_micro210/` (`open-athena/mochi-rl-744-shape1-micro210-traces`,
`open-athena/mochi-rl-735-unshaped-micro210-traces`), the serialized SAE
trace corpora (`sae_traces*.jsonl`), the §86 trace zips and their
retention records, and `recall_trials.json`. GLM-5.3-Flash activation
tensors and trained SAEs live in-region at
`s3://marin-rno2a/marin/loop-judge-sae/glm53flash/`.
