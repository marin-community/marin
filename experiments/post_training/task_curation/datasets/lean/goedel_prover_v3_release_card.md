# Goedel-Prover-V3 train cohort, whole-file extraction

Task specs converted from `PrincetonPLI/Goedel-Prover-V3-train` at revision
`2205e193110016515f81a5a799e2526910159add`, both `iter1` and `iter2` train splits. Each row is a
proved Lean 4 agent trajectory; the task freezes the theorem statement that sat in `/work/Main.lean`
inside the trajectory's sandbox and grades a reply by Lean 4.34.1 kernel replay.

A task is built only from a pre-edit read that shows the whole file: the sandbox did not cut the
output, and the text agrees with the byte size that an `ls -l` printed for `Main.lean` beforehand.
Partial views (`head`, `sed -n`, a `cat` piped into a reader) and reads with unreadable tool-call
arguments are skipped, so a truncated or reordered header can never become a frozen reference.
Targets declared inside `namespace` blocks are matched by their last name components and frozen
under their fully qualified name.

The cohort holds one task per distinct frozen contract in each split, in upstream order: 1,229 tasks
(501 from `iter1`, 728 from `iter2`). Every reference compiled in the graded image
`ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb`
(Lean 4.34.1, Mathlib v4.34.1) before publication.

- `tasks.parquet` holds one row per task: `id`, `path`, the canonical task spec, its sha256, and an
  empty runtime record.
- Provenance: `PrincetonPLI/Goedel-Prover-V3-train@2205e193`, CC BY-SA 4.0.
- Rebuilt by
  `experiments/post_training/task_curation/datasets/lean/goedel_prover_v3_release.py`, which refuses
  to write a cohort from any other input bytes and verifies the published row count and sha256.
