# Policy Governance

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

This page defines Marin's rules for benchmark contamination hygiene, baseline selection, and public score reporting across evaluation policies.

## In-Distribution vs. Out-of-Distribution Benchmarks

### In-Distribution (ID)

- **We will:** deduplicate against SFT training data, inspect model scores during development, and remove or modify ID benchmarks that are broken or contaminated (documenting every modification in the benchmark family page and policy changelog).
- **We may:** build synthetic RL tasks inspired by general capabilities measured by ID benchmarks.
- **We will not:** train on teacher rollouts from evaluation questions, use ID evaluation prompts directly as RL training data, or modify ID benchmarks to favor Marin models.

### Out-of-Distribution (OOD)

- **We will:** deduplicate against raw SFT data, inspect dataset metadata (size, domain, licensing), and evaluate baseline models on OOD suites.
- **We may:** evaluate frozen release candidates on OOD benchmarks.
- **We will not:** inspect individual OOD questions, inspect Marin model scores on OOD benchmarks before the model is frozen, derive synthetic tasks from OOD questions, or modify OOD evaluations.

## Baseline Selection

Baseline cohorts are chosen per policy release to represent open-weight and open-source peer models around the target Marin model's weight class and capability tier. Every Hugging Face baseline in a policy must pin immutable commit SHAs for both weights and tokenizer (enforced by `validate_policy` in `experiments/evaluation/policy/schema.py`); object-store checkpoints are pinned by content digest at plan time. Where hardware constraints require a quantized checkpoint, the exact quantized repository and commit are recorded in the model's catalog page.

## Reporting Standards

- **Reasoning settings:** Report every baseline's effective reasoning setting (thinking-on, agent, and thinking-off). Never label a model that cannot disable reasoning—or one that ignores `/nothink`—as non-thinking on thinking-off benchmarks; state the actual template setting run.
- **Token usage:** Report mean output tokens per item alongside scores so differences in inference-time reasoning compute remain visible.
- **Reply caps and harnesses:** Name each agent evaluation's harness and state policy-level reply caps explicitly when they fall below the output budgets reported by model developers.
- **Zero-score trace audit:** Before publishing an exact `0.0` score on any benchmark, inspect at least ten representative traces (or every trace when fewer than ten exist) to confirm the score reflects model or task failure rather than an untracked serving, parser, or sandbox defect.
- **Warning flags:** Investigate any compliant run flagged by `policy verify` (high reply-cap hit rate, high turn-timeout rate, or elevated unscored-attempt rate) before including it in headline comparisons.
