---
policy_snapshot:
  policy: marin-2026-12-10
  ref: main
---
# Evaluation Policies

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

Marin's evaluation policies define canonical benchmark suites, baseline model cohorts, and execution rules so model scores remain comparable and independently reproducible. For the release manifest, patch carry-over, and EvalDash cohort admission architecture, see [Eval policy](../explanations/eval-policy.md).

Every policy is defined in code under `experiments/evaluation/policy/` and pinned at release time by an annotated git tag (`eval-policy-<version>`). Tables and code links across this section are generated from live Python and YAML definitions and frozen when a policy is released; human-authored rationale and caveat sections are digest-anchored to the code symbols they describe and checked for public-link citations.

## Structure

- **[Runtime & Error Semantics](runtime.md)**: attempt termination and scoring rules, retry budgets, judge deadline allocation, agent harness behavior, context/thinking resolution, and compliance thresholds.
- **[Policy Governance](governance.md)**: in-distribution vs. out-of-distribution rules, baseline selection, and public score reporting standards.
- **[Baseline Models](models/index.md)**: per-model serving geometry, vLLM builds, reasoning settings, and substantiated caveats for Marin's comparison baselines.
- **[Benchmarks](benchmarks/index.md)**: upstream dataset pins, declared protocol variants, code provenance, and caveats for policy benchmarks.
- **[Policy Releases](policies/index.md)**: canonical policy definitions pinning baselines, benchmarks, budgets, judges, and compliance thresholds.

## Policies

| Policy | Scope | Status |
| --- | --- | --- |
| [`marin-2026-12-10`](policies/marin-2026-12-10.md) | December 2026 full post-training policy (23 benchmarks × 14 baselines) | Pending release |
| [Marin Eval Policy (2026-10-16)](https://github.com/marin-community/marin/issues/10197) | October 2026 Snowball release policy (legacy GitHub issue record) | Superseded |
