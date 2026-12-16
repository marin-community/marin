---
policy_snapshot:
  policy: null
  ref: main
---
# Evaluation Policies

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

Marin's evaluation policies define canonical benchmark suites, baseline model cohorts, and execution rules so model scores remain comparable and independently reproducible. For the release manifest, patch carry-over, and EvalDash cohort admission architecture, see [Eval policy](../explanations/eval-policy.md).

Every policy is defined in code under `experiments/evaluation/policy/` and pinned at release time by an annotated git tag (`eval-policy-<version>`). Tables and code links across this section are generated from live Python and YAML definitions and frozen when a policy is released; human-authored rationale and caveat sections are digest-anchored to the code symbols they describe and checked for public-link citations.

## Structure

- **[Runtime & Error Semantics](runtime.md)**: attempt termination and scoring rules, retry budgets, judge deadline allocation, agent harness behavior, context/thinking resolution, and compliance thresholds.
- **[Reproducing Externally](reproducing.md)**: running policy evaluations locally against any OpenAI-compatible inference endpoint with Docker sandboxes and local score aggregation.
- **[Policy Governance](governance.md)**: in-distribution vs. out-of-distribution rules, baseline selection, and public score reporting standards.
- **[Baseline Models](models/index.md)**: per-model serving geometry, vLLM builds, reasoning settings, and substantiated caveats for Marin's comparison baselines.

## Policies

| Policy | Scope | Status |
| --- | --- | --- |
| [Marin Eval Policy (2026-10-16)](https://github.com/marin-community/marin/issues/10197) | October 2026 Snowball release policy (legacy GitHub issue record) | Superseded |
