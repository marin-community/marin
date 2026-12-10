# Evaluation Policies

Marin's evaluation policies define canonical benchmark suites, baseline model cohorts, and execution rules so model scores remain comparable and independently reproducible. For the release manifest, patch carry-over, and EvalDash cohort admission architecture, see [Eval policy](../explanations/eval-policy.md).

Every policy is defined in code under `experiments/evaluation/policy/` and pinned at release time by an annotated git tag (`eval-policy-<version>`). Tables and code links across this section are generated directly from live Python and YAML definitions and verified in CI; human-authored rationale and caveat sections are digest-anchored to the code symbols they describe and checked against Marin's evidence standard.

## Structure

- **[Runtime & Error Semantics](runtime.md)**: shared retry budgets, infrastructure vs. scoreable error classification, agent harness pins, context/thinking resolution, and compliance rules.
- **[Policy Governance](governance.md)**: in-distribution vs. out-of-distribution rules, baseline selection, reporting standards, evidence rules, and Echo intake workflow.
- **[Baseline Models](models/index.md)**: per-model serving geometry, vLLM builds, reasoning settings, and substantiated caveats for Marin's comparison baselines.

## Policies

| Policy | Scope | Status |
| --- | --- | --- |
| `marin-2026-12-10` ([PR #13084](https://github.com/marin-community/marin/pull/13084)) | December 2026 post-training policy (14 baselines, 23 full evaluations) | In review |
| [Marin Eval Policy (2026-10-16)](https://github.com/marin-community/marin/issues/10197) | October 2026 Snowball release policy (legacy GitHub issue record) | Superseded |
