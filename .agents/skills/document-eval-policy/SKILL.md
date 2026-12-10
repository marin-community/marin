---
name: document-eval-policy
description: Create or update public code-backed evaluation policy documentation under docs/evaluations/, including researching and authoring new baseline model cards, benchmark family cards, and freezing documentation at policy release time.
---

# Document an evaluation policy

Own public documentation under `docs/evaluations/` for Marin evaluation policies, baseline models, and benchmark families. Docs on `main` track the latest released policy (frozen to `eval-policy-<version>`) rather than changing on every mid-cycle code PR; routine CI checks evidence rules and renderer health, while `policy release` verifies full code-anchor and coverage sync.

## Workflow 1: Add or update a baseline model card

1. **Read the catalog YAML.** Open the model's YAML under `experiments/evaluation/serve/models/` (lookup via `experiments.evaluation.models.model_catalog_paths()`) and read its comments, weights/tokenizer pins, hardware geometry, vLLM runtime, parsers, chat template overrides, and `thinking_off_template_kwargs`.
2. **Research upstream context.** Check the pinned Hugging Face model card, technical report/paper, and official vLLM serving recipe for:
   - Architecture, parameter count, active parameters (for MoE), native context length, and weight precision/quantization.
   - Developer-reported reasoning and sampling settings (especially thinking-on vs. thinking-off defaults).
   - Upstream serving caveats or known limitations worth citing with public links.
3. **Check internal evaluation findings in Echo.** Search Echo for recorded findings on the model:
   ```bash
   uv run infra/marina/apps/echo/cli.py wiki search --tag eval-finding
   ```
   Promote verified, material serving or parsing caveats to `## Known Caveats` backed by a public citation (catalog YAML, vLLM plugin, GitHub PR/issue, or model card). Record Echo and EvalDash URLs in YAML frontmatter under `internal_evidence:`—never put `*.marina.oa.dev`, `s3://`, or `gs://` links in public prose.
4. **Author `docs/evaluations/models/<key>.md`.** Include:
   - YAML frontmatter with `code_anchors:` pointing to the model YAML (and any vLLM plugin it loads), using `sha256: pending` initially, plus optional `internal_evidence:`.
   - `<!-- BEGIN GENERATED: docs:policy-banner -->` and `<!-- BEGIN GENERATED: model:<key> -->` blocks.
   - Concise, durable `## Serving Rationale`, `## Reasoning & Sampling`, and `## Known Caveats` sections. Avoid PR migration history or point-in-time cohort counts; state what the current config does and why. When there are no substantiated caveats yet, write `_No substantiated caveats recorded yet._`.
5. **Render and verify.** Run `policy docs --write --update-anchors` and validate with `mkdocs build --strict` and `infra/check_docs_source_links.py`.

## Workflow 2: Add or update a benchmark family card

1. **Read the benchmark module and importer.** Inspect the benchmark under `experiments/evaluation/benchmarks/` and its converter/scorer in `lib/taskcompendium/`.
2. **Research upstream benchmark details and Echo findings.** Gather the paper/repository link, license/data restriction, upstream evaluation protocol, and any `eval-finding` notes in Echo (grader audits, truncation rates, judge failure modes).
3. **Author `docs/evaluations/benchmarks/<family>.md`.** Group closely related variants in one family page by listing their catalog keys under `benchmarks:` in YAML frontmatter, anchor key symbols under `code_anchors:`, include `docs:policy-banner` and `benchmark:<family>` generated blocks, and document deviations from upstream and publicly cited `## Known Limitations`.

## Workflow 3: Refresh and freeze docs for a policy release

Run this before `policy release --policy <version>`:

1. **Surface all drift since the last release:**
   ```bash
   uv run python -m experiments.evaluation.policy.cli docs \
     --policy <version> --require-all-baselines --require-all-benchmarks
   ```
2. **Review every reported item:**
   - For each missing baseline or benchmark doc, run Workflow 1 or Workflow 2.
   - For each changed `code_anchors` digest, inspect `git log` for that file/symbol and update the surrounding prose so every claim matches the new policy.
   - Create or update `docs/evaluations/policies/<version>.md` with `docs:policy-banner`, `policy:<version>:{summary,baselines,evaluations}`, differences from the prior policy, and the release health-check placeholder. Update `docs/evaluations/index.md` and `mkdocs.yml`.
3. **Freeze tables, banners, and permalinks to the release tag:**
   ```bash
   uv run python -m experiments.evaluation.policy.cli docs \
     --policy <version> --write --update-anchors --ref eval-policy-<version>
   ```
4. **Verify before merging the docs PR:**
   ```bash
   uv run python -m experiments.evaluation.policy.cli docs \
     --policy <version> --ref eval-policy-<version> \
     --require-all-baselines --require-all-benchmarks
   uv run python infra/check_docs_source_links.py
   uv run --package marin-core --group dev mkdocs build --strict -d /tmp/marin-docs-check && rm -rf /tmp/marin-docs-check
   ```
   Because `docs/` is outside `EVALUATION_CODE`, merging the docs PR on `main` does not invalidate baseline run IDs. Then run `policy release --policy <version>` (which verifies the frozen docs before pushing `eval-policy-<version>`).

## Hand off

Publish through `manage-pr`. Keep public pages free of internal URLs, private helper names, and unsubstantiated caveats.
