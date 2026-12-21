---
name: document-eval-policy
description: Create or update public code-backed evaluation policy documentation under docs/evaluations/, including researching and authoring new baseline model cards, benchmark family cards, and freezing documentation at policy release time.
---

# Document an evaluation policy

Own public documentation under `docs/evaluations/` for Marin evaluation policies, baseline models, and benchmark families. Docs on `main` track the snapshot recorded under `policy_snapshot` in `docs/evaluations/index.md`. A draft tracks `main` without a named policy. For a named policy pending release, use `policy docs --policy <version> --ref main --write` to keep code links on `main`. At release, omit `--ref main` to freeze links to `eval-policy-<version>`. Docs CI runs `experiments.evaluation.policy.doc_lint` on every docs PR to check public-link hygiene, frozen-ref integrity, and caveat citations; `policy release` verifies full generated-block, anchor, and coverage sync before tagging a release.

## Evidence rules for caveats and limitations

- If a finding is backed by publicly available evidence, add it to `## Known Caveats` (model cards) or `## Known Limitations` (benchmark cards) backed by a citation (a Marin code link, GitHub issue/PR, public release artifact, paper, or model card).
- If a finding is not reproducible because it relies on internal evidence, add it to the YAML frontmatter under `internal_evidence`. Non-reproducible findings are any that rely on data contained in internal Marina apps (`*.marina.oa.dev`), S3 (`s3://`), or Google Cloud Storage (`gs://`). MkDocs strips YAML frontmatter from public HTML while preserving clickable audit trails in git:
  ```yaml
  internal_evidence:
    - kind: echo          # echo | evaldash | run_id | issue | pr | other
      url: <internal-url>
      note: Short description of the finding
  ```
- Omit `## Known Caveats` or `## Known Limitations` completely when there are no substantiated findings to report.

## Workflow 1: Add or update a baseline model card

1. **Read the catalog YAML.** Open the model's YAML under `experiments/evaluation/serve/models/` (lookup via `experiments.evaluation.models.model_catalog_paths()`) and read its comments, weights/tokenizer pins, hardware geometry, vLLM runtime, parsers, chat template overrides, and `thinking_off_template_kwargs`.
2. **Research upstream context.** Check the pinned Hugging Face model card, technical report/paper, and official vLLM serving recipe for:
   - Model card URL (and technical report/paper URL when available) to link in `## Overview`.
   - Architecture, parameter count, active parameters (for MoE), native context length, and weight precision/quantization.
   - Developer-reported reasoning and sampling settings (especially thinking-on vs. thinking-off defaults).
   - Upstream serving caveats or known limitations worth citing with public links.
3. **Check internal model findings in Echo.** Search Echo only for findings about this model (serving limitations, parser defects, flakes, quantization or template issues):
   ```bash
   uv run infra/marina/apps/echo/cli.py wiki search --tag eval-finding
   ```
   Apply the evidence rules above: if a finding is backed by publicly available evidence, add it to `## Known Caveats` backed by a citation; if it is not reproducible because it relies on internal evidence (internal Marina apps, S3, or Google storage), add it to YAML frontmatter under `internal_evidence`.
4. **Create or update `docs/evaluations/models/<key>.md`.**
   - **New card:** Add YAML frontmatter with `code_anchors:` pointing to the model YAML (and any vLLM plugin it loads), using `sha256: pending` initially, plus optional `internal_evidence:`. Include `<!-- BEGIN GENERATED: docs:policy-banner -->`, `<!-- BEGIN GENERATED: model:<key> -->`, and concise, durable `## Overview` (linking the model card when available), `## Serving Rationale`, `## Reasoning & Sampling`, and (only when substantiated caveats exist) `## Known Caveats`. Avoid PR migration history or point-in-time cohort counts; state what the current config does and why.
   - **Updating an existing card:** Inspect `git log` or the diff on the anchored YAML and plugin files, preserve existing accurate prose and `internal_evidence`, update only the sections whose facts changed (adding or removing `## Known Caveats` as appropriate), and verify every claim matches current code before refreshing anchors.
5. **Render and verify.** Run:
   ```bash
   uv run python -m experiments.evaluation.cli policy docs --write --update-anchors
   uv run python -m experiments.evaluation.policy.doc_lint docs/evaluations
   uv run python infra/check_docs_source_links.py
   uv run --package marin-core --group dev mkdocs build --strict -d /tmp/marin-docs-check && rm -rf /tmp/marin-docs-check
   ```
   Running `policy docs` without `--policy` or `--ref` checks against the snapshot recorded in `docs/evaluations/index.md`. When docs are frozen to a release tag (`eval-policy-<version>`), `policy docs --write` refuses to overwrite them unless you pass `--policy <version>` (for a release freeze) or `--draft` (to unfreeze back to an unreleased `main` draft).

## Workflow 2: Add or update a benchmark family card

1. **Read the benchmark module and importer.** Inspect the benchmark under `experiments/evaluation/benchmarks/` and its converter/scorer in `lib/taskcompendium/`.
2. **Research upstream benchmark details and Echo findings.** Gather:
   - Paper/repository link, license/data restriction, and upstream evaluation protocol.
   - Published results for any of Marin's baseline models (for comparison purposes).
   - Benchmark-level `eval-finding` notes in Echo (grader audits, truncation rates, judge failure modes).
3. **Create or update `docs/evaluations/benchmarks/<family>.md`.** Group closely related variants in one family page by listing their catalog keys under `benchmarks:` in YAML frontmatter, anchor key symbols/files under `code_anchors:`, include `docs:policy-banner` and `benchmark:<family>` generated blocks, document deviations from upstream and reference baseline scores, and follow the evidence rules above for `## Known Limitations` (omitting the section when none are substantiated). When updating an existing card, preserve accurate prose and `internal_evidence` and update only the sections affected by the code change.

## Workflow 3: Refresh and freeze docs for a policy release

Run this before `policy release --policy <version>`:

1. **Surface all drift since the last release:**
   ```bash
   uv run python -m experiments.evaluation.cli policy docs \
     --policy <version> --require-all-baselines --require-all-benchmarks --require-policy-doc
   ```
2. **Review every reported item:**
   - For each missing baseline or benchmark doc, run Workflow 1 or Workflow 2.
   - For each changed `code_anchors` digest, inspect `git log` for that file/symbol and update the surrounding prose so every claim matches the new policy.
   - Create or update `docs/evaluations/policies/<version>.md` with `docs:policy-banner`, `policy:<version>:{summary,baselines,evaluations}`, differences from the prior policy, and the release health-check placeholder. Update `docs/evaluations/index.md` and `mkdocs.yml`.
3. **Freeze tables, banners, and permalinks to the release tag:**
   ```bash
   uv run python -m experiments.evaluation.cli policy docs \
     --policy <version> --write --update-anchors
   ```
   Passing `--policy <version>` defaults `--ref` to `eval-policy-<version>`, records `policy_snapshot` in `docs/evaluations/index.md`, freezes generated blocks and Marin `blob/` links in prose to `eval-policy-<version>`, and leaves earlier `policies/<older>.md` pages untouched.
4. **Verify before merging the docs PR:**
   ```bash
   uv run python -m experiments.evaluation.cli policy docs \
     --policy <version> --require-all-baselines --require-all-benchmarks --require-policy-doc
   uv run python -m experiments.evaluation.policy.doc_lint docs/evaluations
   uv run python infra/check_docs_source_links.py
   uv run --package marin-core --group dev mkdocs build --strict -d /tmp/marin-docs-check && rm -rf /tmp/marin-docs-check
   ```
   Because `docs/` is outside `EVALUATION_CODE`, merging the docs PR on `main` does not invalidate baseline run IDs. Then run `policy release --policy <version>` (which verifies the frozen docs before pushing `eval-policy-<version>`).

## Hand off

Publish through `manage-pr`. Keep public pages free of internal URLs, private helper names, and unsubstantiated caveats.
