# Policy Governance

This page defines Marin's rules for benchmark contamination hygiene, baseline selection, public score reporting, and evidence standards across evaluation policies.

## In-Distribution vs. Out-of-Distribution Benchmarks

### In-Distribution (ID)

- **We will:** deduplicate against SFT training data, inspect model scores during development, track correlation between ID and OOD evaluations, and remove or modify ID benchmarks that are broken or contaminated (documenting every modification in the benchmark family page and policy changelog).
- **We may:** build synthetic RL tasks inspired by general capabilities measured by ID benchmarks.
- **We will not:** train on teacher rollouts from evaluation questions, use ID evaluation prompts directly as RL training data, or modify ID benchmarks to favor Marin models.

### Out-of-Distribution (OOD)

- **We will:** deduplicate against raw SFT data, inspect dataset metadata (size, domain, licensing), and evaluate baseline models on OOD suites.
- **We may:** evaluate frozen release candidates on OOD benchmarks.
- **We will not:** inspect individual OOD questions, inspect Marin model scores on OOD benchmarks before the model is frozen, derive synthetic tasks from OOD questions, or modify OOD evaluations.

## Baseline Selection

Baseline cohorts are chosen per policy release to represent open-weight and open-source peer models around the target Marin model's weight class and capability tier. Every baseline in a policy must pin immutable Hugging Face commit SHAs for both weights and tokenizer (enforced by `validate_policy` in `experiments/evaluation/policy/schema.py`). Where hardware constraints require a quantized checkpoint, the exact quantized repository and commit are recorded in the model's catalog page.

## Reporting Standards

- **Reasoning settings:** Report every baseline's effective reasoning setting (thinking-on, agent, and thinking-off). Never label a model that cannot disable reasoning—or one that ignores `/nothink`—as non-thinking on thinking-off benchmarks; state the actual template setting run.
- **Token usage:** Report mean output tokens per item alongside scores so differences in inference-time reasoning compute remain visible.
- **Reply caps and harnesses:** Name each agent evaluation's harness and state policy-level reply caps explicitly when they fall below the output budgets reported by model developers.
- **Zero-score trace audit:** Before publishing an exact `0.0` score on any benchmark, inspect at least ten representative traces (or every trace when fewer than ten exist) to confirm the score reflects model or task failure rather than an untracked serving, parser, or sandbox defect.
- **Warning flags:** Investigate any compliant run flagged by `policy verify` (high reply-cap hit rate or elevated unscored-attempt rate) before including it in headline comparisons.

## Evidence Standard for Limitations & Caveats

Unsubstantiated claims are not allowed in `## Known Limitations` (benchmark pages) or `## Known Caveats` (model pages). `policy docs` enforces two rules in CI:

1. **Every bullet must cite public evidence:** Each bullet under `## Known Limitations` or `## Known Caveats` must link to at least one public source:
   - A Marin code permalink (benchmark module, scorer, serving YAML, vLLM plugin) or code-backed policy doc (`../runtime.md`, `../governance.md`).
   - A Marin GitHub issue or pull request (grader audit, bug report, integration decision).
   - A public release artifact (`manifest.json`, `health_check.json`, or `health_check.csv` on the release tag).
   - An upstream paper, model card, or pinned dataset/repository commit.

   When a benchmark or model has no substantiated limitations yet, write `_No substantiated limitations recorded yet._` rather than adding generic caveats.

2. **No private Marina links in public prose:** URLs on private hosts (`*.marina.oa.dev`, such as EvalDash, Echo, or Filer) and private object-store URIs (`s3://`, `gs://`) are rejected in Markdown bodies so `marin.community` never publishes broken private links. Record internal provenance in YAML frontmatter under `internal_evidence:` (which MkDocs strips from public HTML while preserving clickable audit trails in git):

```yaml
internal_evidence:
  - kind: echo          # echo | evaldash | run_id | issue | pr | other
    url: <echo-wiki-url>
    note: Short description of the finding
  - kind: evaldash
    url: <evaldash-run-or-cohort-url>
    note: Observed truncation or failure rate
```

### Echo Intake Workflow for Evaluation Findings

Internal teams and agents should record recurring benchmark defects, grader-audit results, judge failure modes, and truncation investigations in Echo using lowercase kebab-case tags:

- Tag every evaluation finding with `eval-finding` and its benchmark family or model tag (for example `benchmark-frontierscience`, `benchmark-swebench-pro`, `model-k2-horizon`).
- Include the EvalDash links, `run_id`s, and any associated GitHub issue/PR inside the Echo note.
- Before releasing a policy or updating a benchmark page, query Echo for recorded findings:

```bash
uv run infra/marina/apps/echo/cli.py wiki search --tag eval-finding
```

Promote verified, material findings into public `## Known Limitations` / `## Known Caveats` bullets backed by a public citation (GitHub issue/PR, code permalink, or release health-check), and record the Echo and EvalDash URLs in `internal_evidence:`.
