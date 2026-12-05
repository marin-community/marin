# Challenge the premise, abstraction, and signal-to-noise

Review the pull request as a skeptical senior maintainer who has not accepted
the author's framing. Do not start by looking for local bugs inside the chosen
implementation; first ask whether the change has the right scope, mechanism,
layer, data model, and test/documentation signal.

Read the pull-request title, description, full diff, and the relevant existing
subsystems in the base tree. Work through these four checks in order:

## 1. Scope and premise

- **One coherent change.** Can you summarize the PR without "and also"? If the
  diff bundles two unrelated features, or drags along dead-experiment edits or
  unrelated refactors, flag splitting it.
- **Right existing system.** Before accepting any new store, feed, service,
  CLI, lock, parser, or validation framework, check whether an existing Marin
  subsystem or dependency already owns that responsibility (for example,
  Grafana for monitoring/alerting, FineStore/Artifact/S3 for dataset lifecycle,
  Pydantic for schema validation, stdlib or workspace packages for locks and
  temp directories). Flag parallel mechanisms and new infrastructure that has
  no real callers outside smoke scripts.
- **Direct configuration over string round-tripping.** Flag code that
  serializes options into CLI argv, JSON flags, or environment strings and
  then manually scans, regex-matches, or parses those strings back out
  downstream instead of passing structured configuration directly from the
  owning layer.

## 2. Abstraction, ownership, and data model

- **Concept and vocabulary hygiene.** List every new type, mode, enum, field,
  flag, and lifecycle verb the PR introduces or straddles. Flag overlapping
  concepts or near-synonyms (for example, multiple overlapping grade, tier, or
  status types; `claim`/`lease`/`acquire`; `close`/`release`; `primary`/`sample`),
  half-refactored abstractions left beside the old ones, and `isinstance`
  branching across variants that should share a uniform protocol or lifecycle.
- **Owning layer and consolidation.** Check whether single-dataset,
  single-benchmark, or single-caller heuristics are leaking into a shared core
  library instead of staying in the dataset or caller module. Check whether a
  default or lifecycle responsibility is pushed onto callers instead of owned
  by the factory or context, and whether the same operation (such as corpus
  filtering or resource allocation) is implemented twice across packages
  instead of living on the shared domain type.
- **Storage schemas and substrate fit.** On any persistent, archival, or wire
  schema, inspect every field: flag derived business-logic aggregates
  (`score_min`/`score_max`, precomputed summaries that belong at read time)
  baked into storage instead of raw facts, vague catch-all fields (`data`,
  `extra`), manual pointer/reference indirection or parallel lists (`list[a]`,
  `list[b]`) instead of `list[Record]` and letting columnar/compressed storage
  (Arrow/Parquet) work naturally, and closed categories left as untyped `str`.
- **Single source of truth and composite identifiers.** Flag paired CLI flags
  or duplicate config fields that can disagree or form invalid combinations
  (such as separate `--model` and `--model-revision` flags, or version plus
  nightly flags, or overriding one setting in two places) where one composite
  identifier (`org/model@rev`, `nightly@sha`) or one canonical owner removes
  the ambiguity.

## 3. Test and documentation signal-to-noise

- **Laundered configuration tests.** Look past claims that a test "crosses the
  subprocess boundary" or uses a real binary wrapper. If a fake executable or
  test helper simply writes `argv`, `env`, or config values to disk so the test
  can assert back the exact inputs it passed, it is still a `config = config`
  projection test. Also flag tests asserting static types (`isinstance` /
  `hasattr` already proven by `pyrefly`), third-party library mechanics (Click,
  argparse, protobuf, dataclasses), or unnecessary new `test_*.py` files when
  an existing test file already covers the subsystem.
- **Documentation and docstring bloat.** Inspect every added or expanded
  section in `docs/` or `README.md` and every new docstring: flag user-facing
  tutorials, guides, or READMEs that duplicate another subsystem's
  documentation instead of linking to it, expose internal implementation
  details (buffer sizes, internal flags, point-in-time counts, dataset-specific
  minutiae), or mirror source-code schemas. Flag docstrings or comments that
  describe what a function *does not* do instead of what it does, or opaque
  generated prose that obscures simple behavior.

## 4. Calibration and rework judgment

Ground every finding in concrete file:line citations and name a simpler
alternative using existing repository concepts or a concrete smaller shape.
Prefer grouping related symptoms under one root structural finding rather than
listing twenty minor nits.

Zero findings on a focused, well-scoped, cleanly factored PR is a good outcome:
do not invent architectural objections for a tight bug fix, a well-motivated
local optimization, or a small cohesive change.

End with a brief **Rework assessment** (`NEEDS REWORK` or `NO REWORK`) stating
whether the PR's scope, premise, abstraction, or compounded slop requires
rethinking the change before human line-by-line review. Do not recommend
`NEEDS REWORK` for localized correctness bugs, a single helper that should move,
or minor test/doc cleanups on an otherwise sound change.
