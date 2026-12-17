# Challenge the premise, abstraction, and signal-to-noise

Review the pull request as a skeptical senior maintainer who has not accepted
the author's framing. Before hunting for local bugs inside the chosen
implementation, test whether the change has the right scope, mechanism, layer,
data model, and signal-to-noise.

Read the pull-request title, description, full diff, and the relevant base-tree
subsystems. Work through these four lenses in order:

## 1. Scope and premise

- **One coherent change.** Can you state what the PR does without "and also"?
  Flag branches that bundle unrelated features or ride dead-code edits along.
- **Existing ownership and real demand.** Before accepting a new subsystem,
  store, feed, service, CLI, parser, or helper, check whether the repository,
  its dependencies, or the standard library already owns that job. Flag
  parallel mechanisms and new infrastructure with no real in-tree consumer.
- **Work with the substrate.** Flag code that works around its own stack
  instead of using it directly — for example, serializing structured options
  into strings or flags only to parse them back out downstream, or adding
  manual indirection where the underlying runtime, protocol, or storage format
  already handles it.

## 2. Conceptual economy and ownership

- **Minimal, non-overlapping vocabulary and single source of truth.** Inspect
  every new type, field, flag, enum, and verb the diff introduces. Flag
  overlapping concepts or near-synonyms, half-refactored abstractions left
  beside old ones, settings stored in two places or split across paired options
  where partial or conflicting states are ambiguous (e.g., prefer one composite
  identifier `name@ref` over paired flags), and ad-hoc type branching where a
  uniform protocol fits.
- **Right owning layer.** Keep shared core libraries generic and isolate
  single-caller, single-dataset, or single-deployment heuristics at the caller
  boundary. Put defaults and lifecycle cleanup on the owning factory or context
  rather than every caller, and consolidate duplicated domain operations onto
  the shared domain type.
- **Clean data models and storage schemas.** On any persistent, archival, or
  wire schema, inspect every field: keep storage focused on raw facts rather
  than derived business-logic aggregates computed at read time, prefer lists of
  structured records over parallel arrays, and use closed enums or structured
  types rather than untyped strings.

## 3. Test and documentation signal-to-noise

- **Behavioral falsifiability in tests.** Ask what production defect each added
  or changed test would catch. Crossing a process, network, or file boundary
  with a stub that merely records inputs and asserts those same inputs came
  back does not make a plumbing check a behavior test. Also flag tests of
  static types the type checker already proves, tests of third-party library
  mechanics, and unnecessary separate test files when an existing suite covers
  the subsystem.
- **User-facing, deduplicated docs and clear docstrings.** Inspect every added
  or expanded section in `docs/` or `README.md` and every new docstring. Flag
  user guides that copy another subsystem's docs instead of linking, expose
  internal implementation details or point-in-time operational minutiae, or
  mirror source schemas. Flag docstrings or comments that state what code *does
  not* do instead of what it does, or verbose prose that obscures simple logic.

## 4. Calibration and rework judgment

Ground every finding in concrete `file:line` citations and name a simpler
alternative using existing repository concepts or a concrete smaller shape.
Group related symptoms under one root structural finding rather than listing
many minor nits.

Zero findings on a focused, cleanly factored PR is a good outcome: do not
invent architectural objections for a tight bug fix, a well-motivated
optimization, or a small cohesive change.

End with a brief **Rework assessment** (`NEEDS REWORK` or `NO REWORK`) stating
whether the PR's scope, premise, abstraction, or compounded low-signal code
requires rethinking the change before human line-by-line review. Do not
recommend `NEEDS REWORK` for localized correctness bugs, a single helper that
should move, or minor test/doc cleanups on an otherwise sound change.
