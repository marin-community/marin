# Assess the design as a whole

Read the [shared review standard](../SKILL.md#review-standard). Assess the
premise, design, and consequences outside the diff. Return evidence and a
design verdict to the parent. The parent owns the overview and posting.

## Load the context

1. Read the pull-request title and body. Note the claims to verify.
2. Read the complete diff, then the unchanged code it depends on: base classes
   of every new dataclass or config instance, the callers of every changed
   signature, the module each new helper could have reused, and every test
   marked `docker`, `slow`, `integration`, `cluster`, or `manual` that the
   diff adds or edits.
3. Learn the system as it is before the change, for the walkthrough. Read
   the base version of each important changed file
   (`git show <merge-base>:<path>`), the callers of each changed interface
   (`git grep -n <symbol> <merge-base>`), and the recent history of the
   touched paths (`git log --oneline -15 <merge-base> -- <path>`). Read each
   linked issue and pull request within scope through the GitHub API.
4. When the diff or linked work suggests a conflict, duplication, or dependency,
   check open pull requests that touch the affected paths. `gh pr list --search`
   matches titles and bodies only, so list the open PRs with their files and
   filter on paths:
   `gh pr list --state open --limit 100 --json number,title,files`, then keep
   PRs whose `files[].path` intersects the changed paths.

## Independent design and simplification passes

Run the applicable read-only passes independently using the same trusted
policy and head, in parallel when available. Keep other reviews and proposed
verdicts out of their inputs. For forks use only Git object reads or GitHub's
API. The parent may assign these directly alongside the other reviewers.

1. **Caller-side interface design** ([design review](design.md)) — for any
   change to an interface, config surface, or module ownership. Sketches the
   caller's natural API from the base tree and compares it with the proposed
   interface across two supported uses.
2. **Premise, abstraction, and anti-slop skeptic**
   ([simplification review](simplification.md)) — for any non-trivial change
   (more than ~50 changed lines, or adding a new module, schema, CLI option,
   test file, or documentation section). Steps outside the author's framing to
   challenge PR scope, choice of mechanism/system, conceptual economy, data
   model hygiene, test falsifiability, and documentation bloat, and returns an
   independent `NEEDS REWORK` / `NO REWORK` assessment.

If the runtime cannot start independent sub-reviewers, work through both
`design.md` and `simplification.md` explicitly before the implementation audit
and record the missing independent pass under evidence and limits.

Verify the returned claims against the code and callers, reconcile them with
the implementation findings, and lead with the decision that most needs the
author's attention. Do not soften or drop a verified simplification finding
merely because the implementation passes its tests. Scale a follow-up to the
interfaces and scope the delta affects.

## Check the implementation

Use the diff, callers, fixtures, and existing CI results as evidence.

1. **Fit.** For each new helper, type, flag, module, or dependency, name the
   existing repository concept that could carry it. Search `lib/*/src`, the
   nearest `AGENTS.md`, and sibling modules. Cite the existing `def` or class
   by path. Respect dependency direction: `iris`/`haliax` to
   `levanter`/`zephyr` to `marin`. Check responsibility and cohesion: entry
   points should compose reusable work implemented by its owning library.
   Code that changes for the same reason should have a clear owner; flag
   scattered case handling or modules that mix unrelated responsibilities
   when they force callers to understand or coordinate those details.
2. **Better abstraction.** Check the design review's alternative against the
   implementation. Cite the sites that establish the tradeoff.
3. **Consequences outside the diff.** For every new config or dataclass
   instance, read the base defaults and ask whether a critical parameter
   (memory, timeout, user, network, version, region) is satisfied by a silent
   default whose assumption this instance violates. For every status, error,
   or result mapping, enumerate the source states and check that no failure
   is encoded as a legitimate value (zero reward, empty result, `None`, a
   default) that a caller cannot distinguish from a real outcome. For every
   new environment read, check whether planning or dry-run paths reach it.
   Check that producers and consumers agree on the meaning of shared data
   and that each fact has one authoritative definition. Flag semantics
   inferred from names or re-derived independently when they can disagree.
   Trace hidden preparation and side effects across boundaries: does a
   component take on work or policy that belongs to its caller or another
   stage, changing what callers must know or control?
4. **Hidden tests.** For every test under a skipped marker, decide whether it
   would pass. Read its parametrization, fixtures, and the code it calls.
   Report tests that raise before asserting. Use existing CI evidence and
   keep the marker exclusions in force for local probes.
5. **Claims versus evidence.** For each claim and principle noted from the
   body, cite the code, test, or artifact that proves it, or state that
   nothing does. Flag identity or version bumps that rest on unproven claims
   and code that contradicts a principle the body states. Check whether
   mocks or fakes bypass the contract being claimed. Return any unresolved
   mismatch to the parent for safe verification.
6. **Related pull requests.** Check whether each open PR touching the same
   paths deletes, duplicates, or depends on this change. Report only a
   conflict, dependency, or overlap that requires action. Recommend folding
   when one deletes what the other adds, and name the merge order. Omit
   independent PRs and notes that either merge order works.
7. **Test value.** Apply the TESTING.md gate to every added or changed test:
   "this test fails when ___ behavior is wrong". List tests to drop with the
   reason: projection of a fixture, input-echoing stub across a boundary, guard
   mirroring, static type check (`pyrefly` already proves it), third-party
   framework mechanics, prose assertion, private state, unnecessary separate
   test file, or implementation copied into the expectation. Name redundant
   matrices that one parametrized test replaces.
8. **Scope and doc hygiene.** Separate what the title promises from what the
   diff does. Flag conflated unrelated changes that should be split into
   separate PRs, evidence files nothing reads, scripts inside library packages,
   one-shot machinery in reusable code, and unrelated changes or dead-experiment
   edits riding along. Assess whether tests and documentation stay concise and
   user-facing: flag tutorials duplicating another doc instead of linking,
   internal implementation details or dataset minutiae in shared guides,
   READMEs mirroring source schemas, and negative docstrings that state what
   code does not do instead of what it does.

Validate every finding against the code. Do not report style preferences,
speculative failures, or pre-existing problems the PR did not touch. A finding
already reported on this head can be cited briefly. Include material issues
you verified even when another review lane could have found them.
A structural or simplification finding must cite the affected code, explain the
avoidable complexity, ambiguity, or maintenance cost it introduces, and name a
concrete simpler replacement or existing repository concept. A purely cosmetic
reorganization alone is not a finding.

## Review overview

The parent writes a walkthrough followed by the reconciled findings. Explain
the problem, how behavior changes, and the decision so readers can assess
the PR without opening the diff. Without `--comment`, return the overview.
With it, follow Posting below.

Choose the layout by how much explanation the change needs. The examples
below show a short form and a full form; combine or omit sections as needed.
The review questions apply to both.

### Risk rating

Immediately after the opening line, add exactly one of `🔴 RISK: HIGH`,
`🟡 RISK: MED`, or `🟢 RISK: LOW` on its own line. Follow it with a one-sentence
rationale. Include a rating even when the review has no findings. Reassess it
against the full change on each re-review.

Rate the operational risk of merging the change, including its intended
compatibility effects and plausible failures. Identify affected production
systems, callers, and users. Check compatibility with existing clients,
configs, and data. Consider the blast radius and how safely an operator can
roll back.

- **HIGH.** A plausible failure could disrupt a shared production system,
  break compatibility across many callers, expose or lose data, or require a
  difficult recovery.
- **MED.** A plausible failure could disrupt an active workflow or break
  compatibility for a bounded group of callers, with a practical recovery
  path.
- **LOW.** The change has a narrow, isolated effect and is easy to reverse.
  Existing callers and operational behavior are unlikely to be affected.

### Needs-rework verdict

Operational risk and design quality are orthogonal: a low-risk PR can still be
fundamentally mis-scoped or poorly abstracted. Immediately after the risk
rationale, add `🔁 VERDICT: NEEDS REWORK` on its own line, followed by one or
two sentences naming what must be reworked before human review, **only** when
the PR is not ready for line-by-line review because its shape itself must
change. Reassess on every re-review and omit the verdict line once resolved.

Flag `NEEDS REWORK` when one or more of these hold:

- **Premise or architecture mismatch:** the PR builds a parallel subsystem or
  mechanism where an existing Marin system owns the job (or adds infrastructure
  with no real callers), leaks extensive single-dataset or single-caller
  heuristics into a shared core library, or introduces a persistent/archival
  schema or core abstraction with pervasive structural flaws (concept sprawl,
  policy baked into storage, fighting the underlying format) that require
  redesigning the model rather than patching lines.
- **Conflated scope:** the PR bundles two or more unrelated changes that should
  be split into separate PRs, especially when at least one has design or
  testing defects.
- **Compounded abstraction and signal-to-noise breakdown:** multiple layers of
  the change need redesign together — for example, awkward config or interface
  plumbing combined with low-value plumbing tests or bloated docs — so
  reviewing the current diff line by line wastes reviewer time.

Do **not** flag `NEEDS REWORK` for localized correctness bugs, a missing edge
case, one helper that should move to a shared module, a stale PR body, or a few
mechanical test/doc cleanups when the overall scope and architecture are sound.
Leave those as normal `Blocker`, `Should fix`, or `Drop test` findings without
the `NEEDS REWORK` verdict.

When flagged, display `🔁 VERDICT: NEEDS REWORK` immediately below the risk
rationale and emit the HTML marker `<!-- marin-holistic-verdict:needs-rework -->`
beside `<!-- marin-holistic-review:<sha> -->` (automation matches this marker,
not free-form prose). Omit both the banner and the marker when the PR does not
need rework:

```markdown
🟡 RISK: MED

<One-sentence operational risk rationale.>

🔁 VERDICT: NEEDS REWORK

<One or two sentences stating what must be reworked before human review.>

SECURITY: INCOMPLETE

<Missing evidence and how to verify it.>

...
<!-- marin-holistic-verdict:needs-rework -->
<!-- marin-security-verdict:incomplete -->
<!-- marin-holistic-review:<sha> -->
```

### Security verdict

After the risk rationale and any rework banner, include the parent's
independent security verdict and a short explanation. Emit exactly one of
these markers immediately before the final head marker. Keep them out of
quoted material, code snippets, and follow-up comments.

| Verdict | Marker |
| --- | --- |
| SECURITY: BLOCKED | `<!-- marin-security-verdict:blocked -->` |
| SECURITY: INCOMPLETE | `<!-- marin-security-verdict:incomplete -->` |
| SECURITY: CLEAR | `<!-- marin-security-verdict:clear -->` |

A security blocker requires its own finding even when the design is sound.
The design verdict, security verdict, and operational risk are independent.

### Short form

For a self-contained change, a short opening and one or two explanatory
paragraphs are usually enough. Explain the goal, the important before/after
behavior, and the evidence or limits. Add detail, a diagram, or a snippet
when a decision needs it. Avoid inventories of callers, test cases, or
mechanical edits; leave supporting detail for the findings.

This example uses illustrative names. Replace them and its evidence with
facts from the change being reviewed:

```markdown
🤖 Holistic review of <sha>.

🔴 RISK: HIGH

A validation regression could block all submissions to the shared job scheduler.

SECURITY: CLEAR

The scheduler still checks job ownership before allocating a worker.

This change validates job settings before reserving a worker, so invalid
jobs fail without holding resources. One retry path still needs the same
check.

Previously, submission allocated a worker before validating the job. The
shared validation function now runs before allocation and is also used by
the command-line preview. The new test covers invalid submissions; retries
remain untested.

**Findings**

- **1. Should fix:** `src/jobs.py:80` `retry_job` still reserves a worker
  before checking the settings, so an invalid retry holds that worker until
  it times out. Call the shared validation function before `reserve_worker`
  and cover invalid retries in the submission regression test.

<!-- marin-security-verdict:clear -->
<!-- marin-holistic-review:<sha> -->
```

If any pass is incomplete, name the gap instead of giving a clean
verdict. For a complete review with no findings, write `No findings.` and
omit the Findings label. On re-review, add a short resolved-items line below
the findings when needed, such as `Resolved #2. Retries now validate before
allocation.`

### Full form

For a change spanning subsystems, interfaces, or protocols, the walkthrough
can use this outline after the opening verdict:

```markdown
**System**

<Component diagram showing the system after the change.>

**Why**

<The problem and its trigger. Link only evidence safe for this audience.>

**Before**

<The prior entry points, data flow, and behavior that the change replaces.>

**Design**

<The important interfaces and decisions, with focused snippets where useful.>

**Evidence and limits**

<What supports the change, what remains unverified, and limits that affect
the review or merge decision.>

**Findings**

<Numbered findings, as in the short form.>
```

Use only the sections that help the reader. Short sections can use a bold
run-in label such as `**Before.** Previously, ...`. Markdown headings are
appropriate when a long section needs navigation. Avoid a heading for every
paragraph and empty severity/category sections.

### Diagrams and snippets

Use real code names in diagrams. This example shows the notation; replace its
components and edges with those of the system being reviewed:

```mermaid
flowchart TB
  subgraph pipeline["Pipeline"]
    planner["Planner"]:::changed -->|"task"| worker["Worker"]:::changed
    worker -->|"result"| store["ResultStore"]:::added
  end
  classDef changed fill:#fde7c8,stroke:#e8710a,stroke-width:2px
  classDef added fill:#d7f0dd,stroke:#1e8e3e,stroke-width:2px
```

Unstyled boxes existed before; `changed` and `added` mark affected components.
Keep each diagram to about ten boxes, at most three side by side. Use
`flowchart TB`, subgraphs, nodes, edges, and `classDef` lines; quote labels
containing punctuation. An architecture change may also need the old
connections for comparison. A simple change may need no diagram.

Follow the [sensitive findings rules](reporting.md#sensitive-findings) before
including any diagrams, links, or snippets. Use 3–12-line code or diff
snippets when the exact code helps assess a decision or finding. Put the
path in the first line. Show each piece once. Otherwise link to the code. Large changes may need several snippets.

### Findings and evidence

Lead with what the diff does, the verdict, and what needs attention. Flag a
title/body mismatch when it affects the review. State the evidence once,
distinguishing local results from claims in the PR body. Avoid repeating the
PR description or adding process status such as "no review threads yet".

Each finding gives the consequence, evidence, and concrete action. Label it
`Blocker`, `Should fix`, `Drop test`, or `Related PR`, as appropriate. Keep
related-PR notes to required actions and merge order. Use bullets with explicit
finding numbers so Markdown cannot renumber gaps left by resolved items.

Most findings fit in one paragraph. Use another paragraph or a snippet when
the evidence needs it. Avoid nested Why/Effect/Callers/Fix outlines within
each finding. Summarize test evidence once; list individual cases only when
they establish a finding.

On re-review, preserve finding numbers, mark changed items, and keep open
findings in the list. Summarize resolved numbers with a short reason below
it, including when all findings are resolved. Do not repeat open findings in
a separate carried-items section.

Number all items, including tests to drop and related PRs. A blocker makes the change
wrong or unsafe as merged: a hidden test that raises, a resource default
that fails the workload, a failure encoded as a result, a principle the body
states and the code violates, a security boundary the code crosses, or an
open PR stacked on this one that deletes what it adds. A later PR that
supersedes this one is a related-PR note with a merge order; it is never a
blocker. Everything else is should-fix.

Tag holistic findings for [telemetry](reporting.md#telemetry) with `fit`,
`abstraction`, `consequence`, `hidden-test`, `evidence`, `related-pr`,
`slop-test`, or `scope`.

## Posting

Only the parent publishes. Recheck the current head and refresh all pages of
comments before writing. Use the earliest authentic Loom overview's ID even
after a rebase. If older runs left duplicates, use the most recently updated
one for prior findings and numbering. Preserve earlier numbers, record
resolved items, and assign new numbers above the highest used.

- Without `--comment`, return the overview privately. Only the authenticated
  `loom-oa-dev[bot]` may edit Loom comments or manage Loom's reviews.
  Other reviewers publishing a holistic report post their own comment and
  omit automation markers. Never edit another reviewer's overview.
- As Loom with `--comment`, create a missing overview with `gh pr comment <PR>
  --body-file <file>`. Update the original by its exact issue-comment ID
  using `PATCH /repos/marin-community/marin/issues/comments/<id>`. Never use
  `--edit-last` or create a duplicate if editing fails.
- As Loom on the same head, skip unchanged writes. If a fresh verdict or actionable
  finding changed, update the overview in place. If another session published
  a competing assessment while this run was in progress, reload and reconcile
  it first. Stop on a stale head. Never overwrite a newer assessment blindly.
- [Reconcile the bot review](reporting.md#loom-change-requests) even when an
  unchanged overview needed no edit. Report any failed write to the caller.

### Optional new comment with follow-up findings

After editing the overview on a re-review, you may create **one new top-level
PR comment** for new or materially changed actionable findings, including
follow-up lint findings. This is a separate comment from the overview. Use
`gh pr comment <PR> --body-file <file>` and this format:

```markdown
🤖 Follow-up findings for <sha>. See the updated overview at <overview-url>

- **6. Should fix:** `<file>:<line>` <consequence>. <replacement>.

<!-- marin-holistic-followup:<sha> -->
```

Reuse the overview's finding numbers. Include only the new or changed
findings; omit the walkthrough, unchanged open findings, and resolved-item
status. If there are no new or changed actionable findings, edit only the
overview and create no new comment.

Before creating this comment, recheck the PR head and skip it if a comment
by `loom-oa-dev[bot]` already has that head's follow-up marker. Use the
follow-up marker only on this new comment; the overview keeps its overview
marker. Do not post inline review comments.

## Deslop follow-through

A deslop session launched from a posted packet on an `agent-generated` pull
request may apply only these items: tests to drop, aliases and re-exports,
duplicated helpers, nested conditionals replaced by lookups, stale docstrings
and comments, and checked-in evidence nothing reads. It then runs the
`simplify-code` skill over the branch diff. It never applies a blocker, any
item that changes behavior, or a PR currently flagged `VERDICT: NEEDS REWORK`
(unless explicitly requested by a maintainer review); those stay with the
author.

Before editing, verify the head repository is this repository. For automatic
cleanup, verify that the current Loom overview names this exact head, has
only the clear security marker, and has no rework marker. Stop if any check
fails. Never use automatic cleanup to address security findings.
Use the reviewed head as the baseline for validation. These checks also
fulfill `simplify-code` verification for this session. Run them once after
all cleanup edits.

- Review the cleanup diff with `git diff --check <reviewed-sha>`. Run
  `./infra/pre-commit.py --fix -- <paths>` on existing files changed by the
  cleanup. Skip lint when the cleanup only deletes files.
- Skip pytest for prose-only edits and deletion of standalone test cases or
  files when the remaining test setup and behavior stay the same. If a test
  is rewritten or cleanup edits executable code or shared test setup, name
  the affected tests and pass only their individual files or node IDs to
  `uv run pytest`. Keep default marker exclusions. A deleted test file is
  never a pytest target.
- Skip `infra/ci/run_tests.py`, bare pytest, package and repository suites,
  and another advisory lint review. Leave branch-wide validation to PR CI.

Push one commit whose subject starts with `Deslop` and names the reviewed sha.
Reply once with `🤖`, list what was removed, and end the reply with
`<!-- marin-deslop:<sha> -->`. If any test fails, post the findings without
pushing. One deslop commit per reviewed head. A head whose last commit is
itself a deslop commit is never deslopped again.
On a pull request without `agent-generated`, the session posts committable
suggestions and pushes nothing.
