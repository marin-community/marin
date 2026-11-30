# Pull Requests And Commit Messages

Use this file for commit messages and pull request titles and bodies. The PR
body becomes the squash-merge commit message, so the two media use the same
voice: neutral, compact, and useful in `git log`.

## Write The Title

- Use an imperative sentence of at most 72 characters.
- Name the outcome, not the activity or implementation inventory.
- Use an optional `[scope]` prefix. Do not add `feat:`, `fix:`, or another
  conventional-commit prefix.
- Remove adjectives, authoring-tool or agent-provider names, emoji, and trailing
  punctuation.

Prefer `[sft] Add the OpenCode chat template` over
`feat(sft): opencode tools-aware chat template resource + Levanter chat-format wiring`.

## Write The Body

- Treat the body as a permanent changelog entry. It must make sense to a
  competent reader who was not part of the authoring session and may encounter
  it months later. This follows the Linux kernel's guidance for
  [describing changes](https://docs.kernel.org/process/submitting-patches.html#describe-your-changes).
- Use exactly three `##` headings, in this order: `Context`, `Before`, and
  `After`. Write plain paragraphs under each. A small change may need one
  sentence per section.
  - **Context** says why the change exists: the problem, constraint, or goal,
    and the background a cold reader needs to follow the rest.
  - **Before** describes the behavior or state before the change. Give the
    concrete symptom, error, measurement, or limitation.
  - **After** describes the behavior after the change. Give measured results,
    remaining caveats, and choices the reviewer should know about.
- Use as many words as the review-relevant information needs and no more. Three
  one-line sections are too terse when a reader cannot tell what broke or how
  the change was checked; benchmarks, reproduction details, or compatibility
  constraints may justify more.
- Keep concrete symptoms, measured results, baselines, and caveats when they
  explain the change or affect the review decision. State them once and link
  detailed evidence when the full record belongs elsewhere.
- End with `Fixes #NNNN` or `Part of #NNNN` after the `After` section when
  applicable.
- Put extended raw benchmark output and research history in an issue or source
  artifact and link it. Keep the reproduction detail and result summary
  needed to evaluate the change.

The body must stand alone, but it does not need to reproduce the diff. Delete:

- file-by-file or symbol-by-symbol inventories visible in the diff;
- lists of tests and assertions;
- headings other than `Context`, `Before`, and `After`, such as `Testing`,
  `Validation`, `Verification`, `What`, `Changes`, or `Summary`;
- claims framed as verdicts, such as `why this is correct`, `cleaner`, or
  `provably`, when a measured result or explicit technical choice says more;
- boldface, all-caps emphasis, checkboxes, emoji, and attribution or session
  trailers;
- filler openers such as `This PR`, `In this change`, or `Summary of changes`.

Use a list, table, or diagram inside a section only when it conveys steps, data,
or a relationship that is hard to express in prose. Markdown is not a
completeness signal.

## Compress An Implementation Report

A template resource PR does not need separate `What`, parity-verdict,
reproduction, and companion-work sections. Keep the review-relevant facts under
the three headings:

```text
Title: [sft] Add the OpenCode chat template

## Context

SFT on OpenCode traces needs assistant-only loss masking with the OpenCode/Qwen3
tools-aware chat template. Part of #7098.

## Before

Marin had no template for this format, so tool-call turns could not be masked
correctly.

## After

Add the template and a dataset-format builder. Generation markers leave rendered
token IDs unchanged while defining the tokens included in the loss. The template
matched Axolotl token IDs on 60 sampled rows. Its static assistant mask
intentionally differs at turn boundaries. Preprocessing is in #7454.
```

The diff shows constant names and test cases. Linked artifacts can hold the
complete parity data.

## Check The Exact Payload

Before committing or calling `gh pr create` or `gh pr edit`:

1. Read the exact title and body that the command will receive, not the notes
   used to draft them.
2. Count the title characters. Inspect the body length as a signal, not a gate:
   shorten text that narrates the diff, but retain evidence and caveats a future
   reader needs.
3. Apply the [prose review](review-prose.md). Delete every sentence that
   does not add behavior, motivation, evidence, a caveat, or an issue link.
4. Check that the body has the `Context`, `Before`, and `After` headings in
   that order, and that the title, sections, and issue link agree with the
   actual branch scope.
5. After creating or editing the PR, fetch the published text with
   `gh pr view --json title,body` and correct any text added or altered by the
   publishing tool.

Use `printf %s '<title>' | wc -m` for the title. Inspect the body file itself
after drafting it.

The agent prose cleanup workflow defaults to leaving published descriptions
alone. It makes small edits only for egregious prose or agent attribution, such
as "written by Claude". It does not add or remove the three section headings;
length, minor style issues, and harmless formatting alone do not warrant a
rewrite.
It does not replace the author's exact-payload review.
