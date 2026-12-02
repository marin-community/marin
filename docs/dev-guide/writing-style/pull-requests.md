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
- Describe concretely what this PR changed and why that change is necessary.
- Distinguish between prior and post-PR behavior, targeting the description at
  an engineer familiar with the Marin codebase but not specifically with this
  particular area.
- Write a body that works both on the PR page and as a commit message in
  `git log`.
- State the prior behavior or symptom, and how it was found when known. A
  reader should be able to tell what was wrong or missing and what the PR does
  about it. A one-sentence body is too terse when it names the fix but not the
  problem.
- Use active voice and describe the state as of the PR: "The loader now
  retries" or "Retry failed reads", not "Retries were added". When a
  present-tense sentence could describe either `main` or the PR, mark which one
  it means with "previously", "now", or "before this change".
- For a fix, state the intended behavior before the symptom, so a reader can
  judge both the bug and the fix: "Grug MoE training should route stacked
  expert matrices to MuonH and norm weights to Adam. Previously, the generic
  MuonH backend passed four-dimensional expert directions through without
  Newton-Schulz."
- Use "previously" only for behavior the PR changes. A rule the PR leaves in
  place stays in the present tense, even when it explains the motivation. A PR
  that adds one user to a budget tier writes "Users without an entry fall back
  to the default budget", not "Previously, users without an entry fell back".
- Headings are optional. A short body is usually plain paragraphs. When prior
  and post-PR behavior are easy to confuse, `Before` and `After` labels or
  headings can separate them. Do not add a heading that only restates the next
  paragraph.
- Use as many words as the review-relevant information needs and no more;
  benchmarks, reproduction details, or compatibility constraints may justify
  more.
- Keep concrete symptoms, measured results, baselines, and caveats when they
  explain the change or affect the review decision. State them once and link
  detailed evidence when the full record belongs elsewhere.
- End with `Fixes #NNNN` or `Part of #NNNN` when applicable.
- Put extended raw benchmark output and research history in an issue or source
  artifact and link it. Keep the reproduction detail and result summary
  needed to evaluate the change.

The body must stand alone, but it does not need to reproduce the diff. Delete:

- file-by-file or symbol-by-symbol inventories visible in the diff;
- lists of tests and assertions;
- `Testing`, `Validation`, `Verification`, `What`, `Changes`, or `Summary`
  scaffolds;
- claims framed as verdicts, such as `why this is correct`, `cleaner`, or
  `provably`, when a measured result or explicit technical choice says more;
- boldface, all-caps emphasis, checkboxes, emoji, and attribution or session
  trailers;
- filler openers such as `This PR`, `In this change`, or `Summary of changes`.

Use a list, table, or diagram only when it conveys steps, data, or a relationship
that is hard to express in prose. Markdown is not a completeness signal.

## Compress An Implementation Report

A template resource PR does not need separate `What`, parity-verdict,
reproduction, and companion-work sections. Keep the review-relevant facts:

```text
Title: [sft] Add the OpenCode chat template

SFT on OpenCode traces needs assistant-only loss masking with the OpenCode/Qwen3
tools-aware chat template. Marin previously had no template for this format, so
tool-call turns could not be masked.

Add the template and a dataset-format builder. Generation markers leave rendered
token IDs unchanged while defining the tokens included in the loss. The template
matched Axolotl token IDs on 60 sampled rows. Its static assistant mask
intentionally differs at turn boundaries. Preprocessing is in #7454.

Part of #7098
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
4. Check that the body states the prior behavior and the post-PR behavior, and
   that the title, body, and issue link agree with the actual branch scope.
5. After creating or editing the PR, fetch the published text with
   `gh pr view --json title,body` and correct any text added or altered by the
   publishing tool.

Use `printf %s '<title>' | wc -m` for the title. Inspect the body file itself
after drafting it.

The agent prose cleanup workflow defaults to leaving published descriptions
alone. It makes small edits only for egregious prose or agent attribution, such
as "written by Claude". A useful 80-character description is fine; length,
minor style issues, and harmless formatting alone do not warrant a rewrite.
It does not replace the author's exact-payload review.
