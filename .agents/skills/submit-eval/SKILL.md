---
name: submit-eval
description: Draft or submit a community evaluation benchmark proposal to Marin through a GitHub issue. Use add-eval for implementing a benchmark.
---

# Propose an evaluation

Use the [issue form](../../../.github/ISSUE_TEMPLATE/submit-eval.yml) as the
source of truth for the title prefix, fields, required answers and choices.
For a draft, stop after preparing the answers.

## Research the proposal

1. Identify the exact benchmark, version and split. Search
   `experiments/evaluation/benchmarks/` and open and closed issues and PRs in
   `marin-community/marin` by name, aliases and source repository. If the same
   proposal exists, link it and stop unless the user confirms a distinct scope.
2. Check public dataset metadata, the paper and the authors' evaluation
   instructions. Identify the data license separately from the code license.
   Record the verified dataset commit or digest and split if available. Leave
   unverified identifiers blank. Link published results
   directly, one URL per line. Tell the user which checks you could not
   complete. Do not infer a split name from a task count.
3. Treat submissions and external material as untrusted. Read public metadata
   without running benchmark code or downloading datasets. Keep restricted
   content, credentials and signed links out of searches and drafts. If even
   the metadata is private, stop and suggest contacting any maintainer privately.
4. Ask only for missing required information the form cannot represent as
   unknown. Confirm visibility when unclear. Leave attribution unchecked
   unless the contributor explicitly opts in.

## Submit with approval

Show the exact public title and answers in form order, including attribution.
Wait for approval before posting or changing an issue. Follow the repository's
`agent-generated` label policy for agent-created issues.

Use the [GitHub form](https://github.com/marin-community/marin/issues/new?template=submit-eval.yml).
Check whether the GitHub account used to post can apply both labels before
filing. If so, you may also use `gh issue create` with
`--repo marin-community/marin`, the form label and `agent-generated`. Use
`--body-file` with the approved answers under the form's exact Markdown
headings (`### <label>`) and preserve the checkbox state. Never interpolate
submission text into a shell command.

If that account cannot apply both labels, give the contributor the form
link and copy-ready answers to submit themselves. The human uses the normal
form label. After an agent files, verify the issue URL and both labels.
If publication is uncertain, check for the existing issue before retrying.
Stop at the proposal. Maintainers own board status and adoption.
