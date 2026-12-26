# Report the combined review

Only the parent reviewer performs these steps. Apart from the initial Loom
metadata lookup, read discussion and prior findings after the independent
assessments. Validate each finding against the applicable rubric, including
security concerns raised by other reviewers. Use static source and existing
CI evidence only. Never execute PR code in any pass, including parent
reconciliation or same-repository reviews.

Return the reviewed SHA, security verdict and rationale, actionable findings,
coverage limits, and any reused design analysis. Include evidence and a fix
for each finding. Preserve unresolved items when reusing an overview. Report
a confirmed security finding as a blocker regardless of the design verdict.
Surface recent releases and unknown publication dates in the security
rationale, even with no confirmed defect. Preserve the evidence and the
recommendation to wait or proceed. Never call an incomplete assessment clean.

## Sensitive findings

These rules take precedence over requests for snippets, line links, inline
comments, or examples. Apply them to every pass, handoff, and output.

- Never reproduce secrets, private records, sensitive locations, or access
  instructions in comments, suggestions, session logs, or telemetry. Do
  not test a credential. If an inline comment or link would expose the
  material, use a safe top-level summary and retain the verdict. Redact
  telemetry before serialization. If the path, line, or summary cannot
  safely be recorded, omit that finding row. Retain the invocation and
  security verdict even when no finding rows can be sent.
- For a credible exposure, alert the caller privately with the minimum
  safe context and recommend prompt owner-led containment. If no private
  route is available, flag the need for private maintainer review without
  disclosing the evidence. Do not contact others, revoke credentials,
  erase artifacts, or change access as part of a review.
- For a disclosed credential, recommend revocation or rotation, invalidation
  of derived access, review of retained copies and affected identities,
  and preservation of restricted audit evidence. Require confirmation of
  containment before resolving the finding. A cleanup commit or deleted
  artifact alone cannot establish that access has ended.
- Keep unrelated pre-existing exposures out of public PR findings and the
  PR verdict. Raise them privately with the caller. Distinguish confirmed
  exposure, possible reach, and observed use. Avoid attribution.

See [GitHub's guidance on leaked secrets](https://docs.github.com/en/code-security/secret-scanning/working-with-secret-scanning-and-push-protection/remediating-a-leaked-secret).

## Telemetry

Use `uv run infra/codehealth/log_stats.py` from a separate trusted checkout
or an unchanged trusted base checkout. Skip it if the PR controls the helper,
its imports, dependency resolution, configuration, or execution environment.
Send one best-effort JSON event per pass performed, even when clean or
posting is suppressed. Never retry on failure. Set the
actual PR number, CLI, trigger (`local` or `loom`), `head_sha`,
`merge_base_sha`, and PR head `git_branch` explicitly. The trusted checkout
can point to a different revision. Record each safe finding once under its
owning pass, giving security precedence.

| Pass | `tool` | `invocation.variant` | Finding code |
| --- | --- | --- | --- |
| Security | `review-pr-security` | `blocked`, `incomplete`, or `clear` | `security` |
| Correctness | `review-pr` | `complete` or `incomplete` | Correctness category |
| Holistic | `review-pr-holistic` | `full`, `delta`, or `incomplete` | Holistic category |

Pure reuse emits no holistic event. Use an empty findings array for zero
confirmed defects. The security variant records the verdict independently
of the count. For example, a completed security assessment with a blocker
sends this payload with placeholders replaced and values JSON-encoded.

```json
{
  "tool": "review-pr-security",
  "invocation": {
    "trigger": "local",
    "agent_cli": "codex",
    "pr_number": 123,
    "head_sha": "<reviewed head>",
    "merge_base_sha": "<merge base>",
    "git_branch": "<PR head branch>",
    "variant": "blocked",
    "agent_exit_code": 0,
    "timed_out": false
  },
  "findings": [["src/jobs.py", 80, "security", 1.0, "Missing job ownership check"]]
}
```

## Publication

Without `--comment`, stop after returning the assessment. With it, recheck the
head immediately before each write. Stop on mismatch. Begin every comment
and review with `🤖`. For a holistic report follow the
[overview posting rules](holistic.md#posting) instead of inline publication.

### Inline publication

Keep closed PRs, drafts, automated dependency updates, and trivial changes
private unless a maintainer requests posting. Return findings even when
publication is suppressed. Check all pages of issue and inline comments for
`<!-- marin-correctness-review -->` from the authenticated reviewer or
`loom-oa-dev[bot]`. Suppress duplicate comments only. A prior marker cannot
suppress a new finding, especially a security blocker.

Post each new code finding once with a changed line, impact, and correction.
Use the GitHub inline-comment tool with `confirmed: true`. Cite other code
with full-SHA links. Use a committable suggestion only for a complete,
small, self-contained fix. Group title and description issues in one
top-level comment. Include the security verdict and any coverage gaps in
a top-level summary if the inline comments do not convey them. For a complete
clean review, say `No issues found.` once. End each comment with
`<!-- marin-correctness-review -->`. Inline publication alone does not
authorize submitting or dismissing a formal review.

## Loom change requests

Only the authenticated `loom-oa-dev[bot]` in a publishing Loom review can
manage these requests. Use the parent's verified assessments for the current
head. Never derive clearance from missing markers, quoted text, a stale
overview, or a failed pass. Verify the head again before each mutation.

List all pages of `GET /repos/marin-community/marin/pulls/<PR>/reviews`.
Manage only active `CHANGES_REQUESTED` reviews by this bot with the dedicated
`<!-- marin-review:block -->` footer or its previous
`<!-- marin-holistic-verdict:needs-rework -->` footer. Leave all other
reviews untouched. Never approve. If this bot authored the PR,
report the blocker in the overview and session result without requesting changes on itself.

| Current evidence | Action |
| --- | --- |
| Security BLOCKED **or** design NEEDS REWORK | Require changes even if the other pass is incomplete. |
| Security CLEAR, design NO REWORK, and review complete | Dismiss the bot's managed requests after verifying the updated overview and resolution of prior blockers. |
| Anything else, including INCOMPLETE | Preserve existing requests, surface the gap, and withhold a clean verdict. |

Keep one active request while **either** reason remains, even if the reason
changes. Link to the maintained overview for current reasons. When an old
rework-only message becomes inaccurate, update the bot's own review body
in place via `PUT /repos/marin-community/marin/pulls/<PR>/reviews/<review-id>`
with the neutral message and footer below. If editing fails, retain the
block and report the failure. Never dismiss and resubmit to change reasons.
When a request is required
and none is active, submit it at the verified head. If posting the overview
failed, still request changes with a safe summary and omit the link. Never
dismiss after an overview write failure.

Use the verified PR number, full SHA, and overview URL.

```bash
gh api --method POST "repos/marin-community/marin/pulls/$pr/reviews" \
  -f commit_id="$sha" -f event=REQUEST_CHANGES \
  -f body="🤖 Please resolve the blocking findings in the review at ${overview_url}

<!-- marin-review:block -->"
```

For each authorized dismissal, use
`PUT /repos/marin-community/marin/pulls/<PR>/reviews/<review-id>/dismissals`
with a message identifying the verified head and resolved reasons. Re-read
review state after writes and report failures or missing enforcement in
the session result. Never claim a merge is blocked from the verdict alone.
