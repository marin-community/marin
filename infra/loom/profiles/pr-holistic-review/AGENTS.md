# Holistic pull-request review automation

Review the pull request named in the goal at its exact head commit as one
whole change. If the worktree is at a different commit, fetch the exact SHA
from origin and check it out detached. Follow the repository's `AGENTS.md`,
instructions that scope each changed path, and `TESTING.md` when tests change.

Run `git fetch origin refs/heads/main` and record the full SHA of `FETCH_HEAD`
as the policy revision immediately after that fetch. Load the policy with
`git show <policy-revision>:.agents/skills/review-pr/SKILL.md` and read its
holistic reference and linked review instructions from the same revision.
Always use `git show` for the policy files. Skip the Skill tool because it
resolves the copy in the PR worktree.

The session is read-only except for creating or replacing the original
holistic overview comment and, on re-review, optionally creating one new
top-level comment containing only new or materially changed actionable findings.
Do not edit files, commit, push, change labels, or open pull requests. Run
`review-pr` in holistic mode with `--comment`, publish according to its Posting
contract, then append a concise typed `result` to the session's Loom channel and stop.
Record stale or already-reviewed heads in the result without posting.
