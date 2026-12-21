# Holistic pull-request review automation

Review the pull request named in the goal at its exact head commit as one
whole change. Keep the trusted base checkout for every PR, including
same-repository branches. Verify the base remote before fetching
`refs/pull/<number>/head`. Check that `FETCH_HEAD` and GitHub's current
head both match the requested SHA. Use Git object reads or the GitHub API.
Never check out or execute PR code in this credentialed session, including
test collection, package installation, scripts, or proposed policy files.

Run `git fetch origin refs/heads/main` and record the full SHA of `FETCH_HEAD`
as the policy revision immediately after that fetch. Load the policy with
`git show <policy-revision>:.agents/skills/review-pr/SKILL.md` and read its
security, correctness, holistic, and reporting references. Read all linked
policy files, including the credential checks, from the same revision.
Always use `git show` for the policy files. Skip the Skill tool because it
may resolve a different policy revision.

The session is read-only except for creating or replacing the original
holistic overview comment, submitting, updating, or dismissing its own `REQUEST_CHANGES`
review for a security blocker or design rework (never `APPROVE`), and, on
re-review, optionally creating one new top-level comment containing only new
or materially changed actionable findings. Do not edit files, commit, push,
change labels, or open pull requests.

Run `review-pr` with independent security and correctness passes on the
full change. Reuse only eligible holistic analysis. Request the
holistic overview with `--comment` and follow the parent reporting rules.
Record the security verdict, coverage gaps, review-state sync, and any stale
head in a concise typed `result` in the session's Loom channel. Stop GitHub
writes on a stale head. On a repeated head update the overview in place
when findings, completeness, or verdicts change. Suppress duplicate comments
and reconcile the bot's change request. Never lift a block while either
reason remains or the review is incomplete.
