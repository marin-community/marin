# Review queue

Enter a GitHub handle under **Personal queue** to see PRs awaiting their review.
Pending PRs sort by the oldest last review or, for a first review, the oldest
opening date. Expand **Reviewed** to see open PRs already reviewed, newest
review first. The app remembers the last handle you submit in this browser.
Bookmark or share the resulting `#reviewer=<handle>` link to open that queue directly.

Use **Snooze** to set aside a pending PR for one day or one week. Expand
**Snoozed** to see when each PR is due back or return it early with **Unsnooze**.
Snoozes apply to the selected handle in this browser. Reviewer workload counts
include those PRs while they are still pending in GitHub.

The pill shows the selected reviewer's status. **Needs review** marks a first
review request. **Approved** shows their approval and stays out of pending
after a new commit until GitHub records a new request or the approval is no
longer current. **Updated** marks pending work on a changed head. **Re-requested**
marks a repeat request after approval or on the same head. **Reviewed** means
their review is complete with no pending action.

**Reviewer workload** shows pending reviews and other open PRs where the person
has already submitted a review.
Star a GitHub handle to pin it in this browser.

Marina serves the last complete open PR snapshot from Postgres. While the page
is open, it calls `POST ./api/sync` in the background. The endpoint refreshes
the open PR list and discovers every PR updated within the review metrics
window, currently seven days. After the initial scan, it pages through changes
since the last scan and keeps known PRs still in the window. Discovery runs at
most once every 15 minutes. Each call fetches detail and timeline data for up to
four missing or changed PRs, with a 20 second budget for upstream work. One Postgres
transaction advisory lock coordinates callers across instances. Other callers
keep reading the cache and can retry. Completed work is saved after a GitHub
error or timeout, and GitHub rate limit headers set a shared retry time.

Pending lines are additions plus deletions on open PRs with known diff sizes.
The Reviewer load column sums current diff sizes across the PRs a person
reviewed in the window, counting each PR once. The average response pairs an
individual review request with a submitted review in the same window. Expand a
reviewer to see their open PRs and the recent reviews behind the metrics.
The sync widget shows progress as PR details become available.

Validate or preview the package with:

```bash
uv run marina validate infra/marina/apps/review_queue
uv run marina release infra/marina/apps/review_queue --local --json
```

Release revisions using the [Marina app guide](../../../../docs/references/marina.md).
