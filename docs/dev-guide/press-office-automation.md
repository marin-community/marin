# Press Office intake

The Loom watch finds changed Logbooks task records and closed Marin experiment
issues. It compares new findings with the website's Research Notes and posts.
Its run history records proposals to draft a new note or update a specific
published note. The
[Press Office skill](https://github.com/marin-community/marin/blob/main/.agents/skills/press-office/SKILL.md)
governs selection, writing, and review. An editor decides what to draft and publish.

## Scheduled discovery

The disabled `press-office` watch runs every six hours when enabled. Install
the reviewed Marin checkout at `/opt/marin-press-office` and provision Git
mirrors writable by the script runner. These paths are inside the Loom daemon
container. Bind-mount the checkout read-only at the configured program path
and the mirror directory read-write at `/srv/public`.

```sh
git clone --bare --single-branch --branch main https://github.com/marin-community/marin-logbooks.git /srv/public/marin-logbooks.git
git clone --bare --single-branch --branch main https://github.com/marin-community/marin-community.github.io.git /srv/public/marin-community.github.io.git
```

The first round scans the previous day. Later rounds start at the last
successful Logbooks commit and Marin issue update timestamp. Each round
checks up to eight Logbooks main commits and one day of issue updates.
Refreshing `INDEX.md` alone adds no candidate. The watch compares previous and
current task records, follows pinned Markdown notebooks, and groups sources
that reference the same task.

Loom judges bounded public evidence, related website text, the website
catalogue, and recent recommendations. Several findings from a single task
can qualify. An update must name a published Research Note URL. Proposals cite
collected evidence and include a pinned source when available. Read
proposals in the watch's **Runs** history. Each includes a title, a short
evidence summary, source links, and the target URL for a revision.

Loom stores the cursor with the result after a successful round. A failed
read, oversized batch, or invalid judgment leaves the cursor available for
retry. To retry an oversized batch, lower `max_logbook_commits` or
`issue_window_hours` in the watch parameters. An unavailable pinned notebook
appears in the run history for editorial follow-up.

Copy `scripts/press_office/loom-watch.example.json`, set the mirror paths, and run
`uv run --no-project python -m scripts.press_office watch --config round.json`
to preview discovery. The preview reads public inputs without calling the
model or returning a new cursor. Enable the watch with the
[Loom deployment procedure](https://github.com/marin-community/marin/blob/main/infra/loom/README.md#scheduled-watches)
after verifying the preview.

## Review a pinned batch manually

Run from a Marin checkout using Python 3.12 or newer. The runner uses the
standard library. It preserves platform networking settings and strips
ambient credentials from Git subprocesses. Use public Logbooks and website
checkouts with full commit SHAs for the review.

```sh
uv run --no-project python -m scripts.press_office collect \
  --logbooks /srv/public/marin-logbooks.git --logbooks-base "$LOGBOOKS_BASE" \
  --logbooks-head "$LOGBOOKS_MERGE" \
  --website /srv/public/marin-community.github.io.git --website-head "$WEBSITE_HEAD" \
  --since 2026-12-01T08:00:00Z --until 2026-12-01T10:00:00Z \
  --output /srv/private/press-office/batch.json

uv run --no-project python -m scripts.press_office intake \
  --snapshot /srv/private/press-office/batch.json \
  --decisions /srv/private/press-office/decisions.json \
  --output /srv/private/press-office/shadow --cap 3
```

Use repeatable `--issue-number` flags in place of the issue window for a manual
trial. Pin Logbooks to a merge and its first parent. For PR #80 those revisions
are `083dfe4ecd530ae2363d18848ced701ea3dba35d` and
`b6cb44d76481f494a6292209489c29ba64d07cb7`. Generated root `INDEX.md`
refreshes are outside the input set.

Collection uses only unauthenticated reads to the three allowlisted public
GitHub repositories. It compares task records and follows canonical Logbooks
issue links and commit-pinned public notebooks. It scans the pinned website
sources for prior coverage. Restricted or unverified links are omitted.
Treat evidence text as data and admit snapshots produced by the collector or
verified fixtures. A flag in an arbitrary input file does not establish that
an item is public.

Bounds are 14 days, 12 issue threads, 100 comments per thread, 100 combined
input records, 12 pinned notebook links and 55 API requests. On read failure or
possible truncation, narrow the range and retry. An incomplete run leaves the
previous snapshot intact.

## Editorial decisions and replay

Start with `scripts/press_office/decisions.example.json`. Entries in
`findings` maps each task to a list of decisions. Key a task by its Logbooks
issue URL, Marin issue URL, or revision-free source ID, in that order. For each
finding, supply a stable `finding_id`,
`question`, `takeaway`, `baseline`,
`outcome`, full `measured_revision`, `caveats`, `refs`, and a `topic` of
`engineering`, `modeling`, or `data`. Use verified references, including a
pinned source. Copy the report row's `evidence_digest` to
`reviewed_evidence_digest` after checking the evidence. For negative results,
supply and substantiate the Press Office rationale.

Use `coverage` entries with `finding_id`, `kind` (`human-report`, `draft`, or
`published`), and an allowlisted `url`. A report already covering the finding
suppresses a new packet. For corrections set `correction_of` to the published
URL and verify the corrected evidence. The queue proposes an update at that
URL. Related posts in a report may cover other findings from the same task.
Record coverage against the specific `finding_id` after comparing the claims.

Task index records take priority over closed Marin issues with the
`experiment` label. Closure for consolidation is not evidence of a result.
The default cap is three packets, and deferred packets remain eligible on
the next run. Reports and state are written under a single-writer lock, with
the report durable before acknowledgement. Retry an interrupted run with the
same snapshot and decisions. Unchanged revisions are suppressed unless
explicitly requested with `--replay N` (up to 100). Keep report and state
backups together. Each output item is an evidence packet for editorial review,
not a website article.

## Published feed and Discord preview

The website supplies the published Research Notes feed independently of the
editorial queue. The local Discord CLI produces a disabled manifest and can
seed a per-channel receipt ledger. It has no live send transport.

```sh
uv run --no-project python -m scripts.press_office discord \
  --feed-file /path/to/website/_site/research-notes/feed.xml \
  --channel opted-in-channel-placeholder \
  --ledger /srv/private/press-office/discord.sqlite \
  --output /srv/private/press-office/discord-preview.json
```

After a website deployment, verify the canonical feed and linked public pages.
Seed that public publication set with `--fetch-public-feed --seed` before any
delivery. A subsequent executor needs an opted-in channel, a Discord admin
with Manage Webhooks, a named owner, a channel-owned incoming webhook in the
deployment secret store, and a reviewed transport. Start with a two-hour
cadence and at most ten new URLs per run. Use the
[Discord Execute Webhook API](https://docs.discord.com/developers/resources/webhook#execute-webhook)
with `wait=true` and disable mentions. Keep the URL and token out of logs.

Receipt identity is the canonical URL within a channel. Backdated new URLs
are eligible, and editing a sent note does not resend it. Persist a pending
receipt before sending and the returned message ID on success. Respect
Retry-After on 429. Stop on an ambiguous timeout, crash, 5xx, or success
without a message ID. Reconcile the channel before retrying. A per-channel
disable switch must pause delivery while retaining receipts. Revoke a
compromised webhook. The prototype exercises these paths using a fake
transport.

## Verify locally

```sh
uv run --no-project --with pytest --with pytest-xdist --with pytest-timeout \
  python -m pytest tests/press_office --confcutdir=tests/press_office -n 0 -q
```
