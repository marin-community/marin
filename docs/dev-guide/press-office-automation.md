# Press Office shadow intake

The shadow runner collects pinned public evidence, returns a bounded queue of
reviewed findings, and recommends where recent experiment records should live.
It writes local reports and receipts. The
[Press Office skill](../../.agents/skills/press-office/SKILL.md) governs writing
and review. Publication is an editor's decision.

## Collect and review a batch

Run from a Marin checkout using Python 3.12 or newer. The runner uses the
standard library. It preserves platform networking settings and strips
ambient credentials from its child environment. Use public Marin, Logbooks,
and website checkouts and pass the full commit SHAs for the review.

```sh
uv run --no-project python -m scripts.press_office collect \
  --marin /srv/public/marin --marin-base "$MARIN_BASE" --marin-head "$MARIN_HEAD" \
  --logbooks /srv/public/marin-logbooks --logbooks-base "$LOGBOOKS_BASE" \
  --logbooks-head "$LOGBOOKS_MERGE" \
  --website /srv/public/marin-community.github.io --website-head "$WEBSITE_HEAD" \
  --since 2026-12-01T08:00:00Z --until 2026-12-01T10:00:00Z \
  --output /srv/private/press-office/batch.json

uv run --no-project python -m scripts.press_office intake \
  --snapshot /srv/private/press-office/batch.json \
  --decisions /srv/private/press-office/decisions.json \
  --output /srv/private/press-office/shadow --cap 3

uv run --no-project python -m scripts.press_office audit \
  --snapshot /srv/private/press-office/batch.json \
  --output /srv/private/press-office/routing.json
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
previous snapshot intact. Acquisition of new pinned batches and cursor
advancement are separate from this prototype.

## Editorial decisions and replay

Start with `scripts/press_office/decisions.example.json`. Entries in
`findings` are keyed by canonical Logbooks issue URL or fallback Marin issue
URL. Supply a stable `finding_id`, `question`, `takeaway`, `baseline`,
`outcome`, full `measured_revision`, `caveats`, `refs`, and a `topic` of
`engineering`, `modeling`, or `data`. Use verified references, including a
pinned source. Supply `reviewed_evidence_digest` from the canonical JSON
evidence array in `scripts.press_office.intake.evidence_for`; for a grouped
record use the ordered union of its sources and linked records. For negative
results supply and substantiate the Press Office rationale.

Use `coverage` entries with `finding_id`, `kind` (`human-report`, `draft`, or
`published`), and an allowlisted `url`. A report already covering the finding
suppresses a new packet. For corrections set `correction_of` to the published
URL and verify the corrected evidence. The queue proposes an update at that
URL. The prototype admits one finding per canonical task and holds any claim
without reviewed evidence.

Task index records take priority over closed Marin issues with the
`experiment` label. Closure for consolidation is not evidence of a result.
The default cap is three packets, and deferred packets remain eligible on
the next run. Reports and state are written under a single-writer lock, with
the report durable before acknowledgement. Retry an interrupted run with the
same snapshot and decisions. Unchanged revisions are suppressed unless
explicitly requested with `--replay N` (up to 100). Keep report and state
backups together. Each output item is an evidence packet for editorial review,
not a website article.

## Report-only routing

The audit returns a source permalink and revision, a disposition, reason,
alternate destination, confidence, and existing Logbooks links. Keep
coordination issues with canonical Logbooks pointers and maintained runnable
recipes in Marin. Route the design discussion, notebook, and supporting trial
evidence to the coordinating Logbooks issue and Marin-derived research branch.
Keep the existing Marin issue or PR permalink for any implementation decision.

Public controls include [#12586](https://github.com/marin-community/marin/issues/12586)
as a coordination tracker, [#12103](https://github.com/marin-community/marin/issues/12103)
for follow-up review, [#10784](https://github.com/marin-community/marin/issues/10784)
and [PR #10790](https://github.com/marin-community/marin/pull/10790) linked to
Logbooks #20, and [PR #12074](https://github.com/marin-community/marin/pull/12074)
and [PR #12540](https://github.com/marin-community/marin/pull/12540) as
maintained runner and launcher controls. Apply recommendations after checking
the evidence.

## Loom deployment proposal

The current Loom scheduler supports Python script watches. Replay a script
round with `python -m scripts.press_office watch --config round.json`. Use
`scripts/press_office/loom-watch.example.json` for the envelope and
`loom_program.py` for the absolute-path program. Only the counts and report
path enter the scheduler log. Store packets and decisions outside public
Actions artifacts.

For an approved shadow trial, install the reviewed pinned checkout read-only
at `/opt/marin-press-office`. Use a dedicated unprivileged UID, public network
access, no secret mounts or write tokens, and a private `0700` data directory.
Confirm filesystem isolation from the Loom service and its credentials.
Register the following under `marin-loom:watches` only after operator review.

```yaml
press-office-shadow:
  enabled: false
  cron: "0 10 * * 1-5"
  timezone: UTC
  runTimeoutSeconds: 300
  program: /opt/marin-press-office/scripts/press_office/loom_program.py
  profile: watch
  capabilities: [observe]
  scope: {}
  params:
    snapshot: /srv/private/press-office/batch.json
    decisions: /srv/private/press-office/decisions.json
    output: /srv/private/press-office/shadow
    cap: 3
```

A Marin/Loom operator approves the code, owner, isolation, retention and batch
admission before any rollout. Use the existing Loom deployment procedure.
Pause the named watch to stop it. Retain receipts and reports and restore
them together when rolling back to an earlier approved revision. This
proposal uses a weekday review cadence. The admitted batch remains fixed
until replaced by a maintainer or a reviewed acquisition process.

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
