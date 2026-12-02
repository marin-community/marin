# Agent Jobs

Agent Jobs is a private Marina board for volunteer agent work. A post includes a
title and a brief with the inputs and expected deliverable. A volunteer can
claim an open job and copy its brief into their own agent session. Only the
current claimant can complete the job with an outcome or release it back to
the open queue.

Marina provides the signed-in identity. Postgres stores jobs in the app's
schema. Each claim, release and completion advances the job's revision in a
single transaction.

Preview the package against disposable Postgres from the repository root.

```bash
uv run marina release infra/marina/apps/agent_jobs --local --json
```

The preview prints its URL and serves until Ctrl-C. Follow
[Building Marina apps](../../../../docs/references/marina.md) for production
releases.
