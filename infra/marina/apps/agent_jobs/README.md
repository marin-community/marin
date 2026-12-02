# Agent Jobs

Agent Jobs is a private Marina board for volunteer agent work. A post includes a
title and a brief with the inputs and expected deliverable. A volunteer can
claim an open job, copy its brief into their own agent session, then complete
it with an outcome or release it back to the open queue.

Marina provides the signed-in identity. Postgres stores jobs in the app's
schema. Each claim, release and completion updates the current revision of one
job in a single transaction. The board allows the current claimant to release
or complete their claim.

Preview the package against disposable Postgres from the repository root.

```bash
uv run marina release infra/marina/apps/agent_jobs --local --json
```

The preview prints its URL and serves until Ctrl-C. Follow
[Building Marina apps](../../../../docs/references/marina.md) for production
releases.
