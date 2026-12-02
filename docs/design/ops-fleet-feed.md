# Design: One Typed Feed for Fleet Alerts

## Problem

Supervisor agents babysit long-running fleet work — Zephyr pipelines, RL
rollout campaigns, ferry and canary runs — by re-running CLI checks
(`iris rpc controller list-tasks`, coordinator-log tails, thread dumps) on
their own cadence. A watching agent learns that a coordinator went zombie, a
worker pool stopped ramping, or a stage stopped advancing only when it polls
again, and two agents watching the same job duplicate every check. The signals
are fleet-wide and machine-produced, but they reach exactly one consumer: the
agent that happened to ask.

Grafana already evaluates fleet alerts, but its route ends at people: alert
state lives in Postgres, notifications go to Slack and Loom, and the
[alerting contract](https://github.com/marin-community/marin/blob/main/infra/grafana/README.md#alerting)
has no programmatic reader. An agent cannot subscribe to a Grafana rule, and a
Grafana rule cannot hold per-agent acknowledgment state or a reader position
that survives an agent restart. A query API is not a delivery mechanism:
without a position and an acknowledgment, a restarted agent must replay or
guess.

## Goals

- Let a fleet producer record a discrete, typed signal exactly once, durably,
  in a place any authorized consumer can read.
- Let a supervisor agent consume a bounded page of new events, advance a
  durable per-reader position, and acknowledge a condition so a restart does
  not re-act on it.
- Work from the agent's credentials and reach every cluster through the
  existing regional forwarding path — no new servers, relays, or protocol.

Non-goals: replacing Grafana for human monitoring, continuous metrics or
sampling (those stay in Grafana), alert routing to Slack, and any consumer
logic beyond the provided CLI.

## Consumers and producers

The concrete consumer is the fleet supervisor agent described in the Zephyr
[operating guide](https://github.com/marin-community/marin/blob/main/lib/zephyr/OPS.md):
it submits a pipeline, then watches child job states, stage progress, and
coordinator liveness for hours. Today those checks are ad-hoc CLI polls with
no shared state between sessions.

The first producers are the same class of tooling in code that needs to
escalate a durable signal rather than log a line a human may never read:
a difficulty reconciler noticing no-progress escalation (the existing
subscription in `scripts/ops/subscriptions.yaml`), and probe jobs verifying
the regional write path (`scripts/ops/ops_feed_smoke.py`). The feed carries
one producer's decision — "this supervised thing needs attention" — as an
event, not the underlying metrics.

The action an event enables is narrow and local to the consumer: a supervisor
agent polling its subscriptions sees the event and decides to investigate,
re-run its health check, or surface the condition to its user. The feed does
not execute anything.

## Why not the existing paths

- **Grafana**: alerts fire for humans over metrics. No programmatic
  subscription, no per-reader position, no machine acknowledgment. Monitoring
  that a human should see stays there.
- **Coordinator or job logs**: visible only to the agent that tails them, and
  only while it keeps polling. They are a diagnostic after attention exists,
  not a way to request it.
- **A new service**: another deployment, credential, and failure domain for
  one table's worth of append traffic. Finelog already has the durability,
  regional forwarding, and query path this feed needs.

## Solution

`ops.events` is a normal Finelog namespace: one row per event with a content
address (`event_id`), UTC timestamp, source, kind, severity, opaque subject,
JSON payload, and origin cluster. Producers register the table on first write
through `LogClient.get_table`; no server change. A stable `dedup_key` makes a
retried emit converge to one event ID.

Readers are pull-based and stateful on their own host:

- `poll` scans forward from the reader's saved sequence in bounded pages,
  filters by subscription (exact source or `*`, minimum severity), and
  suppresses duplicates.
- `ack` appends an ack row that closes the event's source, subject, and kind
  through that point for every reader; a later distinct event reopens it.
  Acknowledgment is a consumer decision written back to the shared feed, not
  server-side alert state.
- Reader positions live in a local SQLite state file. This keeps cursor
  writes out of Finelog (append-only data plus competing cursor updates would
  fight) and matches the deployment reality: the supervisor agent runs on one
  host at a time and moves rarely, and reader names are scoped by deployment
  when a state file is shared.

Events must not carry personal data or secrets; subjects are opaque
identifiers. Retention and compaction follow the namespace's normal policy.

## Alternatives considered

- **Postgres alert state**: adds a second database and a new serving path to
  avoid one SQLite file on the consumer host. The state is genuinely
  per-reader and local; sharing it centrally buys nothing today.
- **Acknowledgments as a separate table**: one namespace keeps the ordering
  guarantee (an ack's `seq` closes everything before it) without a cross-table
  transaction.
- **Server-side push**: no consumer can accept a push today, and a pull with
  a durable position is the same total work for the reader.

## Rollout

The feed is inert until a producer emits. Each producer is wired separately:
the reconciler escalates through `emit`, and probe jobs validate the regional
write path. A supervisor agent adopts it by adding a subscription and polling
between its existing checks — the CLI is the only surface it needs.
