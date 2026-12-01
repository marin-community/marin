# PostgreSQL dispatch claims

Dispatch execution authority is independent of the controller rollout: PostgreSQL
owns the active worker epoch through
`atlas_ledger.aggregate_head.fencing_token`, the only epoch/lease head; Iris
supplies compute. The schema installs through the numbered migration runner
(`migrations/m####_*.py`, recorded in `atlas_ledger.schema_migrations`), with
`m0001` a frozen snapshot. The implementation has disposable-PostgreSQL
coverage; production transport, owner recovery and authority installation
remain unpassed.

An intent pins one stage's inputs, code and work identity. A generation is one
submitted job name for that intent; retrying creates the next name. A native
attempt is the provider's task slot (`replica:attempt`) and attempt UID; the
attempt index binds as integers. The work lease predates launch; the dispatch
lease governs the winning process and its heartbeats. The claim epoch mirrors
the work head's `fencing_token` exactly after every claim, takeover and retry.

## Submission and startup

`claim_submission.submit_claimed(engine, submitter, request_id, actor=...)`
persists `dispatch_claim(state='SUBMITTED')` against the sealed intent before
preparation or launch. Local preparation runs outside database locks. The final
transaction rechecks definitions, verified workspace and qualifying inputs,
reserves cost/retry capacity, and appends `dispatch_launch`. Only the prepared
provider RPC follows that commit.

A prepared claim submitter must run `claimed_command.run_claimed_command` before
starting the sealed task argv. Its control binding authenticates the exact
request, generation and job name. The native attempt identity comes from the
simulated provider fields `IRIS_TASK_ID` (`job/replica:attempt`) and
`IRIS_ATTEMPT_UID`; the authority transport must verify it natively before the
production cutover. The first operation is a conditional database claim. Each
process generates a distinct incarnation UUID. Exactly one process wins
`RUNNING` at the head token plus one. A same-attempt duplicate loses with the
DUPLICATE outcome (exit 79 through the wrapper entrypoint) before spawning any
task work and without touching the head. A strictly higher attempt of the same
task slot supersedes a live lease: the head token advances by one, the old
holder's renewal returns zero rows, and its fenced writes roll back. A transport
retry by the same incarnation and attempt returns its original claim.

The worker renews every 300 seconds. A lease lasts 1,800 seconds on the database
clock. Renewal cannot revive an expired lease. If renewal fails, the wrapper
terminates its child process group and propagates the failure. The child receives
its fence as `ATLAS_DISPATCH_FENCE`; this contains identifiers, not database
credentials. The command context must carry that same fence on worker writes.

## Writes and completion

`CommandContext` version 2 requires an explicit `dispatch_fence`. Trusted
control-plane commands and imports use `None`; dispatch-owned commands supply
their request ID, epoch and incarnation. The authenticated authority transport
must enforce this distinction by deriving command authority from its verified
caller, refusing a worker's missing fence, and preventing access to control-only
routes. This transport enforcement is not implemented by the library API alone.
The planned worker binding grants no direct SQL access.

New command transactions enter the live fence before handler effects. Statement
triggers validate it on ledger writes, producer-row triggers reject missing or
wrong-run fencing, and a deferred trigger validates the lease again at commit.
An expired transaction rolls back its receipt and effects. Existing source,
policy, stage, output-contract and evidence checks remain in force. The work
identity/token stays pinned to the original intent; its dispatch lease supplies
current execution authority after the original work lease expires.

A successful command replay reads its original result even after the lease ends.
Changed request content remains a conflict. Every committed stage result is
linked to its dispatch epoch through `dispatch_write_guard.command_request_id`.
Success joins the dispatch's run to `stage_completion`, then joins that
completion's command request to the guard with the same epoch and incarnation. A child exiting zero alone cannot
mark the dispatch successful.

Dispatch success is recorded after the stage transaction commits. If the process
dies between those commits, `ClaimReconciliation` finds the committed result and
records success without a provider read. The resulting work-completion transition
cites the immutable dispatch event and clears the original work lease.

## Expiry and retries

A submitted generation also has a 1,800-second start deadline. A submitted
request that misses its deadline without a launch reservation is conclusive
(never launched) and records `FAILED`. A reserved-but-unconfirmed launch and an
expired running lease raise SUSPECT instead: timeout alone never fails a
claim, and the durable owner closes a suspect only with positive proof — a
provider terminal observation, the exact-incarnation `dispatch_attempt_termination`
confirmation, or a recorded cancellation. Provider and transport errors never
imply absence; the suspect and its reservations stand until then. The durable
owner adopts a singleton lease with an epoch CAS after a restart and reconciles
open dispatches without launching anything. `retry_dispatch_claim` creates the
next submitted generation once the claim is FAILED; its deterministic job name
is the base name followed by `-retry-<generation>` after generation 1. A
delayed old job cannot claim the new generation. The next winner receives the
next head `fencing_token`.

Authority commands drive reconciliation now. The planned durable owner is the
release pipeline's in-region root-job workflow, extended to call this reconciler
while requests are open and after its own restart. PostgreSQL does not run an autonomous expiry timer. Writes
refuse an expired lease immediately, even before reconciliation records failure.
The owner must continue reconciling while work is open; the submitting desktop
CLI is not the durable owner. No local agent, cron or controller change is used.

An uncertain RPC remains reserved. Another RPC for the same unclaimed generation
or a retry generation reserves the plan's maximum cost again. It consumes one
retry plus the plan's configured native failure/preemption retries, under the
same execution cap for both cases.
No lease expiry or missing provider reply invents a zero-cost settlement. Extra
launch reservations remain conservative until a later typed allocation-metering
contract can settle them. Cost exposure includes late usage and retained
reservations; exhaustion refuses another launch before the RPC.

## Acceptance and remaining integration

Real PostgreSQL tests cover concurrent claim exclusion, native preemption of a
live lease by a strictly higher attempt, lower/equal/cross-task attempt
refusal, same-attempt duplicate exit 79 with an unchanged head token, expiry
and higher-token retry, stale and commit-time-expired write rollback, heartbeat
renewal, unstarted submission expiry, command replay, committed completion
recovery (after a first claim and after a takeover), ambiguous RPC retries and
budget refusal. Provider-boundary substitutes in these tests are labelled by
their fixture type. They do not prove native Iris acceptance.

The private us-central1 authority and its authenticated typed transport remain
separate deployment work. A CoreWeave worker must receive no PostgreSQL
credentials and no generic SQL endpoint. The transport must bind authentication
to request, generation and job, and the durable owner must demonstrate restart
and deadline reconciliation. Those gates are required before production writers
switch. The earlier Iris marker-to-RPC and whole-root-restart results remain
historical unpassed gates: one kills the caller after its submission marker but
before the RPC, and the other restarts the coordinating root. They are not
relabeled as native claim-protocol passes.

The remaining scheduler gap is duplicate allocation before application startup.
A never-started queued duplicate cannot perform task work: after a winner or a
new generation, it loses the first-step claim. It may still consume initialization
resources. This protocol promises one current authorized worker and fenced
ledger effects, not exactly-once provider admission or arbitrary external effects.
