# Atlas PostgreSQL foundation

The `postgres` extra provides the isolated `atlas_ledger` schema, eight typed
workflow command contracts, execution handlers and pull reconciliation.
`ExecutionService` implements `start_work`, `register_output` and `finish_stage`.
The other five command handlers, production authorization and workflow cutovers
remain pending. Existing catalog publication and legacy lifecycle inputs remain
in use. Experiment bindings expose an explicit CPU submission method; importing
these modules or running the test suite never submits a live job.
`commands.AtlasCommands` is the eight-method target protocol; no complete
implementation of that protocol is supplied yet.

## Authority boundary

The maintained [catalog loader](../../../../../infra/marina/apps/rl_data_catalog/load.py)
owns serving snapshots and advances `atlas_current`. Its proposed
`atlas_source_lifecycle` and load/count provenance integration remain unlanded;
those draft tables are not serving authority. The shared
`finestore.rl.lifecycle.LifecycleRow` contract has landed separately. Its future
adapter will import immutable loader output before an explicit authority switch.
This library imports no code from `infra/**`.

A source identifies a dataset. A source version fixes its upstream revision and
converter, grader and environment definitions. A definition is an immutable,
versioned behavior or configuration contract, such as a grader, image or review
protocol. A population records exact task membership at one processing stage for
one source version; task occurrences preserve original rows and multiplicity.

`catalog_snapshot.legacy_load_id` records catalog import provenance. It does not
identify a materialized data release. `catalog_entry` preserves Available,
Pending, Excluded and Deprecated labels. Unpinned intake can have a source-level
entry or Pending/Excluded lifecycle transition without a source version or
invented upstream revision. Admitted always requires a real version and population. Missing historical
actors remain missing; an import records the importer, not an invented producer.

`AdmissionState` describes the new admission decision stream. It does not rename
the canonical catalog `SourceStatus`. Mapping legacy Available to admission
preserves its version, evidence and legacy policy; import does not requalify it.
Known Pending intake is catalog-known and cannot enter unknown-only ingest.

An explicit, serialized cutover is required before any new lifecycle writer or
frontend query uses the new ledger. After each writer cuts over, its legacy files
become generated exports with hand edits rejected. Until then its existing legacy
inputs remain authoritative. Production placement, roles and credentials
require explicit operational approval before provisioning.

## Schema installation

`schema.install_schema(connection)` requires an explicit PostgreSQL transaction.
It takes a transaction-scoped migration lock, installs the ordered SQL resources,
and records each migration's digest. Reinstall verifies those digests. A changed
installed migration or an unknown newer migration is refused. Migration 2 adds
dispatch contracts, budget accounting and output roles while preserving the
foundation migration. Migration 3 adds an immutable marker before external
submission. Earlier migration resources are unchanged. The installer creates no roles,
credentials, serving-table updates or current-catalog pointer changes.
Migration 2 refuses unresolved dispatch intents from migration 1 rather than
inventing their missing descriptors. Resolve them under their original execution
contract before upgrading.
Here unresolved means an intent has no typed terminal-result row. The install
failure rolls back migration 2. There is no repair command in this library for
legacy execution state; use the original execution owner's reconciliation path.

The SQL contains immutable identity and evidence facts, typed kind children and
foreign keys, population/task indexes, claims, selections, release membership,
dispatch intents and observations, usage records, transition events and derived
heads. The SQL is packaged with FineStore so a worker uses the same pinned
migration as its caller. Every new or substantially rewritten file stays below
500 lines.

Reference integrity and immutable facts are enforced in PostgreSQL. Append
transitions under a locked head; the event, its expected revision, fencing token
and the derived head update commit together. A rollback advances neither. A
successful claim receives a monotonic fencing token. The command handlers must
also validate authenticated authority, active lease, allowed state transitions,
policy and evidence. The execution subset implements these checks against the
ledger. Its intake-authority binding is mandatory; only disposable scratch
authority is supplied here. There is no production catalog-authority binding.

An execution owns one workflow request and its budget. Its work items hold leases
and fences; a run records one attempt of a named stage. A stage completion records
the winning run and generation, with an explicit predecessor when replaced.
Generation is the completion sequence for one `(execution_id, stage_key)`:
the first winner is generation 1; replacing it names that completion in
`supersedes_completion_id` and increments the generation. A failed attempt or
lease takeover does not itself start a new generation.
Aggregate revisions sequence events; code revision identifies repository code.
The reuse key pins inputs, definitions, code and output contract rather than an
attempt number. Work ownership does not itself select or publish a stage result.

Task identity is content-derived under a pinned protocol definition. The experiment
adapter reuses `taskcompendium.identity.task_identity`: it excludes provenance
(id/source/tags/labels), preserving behavior, grader and resource contracts.
`task_index` stores one content identity per population. `task_occurrence` preserves
every original row, alias, serialized-content digest and payload locator, including
raw duplicates. Run revisions never enter the matching key. Dedup evidence names
the exact dropped and retained occurrences.

Typed children are sealed with their parent transaction using durable `fact_seal`
rows. Later appends require a replacement fact. Release membership remains writable
until sealing, with parent locks serializing concurrent sealing and child insertion.
Dump/restore preserves seal rows; this does not depend on transaction IDs or xmin.

## Evidence and release backups

All receipts and decision evidence live in typed PostgreSQL rows: census counts,
dedup and overlap matches, oracle/noop controls, lexical summaries, task QC
observations and issues, per-task solver scores, backend probes, drift results,
license/privacy/exclusion evidence and release manifests. Imported evidence keeps
its original URI, digest and importer; the URI is provenance, not authority.
Prompts, rubrics, policy requirements and source-file manifests are relational or
inline text. Raw datasets, weights, images and trial transcripts remain
digest-registered payload artifacts. An evidence-only stage can complete with
`stage_evidence` links and no object output. No free JSON evidence is accepted.

The schema models the following required backup protocol. Its private HF upload,
scratch restore and finalize runtime remain unimplemented.
Every release seal, release publication and phase cutover must prepare a backup
intent. Per-fact `fact_seal` rows do not trigger backups. Seal/publish must
freeze exact membership, take a consistent read-only snapshot for pg_dump and
counts, upload to a private open-athena HF dataset, restore in scratch Postgres,
then finalize in a short transaction. Finalize checks current authority, matching
prepared/sealed membership and code identity, the verified dump, non-empty restored
counts/invariants, compatible evidence destination and all live eligibility again.
`CodeIdentity` pins the full repository revision and execution code-tree SHA256.
Its `clean` flag must be true, and finalize must match the prepared identity.
The canonical tree scope and hashing implementation belong to the pending workflow
binding; this foundation supplies the typed value, not a code-identity generator.
Restored counts must cover every ledger table, including legitimate zero-row
tables. The invariant list must contain the schema/migration identity, selection
heads, lifecycle counts and applicable release membership checks. Non-empty
means those check lists exist, not that every table contains data.
`authority_head` is one global revision for decisions, claim applications, source
and measurement selections, definition retirement, invalidations and blocking
privacy evidence. Each prepare records that revision. Finalize locks the head;
any intervening advancement invalidates the prepare, including changes to other
sources. Network calls must never hold that lock.
Drift or revocation invalidates the prepare and requires a new prepare and backup.
A failed backup or incompatible restriction blocks publication with a typed
reason; decision evidence is never omitted to make a backup succeed.

Historical incompatible evidence always blocks. Unresolved evidence is preserved
and blocks until a current source-scoped privacy decision for the same source
permits private HF storage, explicitly applies to history and cites that exact
evidence row. Uncited or newly recorded uncertainty remains blocking, as do current
unresolved or incompatible decisions.
New unresolved or incompatible evidence advances the locked authority head. It
cannot race past finalization, and a prepare made before it committed is stale.
Compatible unselected evidence does not change authority.

The dump contains its intent and all earlier receipts. Its own append-only
receipt follows upload and restore; the immutable HF restore manifest links the
intent, dump digest, schema, counts, code and receipt. Restore reconciles that
receipt idempotently after verifying the manifest. This is the sole narrow
self-reference exception. No HF repository or backup service is provisioned by
this foundation. Evidence size has not yet been measured; production placement
will use a measured inventory, with large dumps staged in-region.

## Command transactions

Every request carries an opaque authenticated service/person reference, request
UUID, policy ID and policy digest. Persist a separate canonical digest of the
entire versioned request and its typed result in the same transaction as its
effects. An identical retry returns the previous result;
the same request ID with different content fails. Caller-supplied lease and
verification values are assertions to check against stored facts.

`transactions.command_transaction` commits a receipt and its typed result with
the handler's effects. Concurrent identical requests serialize on their request
ID. A committed retry reads its original result; an interrupted transaction leaves
no receipt or effects. The caller binding authenticates the actor and reconciles
dispatches before entering. Eligibility and work-fence checks remain the handler's
responsibility. This primitive alone does not authorize a workflow.
New commands lock `authority_head` while checking policy retirement and committing
their effects, so retirement cannot race that check. A replay only reads history.

`dispatch_store` persists and reconstructs an exact, versioned dispatch plan:
ordered arguments, the full canonical scheduler job name, workspace artifact,
resources, retry limits, timeouts and secret references. The job name includes
its original user/parent namespace and ends with the intent's UUID-derived
correlation name. Its digest is checked against the immutable intent on write
and read. Secret resolution and scheduler calls happen outside transactions.
An intent cannot commit without its descriptor, contiguous arguments, verified
workspace and matching cost reservation. Its inputs are sealed at commit.

Budget reservations serialize within each execution. Terminal cost can remain
unknown: exhaustion releases the work lease immediately and retains its cost
reservation. Settlement requires a separate versioned metering-completion receipt
from an authenticated provider binding. The receipt cites the terminal observation,
exact usage-event rows, final cost, provider receipt identity and completion time.
PostgreSQL checks subjects, counts and totals, then seals those links. An explicit
zero-cost usage event can support a zero-cost receipt; missing cost stays NULL.
For an authenticated definitive pre-start rejection, reconciliation writes a
`dispatch_rejection` receipt and a `known_zero_usage` event, then settles through
the metering receipt. Missing jobs, timeouts and ambiguous replies do not prove
zero usage. A recorded acceptance prevents this rejection path.
Future capacity counts actual usage and outstanding reservations. Late usage
before or after settlement preserves the receipt, appends a typed adjustment and
updates remaining capacity.
If late charges exhaust the budget, later reservations fail; existing charges and
reservations remain recorded. Accounting does not undo work already dispatched.
Output contracts must declare at least one permitted artifact, evidence or
measurement role with minimum and maximum counts. Definition insertion rejects an
empty contract. Completion rejects missing, extra or unknown roles
and invalidated artifact candidates; verification locks serialize invalidation
against completion.
Cited measurements require current verification and a successful measured outcome.
They must come from the same run or a sealed explicit `run_binding` input. Receipt
evidence uses an `evidence` verification head; cited measurement and evidence heads
remain locked through completion. Invalidated or unverified inputs cannot qualify.

`reconciliation.reconcile_open_dispatches` reads the scheduler by deterministic
persisted full job name before taking database locks. A mismatched readback is
refused before recording terminal state, including at the database write boundary.
Reconciliation records exhaustion and
releases work, preserves newer lease holders, and retains ambiguous readbacks for
later reconciliation. Exit zero requires a matching committed stage receipt;
otherwise it records an integration failure. Real PostgreSQL tests exercise this
with a stateful external scheduler substitute. The Iris adapter is tested through
the native `IrisClient` with a substitute ControllerService transport. Real Iris
unattended root-death acceptance remains pending.

## Execution service and adapters

Construct `execution_service.ExecutionService` with a PostgreSQL engine, scheduler
lookup binding, output verifier, intake-authority binding and an authenticated
opaque actor. Each method authenticates first, then reconciles open dispatches
before a write. It returns only after commit. Replaying a completed request does
not depend on the continued availability of its external payload.

All imports below are under `finestore.atlas`. Request/result pairs in `commands`
are `StartWork`/`WorkStarted`, `RegisterOutput`/`OutputRegistered`, and
`FinishStage`/`StageFinished`. Their frozen Pydantic models define required fields;
`CommandContext` in `types` carries the request ID and pinned policy. Construct
requests from those models rather than untyped dictionaries. Bind
`reconciliation.DispatchScheduler`, `execution_service.OutputVerifier` and
`execution_service.IntakeAuthority` explicitly. The authenticated actor comes from
the calling service's authentication boundary, never from trusting a request field.

The supplied `finestore.testing.atlas_execution.ScratchIntake` is test-only. It
permits only a disposable `marina_test_*` database and does not read or authorize
the production catalog, licenses or intake queue. The handlers check that scratch
ledger's identity, lifecycle, claims, policy digest, leases and budgets; passing
these tests does not establish production eligibility. A production binding must
adopt the approved catalog authority and supply its authorization before cutover.

`start_work` registers a new unknown source or checks an existing execution's
subject, lifecycle and expected revisions. Repair requires registration, a real
retained version, Excluded state and open typed Reasons. It checks conflicting
source ownership, attempt order, immutable code and definitions, then commits the
lease, run, sealed input bindings, budget reservation and exact dispatch plan.
Retry capacity includes retries reserved by other open dispatches. The reuse key
is recomputed from the stage key, input/definition digests, code identity and output
contract digest; run IDs and attempt numbers do not affect it. Reuse selection and
descendant recomputation are not implemented by this service.
Measurement and evidence bindings are qualifying inputs: measurements must have
a measured outcome and the exact current verification event; receipts must be
verified, and invalidated inputs are refused. These checks run at claim and again
before submission. Diagnostic facts remain queryable but cannot be bound through
these qualifying roles. QC issue rates and conclusiveness remain informational;
qualifying here means evidence integrity, not a positive QC judgment.

`register_output` independently verifies the object before taking transaction
locks, then rechecks the work lease and original run's dispatch fence. It records
a candidate, not a consumable output. Optional version/population registration
preserves the execution subject. A repair replacement inherits its excluded
version and retained upstream pin. `finish_stage` checks the run revision, code,
reuse key and original dispatch fence before committing outputs and typed receipts.
PostgreSQL enforces role cardinalities and current evidence verification.
The worker cannot publish an old run by presenting a newer lease token.
Every new receipt candidate must be cited by that completion; unlinked verified
evidence cannot be inserted as a side effect.

The experiment bindings are in `experiments/post_training/task_curation`:

- `atlas_payloads` streams regional payload verification at an exact
  `<root>/<run UUID>/<artifact UUID>/<sha256>` address. Its first validator accepts
  `task_spec` schema version 1 in Parquet, parses every task and checks the row
  count. Other contracts and proposed version/population metadata fail until
  their later-phase validators are implemented. Receipt
  digests are reconstructed from sealed run inputs and exact registered outputs.
- `atlas_workspace` restores a bounded, verified code zip using the maintained
  Iris extractor. It checks both compressed and expanded size, digest and object
  version. It cannot be used to stage datasets or model weights.
- `atlas_dispatch` prepares a frozen native `LaunchJobRequest` using maintained
  Iris environment, runtime-entrypoint, resource, duration and workspace builders.
  Its prepared operation calls `ControllerServiceClientSync.launch_job` directly.
  A parity test compares its bytes with the request built by `IrisClient.submit`.
  This first binding supports non-elevated CPU roots and a digest-pinned runtime
  image with no implicit setup. `network_mode='cluster'` maps to cluster-only
  egress, `disabled` to no egress, and `enabled` to public Internet egress.
  Ambient parent environment or placement inheritance is refused. Secret values
  resolve during preparation, with isolated file delivery. Prepared request bytes
  stay in memory and are hidden from representation; the ledger stores references only.
- `atlas_iris` looks up the original canonical job name. Missing, unavailable or
  timed-out readbacks remain unresolved. A mismatched identity is refused.
  Terminal cost stays unknown because Iris status is not a final metering receipt.
  Application failures remain failed/integration; worker and scheduling failures
  remain failed/infra. Retry counts alone never imply exhaustion. Exhaustion needs
  an explicit ledger budget result or a typed provider signal.

Revision 7 uses [PostgreSQL dispatch claims](dispatch-claims.md) for the authority
cutover. `ClaimReconciliation` and `claim_submission.submit_claimed` have no Iris
lookup dependency. The provider-receipt path below remains an explicit binding
for the earlier recovery harness and its sealed evidence; its liveness limitation
does not gate the claim protocol. Both bindings use the same command handlers.

The earlier provider-receipt workflow calls `ExecutionService.start_work(command)` first. Its
`WorkStarted` result supplies the committed run and lease for worker commands;
the dispatch intent ID remains `command.dispatch.intent_id`. After that call
returns, the binding explicitly calls `submission.submit_once(engine, scheduler,
submitter, command.dispatch.intent_id, actor=authenticated_actor)`. The scheduler
provides lookup for reconciliation; the separate submitter prepares and sends
the request. `ExecutionService` does not submit automatically. A resumed binding
can load the recorded intent ID from the execution ledger.

`submission.submit_once` first reconciles and prepares local inputs outside locks.
Workspace, secret and request-building failures leave the intent retryable without
an attempt marker. Before committing a fenced `dispatch_attempt`, a short transaction
rechecks ownership, all executable definitions, verified workspace/inputs and current
cost/retry exposure. Late usage cannot be erased to make room: `CapacityExceeded`
carries the cap kind, exposure and limit, and every reservation remains recorded.
Only the prepared RPC follows the marker. Concurrent callers cannot submit twice. A crash
after acceptance recovers by lookup; a crash before the marker permits the first
submission. A crash after the marker but before the RPC stays unresolved: a
missing job does not prove non-acceptance. This remaining liveness gap needs a
stronger scheduler idempotency or non-acceptance contract before that recovery gate
can pass. No retry path invents zero usage or a replacement job name.

Subprocess tests use separate Python processes, real disposable PostgreSQL and a
stateful file-backed external scheduler substitute. Those files represent the
substitute provider's state, never Atlas authority. They exercise intent and
acceptance crashes, candidate/completion commit crashes, duplicate completion,
concurrent ingest and terminal exhaustion. They are not evidence of real Iris
recovery. No live schema installation, serving cutover or operational submission
is enabled by these tests.

A work claim is an ownership lease on a work item. An exclusion claim is a
version-scoped assertion that a source has a defect. Exclusion-claim clearance
requires evidence; releasing a work lease does not clear an exclusion claim.

| Command | Preconditions | Atomic effects |
|---|---|---|
| `start_work` | Resolve canonical identity and aliases; check current catalog authority and workflow eligibility; no conflicting active claim; budgets valid | Candidate identity if new, execution/stage inputs, owned work item, lease, intent and receipt |
| `register_output` | Current lease/fence; upload immutable per-attempt object; independent digest/region/output-contract verification | Artifact candidate, verification event and durable output registration; no consumable stage output |
| `finish_stage` | Current work fence and stage revision; matching reuse key/code/inputs; all required roles verified | One winning stage completion and its consumable output links, completion event and receipt |
| `record_measurement` | Typed kind payload; exact subjects/protocol; evidence references verified; outcome preserved | Measurement, child and evidence rows; policy-selected result if eligible; failed retry never displaces valid evidence |
| `transition_source` | Current authority/policy and expected revisions; inherited claims accounted for; individual clearances proved | Claim decisions and lifecycle transition, plus optional source-selection promotion together |
| `record_decision` | Current authenticated policy authority, work fence and typed reasons/evidence | License, privacy, waiver, obligation, frozen-version, repair-outcome, correction, claim application or definition-retirement fact; no lifecycle transition |
| `seal_release` | Frozen exact membership; clean code; current license/admission/privacy, claims, waiver and inclusion-obligation checks | Durable prepare/backup/restore; atomic seal only after current-authority revalidation |
| `publish_release` | Repeat live-authority checks under the authority lock; current or explicitly authorized frozen versions; artifacts still valid | Fresh prepare/backup/restore; publication and obligations together at atomic finalize |

Ingest accepts exactly one catalog-unknown source. Repair accepts exactly one
existing pinned Excluded source with typed Reasons. Intake metadata cannot
supply a pin or claim to bypass this check. Build warns on every in-scope Pending
source with ownership status; blocking follows explicit policy. Drift demotes
Admitted to Excluded with evidence and Reasons.

QC quality, issue rates and conclusive coverage are informational. Reviewer
qualification controls the applicability of QC measurements. Missing or corrupt
observations are integrity failures; never fabricate an unavailable judgment in
place of a returned response. Infrastructure failure and unmeasured values do
not become incorrect, successful or zero-valued task observations.

`transition_decision` is the lifecycle authority. An `admission_decision` is a
release citation bound to exactly that Admitted transition and population; it
cannot independently change lifecycle or admit a different source. Pending,
Excluded and partial repairs do not require selection promotion.

Repair creates a new version when converter, grader or environment changes,
even at the same upstream pin. Claim applications are version-scoped: proving
the replacement fixed a defect does not rewrite the old broken version.
Selections are append-only chains with one initial row and one successor per
row. Release membership stays frozen and catalog metadata remains queryable
regardless of payload eligibility.

## Phase 1 failure-injection plan

Use disposable real PostgreSQL through `marina.testing.test_database`; do not
use SQLite or mock database calls. External execution boundaries may use a
stateful fake scheduler/object store with deterministic fault points. Repeat
the controller recovery cases through the maintained Iris root-job entrypoint
before claiming an unattended execution gate. Obtain explicit operational approval
for each Iris test job before submission. Do not install local pollers or background agents.

The execution candidate is the [maintained in-region release root](../../../../../experiments/post_training/task_curation/release_stages/__main__.py),
specifically `_submit_root` and `_root_command`, with bounded failure/preemption retries. Its database dispatch
and recovery integration is not implemented. Persist intent before scheduler
calls; lookup by correlation ID before retrying an ambiguous submission. A
terminal root failure must be reconciled by the next `AtlasCommands` write command
(including evidence and decision writes, a new request, build and seal) or root
startup. Every such entry point must
use their selected reconciliation binding first. The earlier provider-receipt
harness reconciles open intents against deterministic Iris job names,
record typed terminal outcomes and release the work lease. Exhaustion requires
an explicit ledger budget result or typed provider signal. Scheduler exit zero is
insufficient for completion without the matching committed stage receipt. No Iris
controller change, observer process or local poller is required. The phase-1
root-death case is historical provider-path evidence. The authority cutover uses
the claim-protocol gates in [dispatch-claims.md](dispatch-claims.md).

| Injection | Persisted setup and fault | Required result |
|---|---|---|
| Concurrent admission to work | Two independent transactions request the same canonical source/aliases and starting revision | One claim/dispatch intent; loser sees a typed conflict; no duplicate job or spend |
| Event rollback | Raise after event/head writes but before commit | Neither audit event nor derived head advances |
| Expired owner takeover | Owner A's lease expires; B claims with a higher fence; A finishes late | Only B publishes; A cannot overwrite selected bytes; orphan objects remain unselected |
| Upload interrupted | Kill uploader before verification | No consumable output; retry reconciles or recomputes under the same logical stage |
| Upload complete, commit interrupted | Verified candidate exists; controller dies before completion commit | Durable intent/registration locates the exact object; recovery completes once without folder guessing |
| Duplicate completion | Deliver completion twice and race distinct attempts of the same stage generation | One selected completion and one logical result; all attempts remain auditable |
| Scheduler accept interrupted | Kill dispatcher after remote accept but before job-ID recording | Correlation lookup reattaches the accepted job; no duplicate submission |
| Ambiguous scheduler lookup | Lookup cannot determine whether submit succeeded | Persist typed unresolved state; bounded retry/backoff; never blindly submit another job |
| CLI and root termination | Terminate CLI, then kill the root mid-stage | Maintained backend restart recovers from stored inputs; CLI presence is unnecessary |
| Final root retry dies | Kill the final root attempt, then invoke any `AtlasCommands` write command | Correlation lookup records terminal failure and releases its work item; exhaustion requires an explicit ledger budget result or typed provider signal |
| Retry/cost budget exhausted | Exhaust configured budget across all attempts, including infra failures | Terminal typed event; no further submissions; work lease released |
| Sealed artifact invalidated | Delete or corrupt one dependency after completion | Exact verification fails; only affected descendants rerun; unaffected siblings remain reusable |
| Wrong workflow input | Ingest known/Pending source or repair unknown/unpinned/non-Excluded/reasonless source | Refused before dispatch or cost reservation |
| Repeated command ID | Replay identical request, then same ID with different content | Identical result for replay; conflicting content fails without extra effects |

Later phases add failed-measurement selection, same-pin grader repair, partial
multi-claim repair, historical privacy, waiver expiry, informational QC and
drift-during-publish gates, plus a no-S3 evidence restore in phase 3 and private
HF dump/restore validation in phase 4. A corrupt dump or row-count/invariant
mismatch blocks the release; a drift between backup and finalize leaves it
unexposed and requires a new backup. A phase passes only after its implementation and
automated assertions exist; this plan is not evidence that recovery works.

The phase-3 evidence-restore gate restores a consistent database dump into scratch
PostgreSQL with S3 access disabled. It must reproduce all lifecycle states, reasons,
decisions and their typed evidence using database rows alone. Bulk payload bytes
remain external and are not required to reconstruct those decisions.

The numbered cutovers below are phases 1 through 4. Each moves authority only
after the full schema is installed and that phase's automated gates pass:

1. Execution, artifact registration and stage progress writers move after the
   phase-1 recovery gates pass.
2. Source identity, versions, lifecycle decisions and selections move after the
   legacy catalog import proves semantic parity. Switch the lifecycle writer
   atomically. Frontend readers remain on the existing serving snapshot until
   their phase-4 cutover.
3. Definition, population, task-index and measurement writers move after typed
   evidence import and the no-S3 evidence-restore gate pass.
4. Work-queue planning and release orchestration plus frontend readers move after private
   HF backup/restore and serving parity gates pass.

Phase 1 moves per-stage execution progress and its ownership leases. Phase 4
moves the higher-level queue planner that chooses work and release membership;
it does not install a second writer for the execution rows moved in phase 1.

Each cutover requires its own validated backup. Keep legacy files until every
reader has moved, and generate compatibility exports during the transition.
The cutover backup intent names the migration phase and authority revision rather
than payload-release membership. The cutover finalizer must revalidate that
revision before switching writer/reader authority. That operational finalizer,
its exact import snapshot and deployment switch are not implemented here.

Run the ledger's real-Postgres behavior tests explicitly:

```bash
uv run --frozen --package marin-finestore --extra postgres --group test \
  pytest lib/finestore/tests/test_atlas_*.py -m docker
```
