# Atlas PostgreSQL foundation

The `postgres` extra provides the isolated `atlas_ledger` schema and eight typed
workflow command contracts. This foundation does not change the live catalog,
submit jobs, provide transaction handlers, or retire legacy files. The contracts
implement revision 6 and are Python models plus an `AtlasCommands` protocol, not a callable service yet.

## Authority boundary

The existing catalog loader remains the sole writer of `atlas_source_lifecycle`
and advances `atlas_current` only after immutable readback. Its shared
`finestore.rl.lifecycle.LifecycleRow` contract has landed separately. The load/count
adapter waits for the loader integration to land. No draft source is imported from
`infra/**` into this library.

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
frontend query uses the new ledger. During migration legacy files are generated
exports, with hand edits rejected. Production placement, roles and credentials
require a separate coordinator ruling before provisioning.

## Schema installation

`schema.install_schema(connection)` requires an explicit PostgreSQL transaction.
It takes a transaction-scoped migration lock, installs the ordered SQL resources,
and records their digest. Reinstall verifies that digest. A changed installed
migration is refused; later changes require a new migration. It creates no roles,
credentials, serving-table updates or current-catalog pointer changes.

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
policy and evidence. Those handlers are subsequent work, not passed gates here.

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

Every seal, publication and phase cutover prepares a backup intent. Seal/publish
freeze exact membership, take a consistent read-only snapshot for pg_dump and
counts, upload to a private open-athena HF dataset, restore in scratch Postgres,
then finalize in a short transaction. Finalize checks current authority, matching
prepared/sealed membership and code identity, the verified dump, non-empty restored
counts/invariants, compatible evidence destination and all live eligibility again.
Source and measurement selections both advance authority. Network calls never hold its lock.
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
before claiming an unattended execution gate. Register any Iris jobs with the
coordinator before submission. Do not install local pollers or background agents.

The execution candidate is the [maintained in-region release root](../../../../../experiments/post_training/task_curation/release_stages/__main__.py),
specifically `_submit_root` and `_root_command`, with bounded failure/preemption retries. Its database dispatch
and recovery integration is not implemented. Persist intent before scheduler
calls; lookup by correlation ID before retrying an ambiguous submission. A
terminal root failure is reconciled by the next execution-touching command
(including a new request, build and seal) or root startup. Every such entry point
first reconciles all open dispatch intents against deterministic Iris job names,
records terminal exhaustion and releases its work lease. Scheduler exit zero is
insufficient for completion without the matching committed stage receipt. No Iris
controller change, observer process or local poller is required. The phase-1
root-death gate must prove this recovery before any writer cuts over.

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
| Final root retry dies | Kill the final root attempt, then invoke any command | Correlation lookup records exhaustion and releases its work item before the command proceeds |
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

Run the foundation's real-Postgres behavior tests explicitly:

```bash
uv run --package marin-finestore --extra postgres --group test \
  pytest lib/finestore/tests/test_atlas_schema.py lib/finestore/tests/test_atlas_integrity.py \
    lib/finestore/tests/test_atlas_backup.py lib/finestore/tests/test_atlas_reconciliation.py -m docker
```
