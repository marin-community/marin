# Atlas next-release stage audit

2026-12-05. Audited branch `atlas-track2-db-ingest` at `e4306366cd` against the DB-first next-release requirement. The next release must have one DB owner for current source state and exact-pin evidence, with no separate stage solely to copy that state. This file records removal/consolidation decisions; migration `infra/marina/apps/rl_data_catalog/migrations/m0005_source_registry_and_receipts.py` does not delete stages, delete legacy evidence, deploy code, or select a catalog. Existing consumers remain until their replacements are wired and verified.

`S` means `atlas_source_registry`; `R` means `atlas_stage_receipts`. A current receipt is keyed by `(source_id, pin_sha256, stage, impl_version)`, must have `passed=true`, and must match complete input identities and verified regional output digests. Imported `legacy/*`, `legacy-document` and baseline rows have `passed=false` and cannot satisfy a native measurement gate.

KEEP means the named responsibility still needs executable policy, external I/O, measurement, deployment, or boundary validation. A kept helper is explicitly not a separate pipeline stage. COLLAPSE INTO DB removes a separate lifecycle ledger, pointer export or projection job; any necessary typed validator remains inside its owning transaction or worker. DELETE removes a next-release stage/CLI with no unique responsibility. Proposed S metadata fields and normalized R payloads below need typed producer/consumer wiring; m0005 alone does not implement those consumers.

The release cut reads S and passing R in one SQL snapshot and writes an unselected `atlas_loads` row plus `atlas_source_lifecycle`. It preserves full registry/receipt snapshots on `atlas_loads`. Complete catalog/curriculum population loads, live-DB package compatibility checks, deployment and external checks remain required before any separately authorized selection.

## Next-release execution units

Consolidate ingest into four execution units: intake (claim, license, regional upstream/archive), convert plus dedup, verify plus grade (census, overlap, controls, lexical and sample QC under their required resource profiles), and retained publication plus the DB qualification transaction. Kept library modules remain helpers within those units; KEEP does not justify a separate scheduler node for each helper. Different regional/runtime requirements may require child workers inside a unit.

Consolidate release into a SQL snapshot and admission transaction, package build plus compatibility probes of the released factory against the staged load and the candidate factory against the selected live load, and publication/selection plus hosted/exposure acceptance. Regional corpus, embedding, curriculum and text-codec compute runs only when its exact inputs changed; the release selects its passing receipts. Keep a failed target unselected and preserve the prior public cut.

The audited roots are `experiments/post_training/task_curation/ingest_stages/`
and `experiments/post_training/task_curation/release_stages/`.

## Every ingest module

| Module | Verdict | Unique responsibility or replacement |
| --- | --- | --- |
| `__init__.py` | KEEP | Package namespace only; no independent stage. |
| `__main__.py` | KEEP | Single typed ingest/repair/continue/improve entry point; orchestrates the retained responsibilities without another truth store. |
| `backend.py` | KEEP | Run positive/negative controls and backend measurements on regional workers; persist exact-pin results in R. |
| `bake_verify.py` | COLLAPSE INTO DB | Use environment-build/backend control receipt lookup in R; keep the actual first-image execution as an environment_build helper, remove its separate stage/CLI. |
| `candidate_platform.py` | KEEP | Execute the consumer-platform image compatibility gate; store its measured witness in R. |
| `carry_forward.py` | COLLAPSE INTO DB | SELECT a passing R row for source, pin, stage and implementation, then verify inputs and regional output digests. No independent carry artifact pipeline. |
| `conversion.py` | KEEP | Transform upstream bytes to canonical TaskSpecs and record drops; database queries cannot perform this conversion. |
| `converter_binding.py` | KEEP | Load the reviewed converter and enforce its row/environment contract inside conversion; a library helper, not another stage. |
| `db_qualification.py` | KEEP | Lock and atomically commit lifecycle, exclusion claims cleared by new qualification evidence and qualification evidence to S and R. |
| `eligibility.py` | COLLAPSE INTO DB | Read S by source_id and validate the requested transition inside the same transaction; remove legacy starting-state reconstruction. |
| `environment.py` | KEEP | Select the execution workspace; shared runtime plumbing, not a persisted stage. |
| `environment_build.py` | KEEP | Build and publish digest-pinned task images in-region; retain regional resource and build-context checks. |
| `graph.py` | KEEP | Schedule regional compute and bind dependencies; consult R for completed work instead of maintaining a second truth ledger. |
| `guard.py` | KEEP | Attest submitted code and worker bundle; DB records do not prove the bytes being executed. |
| `host_inputs.py` | COLLAPSE INTO DB | Read S plus the chosen atlas_published_releases record in one bounded metadata snapshot; keep candidate-platform execution in its existing gate. |
| `improve_binding.py` | COLLAPSE INTO DB | Compare exact census/input digests in R and update S metadata transactionally; no separate reconciliation declaration document. |
| `improve_carry.py` | COLLAPSE INTO DB | Query R for unchanged per-row control identities; retain the per-row identity comparison as a receipt validator. |
| `improve_diff.py` | KEEP | Compute row conservation and allowed-field changes from regional populations; save the diff witness in R. |
| `improve_gaps.py` | COLLAPSE INTO DB | Derive work items from missing/stale R rows joined to S; route typed defects as application logic without a second gap ledger. |
| `improve_plan.py` | KEEP | Define allowed change classes and their re-entry requirements; a policy helper, not a separate job. |
| `ingest_config.py` | KEEP | Validate explicit source pins and requested policy at the input boundary; do not make configuration a mutable source registry. |
| `inventory.py` | DELETE | Historical script inventory is migration documentation; it produces no next-release evidence. Retain the historical INVENTORY.md. |
| `landing.py` | COLLAPSE INTO DB | db_qualification commits S/R under a source lock; remove Git pointer landing, atlas-push locking and registry proposal choreography after remaining consumers migrate. |
| `lexical.py` | KEEP | Run lexical/decontamination measurement over the exact regional population; record its result in R. |
| `licensing.py` | KEEP | Acquire and evaluate license/provenance evidence before payload acquisition; write the decision to S/R. |
| `normalized_population.py` | KEEP | Materialize deduplicated canonical rows and measure census in-region; S/R own identities and results, not task payloads. |
| `overlap.py` | KEEP | Compute fingerprints and cross-source overlap in-region; save the measured result in R and identity tables. |
| `placement.py` | KEEP | Enforce worker/bucket region before payload I/O; database state cannot substitute for execution placement. |
| `planning.py` | KEEP | Derive immutable execution identity and regional destinations; helper invoked once at submission. |
| `population.py` | KEEP | Resolve and fingerprint the selected SHA-bound population in-region; persist the resulting pin in R. |
| `preflight.py` | KEEP | Exercise exact worker argv with metadata-only host stubs; catches executable setup errors before regional launch. |
| `publication.py` | KEEP | Publish retained task bytes and remeasure the resulting pin in-region; declaration mutation delegates to db_qualification. |
| `publication_parent.py` | COLLAPSE INTO DB | Select the prior passing sample-qc row from R by exact parent inputs and converter identity; no independent parent-pointer document. |
| `publication_worker.py` | KEEP | Execute publication-only continuation beside payloads; reuse only the exact DB-bound earlier sample evidence. |
| `qc.py` | KEEP | Freeze and inspect a regional task sample and bind reviewer outcomes; R stores the sample and review evidence. |
| `qualification_run.py` | COLLAPSE INTO DB | Query the committed qualification receipt in R for retry state; source locks and idempotency replace out-of-checkout landing hold files. |
| `queue.py` | COLLAPSE INTO DB | Represent source claim/owner in S with a transactional compare-and-swap; keep queue URLs as provenance, not a second lifecycle authority. |
| `raw_archive.py` | KEEP | Preserve upstream raw bytes in-region before destructive filtering; store its immutable receipt in R. |
| `receipts.py` | KEEP | Validate exact inputs, digests and stage versions and persist R; receipt documents remain immutable evidence, not current-state pointers. |
| `registry_update.py` | COLLAPSE INTO DB | S holds current declarations and R holds fingerprint/population locators; replace Git/HF pointer compare-and-swap with a source transaction. |
| `requester.py` | KEEP | Integrate explicit external issue pickup/completion notifications; DB claim state supplies idempotency. No notifications are sent by this audit. |
| `resume.py` | COLLAPSE INTO DB | Read exact execution inputs and completed versioned receipts from R; retain checkout reconstruction as a scheduling helper. |
| `resurvey.py` | KEEP | Recompute overlap against a changed registry snapshot while reusing a fixed population; persist a new measurement in R. |
| `ruled_exclusions.py` | COLLAPSE INTO DB | Store typed source/row rulings in S metadata/exclusion_claims and their signed evidence in R; query by source and pin. |
| `source_closure.py` | KEEP | Verify typed closure evidence and atomically change S plus R, including keeper identity checks for duplicate closures. |
| `submission.py` | KEEP | Submit workers and sample-QC execution roots in the required region with explicit DB credentials/configuration; no source-state mirror. |
| `upstream.py` | KEEP | Download and digest-check pinned upstream bytes directly on regional workers; persist the manifest receipt in R. |
| `worker.py` | KEEP | Run the exact submitted argv and dispatch regional stage bodies; execution cannot be replaced by a metadata query. |

## Every release module

| Module | Verdict | Unique responsibility or replacement |
| --- | --- | --- |
| `__init__.py` | KEEP | Package namespace only; no independent stage. |
| `__main__.py` | KEEP | One release entry point; submit retained compute and invoke the atomic release transaction. |
| `admission_check.py` | COLLAPSE INTO DB | Join S to current passing R by exact pin and required stage; typed admission validation runs within the release transaction. |
| `alerts.py` | KEEP | Emit execution failures and results; telemetry is distinct from source/release state. |
| `archive_snapshot.py` | KEEP | Create a restorable immutable database export on a regional worker; archive identity lives in R. Never export payloads through the Mac. |
| `atlas_drift.py` | KEEP | Measure changed license/grader/recipe evidence before admission; persist decisions in S/R. Cached rows alone cannot detect external drift. |
| `backend_validation.py` | COLLAPSE INTO DB | Select exact-pin backend-oracle receipts in R and their atlas_backend_* projection; rerun backend compute only when inputs change. |
| `build_gate.py` | KEEP | Uncached execution/ownership admission immediately before launching work; read S/R and preserve ownership checks that refuse conflicts immediately. |
| `build_route_deferrals.py` | COLLAPSE INTO DB | S status/stage/pending_claims plus the ruled route receipt in R replace a parallel deferral list. |
| `build_warnings.py` | COLLAPSE INTO DB | SELECT Pending rows, owner and claims from S; render warnings without a separate stage. |
| `catalog_load.py` | KEEP | Validate a complete target and atomically select its catalog in an explicit future release; this migration does not invoke selection. |
| `catalog_stage.py` | COLLAPSE INTO DB | Use an unselected atlas_loads row and its full S/R snapshots plus atlas_source_lifecycle; remove intermediate staged-catalog bundles. |
| `census.py` | KEEP | Measure physical population/actor/integrity facts in-region; record versioned exact-pin census evidence in R. |
| `census_route_correction.py` | KEEP | Remeasure an unchanged population through its corrected execution route; persist route identity and results in R. |
| `contract_census.py` | COLLAPSE INTO DB | Project the selected census receipt into atlas_derived_contracts inside the load transaction; no independent measurement. |
| `corpus_assembly.py` | KEEP | Materialize the frozen regional curriculum corpus and check coverage; DB owns only its identity and evidence. |
| `cpu_embedding.py` | KEEP | Compute missing embeddings in regional partitions; exact cache/input identities and completion evidence belong in R. |
| `curriculum_compose.py` | KEEP | Compute curriculum assignments and conserve retained membership from measured populations; write an immutable result. |
| `curriculum_load.py` | KEEP | Load a complete curriculum and atomically select curriculum_current after coverage/text checks; distinct from computing assignments. |
| `declarations.py` | COLLAPSE INTO DB | SELECT S in the release transaction and freeze it in atlas_loads.source_registry_snapshot; stop importing Python declarations as current truth. |
| `definition_process.py` | KEEP | Isolate a frozen recipe probe in its own interpreter; runtime correctness cannot be inferred from DB records. |
| `drift_bindings.py` | COLLAPSE INTO DB | Join the selected census/retention R rows and their input digests; remove the extra binding document. |
| `embed.py` | KEEP | Run the regional semantic pipeline for the assembled corpus and persist the result identity in R. |
| `embedding_execution.py` | KEEP | Validate exact cache coverage and measured accelerator parity before choosing execution; store the decision in R. |
| `exact_identity.py` | KEEP | Measure question/answer identity over exact regional populations; save results in atlas_identity_measurements and R. |
| `executed_admission_route.py` | COLLAPSE INTO DB | Store executed route and census identity in the exact-pin R payload; use one receipt validator instead of another route artifact. |
| `executed_admission_routes.py` | COLLAPSE INTO DB | Read exact grading/census R rows and their executed route; remove the separate routes manifest. |
| `exposure_probe.py` | KEEP | Probe anonymous public routes and private-content withholding after deployment; database metadata cannot prove HTTP exposure. |
| `fingerprint_index.py` | COLLAPSE INTO DB | Query fingerprint-overlap R rows joined to S; keep legacy index reading only for bounded import/retained historical exports. |
| `fresh_qc_index.py` | COLLAPSE INTO DB | Join exact-pin sample-qc R rows with atlas_review_current and atlas_review_batches; no materialized JSON panel index. |
| `frozen_build.py` | KEEP | Validate the actual frozen executable/data scope before continuation; reuse evidence only after identity checks. |
| `frozen_build_worker.py` | KEEP | Run frozen executable checks on the registered worker; thin runner under frozen_build, not an extra evidence authority. |
| `graph.py` | KEEP | Schedule irreducible compute and release checks; remove projection-only nodes after DB readers are wired. |
| `guard.py` | KEEP | Validate landed source and submitted code identity before execution; preserve the source attestation boundary. |
| `history_staging.py` | COLLAPSE INTO DB | Use INSERT SELECT from the explicitly retained load into atlas_assessments/review tables in the target load transaction; no host-side copy plan stage. |
| `hosted_check.py` | KEEP | Exercise the installed API and rendered population after release; DB checks do not exercise application behavior. |
| `identity_backend_compose.py` | COLLAPSE INTO DB | Project selected exact-pin R and reviewed atlas_identity_*/atlas_backend_* rows into the target load transaction; retain validators, remove the separate composition stage. |
| `identity_overlap_refresh.py` | KEEP | Measure requested source pairs over frozen populations in-region; save versioned identity evidence in R. |
| `inventory.py` | DELETE | Historical out-of-repo script enumeration has no next-release responsibility; retain the existing historical documentation. |
| `lifecycle_inventory.py` | COLLAPSE INTO DB | SELECT source_id,status,stage,claims FROM S; immutable releases read atlas_source_lifecycle by load_id. |
| `live_applet.py` | KEEP | Read current package version/access mode from Marina for optimistic publication checks; distinct from catalog lifecycle state. |
| `main_grader_drift.py` | KEEP | Compare executed grader definitions to current source code and report stale definitions; save measured results in R. |
| `main_sources.py` | KEEP | Discover newly declared training inputs from the chosen main revision; upsert proposed intake into S without treating the discovery report as lifecycle truth. |
| `manifest.py` | KEEP | Typed identities and immutable evidence references remain API contracts; current selection is owned by DB pointers. |
| `marina_release.py` | KEEP | Publish a package through Marina after the live-DB compatibility probe; code deployment is distinct from catalog loading. |
| `metadata_continuation.py` | COLLAPSE INTO DB | Make a new unselected atlas_loads snapshot with reviewed S changes and unchanged passing R identities; remove bespoke continuation projection graphs. |
| `paced_query.py` | KEEP | Bound SQL transport retries and response sizes; shared client plumbing, not a pipeline stage. |
| `package_inputs.py` | COLLAPSE INTO DB | Derive package counts/oracle inventory from the chosen atlas_loads snapshots and count/backend tables; no parallel census-derived package-input stage. |
| `package_preview.py` | KEEP | Build an immutable application package from source and the selected load contract; package bytes require an actual build. |
| `plan_derivation.py` | COLLAPSE INTO DB | Read S/R and explicit retained atlas_published_releases/load IDs in one snapshot; persist release request identity without another authoritative plan export. |
| `policy_recut.py` | COLLAPSE INTO DB | Freeze a new atlas_loads S/R snapshot for reviewed policy changes; same data pins select the same passing R rows. |
| `preflight.py` | KEEP | Check executable code and inputs before dispatch; persist freshness evidence in R where applicable. |
| `preflight_slices.py` | KEEP | Construct bounded validation inputs for exact stage argv; helper under preflight, not another persisted stage. |
| `prior_curriculum.py` | COLLAPSE INTO DB | SELECT manifest,release_id,release_uri FROM curriculum_loads WHERE load_id=:retained; validate its immutable digest. |
| `probe_released_factory.py` | KEEP | Execute the candidate/released factory against the live DB and staged load before publish; keep its package and oracle-asset compatibility checks. |
| `prune_loads.py` | KEEP | Explicit load-retention maintenance with verified regional backups; outside the normal next-release critical path. |
| `public_input_reuse.py` | KEEP | Prove complete task correspondence before alignment reuse; run regional comparison and record the witness in R. |
| `publication_census.py` | COLLAPSE INTO DB | Join current exact-pin census R rows with the retained load snapshot; enforce conservation in the load transaction, remove merged census JSON. |
| `published_release.py` | KEEP | Seal a verified public cut in atlas_published_releases/atlas_publication_current after external checks; this identifies a public release independently of in-flight loads. |
| `qc_browse.py` | COLLAPSE INTO DB | Bind selected review IDs to the target load with INSERT SELECT over atlas_review_* tables after exact-pin checks; no host copying stage. |
| `qualification_catalog.py` | COLLAPSE INTO DB | Query R for qualification outcomes joined to S; replace mutable qualification/admission/deferral JSON indexes with DB rows. |
| `qualification_freshness.py` | KEEP | Compare executed seals with the code/runtime the next build executes; DB presence alone does not establish freshness. |
| `qualification_physical.py` | KEEP | Verify the driver archive and physical-control proof against executed bytes; evidence validator under qualification. |
| `qualification_types.py` | KEEP | Typed executable identity and proof contracts; library definitions, not jobs. |
| `recipe_identity.py` | KEEP | Compute semantic recipe/grader dependency identity from frozen source; persist the digest in R. |
| `refresh_inclusions.py` | COLLAPSE INTO DB | Query explicit inclusion obligations stored in S metadata with their policy receipt in R; enforce at release admission without a second registry. |
| `release_check.py` | KEEP | Orchestrate preflight, hosted and postpublish checks with typed phase receipts; retain only checks that exercise distinct boundaries. |
| `release_config.py` | KEEP | Validate the explicit release request, target and retained IDs; request input is distinct from stored source state. |
| `reverification.py` | KEEP | Choose deterministic samples and compare executable definitions; save outcomes in R. |
| `reverification_admission.py` | COLLAPSE INTO DB | Select explicitly admitted exact-pin qualification evidence from R and admission claims in S; no standalone admissions index. |
| `reverification_collect.py` | KEEP | Collect and verify actual physical-control outputs from regional execution; record normalized evidence in R. |
| `reverification_controls.py` | KEEP | Execute physical positive/negative controls under explicit ownership and org admission; store outcomes in R. |
| `reverification_deferral.py` | COLLAPSE INTO DB | Store Pending claims and owner in S with the exact deferral ruling receipt in R; remove the separate deferrals document. |
| `reverification_evidence.py` | KEEP | Read bounded, digest-verified qualification proof on regional workers; common evidence reader, not a stage. |
| `reverification_index.py` | COLLAPSE INTO DB | Validate and insert conclusive qualification receipts in R transactionally; query them by source/pin/version instead of publishing a JSON index. |
| `reverification_jobs.py` | KEEP | Submit registered CPU qualification jobs beside payloads; preserve admission and clean-code checks. |
| `reverification_ownership.py` | KEEP | Reconcile exact owned remote attempts before physical controls; DB claims do not prove external sandbox ownership/absence. |
| `reverification_packet.py` | KEEP | Build controls in the selected definition interpreter on workers; helper under physical execution. |
| `reverification_physical.py` | KEEP | Execute production oracle/nop Trials in the selected runtime; irreducible measurement. |
| `reverification_plan.py` | KEEP | Freeze executable source, runtime and deterministic sample inputs before regional work; persist its identity in R, avoid another current-state index. |
| `reverification_prepare.py` | KEEP | Stage exact panels and run paired static audits in-region; R records results. |
| `reverification_replacement.py` | KEEP | Select a deterministic same-stratum replacement after a reviewed task exclusion; preserve sample conservation and save the witness in R. |
| `reverification_scope.py` | COLLAPSE INTO DB | Read exact ruled exclusions from S/R and apply them to frozen request membership; remove the sidecar scope ledger. |
| `reverification_static_evidence.py` | KEEP | Validate executed static-route proof against the exact qualification; shared validator, not a separate job. |
| `reverification_static_producer.py` | COLLAPSE INTO DB | Read producer mode and route from the original exact-pin R payload; remove the omitted-route reconstruction artifact after complete native receipts exist. |
| `reverification_static_route.py` | KEEP | Execute an explicitly corrected static route against frozen qualification inputs in-region; record the new route measurement in R. |
| `runtime_closure.py` | KEEP | Compute and compare reachable installed distribution identities for executed code; persist the closure digest in R. |
| `sizing.py` | KEEP | Compute worker resource requirements from measured rows/bytes; scheduling helper with no lifecycle authority. |
| `snapshot_publication.py` | COLLAPSE INTO DB | Use cut_release_load for unselected S/R snapshots and transactionally populate atlas_derived_contracts; regional immutable exports remain optional archives. |
| `strict_audit.py` | KEEP | Check cross-table consistency and served/rendered bounds before and after release; share validators with hosted_check/release_check to avoid duplicate measurements. |
| `swesmith_census_inputs.py` | DELETE | Source-specific input assembly has no unique next-release role; use generic executed-route R payload selection and the common census input builder. |
| `text_scans.py` | KEEP | Run the text-codec scan beside each regional curriculum partition and aggregate measured results; persist evidence in R. |

## Graph node coverage

All eleven ingest enum stages: `claim` collapses to S claim/owner compare-and-swap; `license`, `stage-upstream`, `convert`, `dedup`, `census`, `fingerprint-overlap`, `backend-oracle`, `lexical`, and `sample-qc` KEEP their distinct measurement/I/O responsibilities; `declare` KEEP regional retained publication and collapse lifecycle landing into db_qualification. Raw archive, environment builds and platform checks remain owned suboperations, not new truth stores.

Release graph nodes that do not match a filename: `census_inputs` and `compose_manifest` COLLAPSE INTO DB as typed projections of the chosen S/R/load snapshot. `identity_review_binding` COLLAPSE INTO DB as exact-population review selection in atlas_duplicate_reviews/atlas_identity_measurement_reviews. `main_source_sync` KEEP main_sources discovery; `qc_browse_plan` COLLAPSE INTO DB with qc_browse; `text_scan_region[region]` KEEP regional codec scanning and `text_scans` KEEP aggregation of its measured receipts. `strict_audit_before` and `strict_audit_after` KEEP checks across the predeployment and served boundaries. `release_check_preflight`, `release_check_hosted`, and `release_check_postpublish` KEEP phase-specific external/executable checks; reuse their shared validators and measured receipts. All other graph nodes map directly to the module row above.

## Non-code files and historical inputs

| Path family | Verdict | Replacement or responsibility |
| --- | --- | --- |
| `ingest_stages/configs/*.json` | KEEP | Explicit reviewed requests/pins; not a source registry or proof of completion. |
| `ingest_stages/landing_proposals/*.json` | COLLAPSE INTO DB | Archive as historical evidence in R; current source/pointer updates use the S/R transaction. |
| `ingest_stages/ruled_task_exclusions.json` | COLLAPSE INTO DB | Typed row rulings in S metadata, with immutable ruling evidence in R. |
| `release_stages/definition_qualifications.ref.json` | COLLAPSE INTO DB | Exact-pin qualification R lookup; archive original reference and producer provenance. |
| `release_stages/difficulty_snapshots.json` | COLLAPSE INTO DB | atlas_difficulty_seals and atlas_difficulty_seal_loads select exact immutable measurements. |
| `README.md`, `DESIGN.md`, `INVENTORY.md` | KEEP | Operator/design/history documentation; update execution guidance as consumers migrate. |

## Completion conditions

Replace projection/index consumers before deleting their producers. Compare every SourceRegistryRow field and every imported receipt payload/digest against the authenticated atlas_sources/atlas_source_lifecycle join at the explicitly selected load; preserve private declarations in that baseline. The verification record must name its load ID. This does not prove parity with later branch-only declarations. Preserve all legacy raw JSON bytes and resolved registry generations as nonpassing archival receipts. Remeasure or validate native exact-input receipts before reuse. Run regional payload work beside storage; the Mac handles only bounded metadata. Keep current catalog/package pointers unchanged during m0005 and legacy import.

Coverage: 48 Python modules in `ingest_stages/`, 92 Python modules in `release_stages/`; every module has an explicit verdict, with graph-only nodes and non-code inputs covered above.

## Live migration verification

On 2026-12-05, m0005 was applied to app `c9742a15-fb46-4d56-bc88-aa916351ebd3` in schema `applet_c9742a15fb464d56bc88aa916351ebd3`. The authenticated baseline joined full declarations and lifecycle rows at catalog load `5061655e52db47c5ca8b49be34dda4f7`; it contained 391 sources, including 47 marked as withheld. The import preserved 311 JSON documents, 4,856 resolved entries and 5,167 legacy receipt/archive rows, plus one baseline provenance receipt. The `verify_parity` function in `experiments/post_training/task_curation/atlas_db_store.py` compared the live DB rows with `experiments/post_training/task_curation/datasets/` and its sibling `retired-inventory-only.json` at commit `e4306366cd`, and passed. A repeated import left source timestamps unchanged. All imported receipts remain nonpassing archival evidence.

The live server supports one transaction per SQL request. The authorized migration used its authenticated app-role SQL endpoint for additive DDL and conflict-preserving metadata insert batches, rather than the direct-connection CLI's single savepoint. Exact parity was checked through bounded SQL reads, including text chunks for individual JSON receipts above the response-size limit. No partial import was selected for serving.

`atlas_current`, `curriculum_current` and `atlas_publication_current` matched their pre-migration values after import and parity. No code revision or catalog load was selected. The anonymous [v49 page](https://atlas.oa.dev/v/49/) returned HTTP 200, and its table source API returned HTTP 200 with 222 rows after migration. This verifies additive import against the selected DB baseline; it does not establish native qualification freshness, strict lifecycle validity of legacy evidence, or parity with later branch-only declarations. Legacy JSON deletion and projection-stage removal remain follow-up work.
